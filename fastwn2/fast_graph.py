"""Fused CUDA kernels for inference-time graph messages and modulation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _modulated_norm(X, Mod, Out, N, C: tl.constexpr, B: tl.constexpr, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, B)
    offsets = rows[:, None] * C + cols[None, :]
    valid = (rows[:, None] < N) & (cols[None, :] < C)
    x = tl.load(X + offsets, mask=valid, other=0.0).to(tl.float32)
    mean = tl.sum(x, 1) / C
    centered = tl.where(cols[None, :] < C, x - mean[:, None], 0.0)
    inv = tl.rsqrt(tl.sum(centered * centered, 1) / C + 1e-5)
    scale = 1 + tl.load(Mod + cols, mask=cols < C, other=0.0)
    shift = tl.load(Mod + C + cols, mask=cols < C, other=0.0)
    tl.store(
        Out + offsets,
        centered * inv[:, None] * scale[None, :] + shift[None, :],
        mask=valid,
    )


def modulated_norm(x, modulation, *, out_dtype=None):
    x = x.contiguous()
    n, c = x.shape
    out = torch.empty_like(x, dtype=out_dtype)
    _modulated_norm[(triton.cdiv(n, 8),)](
        x, modulation, out, n, c, triton.next_power_of_2(c), 8, enable_fp_fusion=False
    )
    return out


@triton.jit
def _norm_reduce(
    X,
    Mod,
    Out,
    Nodes,
    N,
    C: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
    PACK_NODES: tl.constexpr,
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, B)
    valid = (rows[:, None] < N) & (cols[None, :] < C)
    scales = 1 + tl.load(Mod + cols, mask=cols < C, other=0.0)
    shifts = tl.load(Mod + C + cols, mask=cols < C, other=0.0)
    total = tl.full((R, B), 0, tl.float32)
    for edge in tl.static_range(D):
        idx = (rows[:, None] * D + edge) * C + cols[None, :]
        x = tl.load(X + idx, mask=valid, other=0.0).to(tl.float32)
        mean = tl.sum(x, 1) / C
        y = tl.where(cols[None, :] < C, x - mean[:, None], 0.0)
        inv = tl.rsqrt(tl.sum(y * y, 1) / C + 1e-5)
        total += y * inv[:, None] * scales[None, :] + shifts[None, :]
    if PACK_NODES:
        features = Out + rows[:, None] * (2 * C) + cols[None, :]
        nodes = tl.load(Nodes + rows[:, None] * C + cols[None, :], mask=valid, other=0)
        tl.store(features, nodes, mask=valid)
        tl.store(features + C, total, mask=valid)
    else:
        tl.store(Out + rows[:, None] * C + cols[None, :], total, mask=valid)


def norm_reduce(messages, modulation, target, degree, *, nodes=None):
    """Write reduced messages, or pack nodes and reduced messages side by side."""
    n = target.shape[0]
    c = messages.shape[1]
    _norm_reduce[(triton.cdiv(n, 4),)](
        messages,
        modulation,
        target,
        target if nodes is None else nodes,
        n,
        c,
        degree,
        triton.next_power_of_2(c),
        4,
        nodes is not None,
        enable_fp_fusion=False,
    )


@triton.jit
def _project_edge(
    E,
    Mod,
    W,
    S,
    T,
    Send,
    Recv,
    Bias,
    Out,
    N,
    C: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    HAS_RECEIVER: tl.constexpr,
    RECEIVER_DEGREE: tl.constexpr,
):
    rows = tl.program_id(0) * M + tl.arange(0, M)
    cols = tl.program_id(1) * B + tl.arange(0, B)
    features = tl.arange(0, K)
    e = tl.load(
        E + rows[:, None] * K + features[None, :], mask=rows[:, None] < N, other=0.0
    )
    scale = 1 + tl.load(Mod + features)
    shift = tl.load(Mod + K + features)
    e = e * scale[None, :] + shift[None, :]
    e = e.to(tl.float16)
    w = tl.load(
        W + features[:, None] * C + cols[None, :], mask=cols[None, :] < C, other=0.0
    ).to(tl.float16)
    a = tl.dot(e, w)
    sender = tl.load(Send + rows, mask=rows < N, other=0)
    a += tl.load(
        S + sender[:, None] * C + cols[None, :], mask=cols[None, :] < C, other=0.0
    )
    if HAS_RECEIVER:
        if RECEIVER_DEGREE:
            recv = tl.where(rows < N, rows // RECEIVER_DEGREE, 0)
        else:
            recv = tl.load(Recv + rows, mask=rows < N, other=0)
        a += tl.load(
            T + recv[:, None] * C + cols[None, :], mask=cols[None, :] < C, other=0.0
        )
    a += tl.load(Bias + cols, mask=cols < C, other=0.0)
    tl.store(
        Out + rows[:, None] * C + cols[None, :],
        a * tl.sigmoid(a),
        mask=(rows[:, None] < N) & (cols[None, :] < C),
    )


def project_edges(
    edges,
    weight,
    source,
    target,
    send,
    recv,
    bias,
    *,
    geometry_mod,
    receiver_degree=0,
):
    """Fuse the 32-channel geometry projection, node gathers and SiLU."""
    edge_count, features = edges.shape
    channels = weight.shape[1]
    out = torch.empty((edge_count, channels), device=edges.device, dtype=torch.float16)
    _project_edge[(triton.cdiv(edge_count, 32), triton.cdiv(channels, 128))](
        edges,
        geometry_mod,
        weight,
        source,
        source if target is None else target,
        send,
        recv,
        bias,
        out,
        edge_count,
        channels,
        features,
        32,
        128,
        target is not None,
        receiver_degree,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
