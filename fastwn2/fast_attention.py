import torch
import triton
import triton.language as tl

from .attention_layout import KEY_TILE, QUERY_TILE


@triton.jit
def _attention(
    Q,
    K,
    V,
    Output,
    Indptr,
    Columns,
    Masks,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    rows = tile * M + tl.arange(0, M)
    cols = tl.arange(0, B)
    channels = tl.arange(0, D)
    qoff = (rows[:, None] * H + head) * D + channels[None, :]
    q = tl.load(Q + qoff, mask=rows[:, None] < N, other=0)
    peak = tl.full((M,), -float("inf"), tl.float32)
    norm = tl.full((M,), 0, tl.float32)
    acc = tl.full((M, D), 0, tl.float32)
    start = tl.load(Indptr + tile)
    end = tl.load(Indptr + tile + 1)
    for index in range(start, end):
        keys = tl.load(Columns + index) * B + cols
        koff = (keys[:, None] * H + head) * D + channels[None, :]
        k = tl.load(K + koff, mask=keys[:, None] < N, other=0)
        score = tl.dot(q, tl.trans(k)) * (1.4426950408889634 * D**-0.5)
        word = tl.load(
            Masks
            + (index * M + tl.arange(0, M)[:, None]) * (B // 32)
            + cols[None, :] // 32
        )
        valid = ((word >> (cols[None, :] % 32)) & 1) != 0
        score = tl.where(valid, score, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(score, 1))
        # Rows can be entirely masked in early tiles or in the padded tail.
        origin = tl.where(new_peak == -float("inf"), 0.0, new_peak)
        prob = tl.exp2(score - origin[:, None])
        decay = tl.exp2(peak - origin)
        norm = norm * decay + tl.sum(prob, 1)
        v = tl.load(V + koff, mask=keys[:, None] < N, other=0)
        acc = tl.dot(prob.to(v.dtype), v, acc * decay[:, None])
        peak = new_peak
    tl.store(
        Output + qoff, acc / tl.maximum(norm[:, None], 1e-30), mask=rows[:, None] < N
    )


class FastMeshAttention(torch.nn.Module):
    def __init__(self, layout, device):
        super().__init__()
        for name, value in layout.items():
            self.register_buffer(
                name, torch.as_tensor(value, device=device), persistent=False
            )

    def forward(self, x, weights, path):
        x = x.to(weights.values[path + "/mha_proj_q:w"].dtype)
        q, k, v = (
            weights.linear(x, path + "/mha_proj_" + suffix).reshape(len(x), 6, -1)
            for suffix in ("q", "k", "v")
        )
        attended = self.sorted_attention(
            q, k, v, weights.values[path + "/mha_final:w"].dtype
        )
        return weights.linear(attended, path + "/mha_final")

    def sorted_attention(self, q, k, v, out_dtype):
        n, h, d = q.shape
        out = torch.empty((n, h, d), device=q.device, dtype=out_dtype)
        _attention[(triton.cdiv(n, QUERY_TILE), h)](
            q,
            k,
            v,
            out,
            self.offsets,
            self.columns,
            self.masks,
            n,
            h,
            d,
            QUERY_TILE,
            KEY_TILE,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=True,
        )
        return out.reshape(n, h * d)
