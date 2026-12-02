"""Exercise exact topology, padded boundary tiles and fused graph operations."""

import unittest

import numpy as np
import torch
from scipy import sparse
from torch.nn import functional as F

from fastwn2.attention_layout import KEY_TILE, QUERY_TILE, pack_layout


def example_layout():
    n = 149
    rng = np.random.default_rng(2025)
    mask = (rng.random((n, n)) < 0.1) | np.eye(n, dtype=bool)
    # A row with only its diagonal tests empty tiles before its first valid key.
    mask[0, :] = False
    mask[0, 0] = True
    lat = np.linspace(-89, 89, n)
    lon = rng.uniform(0, 360, n)
    return mask, pack_layout(sparse.csr_matrix(mask), lat, lon)


class TestTopology(unittest.TestCase):
    def test_packed_adjacency(self):
        mask, layout = example_layout()
        order = layout["order"]
        n = len(order)
        self.assertEqual(layout["masks"].dtype, np.uint32)
        restored = np.zeros(
            (
                ((n + QUERY_TILE - 1) // QUERY_TILE) * QUERY_TILE,
                ((n + KEY_TILE - 1) // KEY_TILE) * KEY_TILE,
            ),
            dtype=bool,
        )
        for block, (lo, hi) in enumerate(
            zip(layout["offsets"][:-1], layout["offsets"][1:], strict=True)
        ):
            for idx in range(lo, hi):
                col = layout["columns"][idx]
                restored[
                    block * QUERY_TILE : (block + 1) * QUERY_TILE,
                    col * KEY_TILE : (col + 1) * KEY_TILE,
                ] = np.unpackbits(
                    layout["masks"][idx].view(np.uint8), axis=1, bitorder="little"
                )
        np.testing.assert_array_equal(restored[:n, :n], mask[order][:, order])
        self.assertEqual(restored.sum(), mask.sum())


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestCudaKernels(unittest.TestCase):
    def test_attention_matches_dense(self):
        from fastwn2.fast_attention import FastMeshAttention

        mask, layout = example_layout()
        n = len(mask)
        torch.manual_seed(13)
        q, k, v = (torch.randn(6, n, 128, device="cuda") for _ in range(3))
        layer = FastMeshAttention(layout, "cuda")
        sorted_qkv = [
            t.transpose(0, 1)[layer.order].half().contiguous() for t in (q, k, v)
        ]
        actual = layer.sorted_attention(*sorted_qkv, out_dtype=torch.float32)[
            layer.inverse
        ]
        logits = (q @ k.transpose(1, 2)) / 128**0.5
        reference = (
            logits.masked_fill(
                ~torch.as_tensor(mask, device="cuda"), -torch.inf
            ).softmax(-1)
            @ v
        )
        torch.testing.assert_close(
            actual,
            reference.transpose(0, 1).reshape_as(actual),
            rtol=0.003,
            atol=0.0025,
        )

    def test_modulated_norm(self):
        from fastwn2.fast_graph import modulated_norm

        torch.manual_seed(41)
        edges = torch.randn(11, 768, device="cuda")
        modulation = torch.randn(1, 1536, device="cuda")
        scale, shift = modulation.chunk(2, dim=-1)
        torch.testing.assert_close(
            modulated_norm(edges, modulation),
            F.layer_norm(edges, (768,)) * (1 + scale) + shift,
        )

    def test_normalize_and_sum_three_edges(self):
        from fastwn2.fast_graph import norm_reduce

        torch.manual_seed(17)
        # Include padded channels and an incomplete final group of receiver rows.
        rows, degree, channels = 13, 3, 96
        x = torch.randn(rows * degree, channels, device="cuda")
        modulation = torch.randn(1, channels * 2, device="cuda")
        scale, shift = modulation.chunk(2, dim=-1)
        edges = F.layer_norm(x, (channels,)) * (1 + scale) + shift
        result = torch.empty(rows, channels, device="cuda")
        norm_reduce(x, modulation, result, degree)
        torch.testing.assert_close(result, edges.reshape(rows, degree, channels).sum(1))

    def test_cached_geometry_modulation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from fastwn2.fast_graph import modulated_norm, project_edges
        from fastwn2.graph import Graph

        torch.manual_seed(51)
        n, k = 39, 32
        prefix = "edges"
        shared = prefix + "/shared_dense/mlp"

        class FrozenWeights:
            def __init__(self):
                self.values = {
                    shared + "/linear_0:b": torch.randn(k, device="cuda"),
                    shared + "/linear_1:b": torch.randn(k, device="cuda"),
                    shared + "/linear_1:w": torch.randn(k, k, device="cuda"),
                }

            def linear(self, x, path):
                return torch.addmm(
                    self.values[path + ":b"], x, self.values[path + ":w"]
                )

        fixed = FrozenWeights()
        coords = np.random.default_rng(51).normal(size=(n, 4)).astype("float32")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "edges.npz"
            np.savez(
                path,
                features=coords,
                sender=np.arange(n) % 5,
                receiver=np.arange(n) // 3,
            )
            graph = Graph(path, "cuda", fast=True)
        edge_weight = torch.randn(4, k, device="cuda")
        geometry = graph.edge_geometry(fixed, prefix, edge_weight)
        self.assertIs(graph.edge_geometry(fixed, prefix, edge_weight), geometry)
        h = F.silu(graph.features @ edge_weight + fixed.values[shared + "/linear_0:b"])
        affine = fixed.linear(h, shared + "/linear_1")
        w = torch.randn(k, 96, device="cuda")
        src = torch.randn(5, 96, device="cuda").half()
        bias = torch.randn(96, device="cuda")
        for _ in range(2):
            modulation = torch.randn(1, 2 * k, device="cuda")
            actual = project_edges(
                geometry,
                w,
                src,
                None,
                graph.sender,
                graph.receiver,
                bias,
                geometry_mod=modulation,
            )
            expected = project_edges(
                modulated_norm(affine, modulation),
                w,
                src,
                None,
                graph.sender,
                graph.receiver,
                bias,
                geometry_mod=torch.zeros_like(modulation),
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        graph.load_state_dict(graph.state_dict())
        self.assertIsNone(graph.encoded_geometry)

    def test_packed_node_input(self):
        from fastwn2.fast_graph import norm_reduce, project_edges

        torch.manual_seed(43)
        nodes, degree, channels = 13, 3, 96
        n = nodes * degree
        dst = torch.randn(nodes, channels, device="cuda").half()
        src = dst[:5]
        send = torch.arange(n, device="cuda") % len(src)
        recv = torch.arange(n, device="cuda") // degree
        edges = torch.randn(n, 32, device="cuda")
        weight = torch.randn(32, channels, device="cuda")
        bias = torch.randn(channels, device="cuda")
        geometry_mod = torch.randn(1, 64, device="cuda")
        explicit = project_edges(
            edges, weight, src, dst, send, recv, bias, geometry_mod=geometry_mod
        )
        computed = project_edges(
            edges,
            weight,
            src,
            dst,
            send,
            recv,
            bias,
            receiver_degree=degree,
            geometry_mod=geometry_mod,
        )
        torch.testing.assert_close(computed, explicit, atol=0, rtol=0)
        modulation = torch.randn(1, 2 * channels, device="cuda")
        reduced = torch.empty_like(dst)
        norm_reduce(explicit, modulation, reduced, degree)
        packed = dst.new_empty((nodes, 2 * channels))
        norm_reduce(computed, modulation, packed, degree, nodes=dst)
        torch.testing.assert_close(
            packed, torch.cat((dst, reduced), dim=1), atol=0, rtol=0
        )

    def test_projected_edge_kernel(self):
        from fastwn2.fast_graph import project_edges

        torch.manual_seed(2)
        n, k, c = 67, 32, 192
        edges = torch.randn(n, k, device="cuda") * 0.25
        w = torch.randn(k, c, device="cuda") * 0.25
        src = torch.randn(17, c, device="cuda").half()
        dst = torch.randn(13, c, device="cuda").half()
        send = torch.arange(n, device="cuda") % len(src)
        recv = torch.arange(n, device="cuda") % len(dst)
        bias = torch.randn(c, device="cuda")
        for target in (None, dst):
            ref = (
                torch.mm(edges.half(), w.half(), out_dtype=torch.float32)
                + src[send].float()
            )
            if target is not None:
                ref += dst[recv].float()
            actual = project_edges(
                edges,
                w,
                src,
                target,
                send,
                recv,
                bias,
                geometry_mod=torch.zeros(1, 2 * k, device="cuda"),
            )
            torch.testing.assert_close(
                actual, F.silu(ref + bias).half(), rtol=0.001, atol=0.001
            )
