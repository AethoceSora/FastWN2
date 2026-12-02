"""Cross-block neighbours and the short trailing mesh block retain their mask."""

import unittest

import numpy as np
import torch
from scipy import sparse

from fastwn2.transformer import MeshAttention


class IdentityProjections:
    def linear(self, x, path):
        return x


class TestMeshAttention(unittest.TestCase):
    def test_against_dense_mask(self):
        n = 11
        distances = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
        mask = torch.from_numpy(distances <= 2)
        x = torch.randn(n, 12, generator=torch.Generator().manual_seed(123))
        q = x.reshape(n, 6, 2).transpose(0, 1)
        score = (q @ q.transpose(-1, -2)) * 2**-0.5
        expected = (
            (score.masked_fill(~mask, -torch.inf).softmax(-1) @ q)
            .transpose(0, 1)
            .reshape_as(x)
        )
        layer = MeshAttention(sparse.csr_matrix(mask.numpy()), "cpu", query_rows=2)
        torch.testing.assert_close(
            layer(x, IdentityProjections(), "attention"), expected
        )

    def test_softmax_handles_large_logits(self):
        mask = torch.ones(4, 4, dtype=torch.bool)
        x = torch.arange(48, dtype=torch.float32).reshape(4, 12)
        layer = MeshAttention(sparse.csr_matrix(mask.numpy()), "cpu", query_rows=2)
        actual = layer(x, IdentityProjections(), "attention")
        q = x.reshape(4, 6, 2).transpose(0, 1)
        logits = (q @ q.transpose(-1, -2)) * 2**-0.5
        expected = (logits.float().softmax(-1).to(q.dtype) @ q).transpose(0, 1)
        torch.testing.assert_close(actual, expected.reshape_as(x))
