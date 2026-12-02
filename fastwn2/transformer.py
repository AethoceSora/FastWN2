"""Sparse self-attention on the 32-hop neighbourhood of each mesh vertex."""

import numpy as np
import torch
from torch.nn import functional as F


class MeshAttention(torch.nn.Module):
    """Tri-block attention in the release's diagonal, upper, lower sum order."""

    def __init__(self, adjacency, device, query_rows=128):
        super().__init__()
        adjacency.sort_indices()
        row = np.arange(adjacency.shape[0])
        first = adjacency.indices[adjacency.indptr[:-1]]
        last = adjacency.indices[adjacency.indptr[1:] - 1]
        width = int(max((row - first).max(), (last - row).max())) + 1
        self.tiles = []
        for block in range(0, len(row), width):
            stop = min(block + width, len(row))
            for start in range(block, stop, query_rows):
                rows = slice(start, min(start + query_rows, stop))
                neighbours = []
                for left in (block, block + width, block - width):
                    if not 0 <= left < len(row):
                        continue
                    cols = slice(left, min(left + width, len(row)))
                    mask = torch.as_tensor(
                        adjacency[rows, cols].toarray(), device=device
                    )
                    name = f"mask_{start}_{left}"
                    self.register_buffer(name, mask, persistent=False)
                    neighbours.append((cols, name))
                self.tiles.append((rows, neighbours))

    def forward(self, x, weights, path):
        heads = 6

        def project(suffix):
            y = weights.linear(x, path + "/mha_proj_" + suffix)
            return y.reshape(len(x), heads, -1).transpose(0, 1)

        q, k, v = (project(name) for name in ("q", "k", "v"))
        return weights.linear(self.attend(q, k, v), path + "/mha_final")

    def attend(self, q, k, v):
        result = q.new_empty((q.shape[1], q.shape[0] * q.shape[2]))
        for rows, neighbours in self.tiles:
            logits = []
            for cols, mask_name in neighbours:
                dot = (q[:, rows] @ k[:, cols].transpose(-1, -2)) * q.shape[-1] ** -0.5
                logits.append(dot.masked_fill(~getattr(self, mask_name), -1e30).float())
            peak = torch.stack([value.amax(-1, keepdim=True) for value in logits]).amax(
                0
            )
            masses = [(value - peak).exp() for value in logits]
            denom = sum(mass.sum(-1, keepdim=True) for mass in masses)
            attended = sum(
                (mass / denom).to(v.dtype) @ v[:, cols]
                for mass, (cols, _) in zip(masses, neighbours, strict=True)
            )
            result[rows] = attended.transpose(0, 1).reshape(rows.stop - rows.start, -1)
        return result


def mesh_transformer(mesh, conditioning, weights, attention):
    prefix = "mesh_transformer/transformer"
    for index in range(24):
        name = f"block_{index:02}"
        path = f"{prefix}/{name}"
        norm = f"{path}/{name}_norm_conditioning"
        y = weights.conditioned_norm(mesh, conditioning, norm + "/linear")
        mesh = mesh + attention(y, weights, path)
        y = weights.conditioned_norm(mesh, conditioning, norm + "_1/linear")
        up = path + "/ffw_up"
        if (
            weights.values[up + ":w"].dtype == torch.float16
            and up + ":b" in weights.values
        ):
            y = torch._addmm_activation(
                weights.values[up + ":b"],
                y.half(),
                weights.values[up + ":w"],
                use_gelu=True,
            )
        else:
            y = F.gelu(weights.linear(y, up), approximate="tanh")
        mesh = mesh + weights.linear(y, path + "/ffw_down")
    return weights.conditioned_norm(
        mesh, conditioning, prefix + "/transformer_final_norm_conditioning/linear"
    )
