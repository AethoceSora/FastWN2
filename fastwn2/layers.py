"""Checkpoint-backed affine layers and noise-conditioned normalization."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Weights(nn.Module):
    """Preserve official Haiku parameter names and [input, output] orientation."""

    def __init__(self, checkpoint: Path, *, fast=False):
        super().__init__()
        self.fast = fast
        prefix = "params:multimodality_forward/"
        self.values = nn.ParameterDict()
        with np.load(checkpoint, allow_pickle=False) as archive:
            for key in archive.files:
                if key.startswith(prefix):
                    tensor = torch.from_numpy(archive[key])
                    self.values[key[len(prefix) :]] = nn.Parameter(
                        tensor, requires_grad=False
                    )
        if not self.values:
            raise ValueError(f"No WeatherNext 2 parameters in {checkpoint}")

    def linear(self, x, path):
        bias = self.values.get(path + ":b")
        w = self.values[path + ":w"]
        if self.fast and w.dtype == torch.float16:
            x = x.to(w.dtype)
            if path.endswith(("/ffw_down", "/mha_final", "/mlp/linear_1")):
                return (
                    torch.mm(x, w, out_dtype=torch.float32)
                    if bias is None
                    else torch.addmm(bias.float(), x, w, out_dtype=torch.float32)
                )
            return x @ w if bias is None else torch.addmm(bias, x, w)
        if self.fast and bias is not None and x.shape[0] > 1:
            return torch.addmm(bias, x, w)
        y = x @ w
        return y if bias is None else y + bias

    def conditioned_norm(self, x, condition, path):
        modulation = self.linear(condition, path)
        if self.fast:
            from .fast_graph import modulated_norm

            return modulated_norm(
                x,
                modulation,
                out_dtype=torch.float16
                if path.startswith("mesh_transformer/transformer/block_")
                else None,
            )
        scale, offset = modulation.chunk(2, dim=-1)
        return F.layer_norm(x, (x.shape[-1],), eps=1e-5) * (1 + scale) + offset

    def dense(self, x, condition, path, *, preprojected=False):
        first = path + "/mlp/linear_0"
        hidden = (
            x + self.values[first + ":b"] if preprojected else self.linear(x, first)
        )
        y = self.linear(F.silu(hidden), path + "/mlp/linear_1")
        return self.conditioned_norm(
            y, condition, path + "/normalization/linear_norm_conditioning/linear"
        )
