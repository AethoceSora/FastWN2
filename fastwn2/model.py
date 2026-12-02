"""One six-hour transition of the full-resolution WeatherNext 2 model."""

import re
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from scipy import sparse
from torch import nn
from torch.nn import functional as F

from .fields import Fields
from .graph import Graph, message_passing
from .layers import Weights
from .transformer import MeshAttention, mesh_transformer


class WeatherNext2(nn.Module):
    def __init__(
        self,
        checkpoint: Path,
        assets: Path,
        device="cuda",
        *,
        fast=False,
    ):
        super().__init__()
        self.fast = fast
        if fast and torch.device(device).type != "cuda":
            raise ValueError("Fast mode requires CUDA")
        self.weights = Weights(checkpoint, fast=fast).to(
            device=device, dtype=torch.float32
        )
        if fast:
            for key, param in self.weights.values.items():
                if (
                    (
                        key.startswith("mesh_transformer/")
                        and "norm_conditioning" not in key
                    )
                    or ("/processor_nodes_" in key and "/mlp/linear_" in key)
                    or (
                        "/processor_edges_" in key
                        and any(v in key for v in ("_sender_", "_receiver_"))
                    )
                ):
                    self.weights.values[key] = nn.Parameter(
                        param.half(), requires_grad=False
                    )
        self.fields = Fields(assets)
        with np.load(assets / "coordinates.npz") as coordinates:
            self.lat = coordinates["lat"]
            self.lon = coordinates["lon"]
            self.mesh_lat = coordinates["mesh_lat"]
            self.mesh_lon = coordinates["mesh_lon"]
        self.to_mesh = Graph(
            assets / "grid_to_mesh.npz",
            device,
            fast=fast,
        )
        self.to_grid = Graph(
            assets / "mesh_to_grid.npz",
            device,
            fast=fast,
        )
        if fast:
            from .attention_layout import load_layout
            from .fast_attention import FastMeshAttention

            for graph, direction, kind in (
                (self.to_mesh, "grid_to_mesh", "points_to_mesh_nodes"),
                (self.to_grid, "mesh_to_grid", "mesh_to_points_nodes"),
            ):
                path = (
                    f"{direction}_gnn/deep_gnn/processor_edges_0_{kind}/mlp/linear_1:w"
                )
                graph.message_weight_half = self.weights.values[path].detach().half()
            self.attention = FastMeshAttention(load_layout(assets), device)
            for name, is_grid in (("grid_spatial", True), ("mesh_spatial", False)):
                self.register_buffer(
                    name,
                    torch.as_tensor(self._spatial_features(is_grid), device=device),
                    persistent=False,
                )
        else:
            self.attention = MeshAttention(
                sparse.load_npz(assets / "attention.npz"), device
            )

    def _spatial_features(self, grid):
        lat, lon = (
            np.meshgrid(self.lat, self.lon, indexing="ij")
            if grid
            else (self.mesh_lat, self.mesh_lon)
        )
        return np.column_stack(
            [
                np.sin(np.deg2rad(lat)).ravel(),
                np.sin(np.deg2rad(lon)).ravel(),
                np.cos(np.deg2rad(lon)).ravel(),
            ]
        ).astype("float32")

    def _encode(self, channels, conditioning, *, grid):
        name = "grid_encoder" if grid else "mesh_encoder"
        template = xr.DataArray(
            np.empty((len(self.lat), len(self.lon)), np.int8), dims=("lat", "lon")
        )
        spatial = (
            (self.grid_spatial if grid else self.mesh_spatial)
            if self.fast
            else self._spatial_features(grid)
        )
        matrices, columns = [], []
        prefix = name + "/split_input_matmul:w_"

        def field_order(key):
            # The checkpoint concatenates alphabetically by field, then by time.
            field, _, offset = key[len(prefix) :].partition("_time=")
            return field.partition("_level=")[0], int(offset or 0)

        keys = (k for k in self.weights.values if k.startswith(prefix))
        for key in sorted(keys, key=field_order):
            desc = key[len(prefix) :]
            if desc.startswith("spatial_"):
                column = spatial
            else:
                feature, _, offset = desc.partition("_time=")
                field = channels[
                    feature.split("_level=")[0], int(offset) if offset else None
                ]
                if self.fast:
                    if grid:
                        column = field.expand(len(self.lat), len(self.lon), -1).reshape(
                            len(spatial), -1
                        )
                    else:
                        column = field.reshape(1, -1).expand(len(spatial), -1)
                elif grid:
                    field = field.broadcast_like(template).transpose("lat", "lon", ...)
                    column = field.values.reshape(len(spatial), -1)
                else:
                    column = np.broadcast_to(
                        field.values.reshape(1, -1), (len(spatial), field.size)
                    )
            columns.append(column)
            matrices.append(self.weights.values[key])
        features = (
            torch.cat(columns, dim=1)
            if self.fast
            else torch.as_tensor(
                np.concatenate(columns, axis=-1),
                device=matrices[0].device,
                dtype=matrices[0].dtype,
            )
        )
        weight = torch.cat(matrices, dim=0)
        latent = weight.new_empty(
            (len(spatial), weight.shape[-1]),
            dtype=torch.float16 if self.fast and grid else weight.dtype,
        )
        chunk = 65536 if self.fast else 8192
        for i in range(0, len(latent), chunk):
            sl = slice(i, i + chunk)
            latent[sl] = self.weights.dense(
                features[sl] @ weight,
                conditioning,
                name + "/shared_dense",
                preprojected=True,
            )
        return latent

    def _decode(self, grid):
        prefix = "grid_decoder/split_output_linear:"
        result = {}
        for key in self.weights.values:
            if not key.startswith(prefix + "w_"):
                continue
            desc = key[len(prefix) + 2 :]
            name = re.split("_level=|_time=", desc)[0]
            matrix = self.weights.values[key]
            values = grid @ matrix + self.weights.values[prefix + "b_" + desc]
            if name == "cyclone_exists_gaussian_unit_mode":
                values = torch.sigmoid(values - 2)
            array = (
                values.float().cpu().numpy().reshape(len(self.lat), len(self.lon), -1)
            )
            coords = {"lat": self.lat, "lon": self.lon}
            if "_level=" in desc:
                coords["level"] = self.fields.task["pressure_levels"]
                field = xr.DataArray(
                    array, dims=("lat", "lon", "level"), coords=coords
                ).transpose("level", "lat", "lon")
            else:
                field = xr.DataArray(array[:, :, 0], dims=("lat", "lon"), coords=coords)
            result[name] = field
        return xr.Dataset(result)

    @torch.inference_mode()
    def prepare_history(self, history):
        if not np.array_equal(history.lat, self.lat) or not np.array_equal(
            history.lon, self.lon
        ):
            raise ValueError("Input grid differs from the checkpoint geometry")
        levels = self.fields.task["pressure_levels"]
        if not self.fast or not np.array_equal(history.level.values, levels):
            history = history.sel(level=levels)
        return history

    def device_frame(self, history):
        from .device_fields import DeviceFrame

        return DeviceFrame(
            self.prepare_history(history), self.fields, self.to_grid.features.device
        )

    @torch.inference_mode()
    def forward(self, history: xr.Dataset, noise: torch.Tensor):
        if self.fast:
            frame = self.device_frame(history)
            return self.predict_frame(frame, noise)
        history = self.prepare_history(history)
        grid = self.transition(self.fields.inputs(history), noise)
        return self.fields.restore(self._decode(grid), history)

    @torch.inference_mode()
    def predict_frame(self, frame, noise, *, device_output=False):
        latent = self.transition(frame.channels, noise)
        return frame.decode(latent, self.weights, device_output=device_output)

    @torch.inference_mode()
    def transition(self, channels, noise):
        path = "global_norm_conditioning_encoder/split_input_matmul:w_input_noise_noise_channels=range(32)"
        condition = (
            noise.to(self.weights.values[path]).reshape(1, 32)
            @ self.weights.values[path]
        )
        grid = self._encode(channels, condition, grid=True)
        mesh = self._encode(channels, condition, grid=False)
        mesh = message_passing(
            grid, mesh, self.to_mesh, condition, self.weights, to_mesh=True
        )
        if self.fast:
            mesh = mesh[self.attention.order]
        mesh = mesh_transformer(
            mesh,
            condition,
            self.weights,
            self.attention,
        )
        if self.fast:
            mesh = mesh[self.attention.inverse]
        grid = message_passing(
            mesh, grid, self.to_grid, condition, self.weights, to_mesh=False
        )
        if self.fast:
            return grid
        chunk = 8192
        for i in range(0, len(grid), chunk):
            sl = slice(i, i + chunk)
            grid[sl] = F.silu(
                self.weights.linear(grid[sl], "grid_decoder/shared_dense/mlp/linear_0")
            )
        return grid
