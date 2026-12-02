"""GPU input history and physical-space decoding."""

import numpy as np
import torch
import xarray as xr

from .fields import clock_features


def _grid_tensor(field, device):
    """Return [latitude, longitude, channel], retaining singleton broadcast axes."""
    field = field.transpose("lat", "lon", "level", missing_dims="ignore")
    shape = tuple(field.sizes.get(d, 1) for d in ("lat", "lon", "level"))
    return torch.as_tensor(field.values, device=device, dtype=torch.float32).reshape(
        shape
    )


class DeviceFrame:
    def __init__(self, history, fields, device):
        self.fields = fields
        self.history = history
        self.device = device
        self.channels = {}
        self.latest = {}
        self._stats = {}
        times = history.datetime.values
        self.time = times[-1]
        if len(times) != 2 or times[1] - times[0] != np.timedelta64(6, "h"):
            raise ValueError("Expected two consecutive six-hour initial states")
        clock = clock_features(
            [*times, times[-1] + np.timedelta64(6, "h")], history.lon.values
        )
        for name in fields.task["input_variables"]:
            field = clock[name] if name in clock else history[name]
            if "time" not in field.dims:
                self.channels["input_" + name, None] = self.normalize(
                    name, _grid_tensor(field, device)
                )
                continue
            for i, offset in enumerate((-21600, 0)):
                raw = _grid_tensor(field.isel(time=i), device)
                if name == "sea_surface_temperature":
                    mask = ~torch.isnan(raw)
                    self.sst_mask = mask if i == 0 else self.sst_mask & mask
                if i == 1 and name in fields.task["target_variables"]:
                    self.latest[name] = raw
                self.channels["input_" + name, offset] = self.normalize(name, raw)
        for name in fields.task["forcing_variables"]:
            raw = _grid_tensor(clock[name].isel(time=2), device)
            self.channels["forcing_" + name, 21600] = self.normalize(name, raw)

    def stat(self, dataset, name):
        key = (id(dataset), name)
        if key not in self._stats:
            self._stats[key] = torch.as_tensor(
                dataset[name].values, device=self.device, dtype=torch.float32
            )
        return self._stats[key]

    def advance(self, physical, layout):
        for name, channels in layout:
            if name in self.latest:
                raw = physical[channels].permute(1, 2, 0)
                self.latest[name] = raw
                key = "input_" + name
                self.channels[key, -21600] = self.channels[key, 0]
                self.channels[key, 0] = self.normalize(name, raw)
        step = np.timedelta64(6, "h")
        self.time += step
        clock = clock_features([self.time + step], self.history.lon.values)
        for name in self.fields.task["forcing_variables"]:
            key = "input_" + name
            self.channels[key, -21600] = self.channels[key, 0]
            self.channels[key, 0] = self.channels["forcing_" + name, 21600]
            raw = _grid_tensor(clock[name].isel(time=0), self.device)
            self.channels["forcing_" + name, 21600] = self.normalize(name, raw)

    def normalize(self, name, raw):
        f = self.fields
        if name == "sea_surface_temperature":
            raw = torch.where(torch.isnan(raw), self.stat(f.fill, name), raw)
        if name in f.mean:
            raw = raw - self.stat(f.mean, name)
        if name in f.scale:
            raw = raw / self.stat(f.scale, name)
        return raw

    def decode(self, latent, weights, *, device_output=False):
        prefix = "grid_decoder/split_output_linear:"
        names = []
        matrices = []
        biases = []
        for key in weights.values:
            if key.startswith(prefix + "w_"):
                desc = key[len(prefix) + 2 :]
                names.append(desc.split("_level=")[0].split("_time=")[0])
                matrices.append(weights.values[key])
                biases.append(weights.values[prefix + "b_" + desc])
        sizes = [m.shape[1] for m in matrices]
        matrix = torch.cat(matrices, dim=1)
        bias = torch.cat(biases)
        pred = matrix.new_empty((len(bias), len(latent)))
        for start in range(0, len(latent), 65536):
            chunk = slice(start, start + 65536)
            activated = torch.nn.functional.silu(
                weights.linear(
                    latent[chunk].float(), "grid_decoder/shared_dense/mlp/linear_0"
                )
            )
            pred[:, chunk] = (activated @ matrix + bias).T
        height, width = self.history.sizes["lat"], self.history.sizes["lon"]
        physical = torch.empty(
            (sum(sizes), height, width), dtype=pred.dtype, device=pred.device
        )
        start = 0
        f = self.fields
        layout = []
        for name, channels in zip(names, sizes, strict=True):
            sl = slice(start, start + channels)
            y = pred[sl].view(channels, height, width).permute(1, 2, 0)
            if name == "cyclone_exists_gaussian_unit_mode":
                y = torch.sigmoid(y - 2)
            if name in self.latest:
                y = y * self.stat(f.diff, name) + self.latest[name]
            else:
                if name in f.scale:
                    y = y * self.stat(f.scale, name)
                if name in f.mean:
                    y = y + self.stat(f.mean, name)
            if name == "sea_surface_temperature":
                y = y.masked_fill(~self.sst_mask, float("nan"))
            physical[sl] = y.permute(2, 0, 1)
            layout.append((name, sl))
            start += channels
        if device_output:
            return physical, layout
        host = torch.empty_like(physical, device="cpu", pin_memory=True)
        host.copy_(physical)
        return self.dataset(host.numpy(), layout)

    def dataset(self, host, layout):
        variables = {}
        for name, sl in layout:
            if sl.stop - sl.start == 1:
                variables[name] = (("lat", "lon"), host[sl.start])
            else:
                variables[name] = (("level", "lat", "lon"), host[sl])
        return xr.Dataset(
            variables, coords={k: self.history[k] for k in ("lat", "lon", "level")}
        )
