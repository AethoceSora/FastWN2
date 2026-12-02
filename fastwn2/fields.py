"""Weather fields, time-dependent forcings and the physical-space residual."""

import json
from pathlib import Path

import numpy as np
import xarray as xr


def clock_features(times, lon):
    seconds = np.asarray(times).astype("datetime64[s]").astype(np.int64)
    year = np.mod(seconds / 86400 / np.float64(365.24219), 1).astype("float32")
    day = np.mod(
        (seconds % 86400 / 86400)[:, None] + np.deg2rad(lon)[None, :] / (2 * np.pi), 1
    ).astype("float32")
    result = xr.Dataset()
    for name, values, dims in [
        ("year", year, ("time",)),
        ("day", day, ("time", "lon")),
    ]:
        phase = values * (2 * np.pi)
        for suffix, fun in [("sin", np.sin), ("cos", np.cos)]:
            result[f"{name}_progress_{suffix}"] = (dims, fun(phase))
    return result


class Fields:
    def __init__(self, assets: Path):
        self.task = json.loads((assets / "task.json").read_text())
        self.mean, self.scale, self.diff, self.fill = (
            xr.load_dataset(assets / (name + ".nc"))
            for name in (
                "mean_by_level",
                "stddev_by_level",
                "diffs_stddev_by_level",
                "fill_value",
            )
        )

    def normalized(self, name, field):
        if name == "sea_surface_temperature":
            field = field.fillna(self.fill[name].astype(field.dtype))
        if name in self.mean:
            field = field - self.mean[name].astype(field.dtype)
        if name in self.scale:
            field = field / self.scale[name].astype(field.dtype)
        return field

    def inputs(self, history):
        times = history.datetime.values
        if len(times) != 2 or times[1] - times[0] != np.timedelta64(6, "h"):
            raise ValueError("Expected two consecutive six-hour initial states")
        clock = clock_features(
            [*times, times[-1] + np.timedelta64(6, "h")], history.lon.values
        )
        channels = {}
        for name in self.task["input_variables"]:
            field = (
                clock[name].isel(time=slice(0, 2)) if name in clock else history[name]
            )
            field = self.normalized(name, field)
            if "time" in field.dims:
                for index, offset in enumerate((-21600, 0)):
                    channels["input_" + name, offset] = field.isel(
                        time=index, drop=True
                    )
            else:
                channels["input_" + name, None] = field
        for name in self.task["forcing_variables"]:
            channels["forcing_" + name, 21600] = self.normalized(
                name, clock[name].isel(time=2, drop=True)
            )
        return channels

    def restore(self, raw, history):
        result = {}
        for name in self.task["target_variables"]:
            y = raw[name]
            if name in history and name in self.task["input_variables"]:
                y = y * self.diff[name].astype(y.dtype) + history[name].isel(
                    time=-1, drop=True
                )
            else:
                if name in self.scale:
                    y = y * self.scale[name].astype(y.dtype)
                if name in self.mean:
                    y = y + self.mean[name].astype(y.dtype)
            if name == "sea_surface_temperature":
                y = y.where(history[name].notnull().all("time"))
            result[name] = y
        return xr.Dataset(result).drop_vars("datetime", errors="ignore")
