"""Run an autoregressive ensemble from two six-hourly analysis frames."""

import argparse
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from .model import WeatherNext2
from .noise import member_key, step_noise


def _device_rollout(
    model, initial, steps, seed, member, batch_index, batch_size, *, output_budget=0
):
    frame = model.device_frame(initial)
    stream = torch.cuda.Stream(device=frame.device)
    key = member_key(seed, member)
    pending = None
    destination = None
    valid_times = []

    def collect(item):
        host, layout, ready, step, valid = item
        ready.synchronize()
        return (
            frame.dataset(host.numpy().copy(), layout)
            .expand_dims(time=[np.timedelta64(step * 6, "h")])
            .assign_coords(datetime=("time", [valid]))
        )

    for step in range(1, steps + 1):
        key, noise = step_noise(key, batch_size)
        with torch.inference_mode():
            physical, layout = model.predict_frame(
                frame, noise[batch_index], device_output=True
            )
            if step == 1 and physical.nbytes * steps <= output_budget:
                destination = torch.empty(
                    (steps, *physical.shape),
                    dtype=physical.dtype,
                    device="cpu",
                    pin_memory=True,
                )
            host = (
                destination[step - 1]
                if destination is not None
                else torch.empty_like(physical, device="cpu", pin_memory=True)
            )
            stream.wait_stream(torch.cuda.current_stream(frame.device))
            with torch.cuda.stream(stream):
                host.copy_(physical, non_blocking=True)
                physical.record_stream(stream)
                ready = stream.record_event()
            valid = frame.time + np.timedelta64(6, "h")
            if step < steps:
                frame.advance(physical, layout)
        if destination is not None:
            valid_times.append(valid)
            continue
        if pending is not None:
            yield collect(pending)
        pending = (host, layout, ready, step, valid)
    if destination is not None:
        ready.synchronize()
        data = destination.numpy()
        variables = {}
        for name, sl in layout:
            if sl.stop - sl.start == 1:
                variables[name] = (("time", "lat", "lon"), data[:, sl.start])
            else:
                variables[name] = (("time", "level", "lat", "lon"), data[:, sl])
        coords = {k: frame.history[k] for k in ("lat", "lon", "level")}
        coords.update(
            time=np.arange(1, steps + 1) * np.timedelta64(6, "h"),
            datetime=("time", valid_times),
        )
        yield xr.Dataset(variables, coords=coords)
    elif pending is not None:
        yield collect(pending)


def _host_rollout(model, initial, steps, seed, member, batch_index, batch_size):
    history = initial
    key = member_key(seed, member)
    for step in range(1, steps + 1):
        key, noise = step_noise(key, batch_size)
        prediction = model(history, noise[batch_index])
        valid = history.datetime.values[-1] + np.timedelta64(6, "h")
        yield prediction.expand_dims(
            time=[np.timedelta64(step * 6, "h")]
        ).assign_coords(datetime=("time", [valid]))
        if step < steps:
            dynamic = [
                name
                for name in model.fields.task["input_variables"]
                if name in prediction and "time" in history[name].dims
            ]
            frames = [
                history[dynamic]
                .isel(time=-1, drop=True)
                .drop_vars("datetime", errors="ignore"),
                prediction[dynamic],
            ]
            updated = xr.concat(frames, dim="time").assign_coords(
                datetime=("time", [history.datetime.values[-1], valid])
            )
            for name in model.fields.task["input_variables"]:
                if name in history and "time" not in history[name].dims:
                    updated[name] = history[name]
            history = updated


def forecast_member(
    model,
    initial,
    steps,
    seed,
    member,
    batch_index=0,
    batch_size=1,
    *,
    output_budget=2**31,
):
    """Collect one complete forecast, bounding the locked host memory for the result."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if not model.fast:
        output_budget = 0
    if model.fast and steps > 1:
        chunks = list(
            _device_rollout(
                model,
                initial,
                steps,
                seed,
                member,
                batch_index,
                batch_size,
                output_budget=output_budget,
            )
        )
    else:
        chunks = list(
            _host_rollout(model, initial, steps, seed, member, batch_index, batch_size)
        )
    if len(chunks) == 1 and chunks[0].nbytes <= output_budget:
        return chunks[0]
    return xr.concat(chunks, dim="time")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--members", type=int, default=1)
    parser.add_argument("--first-member", type=int, default=0)
    parser.add_argument("--mode", choices=("baseline", "fast"), default="baseline")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    if min(args.steps, args.members) < 1:
        parser.error("steps and members must be positive")
    dataset = xr.merge(
        [xr.open_dataset(path) for path in args.input], compat="equals", join="exact"
    )
    if "batch" not in dataset.dims:
        dataset = dataset.expand_dims(batch=[0])
    if dataset.sizes.get("time", 0) < 2:
        parser.error("input must contain two consecutive six-hourly analyses")
    if "datetime" not in dataset or "time" not in dataset.datetime.dims:
        parser.error("input needs a datetime coordinate indexed by time")
    times = dataset.datetime.isel(time=slice(0, 2))
    if not (times.diff("time") == np.timedelta64(6, "h")).all().item():
        parser.error("the two input analyses must be six hours apart")
    model = WeatherNext2(
        args.checkpoint,
        args.assets,
        args.device,
        fast=args.mode == "fast",
    ).eval()
    batches = []
    for b in range(dataset.sizes["batch"]):
        initial = dataset.isel(batch=b, drop=True, time=slice(0, 2))
        members = range(args.first_member, args.first_member + args.members)
        samples = []
        for member in members:
            samples.append(
                forecast_member(
                    model,
                    initial,
                    args.steps,
                    args.seed,
                    member,
                    b,
                    dataset.sizes["batch"],
                    output_budget=(2**31) // (args.members * dataset.sizes["batch"]),
                )
            )
        batch = (
            samples[0]
            if args.members == 1
            else xr.concat(samples, dim=xr.IndexVariable("sample", members))
        )
        batches.append(batch)
    result = (
        batches[0].expand_dims(batch=dataset.batch.values)
        if model.fast and len(batches) == 1
        else xr.concat(batches, dim=xr.IndexVariable("batch", dataset.batch.values))
    )
    result = result.transpose(
        "sample", "time", "batch", "level", "lat", "lon", missing_dims="ignore"
    )
    result.attrs.update(
        model="WeatherNext2",
        checkpoint=args.checkpoint.name,
        seed=args.seed,
        first_member=args.first_member,
        mode=args.mode,
        matmul_precision="tf32",
        network_dtype="mixed" if model.fast else "float32",
    )
    result.to_netcdf(args.output, engine="h5netcdf")


if __name__ == "__main__":
    main()
