# FastWN2

[简体中文](README.md) · **English**

A PyTorch implementation of WeatherNext 2 with an inference path optimized for NVIDIA Ampere GPUs.

| Mode | Computation |
|---|---|
| `baseline` (default) | Uses FP32 tensors and tri-block-diagonal attention to match the official JAX inference path on NVIDIA GPUs. CUDA matrix multiplications allow TF32, matching the default JAX matmul precision used here. |
| `fast` | Uses Triton block-sparse attention, fused graph message passing, and selective FP16 on NVIDIA Ampere GPUs. Normalization, attention accumulation, and physical output fields use FP32 to preserve accuracy. |

## A 24-hour forecast on one A40

![FastWN2 and JAX BF16 forecasts of East Asian temperature and wind on one A40, ending with side-by-side maps of temperature and wind speed differences](docs/forecast-comparison.gif)

**FastWN2 completes the global +24 h forecast in 3.99 s. JAX BF16 takes 29.51 s, a 7.40× speedup for FastWN2.** Both models return a forecast every six forecast hours. When FastWN2 has finished all four steps, JAX is still computing its first +6 h forecast. The right map shows the initial analysis until that forecast arrives at 7.28 s.

Color shows 2 m air temperature. Arrows point downwind at 10 m, with longer arrows indicating stronger winds. The final frame compares forecasts valid at **00 UTC on 8 October**. The lower maps show differences in 2 m air temperature on a ±1 °C scale (left) and 10 m wind speed on a ±2 m/s scale (right). Red means FastWN2 forecasts warmer air or stronger winds than JAX. Blue means cooler air or weaker winds. Values beyond the scale take the endpoint colors.

Both runs use the same model1 checkpoint, 00 UTC analysis on 7 October 2024, seed 17, and member 1. They ran sequentially on the same NVIDIA A40. Animation timings use the median of three warm runs per horizon and include returning all 31 global output fields to host memory. Compilation and file writes are excluded. The animation replays the timing at 2.5× speed. Regional differences are area-weighted. [Timing samples and error metrics](docs/forecast-comparison.json)

## Installation

Use Linux x86_64, Python 3.12, and an NVIDIA driver compatible with CUDA 13.2.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
```

## Inference

Place the official model1 checkpoint in `data/weights/` and the two HRES analysis frames in `data/hres/`. This example reads 100 m wind for the same times from a separate NetCDF file. If the analysis file already contains all required variables, pass that file alone to `--input`. Both modes use the same weights, inputs, and random seed.

```sh
mkdir -p runs
for mode in baseline fast; do
  fastwn2 --mode "$mode" --checkpoint data/weights/*model1.npz \
    --input data/hres/*.nc data/prepared/ifs-100m-winds.nc \
    --steps 1 --seed 0 --output "runs/$mode.nc"
done
```

`--steps 4` forecasts through +24 h. Use `--members` to set the ensemble size and `--first-member` to select the starting member index. By default, `--assets` reads `assets/` in the working directory.

For the model, checkpoint access, and terms of use, see [Google DeepMind WeatherNext](https://github.com/google-deepmind/weathernext/tree/v0.3.0).
