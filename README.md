# FastWN2

**简体中文** · [English](README.en.md)

WeatherNext 2 的 PyTorch 推理实现，附带针对NVIDIA Ampere GPU 的高度优化推理路径。

| 模式 | 计算方式 |
|---|---|
| `baseline`（默认） | 使用 FP32 张量和三块对角注意力，对齐官方 JAX 在 NVIDIA GPU 上的计算路径。CUDA 矩阵乘允许 TF32，对应此处使用的 JAX 默认矩阵乘精度。 |
| `fast` | 面向 NVIDIA Ampere GPU 的 Triton 分块稀疏注意力、图消息融合及选择性 FP16。为了保持精度，归一化计算、注意力累加及输出物理场使用 FP32。 |

## 24 小时预报对比

![单张 A40 上 FastWN2 与 JAX BF16 的东亚气温和风向预报，末帧下方并排显示气温差和风速差](docs/forecast-comparison.gif)

**FastWN2 用 3.99 秒完成全球 +24 h 预报，JAX BF16 用 29.51 秒，FastWN2 的速度是 JAX 的 7.40 倍。** 两者的预报时效步长都是 6 小时。FastWN2 完成四步时，JAX 的首个 +6 h 预报还在计算，到 7.28 秒才返回，因此右图在此之前显示起报分析场。

填色表示 2 米气温，箭头表示 10 米风吹向的方向，越长代表风越强。末帧对比 **10 月 8 日 00 UTC** 的预报。下方左图是 2 米气温差，色标为 ±1 °C。右图是 10 米风速差，色标为 ±2 m/s。红色表示 FastWN2 预报的气温更高或风速更大，蓝色表示更低或更小，超出色标范围的格点显示为端点颜色。

两套实现使用同一份 model1 权重、2024-10-07 00 UTC 初值、种子 17 和成员 1，在同一张 NVIDIA A40 上依次测量。各时效取三次热运行的中位耗时，包含全部 31 个全球预报变量返回主存，计时排除首次编译和写盘。动画以 2.5 倍速回放。区域误差按格点面积加权。[逐次计时与误差数据](docs/forecast-comparison.json)

## 安装

在 Linux x86_64、Python 3.12 和支持 CUDA 13.2 的 NVIDIA 驱动环境中运行。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
```

## 推理

将官方 model1 检查点放入 `data/weights/`，两帧 HRES 初值放入 `data/hres/`。下面的示例从单独的 NetCDF 读取同一时次的 100 米风。若初值已包含完整输入变量，`--input` 只需指定初值文件。两个模式使用相同的权重、输入和随机种子。

```sh
mkdir -p runs
for mode in baseline fast; do
  fastwn2 --mode "$mode" --checkpoint data/weights/*model1.npz \
    --input data/hres/*.nc data/prepared/ifs-100m-winds.nc \
    --steps 1 --seed 0 --output "runs/$mode.nc"
done
```

`--steps 4` 预报至 +24 小时。`--members` 指定集合成员数，`--first-member` 指定起始成员编号。`--assets` 默认读取当前目录下的 `assets/`。

模型、检查点获取方式与使用条款见 [Google DeepMind WeatherNext](https://github.com/google-deepmind/weathernext/tree/v0.3.0)。
