# ComfyUI-FusionRT

将 [fusionrt](https://github.com/losewayy/fusionrt) 中的 CUDA 紧致量化线性核（`fusionrt_ops`）封装接入 ComfyUI 的扩展插件（WIP）。

[English](README.md) | 简体中文

这是一个个人早期的实验项目，用于在不对底座权重做全量反量化（FP16/BF16）的前提下运行低比特量化扩散模型，主要在 Windows 平台的 RTX 5070 Ti Laptop GPU（`sm_120`）上测试。

## 关联项目（均处于 WIP 开发阶段）

- [fusionrt](https://github.com/losewayy/fusionrt)：提供底层 `fusionrt_ops` CUDA 算子库的核心推理引擎。
- [inferpeak](https://github.com/losewayy/inferpeak)：显存带宽与计算吞吐测试工具。
- [kernprobe](https://github.com/losewayy/kernprobe)：差分对齐测试与核函数分析工具。

## 功能范围与当前状态

- **原生 GGUF 加载器（`FusionRT GGUF Loader`）**：复用 ComfyUI 原生 `QuantizedTensor`，让支持的 DiT 线性层权重在 CUDA 上保持紧致打包存储，支持 CPU 锁页内存与 LowVRAM 卸载（覆盖 `Q4_K`/`Q4_KA`、`Q5_K`/`Q5_KA`、`Q6_K`/`Q6_A`、`Q8_0`/`Q8_A`、`Q4_0`/`Q4_A`、`Q4_1`、`Q3_K`、`Q2_K`、`Q8_K`、`MXFP4`、`IQ*`、`TQ*`、`PQ2_0`、`PTQ1_0`、`NVFP4`、`NVFP4_SCALED`、`F8_E4M3`、`F8_E5M2`）。
- **工作流适配节点**：`Apply FusionRT Ops` 可接管现有 `ComfyUI-GGUF` 工作流里支持的线性层；`FusionRT LoRA Bypass` 在不拆包底座权重的前提下叠加 LoRA 更新；另附 `FusionRT GGUF CLIP Loader` 与可选的 `Apply FusionRT Sol VAE` 钩子。
- **原生 `NVFP4`（`sm_120+`）**：在使用标准 ComfyUI 加载器后开启 `Apply FusionRT Ops` 的 `nvfp4` 选项，可将无偏置的 BF16/FP16 线性层派发到 `ops_bridge.nvfp4_*` cuBLASLt FP4 核函数。临界值舍入可能与 `comfy-kitchen` 略有微小差异，且动态激活缩放目前需要一次设备到主机的标量回读。
- **实测对照基线**：已在 `Qwen-Image-2.1` `Q6_K`（1024x1024、Euler Simple 8 步、CFG 4）以及 `FLUX.2-klein-4b-nvfp4` 单步/层投影上对照 `ComfyUI-GGUF` 与 `comfy-kitchen` 完成数值与端到端验证。
- **已知限制**：已紧致打包的模型不支持通过 ComfyUI `Model Save` 节点导出权重；第三方外部扩散模型（如 `MiniMax-H3`、`MiniMax-H3-Image`、`MOSS-Image`）能否加载依赖上游 ComfyUI 原生宿主支持。

## 安装与编译

需要 ComfyUI（`7c78b56` 或更新版本，Python 3.12 + CUDA PyTorch）、CMake 3.24+、Ninja、C++20 编译链、CUDA Toolkit 12.0+（`sm_80+`；使用 NVFP4 需 12.8+ 与 `sm_120+` GPU），以及同级或由环境变量 `FUSIONRT_DIR` 指定的 [fusionrt](https://github.com/losewayy/fusionrt) 源码（`570f6d1` 或更新）。

在 ComfyUI 的 Python 虚拟环境中执行就地编译：

```bash
python setup.py build_ext --inplace
```

`FUSIONRT_CUDA_ARCHITECTURES` 默认为 `native`。CMake 会按 `FUSIONRT_DIR` 路径在 `build/fusionrt-ops/` 下分别缓存构建；切换 `fusionrt` 源码目录或版本后请重新编译并重启 ComfyUI。

## 测试

激活 ComfyUI 的 Python 环境，设置 `COMFYUI_DIR` 与 `FUSIONRT_DIR` 后运行：

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_dit_vs_gguf.py --case smoke --format Q6_K
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn
```

## License

MIT（见 [LICENSE](LICENSE)）
