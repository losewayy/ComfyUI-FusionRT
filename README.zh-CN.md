# ComfyUI-FusionRT

为 ComfyUI 提供紧凑量化线性层与原生 `sm_120` `NVFP4` 加速节点，底层静态链接 [fusionrt](https://github.com/losewayy/fusionrt)（`fusionrt_ops`）。

[English](README.md) | 简体中文

`ComfyUI-FusionRT` 让量化 GGUF 扩散模型与无偏置 `BF16`/`FP16` 模型（Blackwell `NVFP4`）在不做全量 FP16/BF16 反量化的前提下直接于 GPU 执行，降低显存占用并缩短采样耗时，同时完整兼容 ComfyUI 动态显存（AIMDO）与传统 LowVRAM 卸载模式。

## 核心节点与能力

- **原生紧凑加载器（`FusionRT GGUF Loader` / `FusionRT GGUF CLIP Loader`）**：通过 ComfyUI `QuantizedTensor` 维持权重紧致打包（支持 `Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`IQ*`、`MXFP4`、`PTQ1_0`、`NVFP4` 等）及锁页 CPU 卸载，开启 `strict: true` 可禁止隐式稠密回退。
- **零侵入算子适配（`Apply FusionRT Ops`）**：直接加速现有 `ComfyUI-GGUF` 节点或原生 `BF16`/`FP16` 工作流（`sm_120+` 开启 `nvfp4: true` 后启用 cuBLASLt FP4 与 GPU 端动态缩放）。
- **零解包 LoRA（`FusionRT LoRA Bypass`）**：在不解包底座量化权重的情况下直接注入 LoRA 更新。
- **非因果注意力与 Sol VAE（`attention_mode` / `Apply FusionRT Sol VAE`）**：支持 `auto`、`fusionrt`（原精度）、`fusionrt_lowprec`（INT8 Q/K）、`fusionrt_fp8_pv`（SM 120 INT8 Q/K + E4M3 P/V）及 Sol-H3 VAE 解码加速。
- **GGUF 重排缓存（可选）**：设置 `FUSIONRT_REPACK_CACHE_DIR`（默认配额 `FUSIONRT_REPACK_CACHE_MIB=8192`）可在多次启动间复用 CPU 权重重排结果。
- **内置工作流加速 Skill**：[comfyui-fusionrt-accelerate](.agents/skills/comfyui-fusionrt-accelerate/SKILL.md) 提供 4 步自动化接入规范，规范主模型二选一、CLIP 匹配、LoRA Bypass 替换与注意力选档，避免漏接或重复封装。

## 实测表现（RTX 5070 Ti Laptop，12 GB）

- **`NVFP4` 数值与算子基准（`qwen-attn`，`4096×4096×4096`，`bf16`，动态输入缩放）**：
  - `test_numerics.py -k nvfp4`：**5/5 通过**（`float16` `rel_l2=0`，`bfloat16` `rel_l2=1.03688e-07`）。
  - `bench_nvfp4_vs_kitchen.py`：**`0.684 ms` / `200.8 TFLOP/s`**（对比 `comfy-kitchen` `0.925 ms` / `148.7 TFLOP/s`，**1.35× 提速**，`max error 0`、`RMSE 0`、`cosine 1.00000012`）。
- **端到端视频生成（`MiniMax-H3` `fl2va_pruned-Q4_K` + 8 步 Turbo LoRA + Sol VAE INT8，`1344×768`，73 帧）**：
  - 启用 `fusionrt_lowprec` 完成 8 步采样耗时 **`248.55 s` / 峰值显存 `7.85 GB`**（对比 `ComfyUI-GGUF` `301.49 s` / `8.07 GB`，**采样提速 1.21×**）；另已完成 `Qwen-Image-2.1` `Q6_K` 与 `FLUX.2-klein-4b-nvfp4` 验证。

## 安装与编译

需要 ComfyUI（`7c78b56`+）、Python 3.12 + CUDA PyTorch、CMake 3.24+、Ninja、C++20 工具链、CUDA Toolkit 12.0+（`sm_80+`；`NVFP4` 需 CUDA 12.8+ 与 `sm_120+`），以及同级目录的 [fusionrt](https://github.com/losewayy/fusionrt) 源码（或设置 `FUSIONRT_DIR`）。

```bash
python setup.py build_ext --inplace
```

在 x64 MSVC 开发者命令行中设置 `FUSIONRT_CUDA_ARCHITECTURES=120-real` 可直接面向 Blackwell 编译（CUDA 13.4+ 会编入 `sm_120f` NVFP4 内核）；运行 `ops_bridge.fusionrt_build_manifest()` 可检查已链接的构建指纹。

## 测试

在 ComfyUI Python 环境中设置 `COMFYUI_DIR` 与 `FUSIONRT_DIR` 后执行：

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_dit_vs_gguf.py --case smoke --format Q6_K
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn --dynamic-input-scale
```

`tests/e2e_qwen_image21.py` 支持以 `--vram-mode dynamic|legacy` 对比全流程加载与采样计时，并在 Windows 下记录 WDDM 本地显存预算。

## 已知限制

- 已紧致打包的模型不支持通过 ComfyUI `Model Save` 导出权重文件。
- `MiniMax-H3`、`MOSS-Image` 等外部架构依赖上游 ComfyUI 宿主加载支持。
- FP4 边界舍入行为与 `comfy-kitchen` 可能存在极微差异；启用 `fusionrt_fp8_pv` 前建议先抽测画质与显存余量。

## 生态项目

- [fusionrt](https://github.com/losewayy/fusionrt) · [inferpeak](https://github.com/losewayy/inferpeak) · [fusionrt-ui](https://github.com/losewayy/fusionrt-ui) · [kernprobe](https://github.com/losewayy/kernprobe)

## License

MIT（见 [LICENSE](LICENSE)）
