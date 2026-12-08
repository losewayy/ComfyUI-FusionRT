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
- **原生显存管理**：FusionRT 的扩散模型和 CLIP GGUF 加载器沿用 ComfyUI 当前的显存模式。启用动态显存时，打包权重使用 AIMDO 异步卸载；设置 `--disable-dynamic-vram` 时，使用旧版显存管理。两种模式下，`FusionRT LoRA Bypass` 都能在不解包底座权重的情况下叠加 LoRA 更新。
- **工作流适配节点**：`Apply FusionRT Ops` 加速符合条件的 `ComfyUI-GGUF` 线性层，不绕过 ComfyUI 管理的权重。需要原生打包权重卸载时，使用 `FusionRT GGUF Loader`。
- **GGUF 运行时回退**。两个 FusionRT GGUF 加载器默认允许 CUDA 推理回退到稠密计算，并记录原因。启用 `strict` 可拒绝已打包权重的稠密回退。两种模式均支持 CPU 执行和在加载时直接存为稠密的权重。
- **可选注意力加速**：两个 MODEL 节点均提供 `attention_mode`。`auto` 在支持时使用 FusionRT 原精度非因果注意力，并保留已有后端设置。`fusionrt` 优先使用 FusionRT，`fusionrt_lowprec` 使用 INT8 Q/K，`fusionrt_fp8_pv` 在 SM 120 上额外启用实验性的 E4M3 P/V，`default` 由 ComfyUI 或其他节点选择后端。启用 FP8 P/V 前应验证工作流输出质量和工作区显存余量。`Apply FusionRT Sol VAE` 对支持的非量化解码窗口使用同一原精度内核，ConvRot INT8 继续使用原有后端。FusionRT 版本或输入不受支持时，回退到原有实现，不复制 Q/K/V。
- **原生 `NVFP4`（`sm_120+`）**。在 `Apply FusionRT Ops` 中启用 `nvfp4` 后，兼容的无偏置 BF16/FP16 线性层会调用 `ops_bridge.nvfp4_*` 的 cuBLASLt FP4 算子。动态激活缩放在 GPU 上按输入数据类型舍入。FP4 量化临界值的舍入仍可能与 `comfy-kitchen` 不同。
- **实测对照基线**：已在 `MiniMax-H3` `fl2va_pruned-Q4_K` + 8 步 Turbo LoRA + Sol VAE INT8（`1344x768`、73 帧 @ 24 fps、Euler Simple，RTX 5070 Ti Laptop 12 GB：`fusionrt_lowprec` INT8 Q/K 注意力 8 步采样 `248.55 s` / 峰值显存 `7.85 GB`，对照 `ComfyUI-GGUF` `301.49 s` / `8.07 GB`，采样提速 `1.21x`）、`Qwen-Image-2.1` `Q6_K`（1024x1024、Euler Simple 8 步、CFG 4）以及 `FLUX.2-klein-4b-nvfp4` 单步/层投影上对照 `ComfyUI-GGUF` 与 `comfy-kitchen` 完成数值与端到端验证。2026-12-08 对齐 `fusionrt` `28f49fe`（`4bae0b6` 算子提交）重测：NVFP4 数值测试（`test_numerics.py -k nvfp4`）5/5 通过（`float16` `rel_l2=0`，`bfloat16` `rel_l2=1.03688e-07`），`qwen-attn`（`M=K=N=4096`，`bf16`，动态输入缩放）实测 `0.684 ms` / `200.8 TFLOP/s`（对比 `comfy-kitchen` `0.925 ms` / `148.7 TFLOP/s`，`max error 0`，`RMSE 0`，`cosine 1.00000012`）。
- **已知限制**：已紧致打包的模型不支持通过 ComfyUI `Model Save` 节点导出权重；第三方外部扩散模型（如 `MiniMax-H3`、`MiniMax-H3-Image`、`MOSS-Image`）能否加载依赖上游 ComfyUI 原生宿主支持。

## 安装与编译

需要 ComfyUI（`7c78b56` 或更新版本，Python 3.12 + CUDA PyTorch）、CMake 3.24+、Ninja、C++20 编译链、CUDA Toolkit 12.0+ 和 `sm_80+` GPU。NVFP4 要求 CUDA Toolkit 12.8+ 和 `sm_120+` GPU。使用包含 `Nvfp4ScaleRounding` 和 `dequantize_row_q5_ka` 的 [fusionrt](https://github.com/losewayy/fusionrt) 源码。默认从同级目录读取，也可设置 `FUSIONRT_DIR`。

在 ComfyUI 的 Python 虚拟环境中执行就地编译：

```bash
python setup.py build_ext --inplace
```

`FUSIONRT_CUDA_ARCHITECTURES` 默认为 `native`。构建按源码目录、CUDA 工具包、编译器、PyTorch ABI 和目标架构划分 CMake 缓存。变更这些设置后重新编译并重启 ComfyUI。用 `ops_bridge.fusionrt_build_manifest()` 查看已加载扩展的构建信息。

扩展从 `FUSIONRT_DIR` 静态链接独立的 `fusionrt_ops` 目标，不复制内核源码。在 x64 MSVC 开发环境中设置 `FUSIONRT_CUDA_ARCHITECTURES=120-real`，即可为 Blackwell 编译，无需让 CMake 自动探测 GPU 架构。实测已对齐 FusionRT `28f49fe`（`4bae0b6` 算子路径，CUDA 13.4 编译额外 `sm_120f` NVFP4 内核）。4-block 专家预取用于分组 MoE，现有 DiT 的稠密 NVFP4 节点仍走原有线性层路径。

更新插件后，若 ComfyUI 提示扩展 ABI 不兼容或缺少构建清单，重新编译扩展。此时仍可读取 GGUF 文件头，原生算子不可用。

## 内置工作流加速 Skill

仓库内置工作流接入 Skill 位于 [.agents/skills/comfyui-fusionrt-accelerate/SKILL.md](.agents/skills/comfyui-fusionrt-accelerate/SKILL.md)，用于将现有 ComfyUI 工作流 JSON / 节点图按 4 步准确接上加速路径：

1. **扩散主模型二选一不重复叠加**：GGUF 路线直接替换为 `FusionRTGGUFLoader`（`FusionRT GGUF Loader`），原生 `BF16/FP16`（RTX 50 系开 `nvfp4: true`）或第三方 `ComfyUI-GGUF` 则串联 `FusionRTApplyOps`（`Apply FusionRT Ops`）。
2. **文本编码器**：仅对 `qwen_image`、`minimax`、`moss_image` 三类 `.gguf` 编码器替换为 `FusionRTGGUFCLIPLoader`（其余家族保留原节点）。
3. **LoRA 无解包加速**：将主模型与受支持 CLIP 上的所有原生 `Load LoRA` 替换为 `FusionRTLoRABypass`，避免触发稠密权重补丁回退。
4. **注意力与 Sol VAE**：按需求设置 `attention_mode`（如 `fusionrt` 原精度或 `fusionrt_lowprec`），仅在使用 Sol-H3 VAE 时追加 `FusionRTApplySolVAE`。

## GGUF 重排缓存

启动 ComfyUI 前，将 `FUSIONRT_REPACK_CACHE_DIR` 设为本地磁盘上的私有目录，即可启用两个原生 GGUF 加载器共用的重排缓存。发布新条目时按 `FUSIONRT_REPACK_CACHE_MIB` 执行配额，默认 8192 MiB，包含缓存条目和临时写入。读取会跳过超过配额的单个条目。降低配额后，若后续只有读取，缓存目录总量可持续超标，直到下一次写入时执行清理。共用目录的实例应使用相同配额。

缓存只保存实际重排的权重。例如，默认的 `Q6_K` 保留原有布局，不使用缓存。每次命中仍会读取并计算原始权重的哈希，再读取和校验缓存内容。缓存键还包含原布局、目标布局、张量尺寸及原生扩展的源码指纹和构建清单。未命中时执行 CPU 重排并原子发布结果。缓存损坏、正被占用或磁盘出错时，回源执行 CPU 重排。写入可能淘汰最近最少访问的条目。

命中缓存可省去 CPU 重排。每次加载仍需读取原始 GGUF、在 ComfyUI 中装载权重，并由当前显存模式管理权重传输。配额过小可能使权重在下次加载前被淘汰。在 Windows 上用 CPU 测试 8 个合成的 `5376 × 5376` Q4_K 权重（原始数据 124 MiB，预热系统页缓存，每种路径测三轮），读取和重排阶段的耗时中位数分别为关闭缓存 126 ms、写入空缓存 366 ms、全部命中 277 ms。可结合 `read_hit`、`repack_cpu`、`cache_lookup` 与整次加载耗时判断是否值得启用。

## 测试

激活 ComfyUI 的 Python 环境，设置 `COMFYUI_DIR` 与 `FUSIONRT_DIR` 后运行：

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_dit_vs_gguf.py --case smoke --format Q6_K
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn
```

运行 `tests/e2e_qwen_image21.py` 时传入三个模型文件路径，并选择 `--vram-mode legacy` 或 `--vram-mode dynamic`。用 `--fusionrt-plugin-dir` 测试另一个已构建的插件目录。原生 GGUF 加载会报告文件头解析与模型识别、权重读取、CPU 重排、稠密解码、ComfyUI 模型装载和缓存读写的实际耗时。采样阶段会报告 ComfyUI 模型加载调用耗时（`host_load_models_s`），并用 CUDA 事件记录从提交采样到第一次去噪回调的耗时（`first_step_s`），覆盖采样准备及首次去噪。Windows 下的 `timings.json` 还会记录采样期间本进程的 WDDM 本地显存用量和预算。用 `--repeats 3` 重复测试，再用 `--max-*` 为测试机器设置耗时、显存预留和 WDDM 门禁。

## License

MIT（见 [LICENSE](LICENSE)）
