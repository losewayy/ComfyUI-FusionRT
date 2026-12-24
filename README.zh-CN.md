# ComfyUI-FusionRT

面向 ComfyUI 的紧凑量化线性层与原生 `NVFP4` 加速插件，底层由 [fusionrt](https://github.com/losewayy/fusionrt/blob/main/README.zh-CN.md)（`fusionrt_ops`）驱动。

[English](README.md) | 简体中文

让支持格式的 GGUF 扩散模型与原生 `NVFP4` 模型（Blackwell `sm_120+`）在不解压为全精度 FP16/BF16 张量的前提下直接于 GPU 推理，节省显存并缩短采样耗时，原生兼容 ComfyUI 动态显存（AIMDO）与传统 LowVRAM 卸载。

## 支持加速的范围

并不是所有节点和层都会被接管，实际生效范围按以下四类划分（其余层自动走 ComfyUI 原生路径）：

- **1. 跨架构通用的量化线性层与原生 `NVFP4`（`Apply FusionRT Ops`）**：
  不限具体扩散模型家族，只要线性投影来自以下两种权重即可接管加速：
  - **`ComfyUI-GGUF` 加载的模型**：未被其他补丁改写的 GGML `Linear` 层，支持 `Q4_0`、`Q4_1`、`Q8_0`、`Q2_K`、`Q3_K`、`Q4_K`、`Q5_K`、`Q6_K`、`IQ2_XXS/XS/S`、`IQ3_S`、`IQ4_NL/XS`、`TQ1_0/TQ2_0`、`MXFP4`、`Q2_0`、`PQ2_0`、`NVFP4`、`F8_E4M3`（含重排后的 `KA`/`A` 布局）；
  - **ComfyUI 原生 `NVFP4` 模型（`nvfp4: true`，`sm_120+`）**：采用 `TensorCoreNVFP4Layout`、以 `BF16`/`FP16` 计算且无偏置（bias-free）的 `Linear` 层。
  - *不会加速的情况*：普通未量化的 FP16/BF16 稠密权重、Conv2d/3d 卷积层、以及形状不满足对齐条件的层会自动回退（开 `strict: true` 可检测是否发生回退）。
- **2. 原生直装 GGUF 加载器（限已适配模型家族）**：
  通过 `QuantizedTensor` 原生管理锁页内存与显存卸载，支持 `LoRA Bypass`：
  - **扩散主模型（`FusionRT GGUF Loader`）**：`qwen_image`（Qwen-Image-2.1）、`minimax`（MiniMax-H3 视频）、`minimax_h3_image`（P-H3 图像）、`moss_image`（MOSS-Image）。
  - **文本编码器（`FusionRT GGUF CLIP Loader`）**：`qwen_image`、`minimax`、`moss_image` 的 `.gguf` 编码器（及可选配套视觉投影 / 连接器 GGUF）。
  - *其他扩散架构*（如 FLUX、SD3.5、Wan 等）：继续用 `ComfyUI-GGUF` 或原生加载器读取，然后在模型端串联 `Apply FusionRT Ops` 加速线性层与注意力。
- **3. 扩散非因果注意力（`attention_mode`，`sm_80+`）**：
  不限模型家族，满足无掩码（`mask is None`）与头维对齐条件的自注意力 / 交叉注意力均可走 `fusionrt`（原精度）、`fusionrt_lowprec`（INT8 Q/K）或 `fusionrt_fp8_pv`（`sm_120` INT8 Q/K + E4M3 P/V）。
- **4. 零解包 LoRA 与 Sol VAE**：
  `FusionRT LoRA Bypass` 支持给打包量化权重直接叠 LoRA 不解包；`Apply FusionRT Sol VAE` 专用于 **Sol-H3 VAE** 解码加速（普通 FLUX / Qwen / Wan VAE 保持原生路径）。

## 节点接入一眼看懂

```mermaid
flowchart LR
    Start{"权重格式 / 模型?"} -->|已适配直装 GGUF<br/>Qwen-Image / MiniMax-H3 / MOSS| G["FusionRT GGUF Loader<br/>(原生打包加载与卸载)"]
    Start -->|其他 ComfyUI-GGUF<br/>或原生 NVFP4 Safetensors| A["Apply FusionRT Ops<br/>(NVFP4 在 RTX 50 开 nvfp4: true)"]
    G --> L["将所有 Load LoRA 替换为<br/>FusionRT LoRA Bypass"]
    A --> L
    L --> C["若是 GGUF 文本编码器?<br/>qwen_image / minimax / moss_image →<br/>FusionRT GGUF CLIP Loader"]
    C --> Att["配置 attention_mode（Sol-H3 按需串 Sol VAE）"]
```

内置接入规范见 [.agents/skills/comfyui-fusionrt-accelerate/SKILL.md](.agents/skills/comfyui-fusionrt-accelerate/SKILL.md)。

## 节点速查表

| 节点名 | 作用 | 注意事项 |
|---|---|---|
| `FusionRT GGUF Loader` | 原生打包加载 DiT（`Q4_K`–`NVFP4`） | **切勿**在它后面再串 `Apply FusionRT Ops` |
| `Apply FusionRT Ops` | 接管 `ComfyUI-GGUF` 线性层或原生 `NVFP4` | 排查回退时可临时设 `strict: true` |
| `FusionRT GGUF CLIP Loader` | 加载 `qwen_image` / `minimax` / `moss_image` `.gguf` 编码器 | FLUX / SD3.5 / Wan 保留原有 CLIP 加载器 |
| `FusionRT LoRA Bypass` | 零解包叠加 LoRA 权重补丁 | 务必替换所有原生 `Load LoRA` 以防回退慢路径 |
| `Apply FusionRT Sol VAE` | 为 Sol-H3 VAE 解码启用原精度注意力核 | 标准 FLUX / Qwen / Wan VAE 保持不变 |

可选磁盘重排缓存：设置 `FUSIONRT_REPACK_CACHE_DIR`（配额 `FUSIONRT_REPACK_CACHE_MIB`，默认 `8192`）。已紧致打包的模型不支持 `Model Save` 导出。

## 实测表现（RTX 5070 Ti Laptop，12 GB）

![ComfyUI-FusionRT 加速实测图](docs/benchmarks_comfyui.svg)

- `test_numerics.py -k nvfp4` **5/5 通过**（`float16 rel_l2=0`，`bfloat16 rel_l2=1.03688e-07`，余弦相似度 `1.00000012`）。
- 已完成 `MiniMax-H3`、`Qwen-Image-2.1 Q6_K` 与 `FLUX.2-klein-4b-nvfp4` 实测验证。

## 编译与测试

需要 ComfyUI（`7c78b56`+）、Python 3.12 + CUDA PyTorch、CMake 3.24+、Ninja、C++20、CUDA Toolkit 12.0+（`NVFP4` 需 12.8+ 与 `sm_120+`）以及同级 [fusionrt](https://github.com/losewayy/fusionrt/blob/main/README.zh-CN.md) 源码。

在安装了 ComfyUI 及其依赖的 Python 环境中运行。若从源码运行，将 ComfyUI 根目录加入 `PYTHONPATH`，以便测试导入 `comfy` 和 `gguf`。

```bash
python setup.py build_ext --inplace

python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_dit_vs_gguf.py --case smoke --format Q6_K
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn --dynamic-input-scale
```

在 x64 MSVC 环境中设 `FUSIONRT_CUDA_ARCHITECTURES=120-real` 可直接面向 Blackwell 编译。

## 生态项目

[fusionrt](https://github.com/losewayy/fusionrt/blob/main/README.zh-CN.md) · [fusionrt WebUI](https://github.com/losewayy/fusionrt/blob/main/webui/README.zh-CN.md) · [inferpeak](https://github.com/losewayy/inferpeak/blob/main/README.zh-CN.md) · [kernprobe](https://github.com/losewayy/kernprobe/blob/main/README.zh-CN.md)

## License

MIT（见 [LICENSE](LICENSE)）
