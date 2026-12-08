# ComfyUI-FusionRT

面向 ComfyUI 的紧凑量化线性层与原生 `NVFP4` 加速插件，底层由 [fusionrt](https://github.com/losewayy/fusionrt)（`fusionrt_ops`）驱动。

[English](README.md) | 简体中文

让 GGUF 量化扩散模型与原生 `BF16`/`FP16` 模型（Blackwell `sm_120+` 开启 `NVFP4`）在不解压为全精度张量的前提下直接于 GPU 推理，显著节省显存并缩短采样时间，同时原生兼容 ComfyUI 动态显存（AIMDO）与传统 LowVRAM 卸载。

## 节点接入一眼看懂

```mermaid
flowchart LR
    Start{"扩散模型来源?"} -->|GGUF 模型文件| G["FusionRT GGUF Loader<br/>(原生打包加载与卸载)"]
    Start -->|BF16 / FP16 或 ComfyUI-GGUF| A["Apply FusionRT Ops<br/>(RTX 50 系开 nvfp4: true)"]
    G --> L["将所有 Load LoRA 替换为<br/>FusionRT LoRA Bypass"]
    A --> L
    L --> C["若是 GGUF 文本编码器?<br/>qwen_image / minimax / moss_image →<br/>FusionRT GGUF CLIP Loader"]
    C --> Att["配置 attention_mode（按需串 Sol VAE）"]
```

内置工作流接入规范位于 [.agents/skills/comfyui-fusionrt-accelerate/SKILL.md](.agents/skills/comfyui-fusionrt-accelerate/SKILL.md)，支持一键对照工作流 JSON 检查防呆。

## 节点速查表

| 节点名 | 作用 | 注意事项 |
|---|---|---|
| `FusionRT GGUF Loader` | 直接加载打包量化 DiT（`Q4_K`–`NVFP4`） | **切勿**在它后面再串 `Apply FusionRT Ops` |
| `Apply FusionRT Ops` | 适配 `ComfyUI-GGUF` 或加速原生 `BF16`/`FP16`（`nvfp4`） | 排查回退时可临时设 `strict: true` |
| `FusionRT GGUF CLIP Loader` | 加载 `qwen_image` / `minimax` / `moss_image` `.gguf` 编码器 | FLUX / SD3.5 / Wan 保留原有 CLIP 加载器 |
| `FusionRT LoRA Bypass` | 零解包叠加 LoRA 权重补丁 | 务必替换所有原生 `Load LoRA` 以防回退慢路径 |
| `Apply FusionRT Sol VAE` | 为 Sol-H3 VAE 解码启用原精度注意力核 | 标准 FLUX / Qwen / Wan VAE 保持不变 |

可选磁盘重排缓存：启动前设置 `FUSIONRT_REPACK_CACHE_DIR`（默认配额 `FUSIONRT_REPACK_CACHE_MIB=8192`）。

## 实测加速（RTX 5070 Ti Laptop，12 GB）

![ComfyUI-FusionRT 加速实测图](docs/benchmarks_comfyui.svg)

- `test_numerics.py -k nvfp4` **5/5 通过**（`float16 rel_l2=0`，`bfloat16 rel_l2=1.03688e-07`，余弦相似度 `1.00000012`）。
- 端到端已实测 `MiniMax-H3` 视频采样 **1.21× 提速且更省显存**，以及 `Qwen-Image-2.1 Q6_K`、`FLUX.2-klein-4b-nvfp4`。

## 编译与测试

需要 ComfyUI（`7c78b56`+）、Python 3.12 + CUDA PyTorch、CMake 3.24+、Ninja、C++20、CUDA Toolkit 12.0+（`NVFP4` 需 12.8+ 与 `sm_120+`）以及同级 [fusionrt](https://github.com/losewayy/fusionrt) 源码。

```bash
# 在 ComfyUI Python 环境下就地编译扩展
python setup.py build_ext --inplace

# 验证 NVFP4 数值与算子对比
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn --dynamic-input-scale
```

在 x64 MSVC 环境中设 `FUSIONRT_CUDA_ARCHITECTURES=120-real` 可直接面向 Blackwell 编译；已紧致打包的模型不支持 `Model Save` 导出。

## 生态项目

[fusionrt](https://github.com/losewayy/fusionrt) · [inferpeak](https://github.com/losewayy/inferpeak) · [fusionrt-ui](https://github.com/losewayy/fusionrt-ui) · [kernprobe](https://github.com/losewayy/kernprobe)

## License

MIT（见 [LICENSE](LICENSE)）
