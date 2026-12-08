# ComfyUI-FusionRT

Packed CUDA quantized linear and native `NVFP4` acceleration nodes for ComfyUI, powered by [fusionrt](https://github.com/losewayy/fusionrt) (`fusionrt_ops`).

English | [简体中文](README.zh-CN.md)

Run quantized GGUF diffusion models and native `BF16`/`FP16` models (`sm_120+` `NVFP4`) directly on GPU without unpacking base weights to full precision—lowering VRAM usage and accelerating sampling under both ComfyUI Dynamic VRAM (AIMDO) and Legacy LowVRAM modes.

## Workflow Wiring at a Glance

```mermaid
flowchart LR
    Start{"Base Model Format?"} -->|GGUF checkpoint| G["FusionRT GGUF Loader<br/>(direct packed offload)"]
    Start -->|BF16 / FP16 or ComfyUI-GGUF| A["Apply FusionRT Ops<br/>(nvfp4: true on RTX 50)"]
    G --> L["Swap all Load LoRA →<br/>FusionRT LoRA Bypass"]
    A --> L
    L --> C["GGUF Text Encoder?<br/>Swap qwen_image / minimax / moss_image →<br/>FusionRT GGUF CLIP Loader"]
    C --> Att["Set attention_mode + optional Sol VAE"]
```

For automated JSON/graph conversion, use the bundled skill at [.agents/skills/comfyui-fusionrt-accelerate/SKILL.md](.agents/skills/comfyui-fusionrt-accelerate/SKILL.md).

## Node Cheat Sheet

| Node | Purpose | Key rule |
|---|---|---|
| `FusionRT GGUF Loader` | Direct packed DiT loading (`Q4_K`–`NVFP4`) | Never chain `Apply FusionRT Ops` after this node |
| `Apply FusionRT Ops` | Accelerates `ComfyUI-GGUF` or native `BF16`/`FP16` (`nvfp4`) | Set `strict: true` during debugging to catch fallbacks |
| `FusionRT GGUF CLIP Loader` | Direct GGUF text encoders (`qwen_image`, `minimax`, `moss_image`) | Keep native CLIP loaders for FLUX / SD3.5 / Wan |
| `FusionRT LoRA Bypass` | Applies LoRA deltas without unpacking base weights | Replace every `Load LoRA` on packed models |
| `Apply FusionRT Sol VAE` | Native-precision attention windowing for Sol-H3 VAE | Leave standard FLUX / Qwen / Wan VAEs untouched |

Optional GGUF CPU repack cache: set `FUSIONRT_REPACK_CACHE_DIR` (quota via `FUSIONRT_REPACK_CACHE_MIB`, default `8192`).

## Verified Speedups (RTX 5070 Ti Laptop, 12 GB)

![ComfyUI-FusionRT benchmark summary](docs/benchmarks_comfyui.svg)

- `test_numerics.py -k nvfp4` passed **5/5** (`float16 rel_l2=0`, `bfloat16 rel_l2=1.03688e-07`, cosine `1.00000012` vs `comfy-kitchen`).
- End-to-end verified on `MiniMax-H3` (`1.21×` faster sampling, lower VRAM), `Qwen-Image-2.1 Q6_K`, and `FLUX.2-klein-4b-nvfp4`.

## Build & Test

Requires ComfyUI (`7c78b56`+), Python 3.12 + CUDA PyTorch, CMake 3.24+, Ninja, C++20, CUDA Toolkit 12.0+ (`12.8+` and `sm_120+` for `NVFP4`), and [fusionrt](https://github.com/losewayy/fusionrt).

```bash
# Build native extension in ComfyUI Python env
python setup.py build_ext --inplace

# Verify NVFP4 numerics and speedup
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn --dynamic-input-scale
```

Set `FUSIONRT_CUDA_ARCHITECTURES=120-real` in an x64 MSVC developer shell when targeting Blackwell (`CUDA 13.4+` builds `sm_120f` kernels). Packed models cannot be exported via ComfyUI's `Model Save`.

## Ecosystem

[fusionrt](https://github.com/losewayy/fusionrt) · [inferpeak](https://github.com/losewayy/inferpeak) · [fusionrt-ui](https://github.com/losewayy/fusionrt-ui) · [kernprobe](https://github.com/losewayy/kernprobe)

## License

MIT ([LICENSE](LICENSE))
