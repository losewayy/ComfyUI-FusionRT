# ComfyUI-FusionRT

Packed CUDA quantized linear and native `NVFP4` acceleration nodes for ComfyUI, powered by [fusionrt](https://github.com/losewayy/fusionrt) (`fusionrt_ops`).

English | [简体中文](README.zh-CN.md)

Run quantized GGUF diffusion models and native `NVFP4` models (`sm_120+`) directly on GPU without unpacking base weights to FP16/BF16—reducing VRAM footprint and accelerating inference under both ComfyUI Dynamic VRAM (AIMDO) and Legacy LowVRAM modes.

## What gets accelerated

- **Architecture-agnostic linear acceleration (`Apply FusionRT Ops`)**: Works across **any** ComfyUI diffusion model whose linear projections come from:
  - **`ComfyUI-GGUF` checkpoints**: Unpatched GGML `Linear` layers in supported formats (`Q4_0`, `Q4_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS/XS/S`, `IQ3_S`, `IQ4_NL/XS`, `TQ1_0/TQ2_0`, `MXFP4`, `Q2_0`, `PQ2_0`, `NVFP4`, `F8_E4M3`, plus repacked `KA`/`A` variants).
  - **Native `NVFP4` checkpoints (`nvfp4: true`, `sm_120+`)**: Bias-free `TensorCoreNVFP4Layout` `Linear` layers running in `BF16`/`FP16` compute dtype.
  - *Not accelerated by linear hooks*: Standard unquantized FP16/BF16 models, convolutions, patched GGML layers, or shapes failing alignment fall back automatically to native PyTorch/ComfyUI ops (`strict: true` flags fallbacks).
- **Direct native loaders (`FusionRT GGUF Loader`, `FusionRT GGUF CLIP Loader`)**: Built-in packed offloading (`QuantizedTensor` + CPU pinning) for supported model families:
  - **Diffusion DiTs**: `qwen_image` (`Qwen-Image-2.1`), `minimax` (`MiniMax-H3`), `minimax_h3_image` (`P-H3 Image`), and `moss_image` (`MOSS-Image`).
  - **Text encoders**: `qwen_image`, `minimax`, and `moss_image` GGUF encoders (with optional separate vision projector / connector GGUFs).
  - *Other architectures* (such as FLUX, SD3.5, or Wan): Keep `ComfyUI-GGUF` / native CLIP loaders and attach `Apply FusionRT Ops` to the model.
- **Non-causal diffusion attention (`attention_mode`, `sm_80+`)**: Accelerates unmasked (`mask is None`) self/cross-attention across diffusion models via `fusionrt` (full precision), `fusionrt_lowprec` (INT8 Q/K), or `fusionrt_fp8_pv` (`sm_120` INT8 Q/K + E4M3 P/V).
- **Zero-unpack LoRA (`FusionRT LoRA Bypass`) & Sol VAE (`Apply FusionRT Sol VAE`)**: Applies LoRAs without unpacking quantized weights; accelerates **Sol-H3 VAE** decoding windows (standard VAEs stay on the native path).

## Workflow Wiring at a Glance

```mermaid
flowchart LR
    Start{"Checkpoint Type?"} -->|Supported GGUF DiT<br/>Qwen-Image / MiniMax-H3 / MOSS| G["FusionRT GGUF Loader<br/>(direct packed offload)"]
    Start -->|Other GGUF via ComfyUI-GGUF<br/>or Native NVFP4 Safetensors| A["Apply FusionRT Ops<br/>(nvfp4: true for NVFP4 on RTX 50)"]
    G --> L["Swap all Load LoRA →<br/>FusionRT LoRA Bypass"]
    A --> L
    L --> C["GGUF Text Encoder?<br/>qwen_image / minimax / moss_image →<br/>FusionRT GGUF CLIP Loader"]
    C --> Att["Set attention_mode (+ Sol VAE if Sol-H3)"]
```

For automated JSON/graph wiring, use the bundled skill at [.agents/skills/comfyui-fusionrt-accelerate/SKILL.md](.agents/skills/comfyui-fusionrt-accelerate/SKILL.md).

## Node Cheat Sheet

| Node | Role | Rule of thumb |
|---|---|---|
| `FusionRT GGUF Loader` | Direct packed DiT offload (`Q4_K`–`NVFP4`) | Never chain `Apply FusionRT Ops` after this node |
| `Apply FusionRT Ops` | Linear hooks for `ComfyUI-GGUF` & native `NVFP4` | Set `strict: true` during debugging to catch fallbacks |
| `FusionRT GGUF CLIP Loader` | Direct GGUF CLIP (`qwen_image`, `minimax`, `moss_image`) | Keep native CLIP loaders for FLUX / SD3.5 / Wan |
| `FusionRT LoRA Bypass` | Applies LoRAs without unpacking base weights | Replace every `Load LoRA` on packed models |
| `Apply FusionRT Sol VAE` | Native-precision attention windows for Sol-H3 VAE | Leave standard FLUX / Qwen / Wan VAEs untouched |

Optional GGUF CPU repack cache: set `FUSIONRT_REPACK_CACHE_DIR` (`FUSIONRT_REPACK_CACHE_MIB`, default `8192`). Packed models do not support ComfyUI's `Model Save`.

## Verified Speedups (RTX 5070 Ti Laptop, 12 GB)

![ComfyUI-FusionRT benchmark summary](docs/benchmarks_comfyui.svg)

- `test_numerics.py -k nvfp4` passed **5/5** (`float16 rel_l2=0`, `bfloat16 rel_l2=1.03688e-07`, cosine `1.00000012` vs `comfy-kitchen`).
- End-to-end verified on `MiniMax-H3`, `Qwen-Image-2.1 Q6_K`, and `FLUX.2-klein-4b-nvfp4`.

## Build & Test

Requires ComfyUI (`7c78b56`+), Python 3.12 + CUDA PyTorch, CMake 3.24+, Ninja, C++20, CUDA Toolkit 12.0+ (`12.8+` and `sm_120+` for `NVFP4`), and [fusionrt](https://github.com/losewayy/fusionrt).

Run these commands in the Python environment with ComfyUI and its dependencies installed, including `gguf`. For a source checkout, add the ComfyUI root to `PYTHONPATH` so tests can import `comfy`.

```bash
python setup.py build_ext --inplace

python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_dit_vs_gguf.py --case smoke --format Q6_K
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn --dynamic-input-scale
```

Set `FUSIONRT_CUDA_ARCHITECTURES=120-real` in an x64 MSVC developer shell when targeting Blackwell (`CUDA 13.4+` builds `sm_120f` kernels).

## Ecosystem

[fusionrt](https://github.com/losewayy/fusionrt) · [fusionrt WebUI](https://github.com/losewayy/fusionrt/tree/main/webui) · [inferpeak](https://github.com/losewayy/inferpeak) · [kernprobe](https://github.com/losewayy/kernprobe)

## License

MIT ([LICENSE](LICENSE))
