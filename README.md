# ComfyUI-FusionRT

Packed CUDA quantized linear and native `NVFP4` acceleration nodes for ComfyUI, powered by [fusionrt](https://github.com/losewayy/fusionrt) (`fusionrt_ops`).

English | [简体中文](README.zh-CN.md)

`ComfyUI-FusionRT` executes quantized GGUF diffusion models and bias-free `BF16`/`FP16` models (via `sm_120+` `NVFP4`) directly on GPU without full FP16/BF16 weight dequantization, reducing VRAM footprint and sampling latency while remaining compatible with ComfyUI Dynamic VRAM (AIMDO) and Legacy LowVRAM modes.

## Features & Nodes

- **Native Packed Loaders (`FusionRT GGUF Loader`, `FusionRT GGUF CLIP Loader`)**: Keep DiT and text-encoder linear weights packed via ComfyUI `QuantizedTensor` (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ*`, `MXFP4`, `PTQ1_0`, `NVFP4`, etc.) with pinned CPU offload. Set `strict: true` to verify no dense fallback occurs.
- **Drop-In Linear Acceleration (`Apply FusionRT Ops`)**: Wraps `ComfyUI-GGUF` workflows or native `BF16`/`FP16` models (`nvfp4: true` on `sm_120+` for cuBLASLt FP4 linear execution with GPU-resident dynamic scaling).
- **Zero-Unpack LoRA (`FusionRT LoRA Bypass`)**: Applies LoRA deltas without unpacking quantized base weights into dense FP16/BF16 tensors.
- **Non-Causal Attention & Sol VAE (`attention_mode`, `Apply FusionRT Sol VAE`)**: Supports `auto`, `fusionrt` (full-precision non-causal CUDA attention), `fusionrt_lowprec` (INT8 Q/K), `fusionrt_fp8_pv` (SM 120 INT8 Q/K + E4M3 P/V), and `default`, plus Sol-H3 decoder acceleration.
- **GGUF Repack Cache (Opt-In)**: Set `FUSIONRT_REPACK_CACHE_DIR` (quota controlled by `FUSIONRT_REPACK_CACHE_MIB`, default `8192`) to cache CPU layout repacks across launches.
- **Workflow Wiring Skill**: Ships with [.agents/skills/comfyui-fusionrt-accelerate/SKILL.md](.agents/skills/comfyui-fusionrt-accelerate/SKILL.md) to automatically wire `FusionRT GGUF Loader` vs `Apply FusionRT Ops`, CLIP loaders, `FusionRT LoRA Bypass`, `attention_mode`, and `Apply FusionRT Sol VAE` without double-wrapping or slow fallbacks.

## Verified Performance (RTX 5070 Ti Laptop, 12 GB)

- **NVFP4 Numerics & Matmul (`qwen-attn`, `4096×4096×4096`, `bf16`, dynamic input scale)**:
  - `test_numerics.py -k nvfp4`: **5/5 passed** (`float16` `rel_l2=0`, `bfloat16` `rel_l2=1.03688e-07`).
  - `bench_nvfp4_vs_kitchen.py`: **`0.684 ms` / `200.8 TFLOP/s`** vs `comfy-kitchen` `0.925 ms` / `148.7 TFLOP/s` (**1.35× faster**, `max error 0`, `RMSE 0`, `cosine 1.00000012`).
- **End-to-End Video (`MiniMax-H3` `fl2va_pruned-Q4_K` + 8-step Turbo LoRA + Sol VAE INT8, `1344×768`, 73 frames)**:
  - `fusionrt_lowprec` completed 8-step sampling in **`248.55 s` / `7.85 GB` peak VRAM** vs `ComfyUI-GGUF` `301.49 s` / `8.07 GB` (**1.21× faster**). Also verified on `Qwen-Image-2.1` `Q6_K` and `FLUX.2-klein-4b-nvfp4`.

## Install & Build

Requires ComfyUI (`7c78b56`+), Python 3.12 + CUDA PyTorch, CMake 3.24+, Ninja, C++20, CUDA Toolkit 12.0+ (`sm_80+`; CUDA 12.8+ and `sm_120+` for NVFP4), and a sibling checkout of [fusionrt](https://github.com/losewayy/fusionrt) (or set `FUSIONRT_DIR`).

```bash
python setup.py build_ext --inplace
```

Set `FUSIONRT_CUDA_ARCHITECTURES=120-real` inside an x64 MSVC developer shell for Blackwell cross-builds (`13.4+` builds `sm_120f` NVFP4 kernels). `ops_bridge.fusionrt_build_manifest()` inspects the linked build fingerprint.

## Testing

With ComfyUI's Python environment active (`COMFYUI_DIR` and `FUSIONRT_DIR` set):

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_dit_vs_gguf.py --case smoke --format Q6_K
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn --dynamic-input-scale
```

`tests/e2e_qwen_image21.py` benchmarks full Qwen-Image-2.1 workflows across `--vram-mode dynamic|legacy` with per-phase load timing and WDDM budget gates.

## Known Limits

- Packed models do not support ComfyUI's `Model Save` checkpoint export.
- External diffusion architectures (`MiniMax-H3`, `MOSS-Image`) require upstream ComfyUI host loaders.
- FP4 tie-breaking can differ slightly from `comfy-kitchen`; verify visual output before enabling `fusionrt_fp8_pv`.

## Ecosystem

- [fusionrt](https://github.com/losewayy/fusionrt) · [inferpeak](https://github.com/losewayy/inferpeak) · [fusionrt-ui](https://github.com/losewayy/fusionrt-ui) · [kernprobe](https://github.com/losewayy/kernprobe)

## License

MIT ([LICENSE](LICENSE))
