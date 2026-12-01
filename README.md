# ComfyUI-FusionRT

Experimental ComfyUI extension wrapping packed CUDA quantized linear kernels (`fusionrt_ops`) from [fusionrt](https://github.com/losewayy/fusionrt) (WIP).

English | [简体中文](README.zh-CN.md)

This is an early personal research project for running quantized GGUF diffusion models inside ComfyUI without full FP16/BF16 weight dequantization, primarily tested on Windows with an RTX 5070 Ti Laptop GPU (`sm_120`).

## Related projects (all WIP)

- [fusionrt](https://github.com/losewayy/fusionrt): Core inference engine providing the `fusionrt_ops` CUDA library.
- [inferpeak](https://github.com/losewayy/inferpeak): Hardware memory-bandwidth and compute throughput profiler.
- [kernprobe](https://github.com/losewayy/kernprobe): Differential testing and kernel inspection toolkit.

## Scope and current state

- **Direct GGUF loader (`FusionRT GGUF Loader`)**: Uses ComfyUI `QuantizedTensor` to keep eligible DiT linear weights packed on CUDA with CPU pinning and LowVRAM offload (`Q4_K`/`Q4_KA`, `Q5_K`/`Q5_KA`, `Q6_K`/`Q6_A`, `Q8_0`/`Q8_A`, `Q4_0`/`Q4_A`, `Q4_1`, `Q3_K`, `Q2_K`, `Q8_K`, `MXFP4`, `IQ*`, `TQ*`, `PQ2_0`, `PTQ1_0`, `NVFP4`, `NVFP4_SCALED`, `F8_E4M3`, `F8_E5M2`).
- **Workflow adapters**: `Apply FusionRT Ops` patches eligible linear layers in `ComfyUI-GGUF` workflows; `FusionRT LoRA Bypass` applies LoRA deltas without unpacking base weights; also includes `FusionRT GGUF CLIP Loader` and an opt-in `Apply FusionRT Sol VAE` hook.
- **Native NVFP4 (`sm_120+`)**: Enable `nvfp4` in `Apply FusionRT Ops` on bias-free BF16/FP16 linear layers to dispatch `ops_bridge.nvfp4_*` cuBLASLt FP4 kernels. Tie rounding can differ slightly from `comfy-kitchen`, and dynamic activation scales read back a scalar to host.
- **Tested references**: Verified on `Qwen-Image-2.1` `Q6_K` (1024x1024, 8 Euler Simple steps, CFG 4) and `FLUX.2-klein-4b-nvfp4` single-step / layer projections against `ComfyUI-GGUF` and `comfy-kitchen`.
- **Known limits**: Packed models do not support checkpoint export via `Model Save`. Host support for external models such as `MiniMax-H3`, `MiniMax-H3-Image`, or `MOSS-Image` depends on upstream ComfyUI loaders.

## Install and build

Requires ComfyUI (`7c78b56` or later, Python 3.12 + CUDA PyTorch), CMake 3.24+, Ninja, a C++20 toolchain, CUDA Toolkit 12.0+ (`sm_80+`; CUDA 12.8+ and `sm_120+` for NVFP4), and a sibling [fusionrt](https://github.com/losewayy/fusionrt) checkout (`570f6d1` or later, or set `FUSIONRT_DIR`).

```bash
python setup.py build_ext --inplace
```

`FUSIONRT_CUDA_ARCHITECTURES` defaults to `native`. CMake caches each resolved `FUSIONRT_DIR` under `build/fusionrt-ops/`; rebuild and restart ComfyUI when switching `fusionrt` checkouts.

## Test

Run from ComfyUI's Python environment with `COMFYUI_DIR` and `FUSIONRT_DIR` set:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_dit_vs_gguf.py --case smoke --format Q6_K
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn
```

## License

MIT ([LICENSE](LICENSE))
