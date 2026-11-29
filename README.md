# ComfyUI-FusionRT

Experimental ComfyUI extension wrapping packed CUDA quantized linear kernels from [fusionrt](https://github.com/losewayy/fusionrt) (WIP).

This is an early personal research project for running quantized GGUF diffusion models directly inside ComfyUI without dequantizing base weights on the fly.

## Scope

- **Direct GGUF loader (`FusionRT GGUF Loader`)**: Uses ComfyUI's native `QuantizedTensor` to keep eligible DiT linear weights packed on CUDA with CPU pinning and LowVRAM offload (`Q4_K`/`Q4_KA`, `Q6_K`/`Q6_A`, `Q8_0`/`Q8_A`, `Q4_0`/`Q4_A`, `Q4_1`, `Q5_K`, `Q3_K`, `Q2_K`, `MXFP4`, `IQ*`, `TQ*`, `PQ2_0`, `PTQ1_0`).
- **Workflow adapters**: `Apply FusionRT Ops` accelerates eligible layers in existing `ComfyUI-GGUF` workflows; `FusionRT LoRA Bypass` adds adapter updates without dequantizing packed base weights; also includes `FusionRT GGUF CLIP Loader` and an opt-in `Apply FusionRT Sol VAE` hook.
- **Native NVFP4**. Enable `nvfp4` in `Apply FusionRT Ops` after the standard ComfyUI loader. Eligible bias-free BF16/FP16 linears use `ops_bridge.nvfp4_*` cuBLASLt FP4 on `sm_120+` GPUs. Rounding at FP4 quantization ties can differ from comfy-kitchen, and dynamic activation scales currently require a device-to-host scalar read.
- **Verified baseline**: `Qwen-Image-2.1` `Q6_K` (1024x1024, 8 Euler Simple steps, seed 42, CFG 4, RTX 5070 Ti Laptop 12 GB) sampled in **28.13 s** vs **41.92 s** for `ComfyUI-GGUF` (**1.49x**, -0.435 GiB reserved VRAM, PSNR 37.32 dB). Other targeted families (`MiniMax-H3`, `MiniMax-H3-Image`, `MOSS-Image`) require matching native host support.

## Install and build

Requires ComfyUI (`7c78b56` or later, Python 3.12 + CUDA PyTorch), CMake 3.24+, Ninja, C++20 toolchain, CUDA Toolkit 12.0+ (`sm_80+`; CUDA 12.8+ and `sm_120+` for NVFP4), and a sibling [fusionrt](https://github.com/losewayy/fusionrt) checkout at `31fef7d` or later (or set `FUSIONRT_DIR`).

Link or clone into `ComfyUI/custom_nodes/ComfyUI-FusionRT`, activate ComfyUI's Python environment, and build in place:

```bash
python setup.py build_ext --inplace
```

CMake keeps a separate ops build cache for each resolved `FUSIONRT_DIR` under `build/fusionrt-ops/`. Rebuild and restart ComfyUI after switching source checkouts.

`FUSIONRT_CUDA_ARCHITECTURES` defaults to `native` (`sm_80+`). Mostly tested on Windows with Python 3.12, PyTorch `2.11.0+cu130`, MSVC, and CUDA `sm_120`. Packed models do not support checkpoint export via `Model Save`.

## Test

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_dit_vs_gguf.py --case smoke --format Q6_K
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn
```

## License

MIT ([LICENSE](LICENSE))
