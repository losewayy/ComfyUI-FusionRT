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
- **Native VRAM management**: FusionRT's diffusion and CLIP GGUF loaders follow ComfyUI's active VRAM mode. Packed weights use AIMDO's async offload when enabled, or ComfyUI's legacy patcher with `--disable-dynamic-vram`. `FusionRT LoRA Bypass` adds LoRA deltas without unpacking base weights in either mode.
- **Workflow adapters**: `Apply FusionRT Ops` accelerates eligible `ComfyUI-GGUF` linear layers without bypassing host-managed weights. Use `FusionRT GGUF Loader` for native packed offload.
- **Runtime GGUF fallback**: Enable `strict` on either FusionRT GGUF loader to reject dense CUDA fallback for an already packed weight. The default permits fallback and logs the reason. CPU execution and weights loaded directly as dense are supported in both modes.
- **Optional attention**: Both MODEL nodes expose `attention_mode`. `auto` uses FusionRT's native-precision non-causal attention when available and preserves existing overrides. `fusionrt` prefers FusionRT, `fusionrt_lowprec` opts into INT8 Q/K, `fusionrt_fp8_pv` opts into experimental INT8 Q/K plus E4M3 P/V on SM 120, and `default` leaves attention to the host or other nodes. Check workflow quality and scratch headroom before using FP8 P/V. `Apply FusionRT Sol VAE` uses the same native-precision kernel for compatible dense decoder windows; ConvRot INT8 keeps its native path. Older FusionRT builds and unsupported calls fall back without copying Q/K/V.
- **Native NVFP4 (`sm_120+`)**: Enable `nvfp4` in `Apply FusionRT Ops` on bias-free BF16/FP16 linear layers to dispatch `ops_bridge.nvfp4_*` cuBLASLt FP4 kernels. Dynamic scaling stays on the GPU and rounds the scale in the activation dtype. FP4 quantization ties can still round differently from `comfy-kitchen`.
- **Tested references**: Verified on `MiniMax-H3` `fl2va_pruned-Q4_K` + 8-step Turbo LoRA + Sol VAE INT8 (`1344x768`, 73 frames @ 24 fps, Euler Simple, RTX 5070 Ti Laptop 12 GB: `248.55 s` 8-step sampling / `7.85 GB` peak VRAM with `fusionrt_lowprec` INT8 Q/K attention vs `301.49 s` / `8.07 GB` on `ComfyUI-GGUF`, `1.21x` faster sampling), `Qwen-Image-2.1` `Q6_K` (1024x1024, 8 Euler Simple steps, CFG 4), and `FLUX.2-klein-4b-nvfp4` single-step / layer projections against `ComfyUI-GGUF` and `comfy-kitchen`.
- **Known limits**: Packed models do not support checkpoint export via `Model Save`. Host support for external models such as `MiniMax-H3`, `MiniMax-H3-Image`, or `MOSS-Image` depends on upstream ComfyUI loaders.

## Install and build

Requires ComfyUI (`7c78b56` or later, Python 3.12 + CUDA PyTorch), CMake 3.24+, Ninja, a C++20 toolchain, CUDA Toolkit 12.0+ (`sm_80+`; CUDA 12.8+ and `sm_120+` for NVFP4), and the matching sibling [fusionrt](https://github.com/losewayy/fusionrt) checkout. Set `FUSIONRT_DIR` to build from another directory. The core revision must provide `Nvfp4ScaleRounding` and `dequantize_row_q5_ka`.

```bash
python setup.py build_ext --inplace
```

`FUSIONRT_CUDA_ARCHITECTURES` defaults to `native`. The build isolates CMake caches by source checkout, toolkit, compiler, PyTorch ABI, and CUDA targets. Rebuild and restart ComfyUI when changing one of these inputs. `ops_bridge.fusionrt_build_manifest()` reports the settings linked into the imported extension.

After updating the plugin, rebuild if ComfyUI reports an incompatible extension ABI or a missing build manifest. The loader keeps GGUF header metadata available while disabling native dispatch.

## Test

Run from ComfyUI's Python environment with `COMFYUI_DIR` and `FUSIONRT_DIR` set:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_dit_vs_gguf.py --case smoke --format Q6_K
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn
```

Run `tests/e2e_qwen_image21.py` with the three checkpoint paths and select `--vram-mode legacy` or `--vram-mode dynamic`. Use `--fusionrt-plugin-dir` to test an alternate built checkout. On Windows, `timings.json` records sampled WDDM process-local usage and budget during sampling. Use `--repeats 3` and the `--max-*` flags to set timing, reservation and WDDM gates for the test machine.

## License

MIT ([LICENSE](LICENSE))
