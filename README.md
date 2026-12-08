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
- **Tested references**: Verified on `MiniMax-H3` `fl2va_pruned-Q4_K` + 8-step Turbo LoRA + Sol VAE INT8 (`1344x768`, 73 frames @ 24 fps, Euler Simple, RTX 5070 Ti Laptop 12 GB: `248.55 s` 8-step sampling / `7.85 GB` peak VRAM with `fusionrt_lowprec` INT8 Q/K attention vs `301.49 s` / `8.07 GB` on `ComfyUI-GGUF`, `1.21x` faster sampling), `Qwen-Image-2.1` `Q6_K` (1024x1024, 8 Euler Simple steps, CFG 4), and `FLUX.2-klein-4b-nvfp4` single-step / layer projections against `ComfyUI-GGUF` and `comfy-kitchen`. On 2026-12-08 against `fusionrt` `28f49fe` (`4bae0b6` kernels), NVFP4 numerics (`test_numerics.py -k nvfp4`) passed 5/5 (`float16` `rel_l2=0`, `bfloat16` `rel_l2=1.03688e-07`), and `qwen-attn` (`M=K=N=4096`, `bf16`, dynamic input scale) measured `0.684 ms` / `200.8 TFLOP/s` vs `comfy-kitchen` `0.925 ms` / `148.7 TFLOP/s` (`max error 0`, `RMSE 0`, `cosine 1.00000012`).
- **Known limits**: Packed models do not support checkpoint export via `Model Save`. Host support for external models such as `MiniMax-H3`, `MiniMax-H3-Image`, or `MOSS-Image` depends on upstream ComfyUI loaders.

## Install and build

Requires ComfyUI (`7c78b56` or later, Python 3.12 + CUDA PyTorch), CMake 3.24+, Ninja, a C++20 toolchain, CUDA Toolkit 12.0+ (`sm_80+`; CUDA 12.8+ and `sm_120+` for NVFP4), and the matching sibling [fusionrt](https://github.com/losewayy/fusionrt) checkout. Set `FUSIONRT_DIR` to build from another directory. The core revision must provide `Nvfp4ScaleRounding` and `dequantize_row_q5_ka`.

```bash
python setup.py build_ext --inplace
```

`FUSIONRT_CUDA_ARCHITECTURES` defaults to `native`. The build isolates CMake caches by source checkout, toolkit, compiler, PyTorch ABI, and CUDA targets. Rebuild and restart ComfyUI when changing one of these inputs. `ops_bridge.fusionrt_build_manifest()` reports the settings linked into the imported extension.

The extension statically links the standalone `fusionrt_ops` target from `FUSIONRT_DIR`; it does not vendor the kernels. In an x64 MSVC developer shell, set `FUSIONRT_CUDA_ARCHITECTURES=120-real` to build for Blackwell without asking CMake to detect the GPU architecture. Tested against FusionRT `28f49fe` (`4bae0b6` kernels; `sm_120f` NVFP4 kernels built with CUDA 13.4). The four-block expert prefetch is for grouped MoE; the existing dense DiT NVFP4 nodes still use their linear path.

After updating the plugin, rebuild if ComfyUI reports an incompatible extension ABI or a missing build manifest. The loader keeps GGUF header metadata available while disabling native dispatch.

## Agent workflow skill

This repository ships a built-in workflow wiring skill at [.agents/skills/comfyui-fusionrt-accelerate/SKILL.md](.agents/skills/comfyui-fusionrt-accelerate/SKILL.md). When converting an existing ComfyUI workflow JSON/graph to FusionRT nodes, it enforces:

1. Replacing the diffusion GGUF loader with `FusionRTGGUFLoader`, or appending `FusionRTApplyOps` (`nvfp4: true` on RTX 50 series BF16/FP16 models; never chaining both on the same model).
2. Replacing supported `.gguf` text encoders (`qwen_image`, `minimax`, `moss_image`) with `FusionRTGGUFCLIPLoader`.
3. Swapping all `Load LoRA` nodes on packed models to `FusionRTLoRABypass` to prevent dense host-patch fallbacks.
4. Selecting `attention_mode` (`fusionrt`, `fusionrt_lowprec`, etc.) and adding `FusionRTApplySolVAE` only for Sol-H3 VAE workflows.

## GGUF repack cache

Set `FUSIONRT_REPACK_CACHE_DIR` to a private directory on a local disk before starting ComfyUI. Both Direct GGUF loaders share this opt-in cache. The loader enforces `FUSIONRT_REPACK_CACHE_MIB` when publishing a new entry. The default is 8192 MiB, including temporary writes. Reads skip entries larger than the limit. After lowering the limit, a read-only run can leave the directory above the new limit until a write enforces it. Use the same limit for all instances sharing a directory.

Only weights converted to another packed layout are cached. For example, default `Q6_K` loads keep their original layout and do not use the cache. A hit reads and hashes the original tensor, then reads and checks the cached bytes. The key includes both layouts, tensor dimensions and the native source fingerprint and build manifest. On a miss, the CPU repacker runs and publishes its result atomically. Corrupt entries, a busy cache or a disk error fall back to the CPU repacker. Writes may evict the least recently accessed entries.

The cache saves CPU repacking on a hit. Every load still reads the original GGUF, installs weights in ComfyUI and uses the active host staging path. A small quota can evict weights between loads and give few hits. A Windows CPU test using eight synthetic `5376 × 5376` Q4_K weights (124 MiB source, warm OS page cache, three runs per route) measured median times of 126 ms with the cache disabled, 366 ms filling an empty cache and 277 ms with all entries cached. These measurements cover GGUF reads and repacking. Compare `read_hit`, `repack_cpu`, `cache_lookup` and whole-load time across runs before keeping the cache enabled.

## Test

Run from ComfyUI's Python environment with `COMFYUI_DIR` and `FUSIONRT_DIR` set:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_dit_vs_gguf.py --case smoke --format Q6_K
python tests/bench_nvfp4_vs_kitchen.py --comfyui-dir /path/to/ComfyUI --case qwen-attn
```

Run `tests/e2e_qwen_image21.py` with the three checkpoint paths and select `--vram-mode legacy` or `--vram-mode dynamic`. Use `--fusionrt-plugin-dir` to test an alternate built checkout. Direct load reports wall time for GGUF headers and model detection, source payload reads, CPU repacks, dense decoding, ComfyUI model installation and cache I/O. The sampler reports wall time in ComfyUI's model loading calls (`host_load_models_s`) and CUDA event time from sampler submission through the first denoise callback (`first_step_s`), which includes preparation and the first denoise step. On Windows, `timings.json` also records sampled WDDM process-local usage and budget during sampling. Use `--repeats 3` and the `--max-*` flags to set timing, reservation and WDDM gates for the test machine.

## License

MIT ([LICENSE](LICENSE))
