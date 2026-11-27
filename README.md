# ComfyUI-FusionRT

ComfyUI-FusionRT runs eligible GGUF diffusion transformer (DiT) linear layers on CUDA with their weights still packed. It uses `fusionrt_ops` for the matrix multiplication and ComfyUI's native `QuantizedTensor` to support CPU pinning and LowVRAM offload. LoRA Bypass adds adapter updates without dequantizing the packed base weight. Apply FusionRT Ops accelerates eligible layers in existing ComfyUI-GGUF workflows. The Python bridge also exposes standalone NVFP4 operators for Blackwell GPUs.

## Install

- ComfyUI at `7c78b56` or later, with native support for the model you plan to load. Use its Python 3.12 environment and CUDA-enabled PyTorch.
- CUDA Toolkit 12.0+ for GGUF MMQ on `sm_80+`, or CUDA Toolkit 12.8+ and an FP4-capable cuBLASLt runtime for NVFP4 on `sm_120+`. The toolkit must support your build targets.
- CMake 3.24+, Ninja and a C++20 toolchain. On Windows, open an x64 MSVC developer prompt. On Linux, use a CUDA-compatible GCC toolchain.
- A FusionRT checkout at `744134c` or later with the standalone `fusionrt_ops` target. Put it next to this checkout as `fusionrt`, or point `FUSIONRT_DIR` to its source directory.

Clone ComfyUI-FusionRT into `ComfyUI/custom_nodes/ComfyUI-FusionRT`, or clone it alongside ComfyUI and link it into `custom_nodes`. For sibling checkouts, use the following link commands from their common parent.

```sh
ln -s "$(pwd)/ComfyUI-FusionRT" ComfyUI/custom_nodes/ComfyUI-FusionRT
```

```powershell
New-Item -ItemType Junction -Path ComfyUI/custom_nodes/ComfyUI-FusionRT -Target (Resolve-Path ComfyUI-FusionRT)
```

From the plugin checkout, with ComfyUI's Python environment active, build in place. Setuptools 77+ is required.

```sh
python setup.py build_ext --inplace
```

For an editable pip install, use `python -m pip install --no-build-isolation -e .` so the build sees the host's CUDA-enabled PyTorch. Restart ComfyUI after building. The verified Windows configuration used Python 3.12, PyTorch `2.11.0+cu130`, MSVC and CUDA Toolkit 13.4 on an RTX 5070 Ti Laptop GPU.

`FUSIONRT_CUDA_ARCHITECTURES` defaults to `native` and builds cubins for the visible GPUs at `sm_80` or newer. Set a semicolon-separated list to build for other GPUs, for example `80;89-real;120-real`. A bare target includes cubin and PTX, `-real` selects a cubin, and `-virtual` selects PTX. The extension checks GPU capability and build targets before launching the packed kernels.

## Support

| Workload | Support |
| --- | --- |
| Qwen-Image-2.1 | Direct GGUF and Apply routes verified with Q6_K. |
| MiniMax-H3, MiniMax-H3-Image, MOSS-Image | Targeted GGUF DiT families. Require native host support for the family and compatible checkpoint keys. |
| Qwen text encoders | FusionRT GGUF CLIP Loader for compatible family and encoder layouts. Standard ComfyUI CLIP loaders also work alongside the DiT nodes. |
| Sol-H3-VAE | Capability probe and attention hook. Apply requires a compatible candidate registered with `register_sol_attention_kernel`. |
| NVFP4 | Standalone `ops_bridge.nvfp4_*` operator API on `sm_120+`. |

Packed GGUF linear on `sm_80+` supports Q4_K/Q4_KA, Q6_K/Q6_A, Q8_0/Q8_A, Q4_0/Q4_A, Q4_1, Q5_K, Q3_K, Q2_K, MXFP4, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, Q2_0, PQ2_0 and PTQ1_0. Some formats use a packed CUDA path with FP32 activations. Eligibility depends on the layer and block geometry. Use the ComfyUI-GGUF loader for Q5_0 and Q5_1. ComfyUI-GGUF is optional for the direct loader and required for the Apply workflow. The Python `gguf` package is used by the benchmark and test references.

## Nodes

| Node | Wiring |
| --- | --- |
| FusionRT GGUF Loader | Select a diffusion GGUF and connect its `MODEL` to your sampler. `repack_q6_a` opts into Q6_A for eligible Q6_K weights. |
| Apply FusionRT Ops | Connect `Unet Loader (GGUF)` → `Apply FusionRT Ops` → sampler. Use `strict` to require an eligible accelerated path. |
| FusionRT GGUF CLIP Loader | Choose the encoder GGUF and family, then connect `CLIP` to the matching text-encode node. |
| FusionRT LoRA Bypass | Connect a compatible `MODEL` and optional `CLIP`, select the adapter and strengths, then use the returned model and encoder. |
| Apply FusionRT Sol VAE | Connect the compatible VAE before decode when a kernel candidate is registered. |

For a minimal Qwen workflow, pair either model route with the standard Qwen text encoder, connect conditioning and latent to the sampler, and send the result through the matching VAE decoder. Packed tensors do not support checkpoint export through Model Save. NVFP4 is currently an operator API, with no GGUF loader node for it.

## Verified performance

In a single 1024×1024 Qwen-Image-2.1 Q6_K run on an RTX 5070 Ti Laptop GPU with 12 GB VRAM, eight Euler steps sampled in **28.13 s** with the direct loader and **41.92 s** with ComfyUI-GGUF, a **1.49×** speedup. The run used the Simple scheduler, seed 42, CFG 4 and legacy LowVRAM. Reserved VRAM fell by **0.435 GiB**. Image PSNR against the baseline was **37.32 dB**, with zero weight repacks. Sampling includes model staging. Text encoding, node loading and VAE decode happen outside that interval.

Synthetic projection throughput measures individual shapes at `2 × M × N × K / time`. Recorded results were **61.6 TFLOP/s** for Q4_KA, **45.8–47.2 TFLOP/s** for Q6_K, **67.8–78.7 TFLOP/s** for Q8_A, and **110–129 TFLOP/s** for NVFP4.

## Test and benchmark

Use ComfyUI's Python and set `COMFYUI_DIR` to its checkout. Install `gguf` and NumPy for numerical references. Tests also use ComfyUI's Comfy Kitchen and safetensors packages. The full Apply lifecycle and E2E benchmark use an installed ComfyUI-GGUF checkout.

```sh
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/bench_dit_vs_gguf.py --case smoke --format Q6_K
python tests/e2e_qwen_image21.py --comfyui-dir ../ComfyUI --gguf models/diffusion_models/model.gguf --text-encoder models/text_encoders/encoder.safetensors --vae models/vae/vae.safetensors --out-dir ../fusionrt-results --repeats 4 --q6-a
```

Replace the example model names with matching checkpoints. `--repeats 1` reports a smoke test. Repeated runs rotate the route order and report median timings and interquartile ranges. The E2E runner writes gate results to `timings.json` and exits nonzero on failure. Checkpoint filenames and prompts stay in the local `benchmark.log` by default. `--include-prompts` opts into prompts in the shared JSON.

Released under the [MIT License](LICENSE).
