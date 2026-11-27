"""Benchmark a native ComfyUI NVFP4 Linear with and without Apply FusionRT Ops.

Run with ComfyUI's Python and pass --comfyui-dir (or set COMFYUI_DIR).
--model benchmarks one native ComfyUI NVFP4 Safetensors layer without loading
the rest of the checkpoint. Use --layer to select its dotted prefix.
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch


# Both image grids have stride 16 at the DiT input. Joint FLUX blocks add a
# representative 512-token text prefix. Shapes are (image/text tokens, K, N).
CASES = {
    "qwen-attn": (4096, 4096, 4096),
    "qwen-gate-up": (4096, 4096, 24576),
    "qwen-mlp-out": (4096, 12288, 4096),
    "flux-klein-qkv": (4096, 3072, 9216),
    "flux-klein-joint-in": (4608, 3072, 27648),
    "flux-klein-joint-out": (4608, 12288, 3072),
}
MIB = 2**20


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfyui-dir", type=Path, default=os.environ.get("COMFYUI_DIR"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--case", choices=CASES, action="append", help="select synthetic cases (default: all)")
    source.add_argument("--model", type=Path, help="benchmark one layer from this local Safetensors checkpoint")
    parser.add_argument("--layer", help="checkpoint layer prefix without .weight")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--tokens", type=int, help="override the token count")
    parser.add_argument("--dynamic-input-scale", action="store_true", help="omit the synthetic checkpoint input scale")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=8, help="ABBA rounds, with two samples per backend in each round")
    args = parser.parse_args()
    if args.layer and not args.model:
        parser.error("--layer requires --model")
    if args.dynamic_input_scale and args.model:
        parser.error("--dynamic-input-scale applies to synthetic weights")
    if args.rounds < 1 or args.warmup < 1 or (args.tokens is not None and args.tokens < 1):
        parser.error("rounds, warmup, and tokens must be positive")
    if args.comfyui_dir is not None and not (args.comfyui_dir / "comfy" / "ops.py").is_file():
        parser.error("--comfyui-dir must point to the ComfyUI checkout")
    return args


def config_tensor(config, torch):
    return torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)


def checkpoint_layer(path, requested, torch):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as file:
        keys = set(file.keys())
        raw_metadata = (file.metadata() or {}).get("_quantization_metadata", "{}")
        configs = json.loads(raw_metadata).get("layers", {})
        candidates = [requested] if requested else sorted(
            key.removesuffix(".weight_scale_2") for key in keys if key.endswith(".weight_scale_2")
        )
        candidates.sort(key=lambda key: f"{key}.input_scale" not in keys)
        for prefix in candidates:
            if not all(f"{prefix}.{suffix}" in keys for suffix in ("weight", "weight_scale", "weight_scale_2")):
                continue
            if f"{prefix}.bias" in keys:
                continue
            marker = f"{prefix}.comfy_quant"
            config = (json.loads(bytes(file.get_tensor(marker).tolist())) if marker in keys
                      else configs.get(prefix, {}))
            if config.get("format") != "nvfp4" or config.get("full_precision_matrix_mult"):
                continue
            shape = file.get_slice(f"{prefix}.weight").get_shape()
            if len(shape) != 2 or shape[0] % 16 or shape[1] % 16:
                continue
            n, packed_k = shape
            state = {name: file.get_tensor(f"{prefix}.{name}")
                     for name in ("weight", "weight_scale", "weight_scale_2", "input_scale", "pre_quant_scale")
                     if f"{prefix}.{name}" in keys}
            state["comfy_quant"] = config_tensor(config, torch)
            # Safetensors stores packed dimensions. Bias-free DiT projections
            # use aligned logical widths, as in the synthetic cases above.
            return prefix, packed_k * 2, n, state
    raise ValueError("No eligible bias-free NVFP4 layer found in the checkpoint")


def time_call(fn, x, torch):
    torch.cuda.synchronize(x.device)
    start = time.perf_counter_ns()
    fn(x)
    torch.cuda.synchronize(x.device)
    return (time.perf_counter_ns() - start) / 1e6


def peak_memory(fn, x, torch):
    device = x.device
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    fn(x)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)
    allocated, reserved = (value / MIB for value in peak)
    delta_alloc, delta_reserve = ((value - before) / MIB for value, before in zip(peak, baseline))
    return f"peak {allocated:.1f}/{reserved:.1f} MiB alloc/reserved (+{delta_alloc:.1f}/+{delta_reserve:.1f})"


def benchmark(name, m, k, n, state, args, device, dtype, torch):
    import comfy_kitchen as kitchen
    from comfy.model_patcher import ModelPatcher
    from comfy.ops import mixed_precision_ops
    from comfy.quant_ops import QuantizedTensor
    from fusionrt_comfy import ops_bridge
    from fusionrt_comfy.nodes import apply_fusionrt_ops

    generator = torch.Generator(device=device).manual_seed(42)
    if state is None:
        dense = torch.randn((n, k), device=device, dtype=dtype, generator=generator)
        weights = QuantizedTensor.from_float(dense, "TensorCoreNVFP4Layout")
        state = weights.state_dict("weight")
        state["comfy_quant"] = config_tensor({"format": "nvfp4"}, torch)
        if not args.dynamic_input_scale:
            state["input_scale"] = torch.tensor(0.0023)
        del dense, weights
    layer = mixed_precision_ops(compute_dtype=dtype).Linear(k, n, bias=False, device=device)
    layer.load_state_dict(state)
    del state
    x = torch.randn((1, m, k), dtype=dtype, device=device, generator=generator)
    patcher = ModelPatcher(layer, device, torch.device("cpu"))
    branch, _ = apply_fusionrt_ops(patcher, strict=True, nvfp4=True)
    native = layer.forward
    branch.inject_model()
    try:
        fusion = layer.forward
        scaled_mm = kitchen.scaled_mm_nvfp4
        native_calls = []

        def count_native(*args, **kwargs):
            result = scaled_mm(*args, **kwargs)
            native_calls.append(None)
            return result

        with (
            patch.object(kitchen, "scaled_mm_nvfp4", count_native),
            patch.object(ops_bridge, "nvfp4_linear", wraps=ops_bridge.nvfp4_linear) as fusion_mm,
        ):
            actual = fusion(x).flatten().float()
            if fusion_mm.call_count != 1 or native_calls:
                raise RuntimeError("FusionRT did not complete the NVFP4 fast path")
            expected = native(x).flatten().float()
            if len(native_calls) != 1:
                raise RuntimeError("ComfyUI did not dispatch an NVFP4 matmul")
        del fusion_mm
        diff = (actual - expected).abs()
        cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=0).item()
        print(f"\n{name}  M={m} K={k} N={n}  {args.dtype}  "
              f"input scale {'static' if hasattr(layer, 'input_scale') else 'dynamic'}")
        print(f"  error  max {diff.max().item():.6g}  RMSE {diff.square().mean().sqrt().item():.6g}  cosine {cosine:.8f}")
        del actual, expected, diff

        backends = {"Kitchen": native, "FusionRT": fusion}
        for _ in range(args.warmup):
            for fn in backends.values():
                fn(x)
        samples = {name: [] for name in backends}
        for _ in range(args.rounds):
            for backend in ("Kitchen", "FusionRT", "FusionRT", "Kitchen"):
                samples[backend].append(time_call(backends[backend], x, torch))
        for backend, values in samples.items():
            med = statistics.median(values)
            q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
            tflops = 2 * m * n * k / (med * 1e9)
            print(f"  {backend:8s} {med:8.3f} ms  IQR {q3 - q1:7.3f} ms  {tflops:7.1f} TFLOP/s  "
                  f"{peak_memory(backends[backend], x, torch)}")
    finally:
        branch.eject_model()


def main():
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if args.comfyui_dir is not None:
        sys.path.insert(0, str(args.comfyui_dir.resolve()))

    import torch
    from fusionrt_comfy import ops_bridge

    if not ops_bridge.nvfp4_device_supported():
        sys.exit("NVFP4 requires a built FusionRT extension and FP4-capable cuBLASLt on sm_120+")
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    print(f"{torch.cuda.get_device_name(device)} | synchronized wall latency, Kitchen/FusionRT/FusionRT/Kitchen")
    print("VRAM peaks are PyTorch allocator counters in the shared warm process, with deltas above idle.")
    with torch.inference_mode():
        if args.model:
            name, k, n, state = checkpoint_layer(args.model, args.layer, torch)
            benchmark(name, args.tokens or 4096, k, n, state, args, device, dtype, torch)
        else:
            for name in args.case or CASES:
                m, k, n = CASES[name]
                benchmark(name, args.tokens or m, k, n, None, args, device, dtype, torch)


if __name__ == "__main__":
    main()
