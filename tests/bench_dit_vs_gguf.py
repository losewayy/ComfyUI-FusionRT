"""Benchmark synthetic BF16 DiT projections without loading model checkpoints.

Run with --case smoke --format Q6_K for a quick check. COMFYUI_DIR and
COMFYUI_GGUF_DIR select the installed ComfyUI and ComfyUI-GGUF source trees.
"""

import argparse
import io
import json
import math
import statistics
import sys
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import gguf
import torch
from torch.nn import functional as F

if __package__:
    from .test_comfy_lifecycle import import_comfyui_gguf
    from .test_numerics import REPACKS, add_comfyui_root, gguf_weight_fp32, packed_fixture
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from test_comfy_lifecycle import import_comfyui_gguf
    from test_numerics import REPACKS, add_comfyui_root, gguf_weight_fp32, packed_fixture


@dataclass(frozen=True)
class Case:
    name: str
    model: str
    m: int
    k: int
    n: int


CASES = (
    Case("smoke", "Synthetic tail", 65, 256, 33),
    *(Case(f"qwen-{projection}-{m}", "Qwen-Image-2.1", m, k, n)
      for m in (1024, 4096)
      for projection, k, n in (("attn", 4096, 4096), ("gate-up", 4096, 24576), ("down", 12288, 4096))),
    Case("h3-qkv", "MiniMax-H3", 4096, 5376, 21504),
    Case("h3-ffn", "MiniMax-H3", 4096, 5376, 28672),
    Case("moss-qkv", "MOSS-Image", 4096, 3072, 9216),
    Case("moss-gate-up", "MOSS-Image", 4096, 3072, 16384),
)
FORMATS = ("Q6_K", *REPACKS.values(), "IQ4_XS", "MXFP4")
MIB = 1024**2


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def load_baseline(root, require_gguf):
    try:
        return import_comfyui_gguf("dequant", root)
    except FileNotFoundError:
        if require_gguf:
            raise
        return None


def baseline_operation(addon, source, x, n, k):
    qtype = gguf.GGMLQuantizationType[source]
    if addon is None:
        def numpy_baseline(raw_gpu):
            return F.linear(x, gguf_weight_fp32(raw_gpu.cpu(), source).to(device=x.device, dtype=x.dtype))

        return "gguf_numpy", "Python GGUF NumPy decode + cuBLAS", numpy_baseline

    # These are the inputs read by ComfyUI-GGUF's real dequantize_tensor.
    cuda_decode = qtype in addon.dequantize_functions
    backend = "cuda" if cuda_decode else "numpy"
    route = "ComfyUI-GGUF CUDA decode + cuBLAS" if cuda_decode else "ComfyUI-GGUF NumPy fallback + cuBLAS"

    def comfyui_gguf(raw_gpu):
        weight = SimpleNamespace(data=raw_gpu, shape=raw_gpu.shape, tensor_type=qtype,
                                 tensor_shape=(n, k), cpu=raw_gpu.cpu, device=raw_gpu.device)
        return F.linear(x, addon.dequantize_tensor(weight, dtype=torch.bfloat16))

    return f"comfyui_gguf_{backend}", route, comfyui_gguf


def bf16_weight(raw, source):
    # Decode in row chunks so host-side unpacking temporaries stay bounded.
    rows = (gguf_weight_fp32(chunk, source).to(torch.bfloat16) for chunk in raw.split(256))
    return torch.cat(list(rows))


def check_outputs(operations):
    reference = operations["pytorch"]()
    comparisons = {}
    for name, operation in operations.items():
        if name == "pytorch":
            continue
        output = operation()
        if output.dtype != reference.dtype or output.device != reference.device or output.shape != reference.shape:
            raise RuntimeError(f"{name} returned unexpected output metadata")
        ref_sq = out_sq = diff_sq = dot = 0.0
        for actual, expected in zip(output.split(64), reference.split(64)):
            actual, expected = actual.double().flatten(), expected.double().flatten()
            diff = actual - expected
            ref_sq += torch.dot(expected, expected).item()
            out_sq += torch.dot(actual, actual).item()
            diff_sq += torch.dot(diff, diff).item()
            dot += torch.dot(actual, expected).item()
        if not all(map(math.isfinite, (ref_sq, out_sq, diff_sq, dot))):
            raise RuntimeError(f"{name} or the BF16 reference produced nonfinite output")
        ref_norm, out_norm = max(math.sqrt(ref_sq), 1e-8), max(math.sqrt(out_sq), 1e-8)
        error, cosine = math.sqrt(diff_sq) / ref_norm, dot / (ref_norm * out_norm)
        if not (math.isfinite(error) and math.isfinite(cosine) and error < 0.025 and cosine > 0.995):
            raise RuntimeError(f"{name} differs from BF16 reference (rel_l2={error:.6g}, cosine={cosine:.6g})")
        comparisons[name] = {"rel_l2": error, "cosine": cosine}
        del output
    return comparisons


def measure(operations, device, warmup, repeats, flops):
    for _ in range(warmup):
        for operation in operations.values():
            operation()
    torch.cuda.synchronize(device)

    timings = {name: [] for name in operations}
    names = list(operations)
    for index in range(repeats):
        rotation = index % len(names)
        for name in names[rotation:] + names[:rotation]:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            operations[name]()
            end.record()
            end.synchronize()
            timings[name].append(start.elapsed_time(end))

    metrics = {}
    for name, samples in timings.items():
        ms = statistics.median(samples)
        if not math.isfinite(ms) or ms <= 0:
            raise RuntimeError(f"{name} returned invalid CUDA event timing: {ms}")
        metrics[name] = {"median_ms": ms, "effective_tflops": flops / (ms * 1e9)}
    return metrics


def measure_memory(operation, host_weight, device):
    torch.cuda.empty_cache()
    weight = host_weight.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    output = operation(weight)
    torch.cuda.synchronize(device)
    metrics = {"weight_bytes": weight.nbytes, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    del output
    return metrics


def benchmark_case(case, format_name, bridge, addon, device, warmup, repeats):
    m, k, n = case.m, case.k, case.n
    raw, source, packed = packed_fixture(bridge, format_name, n, k)
    dense = bf16_weight(raw, source)
    generator = torch.Generator(device=device).manual_seed(42)
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16, generator=generator)
    route_key, route, gguf_linear = baseline_operation(addon, source, x, n, k)
    functions = {
        "fusionrt": lambda weight: bridge.quantized_linear(x, weight, None, n, format_name),
        route_key: gguf_linear,
        "pytorch": lambda weight: F.linear(x, weight),
    }
    weights = {"fusionrt": packed, route_key: raw, "pytorch": dense}
    raw_gpu = raw.to(device)
    operations = {name: partial(function, raw_gpu if weights[name] is raw else weights[name].to(device))
                  for name, function in functions.items()}
    # The real add-on logs every NumPy fallback invocation. Label that route
    # in the result and keep its progress messages out of the timing table.
    quiet = redirect_stdout(io.StringIO()) if "NumPy fallback" in route else nullcontext()
    with quiet:
        comparisons = check_outputs(operations)
        metrics = measure(operations, device, warmup, repeats, 2 * m * k * n)
        del operations, raw_gpu
        for name, function in functions.items():
            metrics[name].update(measure_memory(function, weights[name], device))
    return {
        "case": case.name, "model": case.model, "m": m, "k": k, "n": n,
        "fusionrt_format": format_name, "gguf_format": source, "baseline": route,
        "baseline_route": route_key,
        "speedup_vs_gguf": metrics[route_key]["median_ms"] / metrics["fusionrt"]["median_ms"],
        "accuracy_vs_pytorch": comparisons, "metrics": metrics,
    }


def print_summary(rows):
    print("| Case | M × K × N | FusionRT / GGUF format | Route | Median ms | Effective TFLOP/s | Weight MiB | Peak allocated MiB | Peak reserved MiB | Speedup |")
    print("|---|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        shape = f"{row['m']} × {row['k']} × {row['n']}"
        pair = f"{row['fusionrt_format']} / {row['gguf_format']}"
        routes = {"fusionrt": "FusionRT packed", row["baseline_route"]: row["baseline"],
                  "pytorch": "PyTorch BF16 (resident dense)"}
        for name, metrics in row["metrics"].items():
            speedup = f"{row['speedup_vs_gguf']:.2f}×" if name == "fusionrt" else ""
            print(f"| {row['case']} | {shape} | {pair} | {routes[name]} | "
                  f"{metrics['median_ms']:.3f} | {metrics['effective_tflops']:.2f} | "
                  f"{metrics['weight_bytes'] / MIB:.2f} | {metrics['peak_allocated_bytes'] / MIB:.2f} | "
                  f"{metrics['peak_reserved_bytes'] / MIB:.2f} | {speedup} |")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=[case.name for case in CASES], help="repeat to select cases")
    parser.add_argument("--format", action="append", choices=FORMATS, help="repeat to select FusionRT formats")
    parser.add_argument("--warmup", type=positive_int, default=3)
    parser.add_argument("--repeats", type=positive_int, default=9)
    parser.add_argument("--require-comfyui-gguf", action="store_true", help="require the installed add-on")
    parser.add_argument("--json", type=Path, help="also write machine-readable results")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("a CUDA device with native BF16 support is required")
    root = add_comfyui_root()
    from fusionrt_comfy import ops_bridge

    device = torch.device("cuda", torch.cuda.current_device())
    if not ops_bridge.is_cuda_device_supported(device):
        parser.error(ops_bridge.cuda_device_unsupported_reason(device))
    try:
        addon = load_baseline(root or Path(), args.require_comfyui_gguf)
    except FileNotFoundError:
        parser.error("ComfyUI-GGUF dequant.py was not found. Check the ComfyUI checkout and the add-on installation.")
    cases = [case for case in CASES if case.name in args.case] if args.case else CASES[1:]
    rows, skipped = [], []
    torch.cuda.init()
    with torch.inference_mode():
        for case in cases:
            for format_name in args.format or FORMATS:
                try:
                    row = benchmark_case(case, format_name, ops_bridge, addon, device, args.warmup, args.repeats)
                except torch.cuda.OutOfMemoryError:
                    skipped.append({"case": case.name, "format": format_name, "reason": "CUDA out of memory"})
                else:
                    rows.append(row)
                torch.cuda.empty_cache()
    print_summary(rows)
    for item in skipped:
        print(f"Skipped {item['case']} {item['format']}: {item['reason']}", file=sys.stderr)
    if args.json:
        report = {"device": torch.cuda.get_device_name(device), "torch": torch.__version__,
                  "fusionrt_build_fingerprint": ops_bridge.fusionrt_build_fingerprint(),
                  "memory": "PyTorch CUDA process peaks measured with one route's weights resident at a time.",
                  "warmup": args.warmup, "repeats": args.repeats, "results": rows, "skipped": skipped}
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
