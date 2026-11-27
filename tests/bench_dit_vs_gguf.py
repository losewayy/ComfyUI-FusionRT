"""Benchmark synthetic BF16 DiT projections without loading model checkpoints.

Run with --case smoke --format Q6_K for a quick check. COMFYUI_DIR and
COMFYUI_GGUF_DIR select the installed ComfyUI and ComfyUI-GGUF source trees.
"""

import argparse
import io
import json
import statistics
import sys
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import gguf
import torch
from torch.nn import functional as F

if __package__:
    from .test_comfy_lifecycle import import_comfyui_gguf
    from .test_numerics import REPACKS, add_comfyui_root, gguf_weight_fp32, packed_fixture, rel_l2_and_cos
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from test_comfy_lifecycle import import_comfyui_gguf
    from test_numerics import REPACKS, add_comfyui_root, gguf_weight_fp32, packed_fixture, rel_l2_and_cos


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


def baseline_operation(addon, source, raw_gpu, x, n, k):
    qtype = gguf.GGMLQuantizationType[source]
    if addon is None:
        def numpy_baseline():
            return F.linear(x, gguf_weight_fp32(raw_gpu.cpu(), source).to(device=x.device, dtype=x.dtype))

        return "GGUF NumPy decode + cuBLAS", numpy_baseline

    # These are the inputs read by ComfyUI-GGUF's real dequantize_tensor.
    weight = SimpleNamespace(data=raw_gpu, shape=raw_gpu.shape, tensor_type=qtype,
                             tensor_shape=(n, k), cpu=raw_gpu.cpu, device=raw_gpu.device)
    route = "ComfyUI-GGUF CUDA decode + cuBLAS" if qtype in addon.dequantize_functions else (
        "ComfyUI-GGUF NumPy fallback + cuBLAS"
    )

    def comfyui_gguf():
        return F.linear(x, addon.dequantize_tensor(weight, dtype=torch.bfloat16))

    return route, comfyui_gguf


def resident_bf16_weight(raw, source, device):
    # Decode in row chunks so host-side unpacking temporaries stay bounded.
    rows = (gguf_weight_fp32(chunk, source).to(torch.bfloat16) for chunk in raw.split(256))
    return torch.cat(list(rows)).to(device)


def check_outputs(operations):
    dense_output = operations["pytorch"]()
    output_shape = dense_output.shape
    reference = dense_output[:32].clone()
    del dense_output
    if not torch.isfinite(reference).all().item():
        raise RuntimeError("PyTorch BF16 reference produced nonfinite output")
    comparisons = {}
    for name in ("fusionrt", "gguf"):
        output = operations[name]()
        if output.dtype != reference.dtype or output.device != reference.device or output.shape != output_shape:
            raise RuntimeError(f"{name} returned unexpected output metadata")
        if not torch.isfinite(output).all().item():
            raise RuntimeError(f"{name} produced nonfinite output")
        error, cosine = rel_l2_and_cos(output[:32], reference)
        if error >= 0.025 or cosine <= 0.995:
            raise RuntimeError(f"{name} differs from BF16 reference (rel_l2={error:.6g}, cosine={cosine:.6g})")
        comparisons[name] = {"rel_l2": error, "cosine": cosine}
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
    for name, operation in operations.items():
        # Use a fresh cache for each high-water measurement. Timing above uses
        # the warmed allocator. All persistent inputs are outside these deltas.
        torch.cuda.empty_cache()
        baseline_allocated = torch.cuda.memory_allocated(device)
        baseline_reserved = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
        output = operation()
        torch.cuda.synchronize(device)
        ms = statistics.median(timings[name])
        metrics[name] = {
            "median_ms": ms,
            "effective_tflops": flops / (ms * 1e9),
            "peak_allocated_delta_bytes": torch.cuda.max_memory_allocated(device) - baseline_allocated,
            "peak_reserved_delta_bytes": torch.cuda.max_memory_reserved(device) - baseline_reserved,
        }
        del output
    return metrics


def benchmark_case(case, format_name, bridge, addon, device, warmup, repeats):
    m, k, n = case.m, case.k, case.n
    raw, source, packed = packed_fixture(bridge, format_name, n, k)
    raw_gpu = raw.to(device)
    packed_gpu = raw_gpu if packed is raw else packed.to(device)
    dense = resident_bf16_weight(raw, source, device)
    generator = torch.Generator(device=device).manual_seed(42)
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16, generator=generator)
    route, gguf_linear = baseline_operation(addon, source, raw_gpu, x, n, k)
    operations = {
        "fusionrt": lambda: bridge.quantized_linear(x, packed_gpu, None, n, format_name),
        "gguf": gguf_linear,
        "pytorch": lambda: F.linear(x, dense),
    }
    # The real add-on logs every NumPy fallback invocation. Label that route
    # in the result and keep its progress messages out of the timing table.
    quiet = redirect_stdout(io.StringIO()) if "NumPy fallback" in route else nullcontext()
    with quiet:
        comparisons = check_outputs(operations)
        metrics = measure(operations, device, warmup, repeats, 2 * m * k * n)
    return {
        "case": case.name, "model": case.model, "m": m, "k": k, "n": n,
        "fusionrt_format": format_name, "gguf_format": source, "baseline": route,
        "dense_bf16_weight_bytes": 2 * n * k,
        "speedup_vs_gguf": metrics["gguf"]["median_ms"] / metrics["fusionrt"]["median_ms"],
        "accuracy_vs_pytorch": comparisons, "metrics": metrics,
    }


def print_summary(rows):
    print("| Case | M × K × N | FusionRT / GGUF format | Route | Median ms | Effective TFLOP/s | Peak allocated Δ MiB | Peak reserved Δ MiB | Speedup |")
    print("|---|---:|---|---|---:|---:|---:|---:|---:|")
    for row in rows:
        shape = f"{row['m']} × {row['k']} × {row['n']}"
        pair = f"{row['fusionrt_format']} / {row['gguf_format']}"
        routes = {"fusionrt": "FusionRT packed", "gguf": row["baseline"], "pytorch": "PyTorch BF16 (resident dense)"}
        for name, metrics in row["metrics"].items():
            speedup = f"{row['speedup_vs_gguf']:.2f}×" if name == "fusionrt" else ""
            print(f"| {row['case']} | {shape} | {pair} | {routes[name]} | "
                  f"{metrics['median_ms']:.3f} | {metrics['effective_tflops']:.2f} | "
                  f"{metrics['peak_allocated_delta_bytes'] / MIB:.2f} | "
                  f"{metrics['peak_reserved_delta_bytes'] / MIB:.2f} | {speedup} |")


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

    if not ops_bridge.is_available():
        parser.error("the FusionRT CUDA extension is unavailable")
    try:
        addon = load_baseline(root or Path(), args.require_comfyui_gguf)
    except FileNotFoundError as exc:
        parser.error(f"ComfyUI-GGUF dequant.py not found at {exc}")
    device = torch.device("cuda", torch.cuda.current_device())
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
                  "warmup": args.warmup, "repeats": args.repeats, "results": rows, "skipped": skipped}
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
