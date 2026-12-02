"""Compare real Qwen-Image-2.1 inference through ComfyUI's installed nodes.

Run with ComfyUI's Python, installed ComfyUI-GGUF and a built FusionRT extension.
Use --fusionrt-plugin-dir to select a checkout outside the host installation.
Model paths are absolute or relative to --comfyui-dir. Use an output directory
outside any Git checkout.
"""

import argparse
import asyncio
import gc
import importlib
import json
import logging
import math
import statistics
import sys
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path
from unittest.mock import patch


FUSION_NODES = (
    "FusionRTGGUFLoader", "FusionRTGGUFCLIPLoader", "FusionRTApplyOps",
    "FusionRTLoRABypass", "FusionRTApplySolVAE",
)
PACKS = ("ComfyUI-GGUF", "ComfyUI-FusionRT")
LORA_TARGETS = ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.img_mlp.gate_up")
GIB = 1024**3
GATES = {
    "max_latent_rel_l2": 0.06, "max_image_mae": 0.012, "min_image_psnr_db": 32.0,
    "min_packed_call_coverage": 0.95, "max_sampling_fallback_calls": 0,
    "max_dense_fallback_weights": 5, "max_dense_fallback_bytes": 256 * 1024**2,
}
TIMING_GATES = {
    "cold_load_ratio": "cold_load_s",
    "load_to_sample_ratio": "load_to_sample_s",
    "sampling_ratio": "sampling_s",
    "warm_step_ratio": "warm_step_s",
}


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comfyui-dir", "gguf", "text-encoder", "vae", "out-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fusionrt-plugin-dir", type=Path, help="load an alternate built plugin checkout in this process")
    parser.add_argument("--vram-mode", choices=("legacy", "dynamic"), default="legacy",
                        help="dynamic uses the legacy FusionRT direct loader as the AIMDO quality reference")
    parser.add_argument("--attention-mode", choices=("auto", "default", "fusionrt", "fusionrt_lowprec", "fusionrt_fp8_pv"), default="auto",
                        help="attention mode for FusionRT routes (default uses the host attention)")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg", type=float, default=4.0)
    parser.add_argument("--prompt", default=(
        "A white lighthouse with a red roof on a rocky island at dawn, waves breaking on dark rocks, "
        "soft pink clouds and a pale blue sea, wide shot, natural landscape photography."
    ))
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--include-prompts", action="store_true", help="include prompts in the shared timings JSON")
    parser.add_argument("--repeats", type=int, default=1, help="rotated timing rounds, one round reports a smoke test")
    parser.add_argument("--q6-a", action="store_true", help="run the Q6_A diagnostic even if raw Q6_K is faster")
    parser.add_argument("--reserve-vram", type=float, metavar="GIB",
                        help="override ComfyUI's VRAM reserve after prompt encoding to exercise CPU offloading")
    for name in TIMING_GATES:
        parser.add_argument(f"--max-{name.replace('_', '-')}", type=float, help="maximum median ratio to the baseline")
    parser.add_argument("--max-peak-reserved-gib", type=float, help="maximum peak PyTorch reservation per sample")
    parser.add_argument("--max-wddm-budget-ratio", type=float, help="maximum sampled WDDM local usage / budget")
    args = parser.parse_args(argv)
    args.comfyui_dir = args.comfyui_dir.resolve()
    args.out_dir = args.out_dir.resolve()
    if not (args.comfyui_dir / "nodes.py").is_file():
        parser.error("--comfyui-dir must point to the ComfyUI checkout")
    if args.fusionrt_plugin_dir is not None:
        args.fusionrt_plugin_dir = args.fusionrt_plugin_dir.resolve()
        if not (args.fusionrt_plugin_dir / "__init__.py").is_file():
            parser.error("--fusionrt-plugin-dir must point to a built ComfyUI-FusionRT checkout")
    if any((parent / ".git").exists() for parent in (args.out_dir, *args.out_dir.parents)):
        parser.error("--out-dir must be outside Git checkouts")
    if args.steps < 2 or args.resolution < 32 or args.resolution % 32:
        parser.error("use at least two steps and a positive resolution divisible by 32")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not math.isfinite(args.cfg):
        parser.error("--cfg must be finite")
    if args.reserve_vram is not None and (not math.isfinite(args.reserve_vram) or args.reserve_vram < 0):
        parser.error("--reserve-vram must be a finite, non-negative number of GiB")
    for name in (*TIMING_GATES, "peak_reserved_gib", "wddm_budget_ratio"):
        value = getattr(args, f"max_{name}")
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--max-{name.replace('_', '-')} must be finite and positive")
    if args.max_wddm_budget_ratio is not None and sys.platform != "win32":
        parser.error("--max-wddm-budget-ratio requires Windows WDDM")
    for name in ("gguf", "text_encoder", "vae"):
        path = (args.comfyui_dir / getattr(args, name)).resolve()
        if not path.is_file():
            parser.error(f"checkpoint not found for --{name.replace('_', '-')}")
        setattr(args, name, path)
    return args


def load_nodes(root, out_dir, plugin_dir=None, dynamic=False, reserve_vram=None):
    sys.path.insert(0, str(root))
    user_dir = out_dir / "comfy-user"
    user_dir.mkdir(parents=True, exist_ok=True)
    whitelist = PACKS if plugin_dir is None else PACKS[:1]
    sys.argv = [sys.argv[0], "--enable-dynamic-vram" if dynamic else "--disable-dynamic-vram",
                "--disable-assets", "--disable-all-custom-nodes",
                "--output-directory", str(out_dir), "--user-directory", str(user_dir),
                "--whitelist-custom-nodes", *whitelist]
    from comfy import options

    options.enable_args_parsing()
    if dynamic:
        import comfy_aimdo.control as aimdo

        if not aimdo.init(simple_vram_headroom=None if reserve_vram is None else int(reserve_vram * GIB),
                          nvml_pressure=True):
            raise RuntimeError("ComfyUI AIMDO could not initialize")
    import nodes
    import server
    from app import governance
    from app.assets.manager import default_asset_manager
    if dynamic:
        from comfy import memory_management, model_management, model_patcher

        if not aimdo.init_devices([model_management.get_torch_device().index]):
            raise RuntimeError("ComfyUI AIMDO does not support the selected CUDA device")
        model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
        memory_management.aimdo_enabled = True

    governance.initialize()
    loop = asyncio.new_event_loop()
    try:
        server.PromptServer(loop, default_asset_manager())
        loop.run_until_complete(nodes.init_extra_nodes(init_api_nodes=False))
        if plugin_dir is not None:
            if not loop.run_until_complete(nodes.load_custom_node(str(plugin_dir), module_parent="custom_nodes")):
                raise RuntimeError("ComfyUI could not load the selected FusionRT plugin checkout")
    finally:
        loop.close()
    required = (*FUSION_NODES, "UnetLoaderGGUF", "TextEncodeQwenImage21")
    missing = set(required) - nodes.NODE_CLASS_MAPPINGS.keys()
    if missing:
        raise RuntimeError(f"ComfyUI's loader did not register: {', '.join(sorted(missing))}")
    fusionrt_pack = PACKS[1] if plugin_dir is None else nodes.get_module_name(str(plugin_dir))
    for names, pack in ((FUSION_NODES, fusionrt_pack), (("UnetLoaderGGUF",), PACKS[0])):
        for name in names:
            if nodes.NODE_CLASS_MAPPINGS[name].RELATIVE_PYTHON_MODULE != f"custom_nodes.{pack}":
                raise RuntimeError(f"Unexpected custom-node pack for {name}")
    return nodes


def model_filename(folder, path):
    import folder_paths

    # A caller can use checkpoint files outside the standard model directories.
    folder_paths.add_model_folder_path(folder, str(path.parent), is_default=True)
    return path.name


@contextmanager
def count_calls(bridge, gguf_ops):
    counts = {name: Counter() for name in ("packed_linear", "fusion_dequantize", "gguf_dequantize", "attention")}

    def counted(operation, count, format_name):
        def call(*args, **kwargs):
            result = operation(*args, **kwargs)
            name = format_name(*args, **kwargs)
            if name is not None and result is not None:
                counts[count][name] += 1
            return result
        return call

    def gguf_format(weight, *_args, **_kwargs):
        return weight.tensor_type.name if gguf_ops.is_quantized(weight) else None

    packed = counted(bridge.quantized_linear, "packed_linear", lambda x, w, b, n, fmt: fmt)
    dequantize = counted(bridge.dequantize_weight, "fusion_dequantize", lambda w, fmt, *args: fmt)
    gguf = counted(gguf_ops.dequantize_tensor, "gguf_dequantize", gguf_format)
    attention = counted(bridge.attention_noncausal, "attention",
                        lambda *args, **kwargs: "int8_qk" if kwargs.get("lowprec") else "native")
    with ExitStack() as stack:
        stack.enter_context(patch.object(bridge, "quantized_linear", packed))
        stack.enter_context(patch.object(bridge, "dequantize_weight", dequantize))
        stack.enter_context(patch.object(gguf_ops, "dequantize_tensor", gguf))
        stack.enter_context(patch.object(bridge, "attention_noncausal", attention))
        fp8_pv = getattr(bridge, "attention_noncausal_fp8_pv", None)
        if fp8_pv is not None:
            stack.enter_context(patch.object(
                bridge, "attention_noncausal_fp8_pv", counted(fp8_pv, "attention", lambda *args, **kwargs: "int8_qk_fp8_pv"),
            ))
        yield counts


def unload_models():
    from comfy import model_management as mm

    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache(force=True)


def sample(model, args, conditioning, noise, bridge, gguf_ops, steps):
    import torch
    import comfy.sample
    from comfy import model_management
    from wddm_telemetry import watch_wddm_budget

    positive, negative, latent = conditioning
    device = model.load_device
    stream = torch.cuda.current_stream(device)
    latent_image = comfy.sample.fix_empty_latent_channels(model, latent["samples"])
    completed = []
    host_load_models_s = 0.0
    load_models_gpu = model_management.load_models_gpu

    def time_load_models(*args, **kwargs):
        nonlocal host_load_models_s
        start = time.perf_counter()
        try:
            return load_models_gpu(*args, **kwargs)
        finally:
            host_load_models_s += time.perf_counter() - start

    def callback(step, *_):
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        completed.append(event)
        logging.info("Denoising iteration %d/%d submitted", step + 1, steps)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    device_index = torch.cuda.current_device() if device.index is None else device.index
    with (
        count_calls(bridge, gguf_ops) as counts, watch_wddm_budget(device_index) as wddm,
        patch.object(model_management, "load_models_gpu", time_load_models),
    ):
        start = time.perf_counter()
        started = torch.cuda.Event(enable_timing=True)
        started.record(stream)
        samples = comfy.sample.sample(
            model, noise, steps, args.cfg, "euler", "simple", positive, negative, latent_image,
            callback=callback, disable_pbar=True, seed=args.seed,
        )
        torch.cuda.synchronize(device)
        wall = time.perf_counter() - start
    peak_allocated = torch.cuda.max_memory_allocated(device) / GIB
    peak_reserved = torch.cuda.max_memory_reserved(device) / GIB
    intervals = [first.elapsed_time(last) / 1000 for first, last in zip(completed, completed[1:])]
    if len(completed) != steps or not torch.isfinite(samples).all():
        raise RuntimeError(f"Expected {steps} complete, finite Euler steps")
    metrics = {
        "sampling_s": wall,
        "host_load_models_s": host_load_models_s,
        "first_step_s": started.elapsed_time(completed[0]) / 1000,
        "warm_step_s": statistics.mean(intervals) if intervals else None,
        "warm_interval_s": intervals,
        "peak_allocated_gib": peak_allocated,
        "peak_reserved_gib": peak_reserved,
        "resident_model_gib": model.loaded_size() / GIB,
        "wddm": wddm,
        "dynamic_vram": model.is_dynamic(),
        "calls": counts,
        "fallback_dequantize_calls": sum(counts["fusion_dequantize"].values()) + sum(counts["gguf_dequantize"].values()),
    }
    return samples.cpu(), metrics


def relative_l2(actual, ref):
    import torch

    actual, ref = actual.float(), ref.float()
    return (torch.linalg.vector_norm(actual - ref) / torch.linalg.vector_norm(ref).clamp_min(1e-8)).item()


def parity(samples, pixels, reference):
    latent, image = reference
    error = pixels.float() - image.float()
    mse = error.square().mean().item()
    values = {
        "latent_rel_l2": relative_l2(samples, latent),
        "image_mae": error.abs().mean().item(),
        "image_psnr_db": -10 * math.log10(mse) if mse else "inf",
    }
    return {name: value if value == "inf" or math.isfinite(value) else None for name, value in values.items()}


def check_route(route, metrics, baseline, legacy_reference=None):
    packed_format = "Q6_A" if route == "direct_q6_a" else "Q6_K"
    actual = metrics["calls"]["packed_linear"].get(packed_format, 0)
    expected = baseline["calls"]["gguf_dequantize"].get("Q6_K", 0)
    coverage = actual / expected if expected else 0.0
    metrics["packed_call_coverage"] = {"format": packed_format, "calls": actual, "baseline_q6_k_calls": expected,
                                       "fraction": coverage}
    load = metrics.get("load_report", {})
    apply = metrics.get("apply_report", {})
    checks = {
        "packed_call_coverage": coverage >= GATES["min_packed_call_coverage"],
        "sampling_fallback_calls": metrics["fallback_dequantize_calls"] <= GATES["max_sampling_fallback_calls"],
        "dense_fallback_weights": load.get("dense_fallback", 0) <= GATES["max_dense_fallback_weights"],
        "dense_fallback_bytes": load.get("dense_fallback_bytes", 0) <= GATES["max_dense_fallback_bytes"],
        "apply_demotions": apply.get("demoted", 0) == 0,
    }
    if legacy_reference is None:
        quality = metrics["parity_vs_baseline"]
        latent, mae, psnr = (quality[key] for key in ("latent_rel_l2", "image_mae", "image_psnr_db"))
        checks.update(
            latent_rel_l2=latent is not None and math.isfinite(latent) and latent <= GATES["max_latent_rel_l2"],
            image_mae=mae is not None and math.isfinite(mae) and mae <= GATES["max_image_mae"],
            image_psnr_db=(psnr == "inf" and mae == 0) or (
                isinstance(psnr, (int, float)) and math.isfinite(psnr) and psnr >= GATES["min_image_psnr_db"]),
        )
    else:
        quality = metrics["parity_vs_legacy"]
        checks.update(
            legacy_latent_exact=quality["latent_exact"],
            legacy_image_exact=quality["image_exact"],
            legacy_reference_dispatch=(
                legacy_reference["fallback_dequantize_calls"] == 0
                and legacy_reference["calls"]["packed_linear"].get(packed_format, 0) > 0
            ),
        )
    return [name for name, passed in checks.items() if not passed]


def timing_summary(runs):
    summary = {}
    for route in runs[0]["routes"]:
        summary[route] = {}
        for key in (*TIMING_GATES.values(), "host_load_models_s", "first_step_s", "load_to_first_step_s"):
            samples = [run["routes"][route][key] for run in runs]
            iqr = None
            if len(samples) > 1:
                q1, _, q3 = statistics.quantiles(samples, n=4, method="inclusive")
                iqr = q3 - q1
            summary[route][key] = {"median": statistics.median(samples), "iqr": iqr}
    return summary


def performance_checks(runs, args):
    thresholds = {name: getattr(args, f"max_{name}") for name in TIMING_GATES}
    thresholds.update(peak_reserved_gib=args.max_peak_reserved_gib, wddm_budget_ratio=args.max_wddm_budget_ratio)
    summary, failures = {}, []
    for route in runs[0]["routes"]:
        if route == "baseline" or route.endswith("_legacy"):
            continue
        metrics = [run["routes"][route] for run in runs]
        results = {
            key: statistics.median(metric[field] / run["routes"]["baseline"][field]
                                   for run, metric in zip(runs, metrics))
            for key, field in TIMING_GATES.items()
        }
        results["peak_reserved_gib"] = max(metric["peak_reserved_gib"] for metric in metrics)
        budgets = [metric["wddm"].get("peak_budget_ratio") for metric in metrics]
        results["wddm_budget_ratio"] = max(budgets) if all(value is not None for value in budgets) else None
        summary[route] = results
        for key, limit in thresholds.items():
            value = results[key]
            if limit is not None and (value is None or value > limit):
                failures.append({"route": route, "gate": f"max_{key}", "actual": value, "threshold": limit})
    return summary, failures


def smoke_lora(model, node, args, conditioning, noise, bridge, gguf_ops, quant):
    import torch
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(args.seed)
    rank, alpha, strength = 4, 2.0, 0.75
    weights, targets = {}, {}
    for target in LORA_TARGETS:
        path = f"diffusion_model.{target}"
        module = model.model.get_submodule(path)
        if not quant.is_fusionrt_tensor(module.weight) or module.weight.params.storage_format != "Q6_K":
            raise RuntimeError(f"LoRA smoke test requires a packed Q6_K weight at {path}")
        a = torch.randn(rank, module.in_features, generator=generator) * 0.04
        b = torch.randn(module.out_features, rank, generator=generator) * 0.04
        weights.update({f"{path}.lora_down.weight": a, f"{path}.lora_up.weight": b,
                        f"{path}.alpha": torch.tensor(alpha)})
        targets[module.out_features] = (path, a, b)

    checks = {path: {"calls": 0, "tiles": 0, "max_abs_error": 0.0, "max_abs_update": 0.0}
              for path, _, _ in targets.values()}
    apply = quant.LoRABypassRecord.apply

    def verify(record, x, base):
        path, a, b = targets[base.shape[-1]]
        # Keep the pre-update values on the CPU. Only one verification tile
        # needs GPU scratch while checking the in-place path.
        before = base.detach().to("cpu", copy=True)
        actual = apply(record, x, base)
        a, b = a.to(x), b.to(x)
        scale = strength * alpha / rank
        eps = torch.finfo(base.dtype).eps
        check = checks[path]
        check["calls"] += 1
        for index in product(*(range(extent) for extent in base.shape[:-2])):
            for offset in range(0, base.shape[-2], 128):
                probe = (*index, slice(offset, offset + 128))
                original = before[probe].to(base.device)
                update = (((x[probe] @ a.T) @ b.T) * scale).to(base.dtype)
                expected = original + update
                observed = actual[probe]
                torch.testing.assert_close(observed, expected, rtol=2 * eps, atol=2 * eps * update.abs().max().item())
                check["tiles"] += 1
                check["max_abs_error"] = max(check["max_abs_error"], (observed - expected).abs().max().item())
                check["max_abs_update"] = max(check["max_abs_update"], (observed - original).abs().max().item())
        return actual

    plain, plain_metrics = sample(model, args, conditioning, noise, bridge, gguf_ops, 1)
    with tempfile.TemporaryDirectory(prefix="rank4-", dir=args.out_dir) as temp:
        path = Path(temp) / "qwen_image21_rank4.safetensors"
        save_file(weights, path)
        import folder_paths

        paths, extensions = folder_paths.folder_names_and_paths["loras"]
        with patch.dict(folder_paths.folder_names_and_paths, {"loras": ([temp, *paths], extensions)}):
            patched, _ = node.load_lora(model, path.name, strength)
        with patch.object(quant.LoRABypassRecord, "apply", verify):
            changed, patched_metrics = sample(patched, args, conditioning, noise, bridge, gguf_ops, 1)
            repeat, repeat_metrics = sample(patched, args, conditioning, noise, bridge, gguf_ops, 1)

    torch.testing.assert_close(changed, repeat, rtol=0, atol=0)
    shift = relative_l2(changed, plain)
    if not shift or not all(check["tiles"] > 0 and check["max_abs_update"] > 0 for check in checks.values()):
        raise RuntimeError("The synthetic LoRA did not change the output at every target")
    for metrics in (plain_metrics, patched_metrics, repeat_metrics):
        if metrics["fallback_dequantize_calls"] or not metrics["calls"]["packed_linear"]["Q6_K"]:
            raise RuntimeError(f"Unexpected packed-weight execution in LoRA test: {metrics['calls']}")
    return {
        "rank": rank, "alpha": alpha, "strength": strength, "targets": checks,
        "one_step_latent_rel_l2": shift, "repeat_max_abs_error": (changed - repeat).abs().max().item(),
        "unpatched": plain_metrics, "patched": patched_metrics, "repeat": repeat_metrics,
    }


def main(argv=None):
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    file_log = logging.FileHandler(args.out_dir / "benchmark.log", mode="w", encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(), file_log,
    ])
    logging.info("Qwen-Image-2.1 %s (%d round%s)", "smoke test" if args.repeats == 1 else "benchmark",
                 args.repeats, "" if args.repeats == 1 else "s")
    dynamic = args.vram_mode == "dynamic"
    nodes = load_nodes(args.comfyui_dir, args.out_dir, args.fusionrt_plugin_dir, dynamic, args.reserve_vram)
    import torch
    from PIL import Image
    from comfy import model_management as mm, sample as comfy_sample
    from comfyui_version import __version__ as comfy_version

    cls = nodes.NODE_CLASS_MAPPINGS
    fusion_nodes = importlib.import_module(cls["FusionRTGGUFLoader"].__module__)
    package = fusion_nodes.__package__
    bridge = importlib.import_module(f"{package}.ops_bridge")
    loader = importlib.import_module(f"{package}.loader")
    quant = importlib.import_module(f"{package}.quant")
    gguf_ops = importlib.import_module(cls["UnetLoaderGGUF"].__module__.rsplit(".", 1)[0] + ".ops")
    if not bridge.is_cuda_device_supported():
        raise RuntimeError(bridge.cuda_device_unsupported_reason())

    gguf_name = model_filename("diffusion_models", args.gguf)
    model_filename("fusionrt_unet_gguf", args.gguf)
    clip_name = model_filename("text_encoders", args.text_encoder)
    vae_name = model_filename("vae", args.vae)
    report = {
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "comfyui": comfy_version,
        "fusionrt_build_fingerprint": bridge.fusionrt_build_fingerprint(),
        "fusionrt_build_manifest": getattr(bridge, "fusionrt_build_manifest", lambda: None)(),
        "comfy_kitchen": version("comfy-kitchen"), "comfy_aimdo": version("comfy-aimdo"),
        "nodes": {name: cls[name].RELATIVE_PYTHON_MODULE for name in (*FUSION_NODES, "UnetLoaderGGUF", "TextEncodeQwenImage21")},
        "inputs": {key: getattr(args, key) for key in ("resolution", "steps", "seed", "cfg", "q6_a", "reserve_vram")},
        "mode": "smoke" if args.repeats == 1 else "benchmark",
        "repeats": args.repeats,
        "settings": {"sampler": "euler", "scheduler": "simple", "vram_mode": args.vram_mode,
                     "fusionrt_attention_mode": args.attention_mode},
        "timing": "Cold is fresh node load including Apply setup (OS file cache is not flushed). "
                  "Load-to-sample adds sampling wall time so eager and lazy loaders cover the same stages. "
                  "Sampling wall includes model staging. Warm is mean CUDA event interval after the first Euler callback.",
        "gates": GATES, "gate_failures": [], "runs": [], "status": "running",
        "dynamic_quality": "exact parity with the matching FusionRT legacy route" if dynamic else None,
        "performance_limits": {name: value for name, value in vars(args).items()
                               if name.startswith("max_") and value is not None},
    }
    if args.include_prompts:
        report["inputs"].update(prompt=args.prompt, negative_prompt=args.negative_prompt)

    def save_report():
        (args.out_dir / "timings.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def load_route(route):
        if route in ("direct", "direct_q6_a"):
            model, = cls["FusionRTGGUFLoader"]().load_unet(
                gguf_name, repack_q6_a=(route == "direct_q6_a"), attention_mode=args.attention_mode,
            )
        elif route in ("direct_legacy", "direct_q6_a_legacy"):
            model, _ = loader.load_gguf_diffusion_model(
                str(args.gguf), allow_q6_a=(route == "direct_q6_a_legacy"),
                attention_mode=args.attention_mode, disable_dynamic=True,
            )
        else:
            model, = cls["UnetLoaderGGUF"]().load_unet(gguf_name)
            if route == "apply":
                model, = cls["FusionRTApplyOps"]().apply_ops(model, strict=True, attention_mode=args.attention_mode)
        if type(model.model).__name__ != "QwenImage21":
            raise RuntimeError(f"{route} did not load QwenImage21")
        expected_dynamic = dynamic and not route.endswith("_legacy")
        if route.startswith("direct") and model.is_dynamic() != expected_dynamic:
            raise RuntimeError(f"{route} returned dynamic_vram={model.is_dynamic()}, expected {expected_dynamic}")
        return model

    def run_route(route, repeat):
        logging.info("Round %d, running %s", repeat, route)
        captured = {}

        def load_direct(*args, **kwargs):
            model, summary = direct_load(*args, **kwargs)
            captured["load_report"] = asdict(summary)
            return model, summary

        def apply_ops(*args, **kwargs):
            model, summary = apply_load(*args, **kwargs)
            captured["apply_report"] = summary
            return model, summary

        direct_load, apply_load = loader.load_gguf_diffusion_model, fusion_nodes.apply_fusionrt_ops
        start = time.perf_counter()
        with patch.object(loader, "load_gguf_diffusion_model", load_direct), \
             patch.object(fusion_nodes, "apply_fusionrt_ops", apply_ops):
            model = load_route(route)
            torch.cuda.synchronize(model.load_device)
        cold = time.perf_counter() - start
        latent, metrics = sample(model, args, conditioning, noise, bridge, gguf_ops, args.steps)
        metrics.update(
            captured, cold_load_s=cold, load_to_sample_s=cold + metrics["sampling_s"],
            load_to_first_step_s=cold + metrics["first_step_s"],
        )
        unload_models()
        pixels = nodes.VAEDecode().decode(vae, {"samples": latent})[0][0].float().cpu()
        if pixels.shape not in ((args.resolution, args.resolution, 3), (args.resolution, args.resolution, 4)):
            raise RuntimeError(f"Unexpected decoded image shape: {pixels.shape}")
        if not torch.isfinite(pixels).all():
            raise RuntimeError(f"Nonfinite decoded image values in {route}")
        unload_models()
        pixels = pixels.clamp(0, 1)
        filename = f"{route}.png" if args.repeats == 1 else f"round-{repeat:02d}-{route}.png"
        Image.fromarray(pixels.mul(255).round().to(torch.uint8).numpy()).save(args.out_dir / filename)
        metrics.update(image=filename, image_channels=pixels.shape[-1])
        logging.info("%s: load %.3fs, sample %.3fs, warm %.3fs/it, calls %s", route, cold,
                     metrics["sampling_s"], metrics["warm_step_s"], metrics["calls"])
        return (latent, pixels), metrics

    stage = "conditioning"
    try:
        with torch.inference_mode():
            start = time.perf_counter()
            clip, = nodes.CLIPLoader().load_clip(clip_name, "qwen_image")
            conditioning = cls["TextEncodeQwenImage21"].execute(
                clip, args.prompt, args.negative_prompt, resolution=args.resolution,
            ).result
            torch.cuda.synchronize()
            report["encode_s_including_load"] = time.perf_counter() - start
            del clip
            unload_models()
            if not dynamic:
                mm.vram_state = mm.VRAMState.LOW_VRAM
                if args.reserve_vram is not None:
                    mm.EXTRA_RESERVED_VRAM = int(args.reserve_vram * GIB)
            logging.info("Sampling in %s with a %.3f GiB VRAM reserve", mm.vram_state.name,
                         mm.extra_reserved_memory() / GIB)
            report["settings"]["reserve_vram_gib"] = mm.extra_reserved_memory() / GIB
            noise = comfy_sample.prepare_noise(conditioning[2]["samples"], args.seed)
            vae, = nodes.VAELoader().load_vae(vae_name)
            stage = "sampling"
            routes = ["baseline", "direct", "direct_legacy" if dynamic else "apply"]
            q6_routes = ["direct_q6_a", "direct_q6_a_legacy"] if dynamic else ["direct_q6_a"]
            if args.q6_a:
                routes.extend(q6_routes)
            for repeat in range(1, args.repeats + 1):
                rotation = (repeat - 1) % len(routes)
                order = routes[rotation:] + routes[:rotation]
                run = {"round": repeat, "route_order": order, "routes": {}}
                report["runs"].append(run)
                outputs = {}
                for route in order:
                    outputs[route], run["routes"][route] = run_route(route, repeat)
                baseline = run["routes"]["baseline"]
                if repeat == 1 and not args.q6_a and any(
                    metrics["warm_step_s"] > baseline["warm_step_s"]
                    for name, metrics in run["routes"].items() if name != "baseline" and not name.endswith("_legacy")
                ):
                    routes.extend(q6_routes)
                    order.extend(q6_routes)
                    for route in q6_routes:
                        outputs[route], run["routes"][route] = run_route(route, repeat)
                for route, metrics in run["routes"].items():
                    metrics["parity_vs_baseline"] = parity(*outputs[route], outputs["baseline"])
                    if route == "baseline" or route.endswith("_legacy"):
                        continue
                    reference = f"{route}_legacy" if dynamic else "baseline"
                    metrics["quality_reference"] = reference
                    if dynamic:
                        metrics["parity_vs_legacy"] = parity(*outputs[route], outputs[reference])
                        latent, image = outputs[route]
                        reference_latent, reference_image = outputs[reference]
                        metrics["parity_vs_legacy"].update(
                            latent_exact=torch.equal(latent, reference_latent),
                            image_exact=torch.equal(image, reference_image),
                        )
                    for gate in check_route(route, metrics, baseline, run["routes"][reference] if dynamic else None):
                        report["gate_failures"].append({"round": repeat, "route": route, "gate": gate})
                save_report()
            report["summary"] = timing_summary(report["runs"])
            report["performance"], failures = performance_checks(report["runs"], args)
            report["gate_failures"].extend(failures)
            for route, metrics in report["summary"].items():
                for name, metric in metrics.items():
                    iqr = "n/a (smoke)" if metric["iqr"] is None else f"{metric['iqr']:.3f} s"
                    logging.info("%s %s median %.3f s, IQR %s", route, name, metric["median"], iqr)
            if report["gate_failures"]:
                stage = "gates"
                raise RuntimeError(f"{len(report['gate_failures'])} Qwen-Image-2.1 gates failed. See timings.json.")
            stage = "lora"
            model = load_route("direct")
            report["lora"] = smoke_lora(model, cls["FusionRTLoRABypass"](), args, conditioning, noise,
                                        bridge, gguf_ops, quant)
            report["status"] = "passed"
            save_report()
    except Exception:
        report["status"] = "failed"
        report["failure_stage"] = stage
        save_report()
        logging.error("Benchmark failed during %s", stage)
        raise
    finally:
        unload_models()


if __name__ == "__main__":
    main()
