"""Compare real Qwen-Image-2.1 inference through ComfyUI's installed nodes.

Run with ComfyUI's Python and a built FusionRT extension. Both custom-node
packs must be installed in ComfyUI/custom_nodes. Model paths are absolute or
relative to --comfyui-dir. Use an output directory outside any Git checkout.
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
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch


FUSION_NODES = (
    "FusionRTGGUFLoader", "FusionRTGGUFCLIPLoader", "FusionRTApplyOps",
    "FusionRTLoRABypass", "FusionRTApplySolVAE",
)
PACKS = ("ComfyUI-GGUF", "ComfyUI-FusionRT")
LORA_TARGETS = ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.img_mlp.gate_up")
GIB = 1024**3


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comfyui-dir", "gguf", "text-encoder", "vae", "out-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg", type=float, default=4.0)
    parser.add_argument("--prompt", default=(
        "A white lighthouse with a red roof on a rocky island at dawn, waves breaking on dark rocks, "
        "soft pink clouds and a pale blue sea, wide shot, natural landscape photography."
    ))
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--q6-a", action="store_true", help="run the Q6_A diagnostic even if raw Q6_K is faster")
    parser.add_argument("--reserve-vram", type=float, metavar="GIB",
                        help="override ComfyUI's VRAM reserve after prompt encoding to exercise CPU offloading")
    args = parser.parse_args(argv)
    args.comfyui_dir = args.comfyui_dir.resolve()
    args.out_dir = args.out_dir.resolve()
    if not (args.comfyui_dir / "nodes.py").is_file():
        parser.error("--comfyui-dir must point to the ComfyUI checkout")
    if any((parent / ".git").exists() for parent in (args.out_dir, *args.out_dir.parents)):
        parser.error("--out-dir must be outside Git checkouts")
    if args.steps < 2 or args.resolution < 32 or args.resolution % 32:
        parser.error("use at least two steps and a positive resolution divisible by 32")
    if args.reserve_vram is not None and (not math.isfinite(args.reserve_vram) or args.reserve_vram < 0):
        parser.error("--reserve-vram must be a finite, non-negative number of GiB")
    for name in ("gguf", "text_encoder", "vae"):
        path = (args.comfyui_dir / getattr(args, name)).resolve()
        if not path.is_file():
            parser.error(f"checkpoint not found: {path}")
        setattr(args, name, path)
    return args


def load_nodes(root, out_dir):
    sys.path.insert(0, str(root))
    # Keep the normal CLIP device for encoding. Sampling uses the legacy LowVRAM patcher.
    sys.argv = [sys.argv[0], "--disable-dynamic-vram", "--disable-assets", "--disable-all-custom-nodes",
                "--output-directory", str(out_dir), "--whitelist-custom-nodes", *PACKS]
    from comfy import options

    options.enable_args_parsing()
    import nodes
    import server
    from app import governance
    from app.assets.manager import default_asset_manager

    governance.initialize()
    loop = asyncio.new_event_loop()
    try:
        server.PromptServer(loop, default_asset_manager())
        loop.run_until_complete(nodes.init_extra_nodes(init_api_nodes=False))
    finally:
        loop.close()
    required = (*FUSION_NODES, "UnetLoaderGGUF", "TextEncodeQwenImage21")
    missing = set(required) - nodes.NODE_CLASS_MAPPINGS.keys()
    if missing:
        raise RuntimeError(f"ComfyUI's loader did not register: {', '.join(sorted(missing))}")
    for names, pack in ((FUSION_NODES, PACKS[1]), (("UnetLoaderGGUF",), PACKS[0])):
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
    counts = {name: Counter() for name in ("packed_linear", "fusion_dequantize", "gguf_dequantize")}

    def counted(operation, count, format_name):
        def call(*args, **kwargs):
            result = operation(*args, **kwargs)
            name = format_name(*args, **kwargs)
            if name is not None:
                counts[count][name] += 1
            return result
        return call

    def gguf_format(weight, *_args, **_kwargs):
        return weight.tensor_type.name if gguf_ops.is_quantized(weight) else None

    packed = counted(bridge.quantized_linear, "packed_linear", lambda x, w, b, n, fmt: fmt)
    dequantize = counted(bridge.dequantize_weight, "fusion_dequantize", lambda w, fmt, *args: fmt)
    gguf = counted(gguf_ops.dequantize_tensor, "gguf_dequantize", gguf_format)
    with patch.object(bridge, "quantized_linear", packed), \
         patch.object(bridge, "dequantize_weight", dequantize), \
         patch.object(gguf_ops, "dequantize_tensor", gguf):
        yield counts


def unload_models():
    from comfy import model_management as mm

    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache(force=True)


def sample(model, args, conditioning, noise, bridge, gguf_ops, steps):
    import torch
    import comfy.sample

    positive, negative, latent = conditioning
    device = model.load_device
    latent_image = comfy.sample.fix_empty_latent_channels(model, latent["samples"])
    completed = []

    def callback(step, *_):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        completed.append(event)
        logging.info("Denoising iteration %d/%d submitted", step + 1, steps)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with count_calls(bridge, gguf_ops) as counts:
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
        "warm_step_s": statistics.mean(intervals) if intervals else None,
        "warm_interval_s": intervals,
        "peak_allocated_gib": peak_allocated,
        "peak_reserved_gib": peak_reserved,
        "resident_model_gib": model.loaded_size() / GIB,
        "calls": counts,
        "fallback_dequantize_calls": sum(counts["fusion_dequantize"].values()) + sum(counts["gguf_dequantize"].values()),
    }
    return samples.cpu(), metrics


def relative_l2(actual, ref):
    import torch

    actual, ref = actual.float(), ref.float()
    return (torch.linalg.vector_norm(actual - ref) / torch.linalg.vector_norm(ref)).item()


def parity(samples, pixels, reference):
    latent, image = reference
    error = pixels.float() - image.float()
    mse = error.square().mean().item()
    return {
        "latent_rel_l2": relative_l2(samples, latent),
        "image_mae": error.abs().mean().item(),
        "image_psnr_db": -10 * math.log10(mse) if mse else "inf",
    }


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

    checks = {path: {"calls": 0, "max_abs_error": 0.0, "max_abs_update": 0.0} for path, _, _ in targets.values()}
    apply = quant.LoRABypassRecord.apply

    def verify(record, x, base):
        path, a, b = targets[base.shape[-1]]
        # Recompute from the saved fixture, independently of the adapter's loaded factors and scale.
        delta = (x @ a.to(x).T) @ b.to(x).T
        expected = base + (delta * (strength * alpha / rank)).to(base.dtype)
        actual = apply(record, x, base)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        check = checks[path]
        check["calls"] += 1
        check["max_abs_error"] = max(check["max_abs_error"], (actual - expected).abs().max().item())
        check["max_abs_update"] = max(check["max_abs_update"], (actual - base).abs().max().item())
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
    if not shift or not all(check["max_abs_update"] > 0 for check in checks.values()):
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(args.out_dir / "benchmark.log", mode="w", encoding="utf-8"),
    ])
    nodes = load_nodes(args.comfyui_dir, args.out_dir)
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
    if not torch.cuda.is_available() or not bridge.is_available():
        raise RuntimeError(f"CUDA and a working FusionRT extension are required: {bridge.load_error()}")

    gguf_name = model_filename("diffusion_models", args.gguf)
    model_filename("fusionrt_unet_gguf", args.gguf)
    clip_name = model_filename("text_encoders", args.text_encoder)
    vae_name = model_filename("vae", args.vae)
    report = {
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "comfyui": comfy_version,
        "comfy_kitchen": version("comfy-kitchen"), "comfy_aimdo": version("comfy-aimdo"),
        "nodes": {name: cls[name].RELATIVE_PYTHON_MODULE for name in (*FUSION_NODES, "UnetLoaderGGUF", "TextEncodeQwenImage21")},
        "inputs": {key: value.name if isinstance(value, Path) else value for key, value in vars(args).items()
                   if key not in ("comfyui_dir", "out_dir")},
        "settings": {"sampler": "euler", "scheduler": "simple", "vram": "LOW_VRAM", "dynamic_vram": False},
        "timing": "Cold is fresh node load including Apply setup (OS file cache is not flushed). "
                  "Sampling wall includes model staging. Warm is mean CUDA event interval after the first Euler callback.",
        "routes": {},
    }

    def save_report():
        (args.out_dir / "timings.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def load_route(route):
        if route == "direct_q6_a":
            model, _ = loader.load_gguf_diffusion_model(str(args.gguf), allow_q6_a=True)
        elif route == "direct":
            model, = cls["FusionRTGGUFLoader"]().load_unet(gguf_name)
        else:
            model, = cls["UnetLoaderGGUF"]().load_unet(gguf_name)
            if route == "apply":
                model, = cls["FusionRTApplyOps"]().apply_ops(model, strict=True)
        if model.is_dynamic() or type(model.model).__name__ != "QwenImage21":
            raise RuntimeError(f"{route} did not load QwenImage21 with a legacy model patcher")
        return model

    def run_route(route, reference=None):
        logging.info("Running %s", route)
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
        packed_format = "Q6_A" if route == "direct_q6_a" else "Q6_K"
        if route != "baseline" and not metrics["calls"]["packed_linear"][packed_format]:
            raise RuntimeError(f"{route} made no {packed_format} packed linear calls")
        metrics.update(captured, cold_load_s=cold)
        unload_models()
        pixels = nodes.VAEDecode().decode(vae, {"samples": latent})[0][0].float().cpu()
        if pixels.shape not in ((args.resolution, args.resolution, 3), (args.resolution, args.resolution, 4)):
            raise RuntimeError(f"Unexpected decoded image shape: {pixels.shape}")
        if not torch.isfinite(pixels).all():
            raise RuntimeError(f"Nonfinite decoded image values in {route}")
        unload_models()
        pixels = pixels.clamp(0, 1)
        filename = f"{route}.png"
        Image.fromarray(pixels.mul(255).round().to(torch.uint8).numpy()).save(args.out_dir / filename)
        metrics.update(image=filename, image_channels=pixels.shape[-1],
                       parity_vs_baseline=parity(latent, pixels, reference or (latent, pixels)))
        report["routes"][route] = metrics
        save_report()
        logging.info("%s: load %.3fs, sample %.3fs, warm %.3fs/it, calls %s", route, cold,
                     metrics["sampling_s"], metrics["warm_step_s"], metrics["calls"])
        if route == "direct":
            try:
                report["lora"] = smoke_lora(model, cls["FusionRTLoRABypass"](), args, conditioning, noise,
                                            bridge, gguf_ops, quant)
            except Exception as exc:
                logging.exception("LoRA smoke test failed")
                report["lora_error"] = str(exc)
            finally:
                unload_models()
                save_report()
        return latent, pixels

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
            mm.vram_state = mm.VRAMState.LOW_VRAM
            if args.reserve_vram is not None:
                mm.EXTRA_RESERVED_VRAM = int(args.reserve_vram * GIB)
            logging.info("Sampling in %s with a %.3f GiB VRAM reserve", mm.vram_state.name,
                         mm.extra_reserved_memory() / GIB)
            report["settings"]["reserve_vram_gib"] = mm.extra_reserved_memory() / GIB
            noise = comfy_sample.prepare_noise(conditioning[2]["samples"], args.seed)
            vae, = nodes.VAELoader().load_vae(vae_name)
            reference = run_route("baseline")
            run_route("direct", reference)
            run_route("apply", reference)
            baseline = report["routes"]["baseline"]["warm_step_s"]
            if args.q6_a or any(report["routes"][route]["warm_step_s"] > baseline for route in ("direct", "apply")):
                run_route("direct_q6_a", reference)
            if "lora_error" in report:
                raise RuntimeError("LoRA smoke test failed. See benchmark.log for details.")
    except Exception:
        logging.exception("Benchmark failed")
        raise
    finally:
        unload_models()


if __name__ == "__main__":
    main()
