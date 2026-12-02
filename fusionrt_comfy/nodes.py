import logging
import sys
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from weakref import WeakKeyDictionary, ref

import torch

import comfy.ops
import folder_paths
from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import PatcherInjection

from .attention import ATTENTION_MODES, configure_attention


_LOG = logging.getLogger(__name__)
_APPLY_KEY = "fusionrt_apply_ops"
_GGML_FORWARD = "forward_ggml_cast_weights"
_GGUF_UNET = "fusionrt_unet_gguf"
_GGUF_CLIP = "fusionrt_clip_gguf"
_FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
_DEQUANT_DTYPES = {
    "default": None,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}
_MISSING = object()
_ATTENTION_INPUT = (list(ATTENTION_MODES), {
    "default": "auto",
    "tooltip": "fusionrt_lowprec uses INT8 Q/K. fusionrt_fp8_pv adds experimental FP8 P/V on SM 120. default leaves attention to the host.",
})
_GGUF_STRICT_INPUT = ("BOOLEAN", {
    "default": False,
    "tooltip": "Raise an error if a packed weight needs a dense fallback during CUDA inference.",
})


def _register_gguf_folders():
    folders = folder_paths.folder_names_and_paths
    for alias, roots in (
        (_GGUF_UNET, ("diffusion_models", "unet")),
        (_GGUF_CLIP, ("text_encoders", "clip")),
    ):
        paths = [path for root in roots if root in folders for path in folders[root][0]]
        folders[alias] = (list(dict.fromkeys(paths)), {".gguf"})


_register_gguf_folders()


def _gguf_path(folder, filename):
    path = folder_paths.get_full_path_or_raise(folder, filename)
    if Path(path).suffix.lower() != ".gguf":
        raise ValueError(f"FusionRT expected a .gguf file, got {filename!r}.")
    return path


def _scoped_method_injection(method, paths, wrap, **attributes):
    """Bind the method and any companion attributes for the lifetime of an injection."""
    installed = WeakKeyDictionary()

    def restore(entries):
        for module_ref, previous in reversed(entries):
            module = module_ref()
            if module is None:
                continue
            for name, value in previous.items():
                if value is _MISSING:
                    vars(module).pop(name, None)
                else:
                    vars(module)[name] = value

    def inject(patcher):
        root = patcher.model
        if root in installed:
            return
        entries = []
        try:
            for path in paths:
                module = root.get_submodule(path)
                replacement = wrap(patcher, path, module, getattr(module, method))
                entries.append((ref(module), {
                    name: vars(module).get(name, _MISSING) for name in (method, *attributes)
                }))
                setattr(module, method, replacement)
                for name, value in attributes.items():
                    setattr(module, name, value)
        except BaseException:
            restore(entries)
            raise
        installed[root] = entries

    def eject(patcher):
        restore(installed.pop(patcher.model, ()))

    return PatcherInjection(inject, eject)


def _ggml_tensor_class(module):
    # The custom node package can be loaded under different names by ComfyUI.
    for base in type(module).__mro__:
        if base.__qualname__ == "GGMLOps.Linear":
            return getattr(sys.modules.get(base.__module__), "GGMLTensor", None)
    return None


def _raw_ggml_weight(module, tensor_class, bridge, supported_formats):
    weight = module.weight
    if not isinstance(weight, tensor_class) or weight.dtype != torch.uint8:
        return None
    qtype = getattr(weight, "tensor_type", None)
    storage_format = bridge.GGML_QTYPE_TO_FORMAT.get(qtype)
    format_name = getattr(qtype, "name", None)
    # Apply uses the existing bytes. Formats with different storage need the direct loader.
    if storage_format not in supported_formats or storage_format != format_name:
        return None
    try:
        row_bytes = bridge.row_bytes_for(storage_format, module.in_features)
    except (KeyError, ValueError):
        return None
    if (
        not 0 < module.in_features <= 2**31 - 1
        or not 0 < module.out_features <= 2**31 - 1
        or tuple(weight.shape) != (module.out_features, module.in_features)
        or weight.device.type not in ("cpu", "cuda")
        or weight.layout != torch.strided
    ):
        return None
    raw = weight.as_subclass(torch.Tensor)
    if not raw.is_contiguous() or raw.numel() != module.out_features * row_bytes:
        return None
    return storage_format, format_name, raw.view(module.out_features, row_bytes)


def _dense_bias(module):
    bias = module.bias
    if bias is None:
        return True, None
    qtype = getattr(bias, "tensor_type", None)
    if (
        isinstance(bias, comfy.ops.QuantizedTensor)
        or (qtype is not None and getattr(qtype, "name", None) not in ("F32", "F16"))
        or bias.dtype not in _FLOAT_DTYPES
        or bias.layout != torch.strided
        or tuple(bias.shape) != (module.out_features,)
        or bias.device.type not in ("cpu", "cuda")
    ):
        return False, None
    return True, bias.as_subclass(torch.Tensor)


def _has_ggml_patches(patcher, path, module):
    if (
        # A foreign GGMLTensor isn't a Kitchen layout. Its raw view cannot
        # participate in the host's VBAR geometry or borrow a prefetched buffer.
        hasattr(module, "_v")
        or getattr(module, "weight_lowvram_function", None)
        or getattr(module, "bias_lowvram_function", None)
        or getattr(module, "weight_function", ())
        or getattr(module, "bias_function", ())
        or getattr(module.weight, "patches", ())
        or getattr(module.bias, "patches", ())
    ):
        return True
    for attr in ("weight", "bias"):
        key = f"{path}.{attr}" if path else attr
        if any(
            (getattr(patcher, name, None) or {}).get(key)
            for name in ("patches", "weight_wrapper_patches", "hook_backup")
        ):
            return True
    return False


def _ggml_injection(paths, bridge, supported_formats):
    from .quant import _aligned_packed_bytes

    def wrap(patcher, path, module, original):
        tensor_class = _ggml_tensor_class(module)
        active_patcher = ref(patcher)

        def fallback(input, reason):
            if not torch.compiler.is_compiling():
                bridge.report_host_fallback("GGUF Linear", reason)
            return original(input)

        def forward(input):
            patcher = active_patcher()
            if (
                patcher is None
                or tensor_class is None
                or input.device.type != "cuda"
                or not bridge.is_cuda_device_supported(input.device)
                or input.dtype not in _FLOAT_DTYPES
                or input.layout != torch.strided
                or not input.ndim
                or module.in_features <= 0
                or input.shape[-1] != module.in_features
                or input.numel() // module.in_features > 2**31 - 1
                or getattr(module, "dequant_dtype", None) not in (None, "target", input.dtype)
            ):
                return fallback(input, "input dtype, layout, device or dimensions are unsupported")
            if _has_ggml_patches(patcher, path, module):
                return fallback(input, "the host owns a dynamic weight buffer or a weight patch")

            packed = _raw_ggml_weight(module, tensor_class, bridge, supported_formats)
            bias_supported, bias = _dense_bias(module)
            if not packed or not bias_supported:
                return fallback(input, "weight or bias storage is unsupported")
            storage_format, _, raw = packed
            if (raw.is_cuda and raw.device != input.device) or (
                bias is not None and bias.is_cuda and bias.device != input.device
            ):
                return fallback(input, "input and weights are on different CUDA devices")

            # Passing a plain byte view prevents the caster from seeing logical GGUF geometry.
            source = SimpleNamespace(weight=raw, bias=bias, weight_function=(), bias_function=())
            try:
                weight, bias, offload = comfy.ops.cast_bias_weight(
                    source, dtype=torch.uint8, device=input.device,
                    bias_dtype=input.dtype, offloadable=True,
                )
                try:
                    return bridge.quantized_linear(
                        input, _aligned_packed_bytes(weight), bias, module.out_features, storage_format,
                    )
                finally:
                    comfy.ops.uncast_bias_weight(source, weight, bias, offload)
            finally:
                # ComfyUI can retain the cast input as a buffer-sizing identity.
                source.weight = source.bias = None

        return forward

    return _scoped_method_injection(_GGML_FORWARD, paths, wrap, comfy_force_forward=True)


def _get_apply_injection(patcher):
    injections = patcher.get_injections(_APPLY_KEY)
    return injections[0] if injections else patcher.get_attachment(_APPLY_KEY)


def apply_fusionrt_ops(
    model: ModelPatcher, strict: bool = False, nvfp4: bool = False, attention_mode: str = "auto",
) -> tuple[ModelPatcher, dict]:
    """Clone a MODEL and schedule its compatible packed Linear hooks."""
    from . import _extension_unavailable_message, nvfp4 as native_fp4, ops_bridge
    from .quant import FusionRTOps, is_fusionrt_tensor

    stats = {"eligible": 0, "injected": 0, "demoted": 0, "by_format": {}}
    if _get_apply_injection(model) or any(
        isinstance(module, FusionRTOps.Linear) or is_fusionrt_tensor(getattr(module, "weight", None))
        for module in model.model.modules()
    ):
        with model.use_ejected():
            clone = model.clone()
        configure_attention(clone, attention_mode)
        return clone, stats

    paths = []
    fp4_paths = []
    by_format = Counter()
    has_ggml_linear = False
    has_nvfp4_linear = False
    supported_formats = frozenset(ops_bridge.FORMAT_IDS)
    with model.use_ejected():
        clone = model.clone()
        for path, module in model.model.named_modules():
            if nvfp4 and native_fp4.is_native_nvfp4(module):
                has_nvfp4_linear = True
                if native_fp4.eligible_module(module):
                    fp4_paths.append(path)
                    by_format["NVFP4"] += 1
                else:
                    stats["demoted"] += 1
                continue
            tensor_class = _ggml_tensor_class(module)
            if tensor_class is None or not isinstance(module.weight, tensor_class):
                continue
            has_ggml_linear = True
            if not module.is_ggml_quantized():
                continue
            packed = _raw_ggml_weight(module, tensor_class, ops_bridge, supported_formats)
            if (
                packed is None
                or not _dense_bias(module)[0]
                or _has_ggml_patches(model, path, module)
            ):
                stats["demoted"] += 1
                continue
            paths.append(path)
            by_format[packed[1]] += 1

    configure_attention(clone, attention_mode)
    stats.update(eligible=len(paths) + len(fp4_paths), by_format=dict(by_format))
    injections = []
    if has_nvfp4_linear:
        if fp4_paths and ops_bridge.nvfp4_device_supported(model.load_device):
            injections.append(_scoped_method_injection(
                "forward", tuple(fp4_paths), native_fp4.wrap_linear, comfy_force_forward=True,
            ))
            stats["injected"] += len(fp4_paths)
        stats["demoted"] += len(fp4_paths) - stats["injected"]

    if paths and ops_bridge.is_cuda_device_supported(model.load_device):
        injections.append(_ggml_injection(tuple(paths), ops_bridge, supported_formats))
        stats["injected"] += len(paths)
    else:
        stats["demoted"] += len(paths)
    if injections:
        clone.set_injections(_APPLY_KEY, injections)
        return clone, stats

    if has_nvfp4_linear:
        reason = ("native NVFP4 requires sm_120+ and FP4-capable FusionRT cuBLASLt"
                  if fp4_paths else "no native NVFP4 Linear has supported geometry and no bias")
    elif not has_ggml_linear:
        reason = "this MODEL has no ComfyUI-GGUF Linear layers. Install ComfyUI-GGUF and load a GGUF with its loader, or use FusionRT GGUF Loader directly"
        if find_spec("gguf") is None:
            reason += ". For ComfyUI-GGUF, install its Python 'gguf' package in ComfyUI's environment"
    elif not paths:
        reason = "all ComfyUI-GGUF layers are already patched or have unsupported formats or shapes. Try an unpatched GGUF or use FusionRT GGUF Loader"
    elif not ops_bridge.is_available():
        reason = _extension_unavailable_message()
    else:
        detail = ops_bridge.cuda_device_unsupported_reason(model.load_device)
        reason = f"packed CUDA is unavailable for the MODEL's load device ({detail.rstrip('.')})"
    if strict:
        raise RuntimeError(f"Apply FusionRT Ops (strict): {reason.rstrip('.')}. Disable strict to keep the original model operations.")
    _LOG.info("Apply FusionRT Ops: %s. Using the original Linear operations.", reason.rstrip("."))
    return clone, stats


def _log_load_report(node_name, report):
    _LOG.info(
        "%s: %d eligible, %d raw packed, %d repacked, %d native dense, "
        "%d dense fallbacks (%d bytes), %d rejected. Formats: %s",
        node_name, report.eligible, report.raw_packed, report.repacked, report.native_dense,
        report.dense_fallback, report.dense_fallback_bytes, report.rejected, report.by_format,
    )
    _LOG.info(
        "%s load phases (wall seconds): %s. Read %d source bytes, ran %d CPU repacks. Cache: %s",
        node_name, {name: round(seconds, 3) for name, seconds in report.timings_s.items()},
        report.payload_bytes, report.repack_cpu_calls, report.repack_cache_events or "unused",
    )


class FusionRTGGUFLoader:
    CATEGORY = "FusionRT"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"unet_name": (folder_paths.get_filename_list(_GGUF_UNET), {
                "tooltip": "Choose a supported diffusion model GGUF.",
            })},
            "optional": {
                "repack_for_mmq": ("BOOLEAN", {"default": True, "tooltip": "Rearrange eligible weights on the CPU for the packed CUDA kernel."}),
                "dequant_dtype": (list(_DEQUANT_DTYPES), {"default": "default", "tooltip": "Precision for quantized weights that must be loaded dense."}),
                "repack_q6_a": ("BOOLEAN", {"default": False, "tooltip": "Repack Q6_K as Q6_A when repacking is enabled. This uses more storage."}),
                "attention_mode": _ATTENTION_INPUT,
                "strict": _GGUF_STRICT_INPUT,
            },
        }

    def load_unet(self, unet_name, repack_for_mmq=True, dequant_dtype="default", repack_q6_a=False,
                  attention_mode="auto", strict=False):
        from .loader import load_gguf_diffusion_model

        model, report = load_gguf_diffusion_model(
            _gguf_path(_GGUF_UNET, unet_name),
            repack=repack_for_mmq,
            allow_q6_a=repack_q6_a,
            dequant_dtype=_DEQUANT_DTYPES[dequant_dtype],
            attention_mode=attention_mode,
            strict=strict,
        )
        _log_load_report("FusionRT GGUF Loader", report)
        return (model,)


class FusionRTGGUFCLIPLoader:
    CATEGORY = "FusionRT"
    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"

    @classmethod
    def INPUT_TYPES(cls):
        gguf_files = folder_paths.get_filename_list(_GGUF_CLIP)
        return {
            "required": {
                "clip_name": (gguf_files, {"tooltip": "Choose the main text encoder GGUF."}),
                "family": (["qwen_image", "minimax", "moss_image"], {"tooltip": "Match the diffusion model family to select the correct encoder and tokenizer."}),
            },
            "optional": {
                "repack_for_mmq": ("BOOLEAN", {"default": True, "tooltip": "Rearrange eligible encoder weights for the packed CUDA kernel."}),
                "projector_name": (["", *gguf_files], {"default": "", "tooltip": "Choose the matching vision GGUF if its weights are separate."}),
                "connector_name": (["", *gguf_files], {"default": "", "tooltip": "Choose the matching P-H3 Image connector GGUF if its weights are separate."}),
                "strict": _GGUF_STRICT_INPUT,
            },
        }

    def load_clip(self, clip_name, family, repack_for_mmq=True, projector_name="", connector_name="", strict=False):
        from .loader import load_gguf_text_encoder

        clip, report = load_gguf_text_encoder(
            [_gguf_path(_GGUF_CLIP, name) for name in (clip_name, projector_name, connector_name) if name],
            family,
            repack=repack_for_mmq,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            strict=strict,
        )
        _log_load_report("FusionRT GGUF CLIP Loader", report)
        return (clip,)


class FusionRTApplyOps:
    CATEGORY = "FusionRT"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply_ops"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL", {"tooltip": "Connect a native NVFP4 model or a model from a GGUF loader."})},
            "optional": {
                "strict": ("BOOLEAN", {"default": False, "tooltip": "Raise an error if packed acceleration cannot be scheduled. Otherwise keep the original operations."}),
                "nvfp4": ("BOOLEAN", {"default": False, "tooltip": "Enable FusionRT cuBLASLt on eligible native NVFP4 linears. FP4 rounding at quantization ties can differ from ComfyUI."}),
                "attention_mode": _ATTENTION_INPUT,
            },
        }

    def apply_ops(self, model, strict=False, nvfp4=False, attention_mode="auto"):
        model, stats = apply_fusionrt_ops(model, strict=strict, nvfp4=nvfp4, attention_mode=attention_mode)
        _LOG.info(
            "Apply FusionRT Ops: %d eligible, %d scheduled, %d demoted, formats %s",
            stats["eligible"], stats["injected"], stats["demoted"], stats["by_format"],
        )
        return (model,)


class FusionRTLoRABypass:
    CATEGORY = "FusionRT"
    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "load_lora"

    @classmethod
    def INPUT_TYPES(cls):
        strength = {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Connect the diffusion model to adapt."}),
                "lora_name": (folder_paths.get_filename_list("loras"), {"tooltip": "Choose a LoRA compatible with the model and optional text encoder."}),
                "strength_model": ("FLOAT", {**strength, "tooltip": "Scale the LoRA on the diffusion model. Set to zero to skip it."}),
            },
            "optional": {
                "clip": ("CLIP", {"tooltip": "Connect a text encoder if the LoRA also adapts it."}),
                "strength_clip": ("FLOAT", {**strength, "tooltip": "Scale the LoRA on the connected text encoder. Set to zero to skip it."}),
            },
        }

    def load_lora(self, model, lora_name, strength_model, clip=None, strength_clip=1.0):
        from .loader import apply_lora_bypass_to_model

        model, clip, _ = apply_lora_bypass_to_model(
            model, folder_paths.get_full_path_or_raise("loras", lora_name), strength_model,
            clip=clip, strength_clip=strength_clip if clip is not None else 0.0,
        )
        return model, clip


class FusionRTApplySolVAE:
    CATEGORY = "FusionRT"
    RETURN_TYPES = ("VAE",)
    FUNCTION = "apply_vae"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE", {"tooltip": "Connect a native Sol-H3 VAE. Native attention is used when no compatible FusionRT kernel is registered."})}}

    def apply_vae(self, vae):
        from .vae_accel import apply_sol_vae_acceleration

        vae, _ = apply_sol_vae_acceleration(vae)
        return (vae,)


NODE_CLASS_MAPPINGS = {
    "FusionRTGGUFLoader": FusionRTGGUFLoader,
    "FusionRTGGUFCLIPLoader": FusionRTGGUFCLIPLoader,
    "FusionRTApplyOps": FusionRTApplyOps,
    "FusionRTLoRABypass": FusionRTLoRABypass,
    "FusionRTApplySolVAE": FusionRTApplySolVAE,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FusionRTGGUFLoader": "FusionRT GGUF Loader",
    "FusionRTGGUFCLIPLoader": "FusionRT GGUF CLIP Loader",
    "FusionRTApplyOps": "Apply FusionRT Ops",
    "FusionRTLoRABypass": "FusionRT LoRA Bypass",
    "FusionRTApplySolVAE": "Apply FusionRT Sol VAE",
}
