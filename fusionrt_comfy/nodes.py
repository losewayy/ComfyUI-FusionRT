import logging
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from weakref import WeakKeyDictionary, ref

import torch

import comfy.ops
import folder_paths
from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import PatcherInjection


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


def _scoped_method_injection(method, paths, wrap):
    """Bind one instance method per path for the lifetime of a patcher injection."""
    installed = WeakKeyDictionary()

    def restore(entries):
        for module_ref, previous in reversed(entries):
            module = module_ref()
            if module is None:
                continue
            if previous is _MISSING:
                vars(module).pop(method, None)
            else:
                vars(module)[method] = previous

    def inject(patcher):
        root = patcher.model
        if root in installed:
            return
        entries = []
        try:
            for path in paths:
                module = root.get_submodule(path)
                replacement = wrap(patcher, path, module, getattr(module, method))
                entries.append((ref(module), vars(module).get(method, _MISSING)))
                setattr(module, method, replacement)
        except Exception:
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
    if raw.is_cuda and raw.data_ptr() % 16:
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
        hasattr(module, "_v")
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
    def wrap(patcher, path, module, original):
        tensor_class = _ggml_tensor_class(module)
        active_patcher = ref(patcher)

        def forward(input):
            patcher = active_patcher()
            if (
                patcher is None
                or tensor_class is None
                or input.device.type != "cuda"
                or input.dtype not in _FLOAT_DTYPES
                or input.layout != torch.strided
                or not input.ndim
                or module.in_features <= 0
                or input.shape[-1] != module.in_features
                or input.numel() // module.in_features > 2**31 - 1
                or getattr(module, "dequant_dtype", None) not in (None, "target", input.dtype)
                or _has_ggml_patches(patcher, path, module)
            ):
                return original(input)

            packed = _raw_ggml_weight(module, tensor_class, bridge, supported_formats)
            bias_supported, bias = _dense_bias(module)
            if not packed or not bias_supported:
                return original(input)
            storage_format, _, raw = packed
            if (raw.is_cuda and raw.device != input.device) or (
                bias is not None and bias.is_cuda and bias.device != input.device
            ):
                return original(input)

            # Passing a plain byte view prevents the caster from seeing logical GGUF geometry.
            source = SimpleNamespace(weight=raw, bias=bias, weight_function=(), bias_function=())
            try:
                weight, bias, offload = comfy.ops.cast_bias_weight(
                    source, dtype=torch.uint8, device=input.device,
                    bias_dtype=input.dtype, offloadable=True,
                )
                try:
                    if weight.data_ptr() % 16 == 0:
                        return bridge.quantized_linear(
                            input, weight, bias, module.out_features, storage_format,
                        )
                finally:
                    comfy.ops.uncast_bias_weight(source, weight, bias, offload)
            finally:
                # ComfyUI can retain the cast input as a buffer-sizing identity.
                source.weight = source.bias = None
            return original(input)

        return forward

    return _scoped_method_injection(_GGML_FORWARD, paths, wrap)


def apply_fusionrt_ops(model: ModelPatcher, strict: bool = False) -> tuple[ModelPatcher, dict]:
    """Clone a MODEL and schedule an Apply hook for its compatible GGUF linears."""
    from . import ops_bridge
    from .quant import FusionRTOps, is_fusionrt_tensor

    stats = {"eligible": 0, "injected": 0, "demoted": 0, "by_format": {}}
    if model.get_injections(_APPLY_KEY) or any(
        isinstance(module, FusionRTOps.Linear) or is_fusionrt_tensor(getattr(module, "weight", None))
        for module in model.model.modules()
    ):
        return model.clone(), stats

    paths = []
    by_format = Counter()
    supported_formats = frozenset(ops_bridge.supported_formats())
    with model.use_ejected():
        clone = model.clone()
        for path, module in model.model.named_modules():
            tensor_class = _ggml_tensor_class(module)
            if tensor_class is None or not isinstance(module.weight, tensor_class):
                continue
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

    stats.update(eligible=len(paths), by_format=dict(by_format))
    if not paths:
        reason = "no compatible unpatched ComfyUI-GGUF Linear layers were found"
    elif model.is_dynamic():
        reason = "the source uses dynamic VRAM. Restart ComfyUI with --disable-dynamic-vram and reload the GGUF"
    elif not ops_bridge.is_available():
        reason = "the FusionRT _C extension is unavailable. Build it before applying FusionRT ops"
    else:
        clone.set_injections(_APPLY_KEY, [
            _ggml_injection(tuple(paths), ops_bridge, supported_formats),
        ])
        stats["injected"] = len(paths)
        return clone, stats

    stats["demoted"] += len(paths)
    if strict:
        raise RuntimeError(f"Apply FusionRT Ops: {reason}.")
    _LOG.info("Apply FusionRT Ops: %s.", reason)
    return clone, stats


def _log_load_report(node_name, report):
    _LOG.info(
        "%s: %d eligible, %d raw packed, %d repacked, %d native dense, "
        "%d dense fallbacks (%d bytes), %d rejected. Formats: %s",
        node_name, report.eligible, report.raw_packed, report.repacked, report.native_dense,
        report.dense_fallback, report.dense_fallback_bytes, report.rejected, report.by_format,
    )


class FusionRTGGUFLoader:
    CATEGORY = "FusionRT"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"unet_name": (folder_paths.get_filename_list(_GGUF_UNET),)},
            "optional": {
                "repack_for_mmq": ("BOOLEAN", {"default": True}),
                "dequant_dtype": (list(_DEQUANT_DTYPES), {"default": "default"}),
                "repack_q6_a": ("BOOLEAN", {"default": False}),
            },
        }

    def load_unet(self, unet_name, repack_for_mmq=True, dequant_dtype="default", repack_q6_a=False):
        from .loader import load_gguf_diffusion_model

        model, report = load_gguf_diffusion_model(
            _gguf_path(_GGUF_UNET, unet_name),
            repack=repack_for_mmq,
            allow_q6_a=repack_q6_a,
            dequant_dtype=_DEQUANT_DTYPES[dequant_dtype],
        )
        _log_load_report("FusionRT GGUF Loader", report)
        return (model,)


class FusionRTGGUFCLIPLoader:
    CATEGORY = "FusionRT"
    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip_name": (folder_paths.get_filename_list(_GGUF_CLIP),),
                "family": (["qwen_image", "minimax", "moss_image"],),
            },
            "optional": {"repack_for_mmq": ("BOOLEAN", {"default": True})},
        }

    def load_clip(self, clip_name, family, repack_for_mmq=True):
        from .loader import load_gguf_text_encoder

        clip, report = load_gguf_text_encoder(
            [_gguf_path(_GGUF_CLIP, clip_name)],
            family,
            repack=repack_for_mmq,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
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
            "required": {"model": ("MODEL",)},
            "optional": {"strict": ("BOOLEAN", {"default": False})},
        }

    def apply_ops(self, model, strict=False):
        model, stats = apply_fusionrt_ops(model, strict=strict)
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
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength_model": ("FLOAT", strength),
            },
            "optional": {"clip": ("CLIP",), "strength_clip": ("FLOAT", strength.copy())},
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
        return {"required": {"vae": ("VAE",)}}

    def apply_vae(self, vae):
        from .vae_accel import apply_sol_vae_acceleration

        vae, report = apply_sol_vae_acceleration(vae)
        _LOG.info("Apply FusionRT Sol VAE: %s", report["reason"])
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
