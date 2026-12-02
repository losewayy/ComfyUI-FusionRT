"""Shared, optional non-causal attention dispatch for ComfyUI MODELs and VAEs."""

from __future__ import annotations

import math

import torch

from . import ops_bridge

ATTENTION_MODES = ("auto", "fusionrt", "fusionrt_lowprec", "fusionrt_fp8_pv", "default")
_LOW_PRECISION = {"fusionrt_lowprec": ops_bridge.ATTENTION_INT8_QK, "fusionrt_fp8_pv": ops_bridge.ATTENTION_FP8_PV}
_OVERRIDE = "optimized_attention_override"
_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_KWARGS = {"transformer_options", "_inside_attn_wrapper", "scale", "enable_gqa", "low_precision_attention"}


def _capability(mode):
    if mode not in ATTENTION_MODES:
        raise ValueError(f"Invalid FusionRT attention mode: {mode!r}.")
    if mode == "default":
        return 0
    return _LOW_PRECISION.get(mode, ops_bridge.ATTENTION_NATIVE)


def attention_available(device, mode="auto"):
    bit = _capability(mode)
    return bool(bit and ops_bridge.attention_capabilities(device) & bit)


def _valid_input(t):
    # Tensor subclasses may have a logical dtype but no ordinary data pointer.
    return (type(t) is torch.Tensor and t.layout == torch.strided and t.device.type == "cuda"
            and t.dtype in _DTYPES and not (torch.is_grad_enabled() and t.requires_grad))


def try_attention(q, k, v, heads, *, mode="auto", scale=None, skip_reshape=True, skip_output_reshape=False):
    """Return ComfyUI-shaped attention, or None without copying unsupported inputs."""
    if torch.compiler.is_compiling() or not _valid_input(q) or not attention_available(q.device, mode):
        return None
    if (
        type(heads) is not int or heads <= 0
        or any(not _valid_input(t) or t.device != q.device or t.dtype != q.dtype for t in (k, v))
        or (scale is not None and (not isinstance(scale, (float, int)) or not math.isfinite(scale) or scale <= 0))
    ):
        return None
    if skip_reshape:
        if (
            q.ndim != 4 or q.shape[1] != heads or q.shape[3] not in (64, 128)
            or k.ndim != 4 or q.shape[:2] != k.shape[:2] or q.shape[3] != k.shape[3] or k.shape != v.shape
        ):
            return None
    else:
        if (
            q.ndim != 3 or q.shape[-1] not in (heads * 64, heads * 128) or k.ndim != 3
            or (q.shape[0], q.shape[2]) != (k.shape[0], k.shape[2]) or k.shape != v.shape
        ):
            return None
        q, k, v = (t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in (q, k, v))
    scale = 0.0 if scale is None else scale
    if mode == "fusionrt_fp8_pv":
        out = ops_bridge.attention_noncausal_fp8_pv(q, k, v, scale=scale)
    else:
        out = ops_bridge.attention_noncausal(q, k, v, scale=scale, lowprec=mode == "fusionrt_lowprec")
    if out is None or skip_output_reshape:
        return out
    return out.transpose(1, 2).flatten(2)


class _AttentionOverride:
    def __init__(self, mode, previous):
        self.mode = mode
        self.previous = previous

    def __call__(self, original, *args, **kwargs):
        out = self._try(*args, **kwargs)
        if out is not None:
            return out
        if self.mode != "auto" and not torch.compiler.is_compiling():
            ops_bridge.report_host_fallback(self.mode, "attention mask, precision, geometry or tensor layout is unsupported")
        if self.previous is not None:
            return self.previous(original, *args, **kwargs)
        return original(*args, **kwargs)

    def _try(self, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        if (
            mask is not None or kwargs.get("enable_gqa") or kwargs.keys() - _SUPPORTED_KWARGS
            or attn_precision not in (None, q.dtype)
            or (self.mode in _LOW_PRECISION and not kwargs.get("low_precision_attention", True))
        ):
            return None
        return try_attention(
            q, k, v, heads, mode=self.mode, scale=kwargs.get("scale"), skip_reshape=skip_reshape,
            skip_output_reshape=skip_output_reshape,
        )


def configure_attention(patcher, mode="auto"):
    """Set or remove our override on an owned patcher, preserving other overrides."""
    available = attention_available(patcher.load_device, mode)
    if mode not in ("auto", "default") and not available:
        ops_bridge.report_host_fallback(mode, "the selected CUDA device or native extension does not support the mode")
    options = patcher.model_options["transformer_options"]
    current = options.get(_OVERRIDE)
    previous = current.previous if isinstance(current, _AttentionOverride) else current
    if available and (mode != "auto" or previous is None):
        options[_OVERRIDE] = _AttentionOverride(mode, previous)
    elif isinstance(current, _AttentionOverride):
        if previous is None:
            options.pop(_OVERRIDE)
        else:
            options[_OVERRIDE] = previous
