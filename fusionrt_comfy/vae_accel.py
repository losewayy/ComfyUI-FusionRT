import logging
from dataclasses import dataclass
from typing import Callable

import torch

import comfy.ops

from .attention import attention_available, try_attention
from .nodes import _scoped_method_injection


_SOL_KEY = "fusionrt_sol_vae"
_CONVROT_KEY = "fusionrt_sol_vae.convrot"
_HEADS = 32
_HEAD_DIM = 64
_WIDTH = _HEADS * _HEAD_DIM
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class _AttentionKernel:
    kernel: Callable
    supports: Callable
    supports_convrot: bool


_attention_kernels: dict[str, _AttentionKernel] = {}


def register_sol_attention_kernel(
    name: str, kernel: Callable, *, supports: Callable, supports_convrot: bool = False,
) -> None:
    """Register a kernel verified against native Sol attention for parity and speed.

    Both callables receive Q, K, V in [B, 32, L, 64] layout. The predicate
    must check the exact device, shape and strides it was verified for. The
    kernel uses noncausal attention with scale 1/sqrt(64) and returns
    [B, Lq, 2048], or None to decline. Register with supports_convrot only
    after verifying against the native ConvRot INT8 attention backend too.
    """
    if not name or not callable(kernel) or not callable(supports):
        raise ValueError("A Sol attention kernel needs a name, a callable and a support predicate.")
    if name in _attention_kernels:
        raise ValueError(f"Sol attention kernel {name!r} is already registered.")
    _attention_kernels[name] = _AttentionKernel(kernel, supports, supports_convrot)


def unregister_sol_attention_kernel(name: str) -> None:
    """Remove a candidate from future Sol attention dispatch."""
    _attention_kernels.pop(name, None)


def _is_convrot_int8(module):
    weight = getattr(module, "weight", None)
    params = getattr(weight, "params", None)
    return bool(getattr(params, "convrot", False)) and (
        getattr(module, "quant_format", None) == "int8_tensorwise"
        or getattr(weight, "storage_dtype", None) == torch.int8
    )


def _valid_sol_attention(attention):
    projection = getattr(attention, "to_qkv", None)
    return (
        getattr(attention, "heads", None) == _HEADS
        and getattr(attention, "dim_head", None) == _HEAD_DIM
        and getattr(projection, "in_features", None) == _WIDTH
        and getattr(projection, "out_features", None) == 3 * _WIDTH
        and callable(getattr(attention, "attention", None))
    )


def probe_sol_vae_capabilities(vae) -> dict:
    """Check the native Sol decoder and list the attention methods it exposes."""
    report = {
        "is_sol_vae": False,
        "num_blocks": 0,
        "has_convrot_int8": False,
        "eligible_modules": (),
        "host_supported": False,
        "reason": "",
    }
    try:
        from comfy.ldm.minimax import vae as minimax_vae
    except ImportError as exc:
        report["reason"] = f"The host MiniMax VAE could not be imported ({exc}). Use a ComfyUI build with native Sol-H3-VAE support."
        return report

    video_type = getattr(minimax_vae, "MiniMaxH3VideoVAE", None)
    decoder_type = getattr(minimax_vae, "NonCausalViT3DDecoder", None)
    attention_type = getattr(minimax_vae, "Attention", None)
    if not all(isinstance(cls, type) for cls in (video_type, decoder_type, attention_type)):
        report["reason"] = "Use a ComfyUI build with the native Sol-H3-VAE NonCausalViT3DDecoder."
        return report

    report["host_supported"] = True
    first_stage = getattr(vae, "first_stage_model", None)
    decoder = getattr(first_stage, "decoder", None)
    if not isinstance(first_stage, video_type) or not isinstance(decoder, decoder_type):
        report["reason"] = "Load a Sol-H3-VAE checkpoint with ComfyUI's VAELoader and connect its VAE output."
        return report

    blocks = getattr(decoder, "blocks", ())
    eligible = tuple(
        f"decoder.blocks.{i}.attn"
        for i, block in enumerate(blocks)
        if isinstance(getattr(block, "attn", None), attention_type)
        and _valid_sol_attention(block.attn)
    )
    report.update(
        is_sol_vae=True,
        num_blocks=len(blocks),
        has_convrot_int8=any(_is_convrot_int8(module) for module in decoder.modules()),
        eligible_modules=eligible,
    )
    geometry = ("window", "block", "time_shift", "num_global", "heads", "dim_head")
    if (
        tuple(getattr(decoder, attr, None) for attr in geometry) != (16, 5, 2, 5, _HEADS, _HEAD_DIM)
        or not eligible
        or len(eligible) != len(blocks)
        or not callable(getattr(decoder, "iter_decode", None))
    ):
        report.update(
            eligible_modules=(),
            reason="The native decoder has incompatible Sol attention geometry. Use a compatible Sol-H3-VAE checkpoint and host.",
        )
        return report

    patcher = getattr(vae, "patcher", None)
    if (
        not callable(getattr(vae, "clone", None))
        or getattr(patcher, "model", None) is not first_stage
        or not all(callable(getattr(patcher, method, None)) for method in (
            "get_injections", "set_injections", "remove_injections", "use_ejected",
        ))
    ):
        report.update(
            host_supported=False,
            reason="Use a ComfyUI build with VAE.clone() and native patcher injections for Sol-H3-VAE.",
        )
        return report

    report["reason"] = f"Native Sol-H3-VAE detected with {len(blocks)} attention blocks."
    return report


def _valid_qkv(query, key, value):
    return (
        query.ndim == key.ndim == value.ndim == 4
        and query.shape[:2] == key.shape[:2]
        and query.shape[0] > 0
        and query.shape[1] == _HEADS
        and query.shape[-1] == key.shape[-1] == _HEAD_DIM
        and 0 < query.shape[2] <= key.shape[2]
        and key.shape == value.shape
        and query.device.type == "cuda"
        and query.device == key.device == value.device
        and query.dtype == key.dtype == value.dtype == torch.float16
        and query.layout == key.layout == value.layout == torch.strided
    )


def _sol_injection(paths, *, has_convrot, allow_convrot_override, native_available):
    def wrap(_patcher, _path, attention, original):
        def forward(query, key, value):
            # QKV interleave, RMSNorm, RoPE and global-row attention live in the decoder.
            # This hook only sees the native window's assembled Q, K and V.
            convrot = has_convrot or _is_convrot_int8(attention.to_qkv)
            if convrot and not allow_convrot_override:
                return original(query, key, value)
            if not convrot:
                if isinstance(attention.to_qkv.weight, comfy.ops.QuantizedTensor):
                    return original(query, key, value)
                if native_available:
                    output = try_attention(query, key, value, _HEADS)
                    if output is not None:
                        return torch.nan_to_num(output)
            if not _attention_kernels or not _valid_qkv(query, key, value):
                return original(query, key, value)

            for candidate in tuple(_attention_kernels.values()):
                if convrot and not candidate.supports_convrot:
                    continue
                try:
                    if not candidate.supports(query, key, value):
                        continue
                    output = candidate.kernel(query, key, value)
                except NotImplementedError:
                    continue
                if (
                    isinstance(output, torch.Tensor)
                    and output.shape == (query.shape[0], query.shape[2], _WIDTH)
                    and output.device == query.device
                    and output.dtype == query.dtype
                    and output.layout == torch.strided
                ):
                    return torch.nan_to_num(output)
            return original(query, key, value)

        return forward

    return _scoped_method_injection("attention", paths, wrap)


def apply_sol_vae_acceleration(vae, *, allow_convrot_override: bool = False) -> tuple[object, dict]:
    """Clone the VAE and scope optional window-attention dispatch to its patcher."""
    report = probe_sol_vae_capabilities(vae)
    if not report["host_supported"] or not report["is_sol_vae"] or not report["eligible_modules"]:
        raise RuntimeError(f"Apply FusionRT Sol VAE: {report['reason']}")

    native = not report["has_convrot_int8"] and attention_available(vae.patcher.load_device)
    if report["has_convrot_int8"] and not allow_convrot_override:
        report["reason"] = "ConvRot INT8 is protected. Using native Sol attention."
        _LOG.info("Apply FusionRT Sol VAE: %s", report["reason"])
        return vae, report
    if not native and not any(
        not report["has_convrot_int8"] or candidate.supports_convrot for candidate in _attention_kernels.values()
    ):
        report["reason"] = "No compatible FusionRT Sol attention kernel is available. Using native Sol attention."
        _LOG.info("Apply FusionRT Sol VAE: %s", report["reason"])
        return vae, report

    with vae.patcher.use_ejected():
        clone = vae.clone()
    patcher = getattr(clone, "patcher", None)
    if (
        clone is vae or patcher is None or patcher is vae.patcher
        or getattr(patcher, "model", None) is not getattr(clone, "first_stage_model", None)
    ):
        raise RuntimeError("Apply FusionRT Sol VAE requires VAE.clone() to return an independent patcher.")
    key, other_key = (_CONVROT_KEY, _SOL_KEY) if allow_convrot_override else (_SOL_KEY, _CONVROT_KEY)
    if not patcher.get_injections(key):
        patcher.remove_injections(other_key)
        patcher.set_injections(key, [_sol_injection(
            report["eligible_modules"],
            has_convrot=report["has_convrot_int8"],
            allow_convrot_override=allow_convrot_override,
            native_available=native,
        )])

    report["reason"] += " Native attention remains the fallback for unsupported windows."
    _LOG.info("Apply FusionRT Sol VAE: %s", report["reason"])
    return clone, report


__all__ = [
    "apply_sol_vae_acceleration",
    "probe_sol_vae_capabilities",
    "register_sol_attention_kernel",
    "unregister_sol_attention_kernel",
]
