"""Use FusionRT GEMM with ComfyUI's native NVFP4 Linear and weight caster."""

import math
from weakref import ref

import torch
from torch.nn import functional as F

from comfy import model_management, ops
from comfy.quant_ops import QuantizedTensor
from comfy_kitchen.float_utils import roundup

from . import ops_bridge


_LAYOUT = "TensorCoreNVFP4Layout"
_DTYPES = (torch.bfloat16, torch.float16)


def is_native_nvfp4(module):
    return (
        isinstance(module, getattr(ops, "MixedPrecisionOp", ()))
        and getattr(module, "quant_format", None) == "nvfp4"
        and callable(getattr(module, "_forward", None))
        and _is_nvfp4(getattr(module, "weight", None))
    )


def _is_nvfp4(weight):
    return isinstance(weight, QuantizedTensor) and weight._layout_cls == _LAYOUT


def _geometry(weight):
    params = weight._params
    n, k = params.orig_shape
    rows, cols = roundup(n, 16), roundup(k, 16)
    # Kitchen's cuBLASLt path needs K aligned to 32. Keep its native fallback
    # for other K, where it can use a dequantized matmul with different rounding.
    if not (0 < n <= 2**31 - 16 and 0 < k <= 2**31 - 32 and cols % 32 == 0):
        return None
    if params.transposed or weight._qdata.shape != (rows, cols // 2) or weight._qdata.dtype != torch.uint8:
        return None
    if params.block_scale.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return None
    if getattr(params, "swizzled", True):
        if params.block_scale.numel() != roundup(rows, 128) * roundup(cols // 16, 4):
            return None
    elif params.block_scale.shape != (rows, cols // 16):
        return None
    return n, k, cols


def eligible_module(module):
    # In eager PyTorch, F.linear with a rank-2 activation and bias dispatches
    # addmm, for which Kitchen NVFP4 uses dequantized operands.
    return (
        module.bias is None and not module._full_precision_mm
        and _geometry(module.weight) is not None
    )


def _version(tensor):
    return None if tensor is None or tensor.is_inference() else tensor._version


def _aligned(tensor):
    return tensor.is_contiguous() and tensor.data_ptr() % 16 == 0


def _aligned_buffer(tensor):
    return tensor if _aligned(tensor) else tensor.clone(memory_format=torch.contiguous_format)


class _WeightCache:
    def __init__(self):
        self.clear()

    def clear(self):
        self.key = ()
        self.scales = None
        self.buffers = None
        self.ready = None

    def refresh(self, weight, input_scale):
        params = weight._params
        tensors = (weight, weight._qdata, params.block_scale, params.scale, input_scale)
        if self.key and all(
            source() is current and version == _version(current)
            for (source, version), current in zip(self.key, tensors)
        ):
            return self.scales

        self.clear()
        if params.scale.numel() != 1 or (input_scale is not None and input_scale.numel() != 1):
            return None
        w_scale = float(params.scale)
        x_scale = None if input_scale is None else float(input_scale)
        if not math.isfinite(w_scale) or w_scale <= 0 or (
            x_scale is not None and (not math.isfinite(x_scale) or x_scale <= 0)
        ):
            return None
        # Inference tensors can be edited in place without a version bump.
        if all(t is None or not t.is_inference() for t in tensors):
            self.key = tuple((ref(t) if t is not None else _no_tensor, _version(t)) for t in tensors)
        self.scales = w_scale, x_scale
        return self.scales

    def packed(self, weight, cacheable):
        qdata, scales = weight._qdata, weight._params.block_scale
        swizzled = getattr(weight._params, "swizzled", True)
        if not cacheable:
            self.buffers = self.ready = None
            # VBAR and offload buffers belong to the native cast context.
            return (qdata, scales) if swizzled and _aligned(qdata) and _aligned(scales) else None

        if self.buffers is not None:
            if self.ready is not None:
                producer, event = self.ready
                stream = torch.cuda.current_stream(weight.device)
                if stream != producer:
                    stream.wait_event(event)
            return self.buffers

        packed = _aligned_buffer(qdata)
        blocked = (_aligned_buffer(scales) if swizzled
                   else ops_bridge.nvfp4_swizzle_scales(scales.contiguous()))
        if not self.key:
            return packed, blocked
        if packed is not qdata or blocked is not scales:
            stream = torch.cuda.current_stream(weight.device)
            self.ready = stream, stream.record_event()
        self.buffers = packed, blocked
        return self.buffers


def _no_tensor():
    return None


def _has_patches(patcher, key, module):
    return (
        module.weight_function or module.bias_function
        or getattr(module, "weight_lowvram_function", None)
        or any(key in getattr(patcher, name, {})
               for name in ("patches", "weight_wrapper_patches", "hook_backup"))
    )


def wrap_linear(patcher, path, module, original):
    active_patcher = ref(patcher)
    key = f"{path}.weight" if path else "weight"
    cache = _WeightCache()
    supported_devices = {}

    def fallback(input, args, kwargs, reason):
        if not torch.compiler.is_compiling():
            ops_bridge.report_host_fallback("NVFP4", reason)
        return original(input, *args, **kwargs)

    def forward(input, *args, **kwargs):
        patcher = active_patcher()
        weight = module.weight
        if (
            patcher is None or not _is_nvfp4(weight) or module.bias is not None
            or module._full_precision_mm or getattr(module, "comfy_force_cast_weights", False)
            or _has_patches(patcher, key, module) or weight.requires_grad
        ):
            cache.clear()
            return fallback(input, args, kwargs, "a patch, bias or weight setting requires the host Linear")
        if (
            input.device.type != "cuda" or input.device != patcher.load_device or input.layout != torch.strided
            or input.dtype not in _DTYPES or input.ndim < 2 or not input.numel()
            or input.requires_grad or isinstance(input, QuantizedTensor)
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()
        ):
            return fallback(input, args, kwargs, "input layout, device, dtype or capture mode is unsupported")
        device = input.device
        if device not in supported_devices:
            supported_devices[device] = ops_bridge.nvfp4_device_supported(device)
        if not supported_devices[device]:
            cache.clear()
            return fallback(input, args, kwargs, "the CUDA device or extension does not support NVFP4")

        geometry = _geometry(weight)
        if geometry is None:
            cache.clear()
            return fallback(input, args, kwargs, "the active NVFP4 weight geometry is unsupported")
        if input.shape[-1] != geometry[1] or input.numel() // input.shape[-1] > 2**31 - 16:
            return fallback(input, args, kwargs, "the input shape is unsupported")
        ops.run_every_op()
        try:
            result = _linear(module, input, weight, geometry, cache, patcher.is_dynamic())
        except RuntimeError as exc:
            cache.clear()
            if model_management.is_oom(exc):
                raise
            if "CUBLAS_STATUS_ALLOC_FAILED" in str(exc):
                raise torch.OutOfMemoryError(str(exc)) from exc
            if "CUBLAS_STATUS_NOT_SUPPORTED" not in str(exc):
                raise
            return fallback(input, args, kwargs, "cuBLASLt rejected the requested FP4 matmul")
        if result is None:
            return fallback(input, args, kwargs, "the active cast buffer or scale is incompatible")
        return result

    return forward


def _linear(module, input, source, geometry, cache, dynamic):
    n, k, cols = geometry
    scales = cache.refresh(source, getattr(module, "input_scale", None))
    if scales is None:
        return None
    weight_scale, input_scale = scales
    x = input
    pre_quant_scale = getattr(module, "pre_quant_scale", None)
    if pre_quant_scale is not None:
        x = x * model_management.cast_to_device(pre_quant_scale, x.device, x.dtype)
    with ops.CastBiasWeightContext(module, x, offloadable=True, compute_dtype=x.dtype, want_requant=True) as (weight, _):
        if source is not weight and (not _is_nvfp4(weight) or _geometry(weight) != geometry):
            return None
        cacheable = not dynamic and source is weight and weight.device == x.device and not hasattr(module, "_v")
        packed = cache.packed(weight, cacheable)
        if packed is None:
            return None
        if cols != k:
            x = F.pad(x, (0, cols - k))
        linear = ops_bridge.nvfp4_linear_bf16 if x.dtype == torch.bfloat16 else ops_bridge.nvfp4_linear_fp16
        return linear(x, *packed, weight_scale, input_scale)[..., :n]
