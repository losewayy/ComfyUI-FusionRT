"""Comfy Kitchen layout, Linear implementation, and scoped additive LoRA."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, replace
from itertools import product
from types import MethodType
from weakref import WeakKeyDictionary, ref

import torch
from torch import nn
from torch.nn import functional as F

from comfy import ops
from comfy.patcher_extension import PatcherInjection

try:
    from comfy.quant_ops import (
        QuantizedLayout,
        QuantizedTensor,
        register_layout_class,
        register_layout_op,
    )
except ImportError as exc:
    raise ImportError("FusionRT GGUF requires ComfyUI with native Comfy Kitchen quantization.") from exc

from . import ops_bridge

__all__ = [
    "FusionRTGGUFTensor",
    "FusionRTGGUFParams",
    "FusionRTGGUFLayout",
    "FusionRTOps",
    "LoRABypassRecord",
    "FusionRTLoRABypassManager",
    "make_packed_tensor",
    "is_fusionrt_tensor",
    "attach_lora_bypass",
]

if not issubclass(QuantizedTensor, torch.Tensor) or not hasattr(QuantizedTensor, "__tensor_flatten__"):
    raise ImportError("FusionRT GGUF requires the real Comfy Kitchen QuantizedTensor.")

FusionRTGGUFTensor = QuantizedTensor
_LAYOUT_NAME = "FusionRTGGUFLayout"
_LINEAR_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_CUDA_IN = 2**31 - 1
_MAX_CUDA_OUT = _MAX_CUDA_IN - 127
_LORA_DELTA_TILE_BYTES = 16 * 1024**2


@dataclass(frozen=True)
class FusionRTGGUFParams:
    orig_shape: tuple[int, ...]
    orig_dtype: torch.dtype
    storage_format: str
    row_bytes: int
    is_transposed: bool = False
    strict: bool = False

    @property
    def weight_shape(self) -> tuple[int, int]:
        rows, cols = self.orig_shape[-2:]
        return (cols, rows) if self.is_transposed else (rows, cols)

    def to_device(self, device: torch.device) -> FusionRTGGUFParams:
        return self.clone()

    def clone(self) -> FusionRTGGUFParams:
        return replace(self)

    def copy_from(self, src: FusionRTGGUFParams, non_blocking: bool = False) -> None:
        if (
            type(src) is not type(self)
            or self.orig_shape != src.orig_shape
            or self.storage_format != src.storage_format
            or self.row_bytes != src.row_bytes
            or self.is_transposed != src.is_transposed
        ):
            raise ValueError("Incompatible FusionRT packed weight copy.")


def _guard_dense_fallback(device, params, reason):
    if device.type != "cuda":
        return
    if params.strict:
        raise RuntimeError(
            f"FusionRT GGUF Loader (strict): {reason}. Disable strict on the loader to allow this dense CUDA fallback."
        )
    ops_bridge.report_host_fallback("Direct GGUF dense fallback", reason)


def _decode_packed_weight(qdata, params, decode_dtype, device, *, dtype=None):
    out_features, in_features = params.weight_shape
    source = qdata if qdata.device.type in ("cuda", "cpu") else qdata.cpu()
    matrix = ops_bridge.dequantize_weight(source, params.storage_format, out_features, in_features, decode_dtype)
    # Transfer one matrix before creating any zero-stride batch views.
    matrix = matrix.to(device=device, dtype=dtype or decode_dtype)
    return matrix.t().expand(params.orig_shape) if params.is_transposed else matrix


class FusionRTGGUFLayout(QuantizedLayout):
    Params = FusionRTGGUFParams

    @classmethod
    def quantize(cls, tensor, **kwargs):
        raise NotImplementedError("Load packed weights with the FusionRT GGUF loader to use this layout.")

    @classmethod
    def dequantize(cls, qdata, params):
        _guard_dense_fallback(qdata.device, params, "an operation requested a dense CUDA weight")
        return _decode_packed_weight(qdata, params, params.orig_dtype, qdata.device)

    @classmethod
    def get_plain_tensors(cls, qtensor):
        return (qtensor._qdata,)

    @classmethod
    def state_dict_tensors(cls, qdata, params):
        return {"": qdata}

    @classmethod
    def supports_fast_matmul(cls):
        return True


register_layout_class(_LAYOUT_NAME, FusionRTGGUFLayout)


def make_packed_tensor(
    qdata_u8: torch.Tensor,
    orig_shape: tuple[int, int],
    orig_dtype: torch.dtype,
    storage_format: str,
    *,
    strict: bool = False,
) -> QuantizedTensor:
    out_features, in_features = orig_shape
    if min(out_features, in_features) <= 0 or not orig_dtype.is_floating_point:
        raise ValueError(f"Invalid FusionRT logical weight shape or dtype: {orig_shape}, {orig_dtype}.")
    row_bytes = ops_bridge.row_bytes_for(storage_format, in_features)
    if (
        qdata_u8.dtype != torch.uint8
        or qdata_u8.layout != torch.strided
        or qdata_u8.shape != (out_features, row_bytes)
        or not qdata_u8.is_contiguous()
    ):
        raise ValueError(f"{storage_format} requires contiguous uint8 storage of shape {(out_features, row_bytes)}.")
    params = FusionRTGGUFParams(tuple(orig_shape), orig_dtype, storage_format, row_bytes, strict=strict)
    return QuantizedTensor(qdata_u8, _LAYOUT_NAME, params)


def is_fusionrt_tensor(t) -> bool:
    return isinstance(t, QuantizedTensor) and t._layout_cls == _LAYOUT_NAME


def _can_run_packed(input, weight):
    out_features, in_features = weight.params.weight_shape
    return (
        input.is_cuda
        and weight.device == input.device
        and input.dtype in _LINEAR_DTYPES
        and input.layout == torch.strided
        and input.ndim > 0
        and input.shape[-1] == in_features
        and out_features <= _MAX_CUDA_OUT
        and in_features <= _MAX_CUDA_IN
        and input.numel() // in_features <= _MAX_CUDA_IN
        and weight.params.storage_format in ops_bridge.FORMAT_IDS
        and ops_bridge.is_cuda_device_supported(input.device)
    )


def _aligned_packed_bytes(qdata: torch.Tensor) -> torch.Tensor:
    qdata = qdata.contiguous()
    # A contiguous view can still have an unaligned storage offset.
    return qdata if qdata.data_ptr() % 16 == 0 else qdata.clone()


def _packed_linear(input, weight, bias):
    return ops_bridge.quantized_linear(
        input, _aligned_packed_bytes(weight._qdata), bias, weight.params.weight_shape[0], weight.params.storage_format
    )


def _dequantized_linear(input, weight, bias):
    _require_packed_cuda_device(input.device)
    params = weight.params
    reason = ("Linear received a transposed packed weight" if params.is_transposed
              else "Linear input dtype, layout or geometry cannot use the packed kernel")
    _guard_dense_fallback(input.device, params, reason)
    decode_dtype = params.orig_dtype if params.is_transposed else input.dtype
    dense = _decode_packed_weight(weight._qdata, params, decode_dtype, input.device, dtype=input.dtype)
    return F.linear(input, dense, bias)


def _require_packed_cuda_device(device):
    if device.type == "cuda" and not ops_bridge.is_cuda_device_supported(device):
        reason = ops_bridge.cuda_device_unsupported_reason(device)
        raise RuntimeError(f"Cannot execute this packed FusionRT weight on {device}. {reason}")


@register_layout_op(torch.ops.aten.linear.default, FusionRTGGUFLayout)
def _layout_linear(_first_arg, args, kwargs):
    input = args[0] if args else kwargs["input"]
    weight = args[1] if len(args) > 1 else kwargs["weight"]
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    if isinstance(input, QuantizedTensor):
        input = input.dequantize()
    if isinstance(bias, QuantizedTensor):
        bias = bias.dequantize()
    if not is_fusionrt_tensor(weight):
        if isinstance(weight, QuantizedTensor):
            weight = weight.dequantize()
        return F.linear(input, weight, bias)
    if not weight.params.is_transposed and _can_run_packed(input, weight):
        return _packed_linear(input, weight, bias)
    return _dequantized_linear(input, weight, bias)


def _packed_view(weight, shape, strides, *, transposed):
    params = replace(weight.params, orig_shape=tuple(shape), is_transposed=transposed)
    view = torch.Tensor._make_wrapper_subclass(
        QuantizedTensor, shape, strides=strides, dtype=weight.dtype, device=weight.device,
    )
    QuantizedTensor.__init__(view, weight._qdata, _LAYOUT_NAME, params)
    return view


@register_layout_op(torch.ops.aten.t.default, FusionRTGGUFLayout)
def _layout_t(weight, args, kwargs):
    if weight.ndim != 2:
        return weight.dequantize().t()
    return _packed_view(weight, weight.shape[::-1], weight.stride()[::-1],
                        transposed=not weight.params.is_transposed)


def _layout_batch_view(op, weight, args, kwargs):
    if weight.params.is_transposed:
        # matmul expands a shared RHS before bmm when the activation cannot be flattened.
        meta = torch.empty_strided(weight.shape, weight.stride(), device="meta", dtype=weight.dtype)
        view = op(meta, *args[1:], **kwargs)
        if (
            view.shape[-2:] == weight.shape[-2:]
            and all(size == 1 or stride == 0 for size, stride in zip(view.shape[:-2], view.stride()[:-2]))
        ):
            return _packed_view(weight, view.shape, view.stride(), transposed=True)
    return op(weight.dequantize(), *args[1:], **kwargs)


@register_layout_op(torch.ops.aten.expand.default, FusionRTGGUFLayout)
def _layout_expand(weight, args, kwargs):
    return _layout_batch_view(torch.ops.aten.expand.default, weight, args, kwargs)


@register_layout_op(torch.ops.aten.view.default, FusionRTGGUFLayout)
def _layout_view(weight, args, kwargs):
    return _layout_batch_view(torch.ops.aten.view.default, weight, args, kwargs)


def _dense_op(op, args, kwargs):
    cuda_device = next((arg.device for arg in args if isinstance(arg, torch.Tensor) and arg.is_cuda), None)
    dense_args = []
    for arg in args:
        if is_fusionrt_tensor(arg):
            _guard_dense_fallback(cuda_device or arg.device, arg.params, f"{op} cannot use the packed kernel")
            arg = _decode_packed_weight(arg._qdata, arg.params, arg.params.orig_dtype, arg.device)
        elif isinstance(arg, QuantizedTensor):
            arg = arg.dequantize()
        dense_args.append(arg)
    return op(*dense_args, **kwargs)


def _can_run_matmul(input, weight, ndim):
    return (
        is_fusionrt_tensor(weight) and weight.params.is_transposed
        and input.ndim == weight.ndim == ndim and input.shape[:-2] == weight.shape[:-2]
        and not isinstance(input, QuantizedTensor) and input.dtype == weight.dtype
        and not (torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad))
        and _can_run_packed(input, weight)
    )


@register_layout_op(torch.ops.aten.mm.default, FusionRTGGUFLayout)
def _layout_mm(_first_arg, args, kwargs):
    input, weight = args[:2]
    if kwargs.get("out_dtype") is None and _can_run_matmul(input, weight, 2):
        return _packed_linear(input, weight, None)
    return _dense_op(torch.ops.aten.mm.default, args, kwargs)


@register_layout_op(torch.ops.aten.addmm.default, FusionRTGGUFLayout)
def _layout_addmm(_first_arg, args, kwargs):
    bias, input, weight = args[:3]
    if (
        kwargs.get("alpha", 1) == kwargs.get("beta", 1) == 1 and kwargs.get("out_dtype") is None
        and _can_run_matmul(input, weight, 2)
        and not isinstance(bias, QuantizedTensor) and bias.shape == (weight.shape[-1],)
        and bias.dtype == input.dtype and bias.device == input.device and bias.layout == torch.strided
        and not (torch.is_grad_enabled() and bias.requires_grad)
    ):
        return _packed_linear(input, weight, bias)
    return _dense_op(torch.ops.aten.addmm.default, args, kwargs)


@register_layout_op(torch.ops.aten.bmm.default, FusionRTGGUFLayout)
def _layout_bmm(_first_arg, args, kwargs):
    input, weight = args[:2]
    if kwargs.get("out_dtype") is None and _can_run_matmul(input, weight, 3):
        return _packed_linear(input, weight, None)
    return _dense_op(torch.ops.aten.bmm.default, args, kwargs)


class FusionRTOps(ops.manual_cast):
    class Linear(ops.manual_cast.Linear):
        # Hosts that fuse an input activation must still execute this module's forward.
        comfy_force_forward = True

        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
            nn.Module.__init__(self)
            self.in_features = in_features
            self.out_features = out_features
            self.weight_function = []
            self.bias_function = []
            self.weight_comfy_model_dtype = dtype
            self.bias_comfy_model_dtype = dtype
            self._initial_device = torch.device(device) if device is not None else None
            self._has_bias = bias
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        def _load_from_state_dict(
            self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        ):
            shapes = {"weight": (self.out_features, self.in_features)}
            if self._has_bias:
                shapes["bias"] = (self.out_features,)
            if strict:
                unexpected_keys.extend(
                    key for key in state_dict if key.startswith(prefix) and key[len(prefix):] not in shapes
                )

            for name, shape in shapes.items():
                key = prefix + name
                if key not in state_dict:
                    if strict:
                        missing_keys.append(key)
                    continue

                value = state_dict[key]
                if not isinstance(value, torch.Tensor) or value.shape != shape:
                    actual = getattr(value, "shape", type(value).__name__)
                    error_msgs.append(f"size mismatch for {key}: expected {shape}, got {actual}")
                    continue

                current = getattr(self, name)
                device = current.device if current is not None else self._initial_device
                if device is None or device.type == "meta":
                    device = value.device
                if name == "weight" and is_fusionrt_tensor(value):
                    value = value.to(device=device)
                elif isinstance(value, QuantizedTensor):
                    error_msgs.append(f"Unsupported quantized parameter at {key}.")
                    continue
                else:
                    dtype = getattr(self, f"{name}_comfy_model_dtype")
                    if current is not None and not is_fusionrt_tensor(current):
                        dtype = current.dtype
                    if dtype is None:
                        dtype = value.dtype if local_metadata.get("assign_to_params_buffers") else torch.get_default_dtype()
                    value = value.to(device=device, dtype=dtype)
                setattr(self, name, nn.Parameter(value, requires_grad=False))

        def _apply(self, fn, recurse=True):
            if self.weight is None:
                metadata = fn(torch.empty(0, device=self._initial_device, dtype=self.weight_comfy_model_dtype))
                self._initial_device = metadata.device
                self.weight_comfy_model_dtype = metadata.dtype
                self.bias_comfy_model_dtype = metadata.dtype
            if is_fusionrt_tensor(self.weight):
                return ops._quantized_apply(self, fn, recurse=recurse)
            return super()._apply(fn, recurse=recurse)

        def forward_comfy_cast_weights(self, input):
            if self.weight is None:
                raise RuntimeError("FusionRT Linear is missing its checkpoint weight.")
            if not is_fusionrt_tensor(self.weight):
                return super().forward_comfy_cast_weights(input)
            if self.weight_function:
                raise RuntimeError("Packed FusionRT weights require the FusionRT LoRA Bypass node for LoRA patches.")
            params = self.weight.params
            _require_packed_cuda_device(input.device)
            with ops.CastBiasWeightContext(
                self, input=None, dtype=self.weight.dtype, device=input.device,
                bias_dtype=input.dtype, offloadable=True,
            ) as (weight, bias):
                # The native CPU fallback may resolve a VBAR weight to dense.
                if not is_fusionrt_tensor(weight):
                    _guard_dense_fallback(input.device, params, "the host supplied a dense Linear weight")
                    return F.linear(input, weight.to(dtype=input.dtype), bias)
                if not weight.params.is_transposed and _can_run_packed(input, weight):
                    return _packed_linear(input, weight, bias)
                return _dequantized_linear(input, weight, bias)

        def forward(self, input):
            ops.run_every_op()
            return self.forward_comfy_cast_weights(input)


@dataclass(frozen=True)
class LoRABypassRecord:
    A: torch.Tensor
    B: torch.Tensor
    strength: float
    alpha: float | None = None
    slice_start: int | None = None
    slice_len: int | None = None

    def validate(self, module, key):
        for factor in (self.A, self.B):
            if (
                not isinstance(factor, torch.Tensor)
                or isinstance(factor, QuantizedTensor)
                or factor.layout != torch.strided
                or not factor.is_floating_point()
            ):
                raise ValueError(f"LoRA for {key} requires dense floating factors A and B.")
        rank = self.A.shape[0] if self.A.ndim == 2 else 0
        sliced = self.slice_start is not None or self.slice_len is not None
        rows = module.out_features
        if sliced:
            if (
                type(self.slice_start) is not int
                or type(self.slice_len) is not int
                or self.slice_start < 0
                or self.slice_len <= 0
                or self.slice_start + self.slice_len > rows
            ):
                raise ValueError(f"Invalid LoRA output slice for {key}.")
            rows = self.slice_len
        if (
            rank <= 0
            or self.A.shape != (rank, module.in_features)
            or self.B.shape != (rows, rank)
        ):
            raise ValueError(f"LoRA for {key} requires floating factors A[r,{module.in_features}] and B[{rows},r].")
        if not math.isfinite(self.strength) or (self.alpha is not None and not math.isfinite(self.alpha)):
            raise ValueError(f"LoRA strength and alpha must be finite for {key}.")

    def apply(self, x, output):
        a = self.A.to(device=x.device, dtype=x.dtype, non_blocking=True)
        b = self.B.to(device=x.device, dtype=x.dtype, non_blocking=True)
        scale = self.strength if self.alpha is None else self.strength * (self.alpha / a.shape[0])
        hidden = F.linear(x, a)
        if hidden.dtype != output.dtype:
            hidden = hidden.to(dtype=output.dtype)
        if b.dtype != output.dtype:
            b = b.to(dtype=output.dtype)
        can_inplace = not (torch.is_grad_enabled() and (output.requires_grad or hidden.requires_grad or b.requires_grad))
        if self.slice_start is not None and not can_inplace:
            # The caller's output can be a leaf. A clone keeps its gradient
            # connection while allowing each update to use a bounded delta.
            output = output.clone()
        target = output if self.slice_start is None else output[..., self.slice_start:self.slice_start + self.slice_len]
        if can_inplace and target.is_contiguous() and target.ndim >= 2:
            target.view(-1, target.shape[-1]).addmm_(hidden.reshape(-1, hidden.shape[-1]), b.t(), beta=1.0, alpha=scale)
            return output
        hidden = hidden * scale
        if self.slice_start is not None and target.ndim >= 2:
            rows = max(1, _LORA_DELTA_TILE_BYTES // (target.shape[-1] * target.element_size()))
            if output.is_contiguous():
                start = self.slice_start
                matrices = ((output.view(-1, output.shape[-1])[:, start:start + self.slice_len],
                             hidden.reshape(-1, hidden.shape[-1])),)
            else:
                matrices = ((target[index], hidden[index])
                            for index in product(*(range(extent) for extent in target.shape[:-2])))
            for dst, src in matrices:
                for offset in range(0, dst.shape[0], rows):
                    dst[offset:offset + rows].add_(F.linear(src[offset:offset + rows], b))
            return output
        delta = F.linear(hidden, b)
        if self.slice_start is None:
            if can_inplace:
                return output.add_(delta)
            return output + delta
        target.add_(delta)
        return output


_LORA_ATTACHMENT = "fusionrt_comfy.lora_bypass"


class FusionRTLoRABypassManager:
    def __init__(self, records):
        self.records = {path: tuple(items) for path, items in records.items()}
        self.injection_key = f"{_LORA_ATTACHMENT}.{uuid.uuid4().hex}"
        self._active = WeakKeyDictionary()

    @staticmethod
    def _check_module(patcher, module, path):
        if not isinstance(module, FusionRTOps.Linear) or not is_fusionrt_tensor(module.weight):
            from . import nodes

            tensor_class = nodes._ggml_tensor_class(module)
            if (
                tensor_class is None
                or not nodes._get_apply_injection(patcher)
                or not nodes._raw_ggml_weight(module, tensor_class, ops_bridge, ops_bridge.FORMAT_IDS)
                or not nodes._dense_bias(module)[0]
                or nodes._has_ggml_patches(patcher, path, module)
            ):
                raise ValueError(f"LoRA bypass target {path} requires a FusionRT packed Linear or an eligible Apply FusionRT Ops layer.")
        if "forward" in vars(module) or module._forward_hooks or module._forward_pre_hooks:
            raise ValueError(f"LoRA bypass target {path} already has a forward override or hook.")
        if module.weight_function:
            raise ValueError(f"LoRA bypass target {path} already has a weight transform.")

    @staticmethod
    def _forward(base_forward, records):
        def forward(_module, input):
            output = base_forward(input)
            for record in records:
                output = record.apply(input, output)
            return output
        return forward

    def inject(self, patcher):
        model = patcher.model
        if model in self._active:
            return
        installed = []
        try:
            for path, records in self.records.items():
                module = model.get_submodule(path)
                self._check_module(patcher, module, path)
                forward = MethodType(self._forward(module.forward, records), module)
                module.forward = forward
                installed.append((ref(module), ref(forward)))
        except BaseException:
            self._restore(installed)
            raise
        self._active[model] = installed

    @staticmethod
    def _restore(installed):
        for module_ref, forward_ref in reversed(installed):
            module = module_ref()
            forward = forward_ref()
            if module is not None and forward is not None and vars(module).get("forward") is forward:
                del module.forward

    def eject(self, patcher):
        self._restore(self._active.pop(patcher.model, ()))


def _bypass_injection(manager, apply):
    if apply is None:
        return PatcherInjection(manager.inject, manager.eject)

    def inject(patcher):
        apply.inject(patcher)
        try:
            manager.inject(patcher)
        except BaseException:
            apply.eject(patcher)
            raise

    def eject(patcher):
        try:
            manager.eject(patcher)
        finally:
            apply.eject(patcher)

    return PatcherInjection(inject, eject)


def attach_lora_bypass(model, records):
    """Clone a patcher and append packed Linear LoRAs keyed by module path."""
    with model.use_ejected():
        previous = model.get_attachment(_LORA_ATTACHMENT)
        stack = previous.records.copy() if previous is not None else {}
        for path, items in records.items():
            module = model.model.get_submodule(path)
            FusionRTLoRABypassManager._check_module(model, module, path)
            staged = []
            for record in items:
                record.validate(module, path)
                staged.append(replace(
                    record,
                    A=record.A.detach().to(model.offload_device),
                    B=record.B.detach().to(model.offload_device),
                ))
            stack[path] = stack.get(path, ()) + tuple(staged)
        clone = model.clone()
        if records:
            from .nodes import _APPLY_KEY, _get_apply_injection

            manager = FusionRTLoRABypassManager(stack)
            apply = _get_apply_injection(clone)
            if apply is not None:
                clone.set_attachments(_APPLY_KEY, apply)
                clone.remove_injections(_APPLY_KEY)
            if previous is not None:
                clone.remove_injections(previous.injection_key)
            clone.set_attachments(_LORA_ATTACHMENT, manager)
            clone.set_injections(manager.injection_key, [_bypass_injection(manager, apply)])
    return clone
