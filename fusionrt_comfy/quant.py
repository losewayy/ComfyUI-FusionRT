"""Comfy Kitchen layout, Linear implementation, and scoped additive LoRA."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, replace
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


@dataclass(frozen=True)
class FusionRTGGUFParams:
    orig_shape: tuple[int, int]
    orig_dtype: torch.dtype
    storage_format: str
    row_bytes: int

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
        ):
            raise ValueError("Incompatible FusionRT packed weight copy.")


class FusionRTGGUFLayout(QuantizedLayout):
    Params = FusionRTGGUFParams

    @classmethod
    def quantize(cls, tensor, **kwargs):
        raise NotImplementedError("Load packed weights with the FusionRT GGUF loader to use this layout.")

    @classmethod
    def dequantize(cls, qdata, params):
        out_features, in_features = params.orig_shape
        source = qdata if qdata.device.type in ("cuda", "cpu") else qdata.cpu()
        return ops_bridge.dequantize_weight(
            source, params.storage_format, out_features, in_features, params.orig_dtype
        ).to(device=qdata.device)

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
    params = FusionRTGGUFParams(tuple(orig_shape), orig_dtype, storage_format, row_bytes)
    return QuantizedTensor(qdata_u8, _LAYOUT_NAME, params)


def is_fusionrt_tensor(t) -> bool:
    return isinstance(t, QuantizedTensor) and t._layout_cls == _LAYOUT_NAME


def _can_run_packed(input, weight):
    return (
        input.is_cuda
        and weight.device == input.device
        and input.dtype in _LINEAR_DTYPES
        and input.layout == torch.strided
        and input.ndim > 0
        and input.shape[-1] == weight.shape[1]
        and weight.shape[0] <= _MAX_CUDA_OUT
        and weight.shape[1] <= _MAX_CUDA_IN
        and input.numel() // weight.shape[1] <= _MAX_CUDA_IN
        and weight.params.storage_format in ops_bridge.FORMAT_IDS
        and ops_bridge.is_cuda_device_supported(input.device)
    )


def _aligned_packed_bytes(qdata: torch.Tensor) -> torch.Tensor:
    qdata = qdata.contiguous()
    # A contiguous view can still have an unaligned storage offset.
    return qdata if qdata.data_ptr() % 16 == 0 else qdata.clone()


def _dequantized_linear(input, weight, bias):
    params = weight.params
    out_features, in_features = params.orig_shape
    qdata = weight._qdata
    if qdata.device.type not in ("cuda", "cpu"):
        qdata = qdata.cpu()
    dense = ops_bridge.dequantize_weight(
        qdata, params.storage_format, out_features, in_features, input.dtype
    )
    return F.linear(input, dense.to(device=input.device), bias)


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
    if _can_run_packed(input, weight):
        return ops_bridge.quantized_linear(
            input, _aligned_packed_bytes(weight._qdata), bias, weight.shape[0], weight.params.storage_format
        )
    return _dequantized_linear(input, weight, bias)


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
            with ops.CastBiasWeightContext(
                self, input=None, dtype=self.weight.dtype, device=input.device,
                bias_dtype=input.dtype, offloadable=True,
            ) as (weight, bias):
                if _can_run_packed(input, weight):
                    return ops_bridge.quantized_linear(
                        input, _aligned_packed_bytes(weight._qdata), bias, self.out_features, weight.params.storage_format
                    )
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
        a = self.A.to(device=x.device, dtype=x.dtype)
        b = self.B.to(device=x.device, dtype=x.dtype)
        scale = self.strength if self.alpha is None else self.strength * (self.alpha / a.shape[0])
        delta = (F.linear(F.linear(x, a), b) * scale).to(dtype=output.dtype)
        if self.slice_start is None:
            return output + delta
        output[..., self.slice_start:self.slice_start + self.slice_len].add_(delta)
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
                or not nodes._raw_ggml_weight(module, tensor_class, ops_bridge, ops_bridge.supported_formats())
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
    if model.is_dynamic():
        raise ValueError("FusionRT LoRA bypass requires a non-dynamic GGUF patcher. Reload with FusionRT GGUF Loader.")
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
