"""Python entry points for the FusionRT packed-weight extension."""

from importlib import import_module
from operator import index

import torch


# FusionRT DType IDs and GGML qtype IDs are distinct, even for the same format.
# Name, DType ID, GGML ID, logical block size, bytes per block, INT8 MMQ.
_FORMATS = (
    ("Q4_0",     4,   2,  32,  18, False),
    ("Q4_1",     7,   3,  32,  20, False),
    ("Q8_0",     3,   8,  32,  34, False),
    ("Q2_K",    16,  10, 256,  84, False),
    ("Q3_K",    17,  11, 256, 110, False),
    ("Q4_K",     8,  12, 256, 144, True),
    ("Q5_K",    10,  13, 256, 176, True),
    ("Q6_K",     9,  14, 256, 210, True),
    ("Q4_A",    11, None, 256, 144, True),
    ("Q4_KA",   14, None, 256, 144, True),
    ("Q8_A",    12, None, 256, 272, True),
    ("Q6_A",    15, None, 256, 224, True),
    ("IQ2_XXS", 18,  16, 256,  66, False),
    ("IQ2_XS",  19,  17, 256,  74, False),
    ("IQ3_XXS", 20,  18, 256,  98, False),
    ("IQ4_NL",  21,  20,  32,  18, True),
    ("IQ3_S",   22,  21, 256, 110, False),
    ("IQ4_XS",  23,  23, 256, 136, True),
    ("TQ1_0",   24,  34, 256,  54, True),
    ("TQ2_0",   25,  35, 256,  66, True),
    ("MXFP4",   26,  39,  32,  17, True),
    ("Q2_0",    27,  42,  64,  18, True),
    ("PQ2_0",   28, 142, 128,  34, True),
    ("PTQ1_0",  29, 143, 128,  28, True),
)

FORMAT_IDS: dict[str, int] = {name: format_id for name, format_id, *_ in _FORMATS}
GGML_QTYPE_TO_FORMAT: dict[int, str] = {
    ggml_id: name for name, _, ggml_id, *_ in _FORMATS if ggml_id is not None
}
FORMAT_SPECS: dict[str, dict] = {
    name: dict(format_id=format_id, ggml_id=ggml_id, block_size=block_size,
               block_bytes=block_bytes, int8_mmq=int8_mmq)
    for name, format_id, ggml_id, block_size, block_bytes, int8_mmq in _FORMATS
}
_FORMAT_NAMES = {format_id: name for name, format_id in FORMAT_IDS.items()}
_REPACK_TARGETS = {"Q4_0": "Q4_A", "Q8_0": "Q8_A", "Q4_K": "Q4_KA", "Q6_K": "Q6_A"}

try:
    _C = import_module("._C", __package__)
except (ImportError, OSError) as exc:
    _C = None
    _LOAD_ERROR = str(exc)
else:
    _LOAD_ERROR = None


def row_bytes_for(storage_format: str, in_features: int) -> int:
    spec = FORMAT_SPECS[storage_format]
    in_features = index(in_features)
    block_size = spec["block_size"]
    if in_features <= 0 or in_features % block_size:
        raise ValueError(f"in_features must be a positive multiple of {block_size} for {storage_format}")
    return in_features // block_size * spec["block_bytes"]


def is_available() -> bool:
    return _C is not None


def load_error() -> str | None:
    return _LOAD_ERROR


def _require_extension():
    if _C is None:
        raise RuntimeError(
            "FusionRT extension unavailable. Run `python setup.py build_ext --inplace` "
            f"with ComfyUI's Python. Import error: {_LOAD_ERROR}"
        )
    return _C


def _cuda_device_index(device):
    if isinstance(device, int):
        device_index = device
    else:
        device = torch.device("cuda" if device is None else device)
        if device.type != "cuda":
            raise ValueError("FusionRT requires a CUDA device")
        device_index = device.index
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if device_index is None:
        return torch.cuda.current_device()
    if not 0 <= device_index <= 2**31 - 1:
        raise ValueError("Invalid CUDA device index")
    return device_index


def _legacy_cuda_unsupported_reason(device_index):
    major, minor = torch.cuda.get_device_capability(device_index)
    return "" if (major, minor) >= (8, 0) else f"FusionRT MMQ kernels require sm_80+ (got sm_{major}{minor})"


def is_cuda_device_supported(device=None) -> bool:
    if _C is None:
        return False
    try:
        device_index = _cuda_device_index(device)
        check = getattr(_C, "is_cuda_device_supported", None)
        return check(device_index) if check is not None else not _legacy_cuda_unsupported_reason(device_index)
    except (AssertionError, IndexError, RuntimeError, TypeError, ValueError):
        return False


def cuda_device_unsupported_reason(device=None) -> str:
    if _C is None:
        return f"FusionRT extension unavailable: {_LOAD_ERROR}"
    try:
        device_index = _cuda_device_index(device)
        explain = getattr(_C, "cuda_device_unsupported_reason", None)
        if explain is not None:
            return explain(device_index)
        if not is_cuda_device_supported(device_index):
            return (_legacy_cuda_unsupported_reason(device_index)
                    or "FusionRT extension has no compatible CUDA image for this device")
        return ""
    except (AssertionError, IndexError, RuntimeError, TypeError, ValueError) as exc:
        return str(exc)


def supported_formats() -> dict[str, dict]:
    if _C is None:
        return {
            name: dict(spec, name=name, repacked_target=_REPACK_TARGETS.get(name))
            for name, spec in FORMAT_SPECS.items()
        }
    return {entry["name"]: entry for entry in _C.supported_format_table()}


def repacked_format(src_format: str, out_features: int, in_features: int, allow_q6_a: bool = False) -> str:
    dst_id = _require_extension().repacked_format(FORMAT_IDS[src_format], out_features, in_features, allow_q6_a)
    return _FORMAT_NAMES[dst_id]


def repack_weight_cpu(
    src_u8: torch.Tensor,
    src_format: str,
    out_features: int,
    in_features: int,
    dst_format: str | None = None,
    allow_q6_a: bool = False,
) -> tuple[torch.Tensor, str]:
    if dst_format is None:
        dst_format = repacked_format(src_format, out_features, in_features, allow_q6_a)
    packed = _require_extension().repack_weight_cpu(
        src_u8, FORMAT_IDS[src_format], out_features, in_features, FORMAT_IDS[dst_format]
    )
    return packed, dst_format


def quantized_linear(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_features: int,
    storage_format: str,
) -> torch.Tensor:
    return _require_extension().quantized_linear(x, packed_weight, bias, out_features, FORMAT_IDS[storage_format])


def dequantize_weight(
    packed_weight: torch.Tensor,
    storage_format: str,
    out_features: int,
    in_features: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return _require_extension().dequantize_weight(packed_weight, FORMAT_IDS[storage_format], out_features, in_features, dtype)


def nvfp4_device_supported(device: torch.device | str | int | None = None) -> bool:
    check = getattr(_C, "nvfp4_device_supported", None)
    if check is None:
        return False
    try:
        return check(_cuda_device_index(device))
    except (RuntimeError, TypeError, ValueError):
        return False


def nvfp4_swizzled_scale_bytes(rows: int, cols: int) -> int:
    """Return the padded byte count for a logical NVFP4 matrix."""
    return _require_extension().nvfp4_swizzled_scale_bytes(rows, cols)


def nvfp4_quantize_2d(x: torch.Tensor, global_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return high-nibble-first uint8 qdata and a flat uint8 swizzled scale buffer."""
    return _require_extension().nvfp4_quantize_2d(x, global_scale)


def nvfp4_swizzle_scales(linear_scales: torch.Tensor) -> torch.Tensor:
    """Swizzle [rows, cols / 16] UE4M3 scales into a flat uint8 cuBLASLt buffer."""
    return _require_extension().nvfp4_swizzle_scales(linear_scales)


def nvfp4_dequantize_2d(
    qdata: torch.Tensor,
    swizzled_scales: torch.Tensor,
    global_scale: float,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return _require_extension().nvfp4_dequantize_2d(qdata, swizzled_scales, global_scale, dtype)


def nvfp4_linear(
    x: torch.Tensor,
    w_qdata: torch.Tensor,
    w_scales_swizzled: torch.Tensor,
    w_global_scale: float,
    bias: torch.Tensor | None = None,
    x_global_scale: float = 0.0,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Use native FP4 GEMM, with on-device amax scaling when x_global_scale <= 0."""
    return _require_extension().nvfp4_linear(x, w_qdata, w_scales_swizzled, w_global_scale, bias, x_global_scale, dtype)


def nvfp4_linear_bf16(x, qdata, scales, weight_scale, input_scale):
    return nvfp4_linear(x, qdata, scales, weight_scale, x_global_scale=input_scale, dtype=torch.bfloat16)


def nvfp4_linear_fp16(x, qdata, scales, weight_scale, input_scale):
    return nvfp4_linear(x, qdata, scales, weight_scale, x_global_scale=input_scale, dtype=torch.float16)
