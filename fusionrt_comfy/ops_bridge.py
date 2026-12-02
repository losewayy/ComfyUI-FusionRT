"""Python entry points for the FusionRT CUDA extension."""

import logging
from collections import Counter
from functools import lru_cache
from importlib import import_module
from operator import index

import torch

from ._build_fingerprint import fusionrt_source_dir, source_fingerprint

_LOG = logging.getLogger(__name__)

# GGUF geometry remains available even when the extension cannot run a format.
# FusionRT DType IDs and GGML qtype IDs are distinct, even for the same format.
# Name, DType ID, GGML ID, logical block size, bytes per block, INT8 MMQ.
_FALLBACK_FORMATS = (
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
    ("IQ2_S",   31,  22, 256,  82, False),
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
    ("IQ1_S",   32,  19, 256,  50, True),
    ("IQ1_M",   33,  29, 256,  56, False),
    ("Q8_K",    34,  15, 256, 292, True),
    ("NVFP4",   35,  40,  64,  36, False),
    ("F8_E4M3", 36,  43,   1,   1, False),
    ("F8_E5M2", 37, None,  1,   1, False),
    ("NVFP4_SCALED", 38, None, 64, 40, False),
)


def _fallback_format_table():
    repack_targets = {"Q4_0": "Q4_A", "Q8_0": "Q8_A", "Q4_K": "Q4_KA", "Q5_K": "Q5_KA", "Q6_K": "Q6_A"}
    return [
        dict(name=name, format_id=format_id, ggml_id=ggml_id, block_size=block_size,
             block_bytes=block_bytes, int8_mmq=int8_mmq, repacked_target=repack_targets.get(name))
        for name, format_id, ggml_id, block_size, block_bytes, int8_mmq in _FALLBACK_FORMATS
    ]


def _native_format_table(extension, fallback):
    if extension is None:
        return {}
    known_qtypes = {spec["ggml_id"]: name for name, spec in fallback.items() if spec["ggml_id"] is not None}
    geometry_fields = ("ggml_id", "block_size", "block_bytes")

    for export in ("supported_formats", "supported_format_table"):
        read_table = getattr(extension, export, None)
        if not callable(read_table):
            continue
        try:
            rows = read_table()
        except (RuntimeError, TypeError, ValueError):
            continue
        if not isinstance(rows, (list, tuple)):
            continue

        candidates = []
        for row in rows:
            if not isinstance(row, dict) or not {
                "name", "format_id", "int8_mmq", "repacked_target", *geometry_fields
            } <= row.keys():
                continue
            name, format_id, qtype = row["name"], row["format_id"], row["ggml_id"]
            target = row["repacked_target"]
            if (
                not isinstance(name, str) or not name
                or type(format_id) is not int or not 0 <= format_id <= 2**31 - 1
                or (qtype is not None and (type(qtype) is not int or qtype < 0))
                or any(type(row[key]) is not int or row[key] <= 0 for key in geometry_fields[1:])
                or type(row["int8_mmq"]) is not bool
                or (target is not None and not isinstance(target, str))
                or (name in fallback and any(row[key] != fallback[name][key] for key in geometry_fields))
                or known_qtypes.get(qtype, name) != name
            ):
                continue
            candidates.append(row)

        names = Counter(row["name"] for row in candidates)
        ids = Counter(row["format_id"] for row in candidates)
        qtypes = Counter(row["ggml_id"] for row in candidates if row["ggml_id"] is not None)
        valid = {
            row["name"]: row.copy() for row in candidates
            if names[row["name"]] == ids[row["format_id"]] == 1 and qtypes[row["ggml_id"]] <= 1
        }
        if len(valid) != len(rows):
            _LOG.warning("Ignored invalid or ambiguous FusionRT format table entries.")
        if valid:
            return valid

    _LOG.warning("FusionRT extension has no usable packed-weight format table. GGUF parsing metadata remains available.")
    return {}


try:
    _C = import_module("._C", __package__)
except (ImportError, OSError) as exc:
    _C = None
    _LOAD_ERROR = str(exc)
else:
    _LOAD_ERROR = None

_fallback_specs = {entry["name"]: entry for entry in _fallback_format_table()}
_native_specs = _native_format_table(_C, _fallback_specs)
FORMAT_SPECS: dict[str, dict] = _fallback_specs | _native_specs
GGML_QTYPE_TO_FORMAT: dict[int, str] = {
    spec["ggml_id"]: name for name, spec in FORMAT_SPECS.items() if spec["ggml_id"] is not None
}
FORMAT_IDS: dict[str, int] = {name: spec["format_id"] for name, spec in _native_specs.items()}
_FORMAT_NAMES = {format_id: name for name, format_id in FORMAT_IDS.items()}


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


def fusionrt_build_fingerprint() -> str | None:
    """Identify the FusionRT sources compiled into the loaded extension."""
    fingerprint = getattr(_C, "fusionrt_build_fingerprint", None)
    return fingerprint() if fingerprint is not None else None


def _log_build_fingerprint():
    compiled = fusionrt_build_fingerprint()
    if compiled is None:
        _LOG.warning("FusionRT extension has no build fingerprint. Rebuild with `python setup.py build_ext --inplace`.")
        return
    _LOG.info("FusionRT compiled build: %s", compiled)
    try:
        source_dir = fusionrt_source_dir()
        if not (source_dir / "CMakeLists.txt").is_file():
            return
        current = source_fingerprint(source_dir)
    except OSError as exc:
        _LOG.debug("Could not fingerprint the local FusionRT sources (%s, errno %s).",
                   type(exc).__name__, exc.errno)
        return
    if compiled != current:
        _LOG.warning(
            "FusionRT extension build (%s) differs from local sources (%s). "
            "Rebuild with `python setup.py build_ext --inplace` and restart ComfyUI.",
            compiled, current,
        )


if _C is not None:
    _log_build_fingerprint()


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
    return {name: spec.copy() for name, spec in FORMAT_SPECS.items()}


def _native_format_id(storage_format: str) -> int:
    format_id = FORMAT_IDS.get(storage_format)
    if format_id is None:
        raise RuntimeError(f"FusionRT extension does not advertise weight format {storage_format}.")
    return format_id


def repacked_format(src_format: str, out_features: int, in_features: int, allow_q6_a: bool = False) -> str:
    native = _require_extension()
    src_id = _native_format_id(src_format)
    select = getattr(native, "repacked_format", None)
    if not callable(select) or not callable(getattr(native, "repack_weight_cpu", None)):
        return src_format
    dst_id = select(src_id, out_features, in_features, allow_q6_a)
    return _FORMAT_NAMES.get(dst_id, src_format) if type(dst_id) is int else src_format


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
    native = _require_extension()
    src_id, dst_id = _native_format_id(src_format), _native_format_id(dst_format)
    packed = native.repack_weight_cpu(src_u8, src_id, out_features, in_features, dst_id)
    return packed, dst_format


def quantized_linear(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_features: int,
    storage_format: str,
) -> torch.Tensor:
    native = _require_extension()
    format_id = _native_format_id(storage_format)
    return native.quantized_linear(x, packed_weight, bias, out_features, format_id)


def dequantize_weight(
    packed_weight: torch.Tensor,
    storage_format: str,
    out_features: int,
    in_features: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    native = _require_extension()
    format_id = _native_format_id(storage_format)
    return native.dequantize_weight(packed_weight, format_id, out_features, in_features, dtype)


ATTENTION_NATIVE = 1 << 0
ATTENTION_INT8_QK = 1 << 1


@lru_cache(maxsize=32)
def _attention_caps(check, device_index):
    return int(check(device_index))


def attention_capabilities(device) -> int:
    check = getattr(_C, "attention_capabilities", None)
    if check is None or not callable(getattr(_C, "attention_noncausal", None)):
        return 0
    try:
        return _attention_caps(check, _cuda_device_index(device))
    except (AssertionError, IndexError, RuntimeError, TypeError, ValueError):
        return 0


def attention_noncausal(q, k, v, *, scale=0.0, lowprec=False):
    """Submit BHLD attention on the current CUDA stream; None means unsupported."""
    run = getattr(_C, "attention_noncausal", None)
    return run(q, k, v, scale, lowprec) if run is not None else None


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
