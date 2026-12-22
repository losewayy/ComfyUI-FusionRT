"""Python entry points for the FusionRT CUDA extension."""

import json
import logging
import os
import sys
import sysconfig
from collections import Counter
from functools import lru_cache
from importlib import import_module
from operator import index

import torch

from ._build_fingerprint import fusionrt_source_dir, source_fingerprint

_LOG = logging.getLogger(__name__)
_NATIVE_BRIDGE_ABI_VERSION = 1


@lru_cache(maxsize=32)
def report_host_fallback(route: str, reason: str) -> None:
    """Log the first live fallback for a route and reason in this process."""
    _LOG.info("FusionRT %s is using the host implementation for some calls (%s).", route, reason)


# The parser can identify GGUF rows without loading a CUDA extension.
# Native dtype IDs, repack targets, and kernel eligibility come from FusionRT.
_GGUF_GEOMETRY = (
    ("Q4_0",     2,  32,  18),
    ("Q4_1",     3,  32,  20),
    ("Q8_0",     8,  32,  34),
    ("Q2_K",    10, 256,  84),
    ("Q3_K",    11, 256, 110),
    ("Q4_K",    12, 256, 144),
    ("Q5_K",    13, 256, 176),
    ("Q6_K",    14, 256, 210),
    ("IQ2_XXS", 16, 256,  66),
    ("IQ2_XS",  17, 256,  74),
    ("IQ2_S",   22, 256,  82),
    ("IQ3_XXS", 18, 256,  98),
    ("IQ4_NL",  20,  32,  18),
    ("IQ3_S",   21, 256, 110),
    ("IQ4_XS",  23, 256, 136),
    ("TQ1_0",   34, 256,  54),
    ("TQ2_0",   35, 256,  66),
    ("MXFP4",   39,  32,  17),
    ("Q2_0",    42,  64,  18),
    ("PQ2_0",  142, 128,  34),
    ("PTQ1_0", 143, 128,  28),
    ("IQ1_S",   19, 256,  50),
    ("IQ1_M",   29, 256,  56),
    ("Q8_K",    15, 256, 292),
    ("NVFP4",   40,  64,  36),
    ("F8_E4M3", 43,   1,   1),
)


def _fallback_format_table():
    return [
        dict(name=name, ggml_id=ggml_id, block_size=block_size, block_bytes=block_bytes)
        for name, ggml_id, block_size, block_bytes in _GGUF_GEOMETRY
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


def _runtime_identity():
    return {
        "python_abi": sysconfig.get_config_var("SOABI") or sys.implementation.cache_tag,
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "cxx11_abi": None if os.name == "nt" else int(torch.compiled_with_cxx11_abi()),
    }


def _runtime_build_error(extension):
    abi = getattr(extension, "fusionrt_bridge_abi_version", None)
    if type(abi) is not int or abi != _NATIVE_BRIDGE_ABI_VERSION:
        return f"FusionRT extension ABI {abi!r} is incompatible with bridge ABI {_NATIVE_BRIDGE_ABI_VERSION}."
    load_manifest = getattr(extension, "fusionrt_build_manifest", None)
    if not callable(load_manifest):
        return "FusionRT extension has no build manifest. Rebuild the extension."
    try:
        manifest = json.loads(load_manifest())
    except (TypeError, ValueError):
        return "FusionRT extension has an invalid build manifest."
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "fusionrt.comfy_build.v1":
        return "FusionRT extension has an unsupported build manifest."
    mismatch = [f"{key} (built {manifest.get(key)!r}, running {value!r})"
                for key, value in _runtime_identity().items() if key not in manifest or manifest[key] != value]
    return f"FusionRT extension has an incompatible runtime: {', '.join(mismatch)}." if mismatch else None


try:
    _C = import_module("._C", __package__)
except (ImportError, OSError) as exc:
    _C = None
    _LOAD_ERROR = str(exc)
else:
    _LOAD_ERROR = _runtime_build_error(_C)
    if _LOAD_ERROR:
        _C = None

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


def fusionrt_build_manifest() -> dict | None:
    """Return the toolchain manifest embedded in the native extension."""
    manifest = getattr(_C, "fusionrt_build_manifest", None)
    return json.loads(manifest()) if manifest is not None else None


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
    # A commit outside fusionrt_ops changes HEAD but leaves the source digest intact.
    if compiled.split(" sha256=", 1)[-1] != current.split(" sha256=", 1)[-1]:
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
    return {name: spec.copy() for name, spec in _native_specs.items()}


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
    if type(dst_id) is not int or dst_id not in _FORMAT_NAMES:
        raise RuntimeError(f"FusionRT selected an unavailable repack format for {src_format}: {dst_id!r}. Rebuild the extension.")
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
ATTENTION_FP8_PV = 1 << 2


@lru_cache(maxsize=32)
def _attention_caps(check, device_index):
    return int(check(device_index))


def attention_capabilities(device) -> int:
    check = getattr(_C, "attention_capabilities", None)
    if check is None or not callable(getattr(_C, "attention_noncausal", None)):
        return 0
    try:
        caps = _attention_caps(check, _cuda_device_index(device))
        if not callable(getattr(_C, "attention_noncausal_fp8_pv", None)):
            caps &= ~ATTENTION_FP8_PV
        return caps
    except (AssertionError, IndexError, RuntimeError, TypeError, ValueError):
        return 0


def attention_noncausal(q, k, v, *, scale=0.0, lowprec=False):
    """Submit BHLD attention on the current CUDA stream; None means unsupported."""
    run = getattr(_C, "attention_noncausal", None)
    return run(q, k, v, scale, lowprec) if run is not None else None


def attention_noncausal_fp8_pv(q, k, v, *, scale=0.0):
    """Submit experimental INT8 QK + E4M3 PV to the current CUDA stream."""
    run = getattr(_C, "attention_noncausal_fp8_pv", None)
    return run(q, k, v, scale) if run is not None else None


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
    *,
    round_dynamic_scale: bool = False,
) -> torch.Tensor:
    """Use native FP4 GEMM, with on-device amax scaling when x_global_scale <= 0."""
    return _require_extension().nvfp4_linear(
        x, w_qdata, w_scales_swizzled, w_global_scale, bias, x_global_scale, dtype,
        round_dynamic_scale=round_dynamic_scale,
    )


def nvfp4_linear_bf16(x, qdata, scales, weight_scale, input_scale):
    return nvfp4_linear(
        x, qdata, scales, weight_scale, x_global_scale=input_scale or 0.0, dtype=torch.bfloat16,
        round_dynamic_scale=input_scale is None,
    )


def nvfp4_linear_fp16(x, qdata, scales, weight_scale, input_scale):
    return nvfp4_linear(
        x, qdata, scales, weight_scale, x_global_scale=input_scale or 0.0, dtype=torch.float16,
        round_dynamic_scale=input_scale is None,
    )
