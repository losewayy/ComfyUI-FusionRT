"""GGUF ingestion and ComfyUI model loading for the supported image families."""

from __future__ import annotations

import json
import math
import os
import re
import struct
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import torch

from comfy import lora, lora_convert, model_detection, model_management, sd, utils
from comfy.model_patcher import ModelPatcher, ModelPatcherDynamic, get_key_weight
from comfy.weight_adapter.lora import LoRAAdapter

from . import _extension_unavailable_message, ops_bridge
from .attention import configure_attention
from .ops_bridge import (
    FORMAT_IDS,
    FORMAT_SPECS,
    GGML_QTYPE_TO_FORMAT,
    dequantize_weight,
    repack_weight_cpu,
    repacked_format,
    row_bytes_for,
)
from .quant import FusionRTGGUFLayout, FusionRTOps, LoRABypassRecord, attach_lora_bypass, is_fusionrt_tensor, make_packed_tensor
from .repack_cache import RepackCache

__all__ = [
    "MODEL_POLICIES",
    "LoadReport",
    "FusionRTModelPatcher",
    "is_eligible_packed_linear",
    "load_gguf_diffusion_model",
    "load_gguf_text_encoder",
    "apply_lora_bypass_to_model",
]

_QWEN_DIT = re.compile(
    r"(?:transformer_blocks\.\d+\.(?:attn\.(?:to_[qkv]|to_out\.0)"
    r"|img_mlp\.(?:gate_up|proj|gate_layer|out))|txt_in\.(?:in_layer|out_layer))\.weight"
)
_H3_DIT = re.compile(
    r"(?:(?:token_refiner\.)?blocks\.\d+\.(?:attn\.(?:qkv_proj|out_proj|to_gate_compress)"
    r"|mlp\.fc[12])|condition_proj)\.weight"
)
_MOSS_DIT = re.compile(
    r"(?:layers\.\d+\.proj\.(?:q|k|v|o|qkv|ffn_up_gate|ffn_down)"
    r"|text_embedder\.(?:proj|blocks\.\d+\.(?:qkv|proj|ffn_gate|ffn_up|ffn_down)))\.weight"
)
_QWEN_TEXT = (
    r"(?:self_attn\.(?:[qkvo]_proj|qkv_proj)"
    r"|mlp\.(?:gate_proj|up_proj|gate_up_proj|down_proj))"
)
_TEXT_PREFIX = r"(?:(?:.+\.)?transformer\.)?model\.(?:language_model\.)?layers\.\d+\."
_COMMON_TEXT = re.compile(_TEXT_PREFIX + _QWEN_TEXT + r"\.weight")
_MOSS_TEXT = re.compile(
    _TEXT_PREFIX + rf"(?:{_QWEN_TEXT}|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj))\.weight"
)
_H3_FP32 = re.compile(r"(?:video_patch_proj|audio_patch_proj|final_layer\.(?:video_out|audio_out)|time_embedder\.\w+)\.(?:weight|bias)")
_H3_CURVE = re.compile(r"(?:blocks\.\d+|final_layer)\.adaln_proj\.linear\.(?:weight|bias)")

MODEL_POLICIES = {
    "qwen_image": (_QWEN_DIT, _COMMON_TEXT),
    "minimax": (_H3_DIT, _COMMON_TEXT),
    "minimax_h3_image": (_H3_DIT, _COMMON_TEXT),
    "moss_image": (_MOSS_DIT, _MOSS_TEXT),
}
_FAMILY_ALIASES = {
    "qwen_image_2.1": "qwen_image",
    "qwen_image_21": "qwen_image",
    "qwen_image21": "qwen_image",
    "minimax_h3": "minimax",
    "ph3": "minimax_h3_image",
}
_DETECTOR_FAMILY = {
    "qwen_image": "qwen_image21",
    "minimax": "minimax_h3",
    "minimax_h3_image": "minimax_h3_image",
    "moss_image": "moss_image",
}
_DIT_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.model.", "transformer.")
_INT_MAX = 2**31 - 1


def _family_name(family: str) -> str:
    name = family.lower().replace("-", "_")
    name = _FAMILY_ALIASES.get(name, name)
    if name not in MODEL_POLICIES:
        raise ValueError(f"Unsupported FusionRT GGUF family {family!r}.")
    return name


def _strip_prefix(key, prefixes):
    return next((key[len(prefix):] for prefix in prefixes if key.startswith(prefix)), key)


def _matches_policy(key, family, text_encoder):
    if not text_encoder:
        key = _strip_prefix(key, _DIT_PREFIXES)
    policies = MODEL_POLICIES.values() if family is None else (MODEL_POLICIES[_family_name(family)],)
    return any(policy[text_encoder].fullmatch(key) for policy in policies)


def is_eligible_packed_linear(
    key: str,
    storage_format: str,
    out_features: int,
    in_features: int,
    family: str | None = None,
    *,
    text_encoder: bool | None = None,
) -> bool:
    if storage_format not in FORMAT_SPECS or not (0 < out_features <= _INT_MAX and 0 < in_features <= _INT_MAX):
        return False
    scopes = (False, True) if text_encoder is None else (text_encoder,)
    if not any(_matches_policy(key, family, scope) for scope in scopes):
        return False
    try:
        row_bytes_for(storage_format, in_features)
    except ValueError:
        return False
    return True


@dataclass
class LoadReport:
    eligible: int = 0
    repacked: int = 0
    raw_packed: int = 0
    native_dense: int = 0
    dense_fallback: int = 0
    rejected: int = 0
    by_format: dict[str, int] = field(default_factory=dict)
    dense_fallback_bytes: int = 0
    payload_bytes: int = 0
    repack_cpu_calls: int = 0
    repack_cache_events: dict[str, int] = field(default_factory=dict)
    timings_s: dict[str, float] = field(default_factory=lambda: dict.fromkeys(
        ("headers", "payload_read", "repack_cpu", "dense_decode", "host_install", "cache_lookup", "cache_write"), 0.0,
    ))

    def _record(self, category, storage_format):
        setattr(self, category, getattr(self, category) + 1)
        self.by_format[storage_format] = self.by_format.get(storage_format, 0) + 1

    @contextmanager
    def measure(self, phase):
        start = perf_counter()
        try:
            yield
        finally:
            self.timings_s[phase] += perf_counter() - start

    def _cache_event(self, phase, result):
        name = f"{phase}_{result}"
        self.repack_cache_events[name] = self.repack_cache_events.get(name, 0) + 1


_DENSE_TYPES = {
    0: ("F32", torch.float32),
    1: ("F16", torch.float16),
    24: ("I8", torch.int8),
    25: ("I16", torch.int16),
    26: ("I32", torch.int32),
    27: ("I64", torch.int64),
    28: ("F64", torch.float64),
    30: ("BF16", torch.bfloat16),
}
_GGUF_SCALARS = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
    6: "f", 7: "?", 10: "Q", 11: "q", 12: "d",
}


@dataclass(frozen=True)
class _TensorInfo:
    name: str
    shape: tuple[int, ...]
    storage_shape: tuple[int, ...]
    qtype: int
    offset: int
    nbytes: int
    format_name: str
    row_bytes: int


def _format_geometry(qtype, name):
    if qtype in _DENSE_TYPES:
        format_name, dtype = _DENSE_TYPES[qtype]
        return format_name, 1, dtype.itemsize
    format_name = GGML_QTYPE_TO_FORMAT.get(qtype)
    if format_name is not None:
        spec = FORMAT_SPECS[format_name]
        return format_name, spec["block_size"], spec["block_bytes"]
    try:
        from gguf import GGML_QUANT_SIZES, GGMLQuantizationType

        ggml_type = GGMLQuantizationType(qtype)
        block_size, block_bytes = GGML_QUANT_SIZES[ggml_type]
    except ImportError as exc:
        raise RuntimeError(
            f"GGUF tensor {name!r} uses qtype {qtype}, which requires the Python 'gguf' package. "
            "Run 'python -m pip install gguf' with ComfyUI's Python, then restart ComfyUI."
        ) from exc
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Unsupported GGUF qtype {qtype} for {name!r}.") from exc
    return ggml_type.name, block_size, block_bytes


class _GGUFReader:
    def __init__(self, file):
        self.file = file
        self.size = os.fstat(file.fileno()).st_size
        if self._read(4) != b"GGUF":
            raise ValueError("Expected a GGUF file.")
        version = self._scalar("I")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version or byte order ({version}). Expected little-endian v2/v3.")
        tensor_count, metadata_count = self._unpack("QQ")
        if tensor_count > self.size // 25 or metadata_count > self.size // 13:
            raise ValueError("GGUF header counts exceed the file size.")
        self.metadata = self._metadata(metadata_count)
        alignment = self.metadata.get("general.alignment", 32)
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"Invalid GGUF alignment {alignment!r}.")

        entries = []
        names = set()
        for _ in range(tensor_count):
            name = self._string()
            if not name or name in names:
                raise ValueError(f"Empty or duplicate GGUF tensor name {name!r}.")
            names.add(name)
            ndim = self._scalar("I")
            if ndim > 4:
                raise ValueError(f"Unsupported GGUF tensor rank {ndim} for {name!r}.")
            storage_shape = self._unpack("Q" * ndim)[::-1]
            qtype, offset = self._unpack("IQ")
            shape = self.metadata.get(f"comfy.gguf.orig_shape.{name}", storage_shape)
            if (
                not all(storage_shape)
                or not isinstance(shape, tuple)
                or any(type(x) is not int or x <= 0 for x in shape)
                or math.prod(shape) != math.prod(storage_shape)
            ):
                raise ValueError(f"Invalid original or stored GGUF shape for {name!r}: {shape!r}, {storage_shape}.")
            format_name, block_size, block_bytes = _format_geometry(qtype, name)
            columns = storage_shape[-1] if storage_shape else 1
            if columns % block_size:
                raise ValueError(f"GGUF tensor {name!r} has an unaligned {format_name} row: {columns}.")
            row_bytes = (columns // block_size) * block_bytes
            nbytes = math.prod(storage_shape[:-1]) * row_bytes
            if offset % alignment:
                raise ValueError(f"GGUF tensor {name!r} has an unaligned data offset.")
            entries.append(_TensorInfo(name, shape, storage_shape, qtype, offset, nbytes, format_name, row_bytes))

        self.data_offset = (self.file.tell() + alignment - 1) & -alignment
        end = 0
        for info in sorted(entries, key=lambda item: item.offset):
            if info.offset < end:
                raise ValueError(f"GGUF tensor {info.name!r} overlaps another payload.")
            end = info.offset + info.nbytes
            if self.data_offset + end > self.size:
                raise ValueError(f"Truncated GGUF payload for {info.name!r} ({info.format_name}).")
        self.tensors = entries

    def _read(self, length):
        if length > self.size - self.file.tell():
            raise ValueError("Truncated GGUF header.")
        data = self.file.read(length)
        if len(data) != length:
            raise ValueError("Truncated GGUF header.")
        return data

    def _skip(self, length):
        if length > self.size - self.file.tell():
            raise ValueError("Truncated GGUF metadata.")
        self.file.seek(length, os.SEEK_CUR)

    def _unpack(self, fmt):
        fmt = "<" + fmt
        return struct.unpack(fmt, self._read(struct.calcsize(fmt)))

    def _scalar(self, fmt):
        return self._unpack(fmt)[0]

    def _string(self, keep=True):
        size = self._scalar("Q")
        if keep:
            return self._read(size).decode("utf-8")
        self._skip(size)
        return None

    def _metadata_value(self, kind, keep, depth=0):
        if kind in _GGUF_SCALARS:
            fmt = _GGUF_SCALARS[kind]
            if keep:
                return self._scalar(fmt)
            self._skip(struct.calcsize("<" + fmt))
            return None
        if kind == 8:
            return self._string(keep)
        if kind != 9 or depth >= 8:
            raise ValueError(f"Unsupported GGUF metadata type {kind}.")
        subtype, count = self._unpack("IQ")
        if subtype not in _GGUF_SCALARS and subtype not in (8, 9):
            raise ValueError(f"Unsupported GGUF array element type {subtype}.")
        if not keep and subtype in _GGUF_SCALARS:
            self._skip(struct.calcsize("<" + _GGUF_SCALARS[subtype]) * count)
            return None
        if count > self.size - self.file.tell() or (keep and count > 16):
            raise ValueError("Invalid GGUF metadata array length.")
        if keep:
            return tuple(self._metadata_value(subtype, True, depth + 1) for _ in range(count))
        for _ in range(count):
            self._metadata_value(subtype, False, depth + 1)
        return None

    def _metadata(self, count):
        metadata = {}
        seen = set()
        for _ in range(count):
            name = self._string()
            if name in seen:
                raise ValueError(f"Duplicate GGUF metadata key {name!r}.")
            seen.add(name)
            kind = self._scalar("I")
            keep = name in {"general.architecture", "general.alignment", "config"} or name.startswith("comfy.gguf.orig_shape.")
            value = self._metadata_value(kind, keep)
            if keep:
                metadata[name] = value
        return metadata

    def read_tensor(self, info):
        self.file.seek(self.data_offset + info.offset)
        buffer = bytearray(info.nbytes)
        if self.file.readinto(buffer) != info.nbytes:
            raise ValueError(f"Truncated GGUF payload for {info.name!r}.")
        return torch.frombuffer(buffer, dtype=torch.uint8)


def _diffusion_entries(reader):
    entries = {}
    for info in reader.tensors:
        key = _strip_prefix(info.name, _DIT_PREFIXES)
        if key in entries:
            raise ValueError(f"GGUF diffusion keys collide at {key!r}.")
        entries[key] = info
    keys = entries.keys()
    if "video_patch_proj.weight" in keys and "condition_proj.weight" in keys:
        family = "minimax" if "audio_patch_proj.weight" in keys else "minimax_h3_image"
    elif "shared_block_modulation.weight" in keys or "video_embedder.weight" in keys:
        family = "moss_image"
    elif "txt_in.text_norm.weight" in keys or "transformer_blocks.0.img_mlp.out.weight" in keys:
        family = "qwen_image"
    else:
        arch = reader.metadata.get("general.architecture")
        raise ValueError(f"GGUF architecture {arch!r} has no supported FusionRT diffusion key signature.")
    return entries, family


def _require_host_diffusion(family):
    from comfy import supported_models

    class_name = {
        "minimax": "MiniMaxH3",
        "minimax_h3_image": "MiniMaxH3Image",
        "moss_image": "MOSSImage",
        "qwen_image": "QwenImage21",
    }[family]
    if not hasattr(supported_models, class_name):
        raise RuntimeError(f"Install a ComfyUI host with native {class_name} support to load this GGUF.")


def _minimax_config(entries, family, overrides):
    if not isinstance(overrides, dict):
        raise ValueError("GGUF config.transformer must be an object.")

    image = family == "minimax_h3_image"
    steps = overrides.get("pdd_steps", 1)
    if type(steps) is not int or steps <= 0:
        raise ValueError("GGUF config.transformer.pdd_steps must be a positive integer.")
    patch_size = overrides.get("patch_size", (1, 2, 2))
    if (
        not isinstance(patch_size, (tuple, list)) or len(patch_size) != 3
        or any(type(dim) is not int or dim <= 0 for dim in patch_size)
        or math.prod(patch_size) != 4
    ):
        raise ValueError("GGUF config.transformer.patch_size must have three positive dimensions with volume 4 for native MiniMax detection.")

    streams = ("video",) if image else ("video", "audio")
    for stream in streams:
        key = f"final_layer.{stream}_out.weight"
        divisor = steps * (math.prod(patch_size) if stream == "video" else 1)
        shape = entries[key].shape
        if len(shape) != 2 or shape[0] % divisor:
            raise ValueError(
                f"GGUF config.transformer.pdd_steps={steps} is incompatible with {key!r} "
                f"shape {shape}. The output row count must be divisible by {divisor}."
            )
        project = f"{stream}_patch_proj.weight"
        project_shape = entries[project].shape
        if len(project_shape) != 2 or shape[0] != steps * project_shape[1]:
            raise ValueError(
                f"GGUF config.transformer.pdd_steps={steps} is incompatible with the "
                f"output rows of {key!r} ({shape[0]}) and input channels of {project!r} ({project_shape})."
            )

    if image or "pdd_sigmas" in overrides:
        sigmas = overrides.get("pdd_sigmas")
        if (
            not isinstance(sigmas, list) or len(sigmas) != steps + 1
            or any(type(s) not in (int, float) or not 0 <= s <= 1 for s in sigmas)
            or any(a <= b for a, b in zip(sigmas, sigmas[1:]))
        ):
            raise ValueError(f"GGUF config.transformer.pdd_sigmas must contain {steps + 1} strictly decreasing sigma values in [0, 1].")
    if image and "audio_latents_dim" in overrides:
        raise ValueError("GGUF config.transformer.audio_latents_dim is invalid for the image-only model.")

    # Keep ComfyUI's shape inference, but exclude checkpoint overrides while deriving the expected geometry.
    inferred = model_detection.detect_unet_config(
        entries, "", metadata={"config": json.dumps({"transformer": {"pdd_steps": steps}})},
    )
    expected = {**inferred, "adaln_curve_grid": inferred.get("adaln_curve_grid")}
    for field, value in expected.items():
        if field in overrides and (type(overrides[field]) is not type(value) or overrides[field] != value):
            raise ValueError(f"GGUF config.transformer.{field}={overrides[field]!r} disagrees with tensor headers ({value!r}).")

    def check(field, key, shape):
        if key in entries and entries[key].shape != shape:
            raise ValueError(
                f"GGUF config.transformer.{field} is inconsistent with {key!r}: "
                f"expected shape {shape}, found {entries[key].shape}."
            )

    hidden = inferred["hidden_size"]
    time_dim = inferred["time_embed_dim"]
    inner = inferred["num_attention_heads"] * inferred["attention_head_dim"]
    ffn = inferred["ffn_hidden_size"]
    for stream in streams:
        channels = inferred["latents_dim"] * 4 if stream == "video" else inferred["audio_latents_dim"]
        field = "latents_dim" if stream == "video" else "audio_latents_dim"
        check(field, f"{stream}_patch_proj.weight", (hidden, channels))
        check(field, f"final_layer.{stream}_out.weight", (steps * channels, hidden))
        check("pdd_steps", f"final_layer.{stream}_out.bias", (steps * channels,))
    check("text_dim", "condition_proj.weight", (hidden, inferred["text_dim"]))
    if "time_embed_hidden_size" in inferred:
        check("time_embed_hidden_size", "time_embedder.proj_out.weight", (time_dim, inferred["time_embed_hidden_size"]))
    check("time_embed_dim", "final_layer.adaln_proj.linear.weight", (2 * hidden, time_dim))

    for prefix, field in (("blocks", "num_layers"), ("token_refiner.blocks", "token_refiner_num_layers")):
        pattern = re.compile(re.escape(prefix) + r"\.(\d+)\.")
        indices = {int(match[1]) for key in entries if (match := pattern.match(key))}
        if len(indices) != inferred[field]:
            raise ValueError(f"GGUF config.transformer.{field} requires consecutive layer indices starting at zero.")
        for index in indices:
            block = f"{prefix}.{index}"
            for suffix, shape, geometry in (
                ("attn.qkv_proj.weight", (3 * inner, hidden), "num_attention_heads"),
                ("attn.out_proj.weight", (hidden, inner), "num_attention_heads"),
                ("attn.q_norm.weight", (inferred["attention_head_dim"],), "attention_head_dim"),
                ("attn.k_norm.weight", (inferred["attention_head_dim"],), "attention_head_dim"),
                ("mlp.fc1.weight", (2 * ffn, hidden), "ffn_hidden_size"),
                ("mlp.fc2.weight", (hidden, ffn), "ffn_hidden_size"),
            ):
                check(geometry, f"{block}.{suffix}", shape)
            if prefix == "blocks":
                check("time_embed_dim", f"{block}.adaln_proj.linear.weight", (18 * hidden, time_dim))
                check("gate_compress", f"{block}.attn.to_gate_compress.weight", (inner, hidden))
    return inferred | overrides


def _require_extension_for_headers(tensors):
    if ops_bridge.is_available():
        return
    for info in tensors:
        if info.format_name in FORMAT_SPECS:
            raise RuntimeError(
                f"GGUF tensor {info.name!r} ({info.format_name}) requires the packed-weight extension. "
                + _extension_unavailable_message()
            )


def _packed_entry(key, info, family, text_encoder):
    return (
        info.format_name in FORMAT_IDS and len(info.shape) == 2 and info.shape == info.storage_shape
        and is_eligible_packed_linear(key, info.format_name, *info.shape, family, text_encoder=text_encoder)
    )


def _require_device_for_packed(device, entries, family, text_encoder=False):
    if (
        device.type == "cuda" and not ops_bridge.is_cuda_device_supported(device)
        and any(_packed_entry(key, info, family, text_encoder) for key, info in entries)
    ):
        reason = ops_bridge.cuda_device_unsupported_reason(device)
        raise RuntimeError(f"The FusionRT GGUF loader cannot run packed weights on {device}. {reason}")


def _decode_dense(raw, info, dtype):
    rows = math.prod(info.storage_shape[:-1])
    columns = info.storage_shape[-1]
    output_bytes = rows * columns * dtype.itemsize
    peak_decode_bytes = min(rows * columns * 4, 16 * 1024**2)
    if output_bytes >= 128 * 1024**2 and output_bytes + peak_decode_bytes > model_management.get_free_memory(torch.device("cpu")):
        raise MemoryError(f"Dense conversion of {info.name!r} ({info.format_name}) needs {output_bytes:,} output bytes plus decode workspace.")
    raw = raw.view(rows, info.row_bytes)
    use_bridge = info.format_name in FORMAT_IDS
    if not use_bridge:
        try:
            from gguf import GGMLQuantizationType, dequantize

            qtype = GGMLQuantizationType(info.qtype)
        except ImportError as exc:
            raise RuntimeError(
                f"Dense decoding of {info.name!r} ({info.format_name}) requires the Python 'gguf' package. "
                "Run 'python -m pip install gguf' with ComfyUI's Python, then restart ComfyUI."
            ) from exc
        except ValueError as exc:
            raise ValueError(
                f"No dense decoder for {info.name!r} ({info.format_name}). Build FusionRT or use a checkpoint with native dense tensors."
            ) from exc

    chunk_rows = max(1, peak_decode_bytes // (columns * 4))
    dense = torch.empty((rows, columns), dtype=dtype, device="cpu")
    for start in range(0, rows, chunk_rows):
        part = raw[start:start + chunk_rows]
        if use_bridge:
            chunk = dequantize_weight(part, info.format_name, len(part), columns, dtype)
        else:
            chunk = torch.from_numpy(dequantize(part.numpy(), qtype))
        dense[start:start + len(part)].copy_(chunk)
    return dense.view(info.shape)


def _repack_weight(raw, source, target, n, k, allow_q6_a, cache, report):
    key = None
    if cache is not None:
        with report.measure("cache_lookup"):
            try:
                key = cache.key(memoryview(raw.numpy()).cast("B"), source, target, n, k)
            except RuntimeError:  # NumPy may be unavailable in a minimal host.
                report._cache_event("read", "unavailable")
            else:
                row_bytes = row_bytes_for(target, k)
                payload, result = cache.read(key, n * row_bytes)
                report._cache_event("read", result)
                if payload is not None:
                    packed = torch.frombuffer(payload, dtype=torch.uint8).view(n, row_bytes)
                    # Keep the CPU repacker's base-pointer contract for cached weights.
                    return (packed if packed.data_ptr() % 16 == 0 else packed.clone()), target

    with report.measure("repack_cpu"):
        packed, actual = repack_weight_cpu(raw, source, n, k, dst_format=target, allow_q6_a=allow_q6_a)
    report.repack_cpu_calls += 1
    if key is not None and actual == target:
        with report.measure("cache_write"):
            result = cache.write(key, memoryview(packed.numpy()).cast("B"))
            report._cache_event("write", result)
    return packed, actual


def _materialize(
    reader, entries, family, dtype, report, repack, allow_q6_a, text_encoder=False, *, strict=False, repack_cache=None,
):
    state = {}
    for key, info in entries.items():
        try:
            with report.measure("payload_read"):
                raw = reader.read_tensor(info)
            report.payload_bytes += info.nbytes
            if info.qtype in _DENSE_TYPES:
                state[key] = raw.view(_DENSE_TYPES[info.qtype][1]).view(info.shape)
                report._record("native_dense", info.format_name)
                continue

            if _packed_entry(key, info, family, text_encoder):
                n, k = info.shape
                raw = raw.view(n, info.row_bytes)
                target = repacked_format(info.format_name, n, k, allow_q6_a) if repack else info.format_name
                if target != info.format_name:
                    raw, target = _repack_weight(raw, info.format_name, target, n, k, allow_q6_a, repack_cache, report)
                state[key] = make_packed_tensor(raw, info.shape, dtype, target, strict=strict)
                report.eligible += 1
                report._record("repacked" if target != info.format_name else "raw_packed", target)
            else:
                native_fp32 = (
                    not text_encoder and family.startswith("minimax") and (
                        _H3_FP32.fullmatch(key) or ("adaln_t_table" in entries and _H3_CURVE.fullmatch(key))
                    )
                ) or (text_encoder and key.startswith("text_connector."))
                with report.measure("dense_decode"):
                    dense = _decode_dense(raw, info, torch.float32 if native_fp32 else dtype)
                state[key] = dense
                report._record("dense_fallback", info.format_name)
                report.dense_fallback_bytes += dense.nbytes
        except (ValueError, RuntimeError, NotImplementedError, MemoryError) as exc:
            report._record("rejected", info.format_name)
            raise ValueError(f"Cannot load GGUF tensor {info.name!r} ({info.format_name}): {exc}") from exc
    return state


def _reconcile_conv3d_weight(state, key, target_shape):
    """Undo GGUF's four-axis limit when only the two leading axes were folded."""
    weight = state.get(key)
    if weight is None or weight.ndim != 4 or len(target_shape) != 5:
        return
    if (
        weight.numel() == math.prod(target_shape)
        and weight.shape[0] == target_shape[0] * target_shape[1]
        and tuple(weight.shape[1:]) == tuple(target_shape[2:])
    ):
        state[key] = weight.reshape(target_shape)


class _GGUFLoadOps(FusionRTOps):
    class Conv3d(FusionRTOps.Conv3d):
        def _load_from_state_dict(
            self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        ):
            # Only the constructed layer knows the expected output channels,
            # groups and kernel geometry. Other load paths stay untouched.
            _reconcile_conv3d_weight(state_dict, prefix + "weight", self.weight.shape)
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
            )


def _patch_key(key):
    return key if isinstance(key, str) else key[0]


class FusionRTModelPatcher(ModelPatcher):
    def model_state_dict_for_saving(self, model=None, prefix=""):
        target = self.model if model is None else model
        for key, value in target.state_dict(keep_vars=True).items():
            if getattr(value, "_layout_cls", None) == FusionRTGGUFLayout.__name__:
                raise RuntimeError(
                    f"Cannot save packed FusionRT tensor {prefix + key!r} to a safetensors checkpoint. "
                    "Keep the original GGUF, or load a dense checkpoint before exporting to safetensors."
                )
        return super().model_state_dict_for_saving(model, prefix)

    def _guard_packed_patch(self, key):
        try:
            weight = utils.get_attr(self.model, key)
        except AttributeError:
            return
        if is_fusionrt_tensor(weight):
            raise ValueError(f"Cannot merge a patch into packed weight {key!r}. Use FusionRT LoRA Bypass or load dense weights.")

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        for key in patches:
            self._guard_packed_patch(_patch_key(key))
        return super().add_patches(patches, strength_patch, strength_model)

    def add_weight_wrapper(self, name, function):
        self._guard_packed_patch(name)
        return super().add_weight_wrapper(name, function)

    def add_hook_patches(self, hook, patches, strength_patch=1.0, strength_model=1.0):
        for key in patches:
            self._guard_packed_patch(_patch_key(key))
        return super().add_hook_patches(hook, patches, strength_patch, strength_model)

    def patch_weight_to_device(self, key, device_to=None, inplace_update=False, return_weight=False, force_cast=False):
        weight, _, _ = get_key_weight(self.model, key)
        if is_fusionrt_tensor(weight):
            if self.patches.get(key) or self.weight_wrapper_patches.get(key):
                self._guard_packed_patch(key)
            if not force_cast:
                return weight
            # Dynamic load eagerly places small parameters; larger ones are cast
            # by ComfyUI into its streamed VBAR buffers on demand.
        return super().patch_weight_to_device(key, device_to, inplace_update, return_weight, force_cast)

    def patch_cached_hook_weights(self, cached_weights, key, memory_counter):
        self._guard_packed_patch(key)
        return super().patch_cached_hook_weights(cached_weights, key, memory_counter)

    def patch_hook_weight_to_device(self, hooks, combined_patches, key, original_weights, memory_counter):
        if key in combined_patches:
            self._guard_packed_patch(key)
        return super().patch_hook_weight_to_device(hooks, combined_patches, key, original_weights, memory_counter)


class FusionRTModelPatcherDynamic(FusionRTModelPatcher, ModelPatcherDynamic):
    def clone(self, disable_dynamic=False, model_override=None, force_deepcopy=False):
        clone = super().clone(disable_dynamic, model_override, force_deepcopy)
        if not isinstance(clone, FusionRTModelPatcher):
            # Host delegates and CPU fallback can return a plain ModelPatcher.
            # Retain the packed-weight guards on these clones too.
            clone.__class__ = FusionRTModelPatcher
        return clone


def _adopt_native_patcher(native, reload_factory, reload_args):
    # Keep the initialized patcher itself: AIMDO registers its object identity
    # with the model, and replacing it would run the native destructor early.
    native.__class__ = FusionRTModelPatcherDynamic if native.is_dynamic() else FusionRTModelPatcher
    native.cached_patcher_init = (reload_factory, reload_args)
    return native


def _validate_loaded_linears(module, report, *, text_encoder=False):
    missing = []
    packed = 0
    for path, linear in module.named_modules():
        if not isinstance(linear, FusionRTOps.Linear):
            continue
        if text_encoder and path.endswith(".lm_head") and linear.weight is None:
            continue
        if linear.weight is None:
            missing.append(f"{path}.weight")
        if linear._has_bias and linear.bias is None:
            missing.append(f"{path}.bias")
        packed += int(is_fusionrt_tensor(linear.weight))
    if missing:
        raise ValueError("Missing required GGUF parameters: " + ", ".join(missing[:8]) + _text_aux_hint(missing))
    if packed != report.eligible:
        raise ValueError(f"Host installed {packed} of {report.eligible} packed GGUF linears. Check the checkpoint key schema.")


def _validate_required_keys(module, entries, optional=()):
    missing = sorted(module.state_dict().keys() - entries.keys() - set(optional))
    if missing:
        raise ValueError("Missing required GGUF parameters or buffers: " + ", ".join(missing[:8]) + _text_aux_hint(missing))


def _text_aux_hint(keys):
    hint = ""
    if any("visual." in key for key in keys):
        hint += " Select the matching vision GGUF in projector_name if its weights are separate."
    if any("text_connector." in key for key in keys):
        hint += " Select the matching P-H3 Image connector GGUF in connector_name if its weights are separate."
    return hint


def _reload_diffusion(path, repack, allow_q6_a, dtype, attention_mode, strict, *, disable_dynamic=False):
    return load_gguf_diffusion_model(
        path, repack=repack, allow_q6_a=allow_q6_a, dequant_dtype=dtype, attention_mode=attention_mode,
        strict=strict, disable_dynamic=disable_dynamic,
    )[0]


def load_gguf_diffusion_model(
    path: str,
    *,
    repack: bool = True,
    allow_q6_a: bool = False,
    dequant_dtype: torch.dtype | None = None,
    attention_mode: str = "auto",
    strict: bool = False,
    disable_dynamic: bool = False,
) -> tuple[ModelPatcher, LoadReport]:
    report = LoadReport()
    dtype = torch.bfloat16 if dequant_dtype is None else dequant_dtype
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("GGUF dequant_dtype must be torch.float16, torch.bfloat16 or torch.float32.")
    load_device = model_management.get_torch_device()
    repack_cache = RepackCache.from_environment(
        ops_bridge.fusionrt_build_fingerprint, ops_bridge.fusionrt_build_manifest,
    ) if repack else None
    headers_start = perf_counter()
    with open(path, "rb") as file:
        reader = _GGUFReader(file)
        entries, family = _diffusion_entries(reader)
        _require_extension_for_headers(entries.values())
        _require_host_diffusion(family)
        config = reader.metadata.get("config")
        config_doc = {}
        if config is not None:
            if not isinstance(config, str):
                raise ValueError("GGUF config metadata must be a JSON object.")
            config_doc = json.loads(config)
            if not isinstance(config_doc, dict):
                raise ValueError("GGUF config metadata must be a JSON object.")
        metadata = {"config": config} if config is not None else {}
        try:
            if family.startswith("minimax"):
                detected = _minimax_config(entries, family, config_doc.get("transformer", {}))
            else:
                detected = model_detection.detect_unet_config(entries, "", metadata=metadata)
        except (AttributeError, IndexError, KeyError, TypeError, ZeroDivisionError) as exc:
            raise ValueError(f"Incomplete canonical {family} GGUF diffusion checkpoint: {exc}.") from exc
        if not detected or detected.get("image_model") != _DETECTOR_FAMILY[family]:
            raise ValueError(f"ComfyUI could not identify a canonical {family} diffusion checkpoint.")
        _require_device_for_packed(load_device, entries.items(), family)
        report.timings_s["headers"] = perf_counter() - headers_start
        state = _materialize(
            reader, entries, family, dtype, report, repack, allow_q6_a, strict=strict, repack_cache=repack_cache,
        )

    host_start = perf_counter()
    native = sd.load_diffusion_model_state_dict(
        state, model_options={"custom_operations": _GGUFLoadOps, "load_device": load_device},
        metadata=metadata, disable_dynamic=disable_dynamic,
    )
    if native is None:
        raise ValueError(f"ComfyUI could not load the detected {family} diffusion model.")
    _validate_loaded_linears(native.model.diffusion_model, report)
    _validate_required_keys(native.model.diffusion_model, entries)
    patcher = _adopt_native_patcher(
        native, _reload_diffusion, (path, repack, allow_q6_a, dequant_dtype, attention_mode, strict),
    )
    configure_attention(patcher, attention_mode)
    report.timings_s["host_install"] = perf_counter() - host_start
    return patcher, report


_GGUF_TEXT_GLOBAL_KEYS = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "model.lm_head.weight",
}
_TEXT_WRAPPER_PREFIXES = (
    "qwen3vl_8b.transformer.", "qwen3vl_32b.transformer.", "qwen3vl_4b.transformer.",
    "qwen35_9b.transformer.", "transformer.",
)
_GGUF_TEXT_BLOCK_KEYS = {
    "attn_norm": "input_layernorm",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def _canonical_text_key(key, architecture, family):
    key = _strip_prefix(key.removeprefix("text_encoders."), _TEXT_WRAPPER_PREFIXES)
    if key.startswith(("blk.", "token_embd.", "output_norm.", "output.")):
        if architecture != "qwen3vl" or family == "moss_image":
            raise ValueError(f"Unsupported GGUF text key transform for {key!r} in {architecture!r}. Use canonical checkpoint keys.")
        if key in _GGUF_TEXT_GLOBAL_KEYS:
            return _GGUF_TEXT_GLOBAL_KEYS[key]
        match = re.fullmatch(r"blk\.(\d+)\.([^.]+)\.(weight|bias)", key)
        if match and match[2] in _GGUF_TEXT_BLOCK_KEYS:
            return f"model.layers.{match[1]}.{_GGUF_TEXT_BLOCK_KEYS[match[2]]}.{match[3]}"
        raise ValueError(f"Unrecognized Qwen3-VL GGUF key {key!r}.")
    if key.startswith(("v.", "mm.")):
        raise ValueError(f"Unsupported vision GGUF key transform for {key!r}. Select a matching projector_name with canonical visual.* keys.")
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model."):]
    if key.startswith("model.visual."):
        return key[len("model."):]
    if key.startswith("lm_head."):
        return "model." + key
    return key


def _text_entries(readers, family):
    entries = {}
    encoders = 0
    for reader in readers:
        keys = set()
        for info in reader.tensors:
            key = _canonical_text_key(info.name, reader.metadata.get("general.architecture"), family)
            if key in entries:
                raise ValueError(f"GGUF text encoder keys collide at {key!r}.")
            keys.add(key)
            entries[key] = (reader, info)
        if "model.embed_tokens.weight" in keys:
            encoders += 1
        elif not keys or not all(key.startswith(("visual.", "text_connector.")) for key in keys):
            raise ValueError("Extra GGUF inputs must be canonical vision or text connector weights.")
    if encoders != 1:
        raise ValueError("Provide one GGUF text encoder and any matching canonical vision or connector weights.")
    return entries


def _text_layout(entries, family):
    embedding = entries["model.embed_tokens.weight"][1].shape
    width = embedding[1] if len(embedding) == 2 else 0
    clip_type_name = {
        "qwen_image": "QWEN_IMAGE", "minimax": "MINIMAX", "minimax_h3_image": "MINIMAX", "moss_image": "MOSS_IMAGE",
    }[family]
    clip_type = getattr(sd.CLIPType, clip_type_name, None)
    if clip_type is None:
        raise RuntimeError(f"Install a ComfyUI host with native {clip_type_name} CLIP support.")

    type_key = (family, width)
    text_models = {
        ("qwen_image", 4096): ("QWEN3VL_8B", 36, 4096, 1024, 12288),
        ("minimax", 5120): ("QWEN3VL_32B", 50, 8192, 1024, 25600),
        ("minimax_h3_image", 5120): ("QWEN3VL_32B", 50, 8192, 1024, 25600),
        ("minimax_h3_image", 2560): ("QWEN3VL_4B", 36, 4096, 1024, 9728),
        ("moss_image", 4096): ("QWEN35_9B", 32, 8192, 1024, 12288),
    }
    if type_key not in text_models:
        raise ValueError(f"GGUF text encoder width {width} is incompatible with {family}.")
    expected_te, layers, q_rows, kv_rows, ffn = text_models[type_key]
    if expected_te == "QWEN3VL_4B":
        from comfy.text_encoders import minimax

        if not hasattr(minimax, "PH3ImageTEModel"):
            raise RuntimeError("Install a ComfyUI host with native P-H3 Image text encoder support.")

    def require(key, shape=None):
        if key not in entries:
            raise ValueError(f"{family} GGUF text encoder requires {key!r}." + _text_aux_hint((key,)))
        if shape is not None and entries[key][1].shape != shape:
            raise ValueError(f"Invalid GGUF shape for {key!r}: expected {shape}, got {entries[key][1].shape}.")

    if expected_te != "QWEN3VL_32B" or "model.norm.weight" in entries:
        require("model.norm.weight", (width,))
    require("visual.patch_embed.proj.weight")
    vision_width = 1024 if expected_te == "QWEN3VL_4B" else 1152
    require("visual.merger.linear_fc2.weight", (width, 4 * vision_width))
    require("visual.pos_embed.weight", (2304, vision_width))
    if expected_te != "QWEN35_9B":
        for index in range(3):
            require(f"visual.deepstack_merger_list.{index}.norm.weight", (4 * vision_width,))
    if expected_te == "QWEN3VL_4B":
        require("text_connector.proj.weight", (5120, 5 * width))
        for name in ("input_mean", "input_std"):
            require(f"text_connector.{name}", (5 * width,))
        for name in ("output_mean", "output_std", "sink_embedding"):
            require(f"text_connector.{name}", (5120,))
    elif any(key.startswith("text_connector.") for key in entries):
        raise ValueError("The text connector is specific to the P-H3 Image 4B encoder.")

    merged_qkv = "model.layers.0.self_attn.qkv_proj.weight" in entries
    merged_mlp = "model.layers.0.mlp.gate_up_proj.weight" in entries
    if expected_te == "QWEN35_9B" and (merged_qkv or merged_mlp):
        raise ValueError("MOSS Qwen3.5-9B requires the native full-attention and MLP projection schema.")
    for index in range(layers):
        prefix = f"model.layers.{index}."
        require(prefix + "input_layernorm.weight", (width,))
        require(prefix + "post_attention_layernorm.weight", (width,))
        if expected_te == "QWEN35_9B" and (index + 1) % 4:
            for name, shape in (
                ("in_proj_qkv", (8192, width)), ("in_proj_z", (width, width)),
                ("in_proj_a", (32, width)), ("in_proj_b", (32, width)), ("out_proj", (width, width)),
            ):
                require(prefix + f"linear_attn.{name}.weight", shape)
            for name in ("A_log", "dt_bias", "conv1d.weight", "norm.weight"):
                require(prefix + f"linear_attn.{name}")
        else:
            if merged_qkv:
                require(prefix + "self_attn.qkv_proj.weight", (q_rows + 2 * kv_rows, width))
            else:
                for name, rows in (("q_proj", q_rows), ("k_proj", kv_rows), ("v_proj", kv_rows)):
                    require(prefix + f"self_attn.{name}.weight", (rows, width))
            attention_width = q_rows // 2 if expected_te == "QWEN35_9B" else q_rows
            require(prefix + "self_attn.o_proj.weight", (width, attention_width))
            head_dim = 256 if expected_te == "QWEN35_9B" else 128
            require(prefix + "self_attn.q_norm.weight", (head_dim,))
            require(prefix + "self_attn.k_norm.weight", (head_dim,))
        for name in (("gate_up_proj",) if merged_mlp else ("gate_proj", "up_proj")):
            require(prefix + f"mlp.{name}.weight", ((2 if merged_mlp else 1) * ffn, width))
        require(prefix + "mlp.down_proj.weight", (width, ffn))
    return clip_type, expected_te, merged_qkv, merged_mlp


class _Fused32BState(dict):
    def __contains__(self, key):
        # ComfyUI 7c78b56 detects the 32B variant by membership of a split key.
        # Keep the alias out of iteration and the tensors passed to load_state_dict.
        if key == "model.layers.49.self_attn.q_proj.weight":
            return super().__contains__("model.layers.49.self_attn.qkv_proj.weight")
        return super().__contains__(key)


def _text_host_keys(state, expected_te, merged_qkv):
    if expected_te == "QWEN35_9B":
        return utils.state_dict_prefix_replace(state, {"model.": "model.language_model.", "visual.": "model.visual."})
    if expected_te == "QWEN3VL_32B":
        return _Fused32BState(state) if merged_qkv else state
    return utils.state_dict_prefix_replace(state, {"visual.": "model.visual."})


def _reload_text(paths, family, repack, allow_q6_a, embedding_directory, strict, *, disable_dynamic=False):
    clip, _ = load_gguf_text_encoder(
        list(paths), family, repack=repack, allow_q6_a=allow_q6_a, embedding_directory=embedding_directory,
        strict=strict, disable_dynamic=disable_dynamic,
    )
    return clip.patcher


def load_gguf_text_encoder(
    paths: list[str],
    family: str,
    *,
    repack: bool = True,
    allow_q6_a: bool = False,
    embedding_directory: str | None = None,
    strict: bool = False,
    disable_dynamic: bool = False,
) -> tuple[Any, LoadReport]:
    if not paths:
        raise ValueError("Provide a GGUF text encoder path.")
    family = _family_name(family)
    if family == "minimax":
        # The MiniMax CLIP node supports both official conditioning encoders.
        family = "minimax_h3_image"
    report = LoadReport()
    load_device = model_management.text_encoder_device()
    repack_cache = RepackCache.from_environment(
        ops_bridge.fusionrt_build_fingerprint, ops_bridge.fusionrt_build_manifest,
    ) if repack else None
    headers_start = perf_counter()
    with ExitStack() as stack:
        readers = [_GGUFReader(stack.enter_context(open(path, "rb"))) for path in paths]
        entries = _text_entries(readers, family)
        _require_extension_for_headers(info for _, info in entries.values())
        clip_type, expected_te, merged_qkv, merged_mlp = _text_layout(entries, family)
        _require_device_for_packed(
            load_device, ((key, info) for key, (_, info) in entries.items()), family, text_encoder=True,
        )
        report.timings_s["headers"] = perf_counter() - headers_start
        state = {}
        for reader in readers:
            reader_entries = {key: info for key, (owner, info) in entries.items() if owner is reader}
            state.update(_materialize(
                reader, reader_entries, family, torch.float16, report, repack, allow_q6_a, text_encoder=True,
                strict=strict, repack_cache=repack_cache,
            ))

    host_start = perf_counter()
    state = _text_host_keys(state, expected_te, merged_qkv)
    if getattr(sd.detect_te_model(state), "name", None) != expected_te:
        raise ValueError(f"ComfyUI could not identify the GGUF as {expected_te}. Check encoder and vision weights.")
    options = {"custom_operations": _GGUFLoadOps, "initial_device": torch.device("cpu"), "load_device": load_device}
    if merged_qkv or merged_mlp:
        options[f"{expected_te.lower()}_model_config"] = {"merged_qkv": merged_qkv, "merged_mlp": merged_mlp}
    clip = sd.load_text_encoder_state_dicts(
        [state], embedding_directory=embedding_directory, clip_type=clip_type,
        model_options=options, disable_dynamic=disable_dynamic,
    )
    _validate_loaded_linears(clip.cond_stage_model, report, text_encoder=True)
    transformer = getattr(clip.cond_stage_model, clip.cond_stage_model.clip).transformer
    _validate_required_keys(transformer, entries, optional=("model.lm_head.weight",))
    clip.patcher = _adopt_native_patcher(
        clip.patcher, _reload_text, (tuple(paths), family, repack, allow_q6_a, embedding_directory, strict),
    )
    report.timings_s["host_install"] = perf_counter() - host_start
    return clip, report


_FUSED_LORA_TARGETS = (
    ".qkv_proj.weight", ".proj.qkv.weight", ".img_mlp.gate_up.weight", ".mlp.gate_up_proj.weight",
    ".proj.ffn_up_gate.weight", ".mlp.fc1.weight", ".linear_attn.in_proj_qkv.weight",
    ".text_embedder.blocks.",
)


def _packed_lora_record(key, patch, strength):
    name = _patch_key(key)
    instruction = f"Packed LoRA target {name!r} requires a plain additive LoRA. Use native LoRA loading with dense weights for this patch."
    if type(patch) is not LoRAAdapter:
        raise ValueError(f"{instruction} Received {type(patch).__name__}.")
    b, a, alpha, mid, dora, reshape = patch.weights
    if any(value is not None for value in (mid, dora, reshape)):
        raise ValueError(f"{instruction} Mid, DoRA, and reshape transforms are unsupported.")
    start = length = None
    if not isinstance(key, str):
        if len(key) not in (2, 3) or (len(key) == 3 and key[2] is not None):
            raise ValueError(f"{instruction} Custom transforms are unsupported.")
        offset = key[1]
        if offset is not None:
            fused = name.endswith(_FUSED_LORA_TARGETS[:-1]) or (
                _FUSED_LORA_TARGETS[-1] in name and name.endswith(".qkv.weight")
            )
            if not fused or not isinstance(offset, (tuple, list)) or len(offset) != 3 or offset[0] != 0:
                raise ValueError(f"{instruction} The offset must map to a known fused output-row range.")
            _, start, length = offset
    return LoRABypassRecord(a, b, strength, alpha, start, length)


def _split_lora(patcher, loaded, strength):
    records, dense, accepted = {}, {}, set()
    if patcher is None or not strength:
        return records, dense, accepted
    with patcher.use_ejected():
        keys = patcher.model.state_dict().keys()
        for key, patch in loaded.items():
            if isinstance(patch, tuple) and len(patch) == 2 and patch[0] == "config":
                dense[key] = patch
                continue
            name = _patch_key(key)
            if name not in keys:
                continue
            path, _, param = name.rpartition(".")
            module = patcher.model.get_submodule(path)
            weight = getattr(module, param, None)
            legacy_qtype = getattr(weight, "tensor_type", None)
            legacy_packed = legacy_qtype is not None and getattr(legacy_qtype, "name", None) not in ("F32", "F16", "BF16")
            if is_fusionrt_tensor(weight) or legacy_packed:
                if (
                    param != "weight"
                    or patcher.patches.get(name)
                    or patcher.weight_wrapper_patches.get(name)
                    or any(patches.get(name) for patches in patcher.hook_patches.values())
                ):
                    raise ValueError(f"Packed LoRA target {name!r} has a weight transform. Reload the GGUF before applying bypass.")
                record = _packed_lora_record(key, patch, strength)
                record.validate(module, name)
                records.setdefault(path, []).append(record)
                accepted.add(key)
            else:
                dense[key] = patch
    return records, dense, accepted


def apply_lora_bypass_to_model(
    model: ModelPatcher,
    lora_path: str,
    strength_model: float,
    clip: Any = None,
    strength_clip: float = 0.0,
) -> tuple[ModelPatcher, Any, dict]:
    if not math.isfinite(strength_model) or not math.isfinite(strength_clip):
        raise ValueError("LoRA strengths must be finite.")
    report = {"model_bypassed": 0, "model_dense": 0, "clip_bypassed": 0, "clip_dense": 0, "unmatched": 0}
    if not strength_model and (clip is None or not strength_clip):
        return model, clip, report

    key_map = {}
    if model is not None:
        lora.model_lora_keys_unet(model.model, key_map)
    if clip is not None:
        lora.model_lora_keys_clip(clip.cond_stage_model, key_map)
    weights = lora_convert.convert_lora(utils.load_torch_file(lora_path, safe_load=True))
    loaded = lora.load_lora(weights, key_map)
    clip_patcher = clip.patcher if clip is not None else None
    model_records, model_dense, model_keys = _split_lora(model, loaded, strength_model)
    clip_records, clip_dense, clip_keys = _split_lora(clip_patcher, loaded, strength_clip)

    new_model = model
    new_clip = clip
    if model_records or model_dense:
        new_model = attach_lora_bypass(model, model_records) if model_records else _clone_ejected(model)
        if model_dense:
            model_keys.update(new_model.add_patches(model_dense, strength_model))
    if clip_records or clip_dense:
        with clip_patcher.use_ejected():
            new_clip = clip.clone()
        if clip_records:
            new_clip.patcher = attach_lora_bypass(clip_patcher, clip_records)
        if clip_dense:
            clip_keys.update(new_clip.add_patches(clip_dense, strength_clip))
    report.update(
        model_bypassed=sum(map(len, model_records.values())),
        model_dense=len(model_keys) - sum(map(len, model_records.values())),
        clip_bypassed=sum(map(len, clip_records.values())),
        clip_dense=len(clip_keys) - sum(map(len, clip_records.values())),
        unmatched=len(loaded.keys() - model_keys - clip_keys),
    )
    return new_model, new_clip, report


def _clone_ejected(patcher):
    with patcher.use_ejected():
        return patcher.clone()
