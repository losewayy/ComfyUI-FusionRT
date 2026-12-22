"""Synthetic DiT kernel conformance with independent GGUF and FP32 references."""

import importlib
import json
import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gguf
import numpy as np
import torch
from torch.nn import functional as F


def add_comfyui_root():
    env = os.environ.get("COMFYUI_DIR")
    candidates = [Path(env)] if env else [Path(__file__).resolve().parents[2] / "ComfyUI"]
    for candidate in candidates:
        root = candidate.resolve()
        if (root / "comfy").is_dir():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            return root
    return None


def native_nvfp4_linear(weight, input_scale=None, bias=None, pre_quant_scale=None):
    from comfy.ops import mixed_precision_ops
    from comfy.quant_ops import QuantizedTensor

    n, k = weight.shape
    packed = QuantizedTensor.from_float(weight.contiguous(), "TensorCoreNVFP4Layout")
    layer = mixed_precision_ops(compute_dtype=weight.dtype).Linear(k, n, bias=bias is not None, device=weight.device)
    state = packed.state_dict("weight")
    state["comfy_quant"] = torch.tensor(list(json.dumps({"format": "nvfp4"}).encode()), dtype=torch.uint8)
    for name, value in (("input_scale", input_scale), ("bias", bias), ("pre_quant_scale", pre_quant_scale)):
        if value is not None:
            state[name] = value
    layer.load_state_dict(state)
    return layer


REPACKS = {"Q4_K": "Q4_KA", "Q4_0": "Q4_A", "Q8_0": "Q8_A", "Q5_K": "Q5_KA", "Q6_K": "Q6_A"}
RAW_FORMATS = ("Q6_K", "Q4_K", "Q4_0", "Q8_0", "Q5_K", "Q2_K", "IQ4_XS", "MXFP4", "Q3_K")
Q8_ACTIVATION_FORMATS = {"Q6_K", "Q6_A", "Q4_K", "Q4_KA", "Q4_A", "Q8_A", "Q5_K", "Q5_KA", "IQ4_XS", "MXFP4"}
BLOCK_256_FORMATS = ("Q6_K", "Q4_K", "Q5_K", "Q2_K", "IQ4_XS", "Q3_K")
UNALIGNED_K = (32, 96, 128, 2688)
DTYPES = (torch.float32, torch.float16, torch.bfloat16)
KERNEL_REL_L2 = dict(zip(DTYPES, (1e-4, 1e-3, 6e-3)))
MODEL_CASES = (
    ("Qwen-Image-2.1", "Q6_K", 2500, 4096, 4096),
    ("Qwen-Image-2.1", "Q6_A", 2500, 4096, 4096),
    ("MiniMax-H3 video", "Q4_K", 65, 5376, 7168),
    ("MiniMax-H3-Image", "Q4_KA", 32, 5376, 5376),
    ("MOSS-Image", "IQ4_XS", 16, 3072, 3072),
    ("Sol-H3-VAE", "Q8_A", 65, 2048, 3072),
)


def make_raw_weight(format_name, n, k, seed=17):
    """Build legal blocks without FusionRT encoder/decoder dependencies."""
    qtype = gguf.GGMLQuantizationType[format_name]
    block_size, block_bytes = gguf.GGML_QUANT_SIZES[qtype]
    if k % block_size:
        raise ValueError(f"{format_name} requires complete {block_size}-value blocks")
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, (n * (k // block_size), block_bytes), dtype=np.uint8)

    def half_scale(offset, denominator):
        scale = rng.integers(1, 9, len(blocks), dtype=np.uint8) / denominator
        blocks[:, offset:offset + 2] = scale.astype("<f2").view(np.uint8).reshape(-1, 2)

    if format_name in {"Q4_0", "Q8_0", "IQ4_XS"}:
        half_scale(0, {"Q4_0": 256, "Q8_0": 4096, "IQ4_XS": 65536}[format_name])
    elif format_name in {"Q4_K", "Q5_K"}:
        half_scale(0, 4096)
        half_scale(2, 1024)
        # Set a low bit in each packed 6-bit scale/min field.
        blocks[:, 4:12] |= 1
        blocks[:, 12:16] |= 0x11
    elif format_name == "Q6_K":
        blocks[:, 192:208] |= 1  # Nonzero signed subscales.
        half_scale(208, 65536)
    elif format_name == "Q2_K":
        blocks[:, :16] |= 0x11
        half_scale(80, 512)
        half_scale(82, 512)
    elif format_name == "Q3_K":
        blocks[:, 96:104] |= 0x11
        half_scale(108, 2048)
    elif format_name == "MXFP4":
        blocks[:, 0] = rng.integers(119, 124, len(blocks), dtype=np.uint8)
    return torch.from_numpy(blocks.reshape(n, -1))


def gguf_weight_fp32(raw, format_name):
    qtype = gguf.GGMLQuantizationType[format_name]
    return torch.from_numpy(gguf.dequantize(raw.numpy(), qtype))


def make_activations(shape, dtype, device, seed=31):
    generator = torch.Generator(device=device).manual_seed(seed)
    blocks = torch.randint(-120, 121, (*shape[:-1], shape[-1] // 32, 32), device=device, generator=generator)
    # The known block max and quarter-step values avoid ambiguous Q8 rounding ties,
    # including after conversion to FP16/BF16. Vary the scale between blocks.
    offsets = torch.randint(0, 2, blocks.shape, device=device, generator=generator).float().mul_(0.5).sub_(0.25)
    values = blocks.float().add_(offsets)
    values[..., 0] = 127
    scales = torch.randint(0, 3, (*values.shape[:-1], 1), device=device, generator=generator)
    return (values * torch.exp2(scales.float() - 7)).reshape(shape).to(dtype)


def q8_1_reference(x):
    blocks = x.float().reshape(-1, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    inverse = torch.where(amax > 0, 127.0 / amax, 0.0)
    return ((blocks * inverse).round() * (amax * (1.0 / 127.0))).reshape(x.shape)


@contextmanager
def fp32_matmul():
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(precision)


def rel_l2_and_cos(actual, reference):
    actual = actual.float().flatten()
    reference = reference.float().flatten()
    norm = torch.linalg.vector_norm(reference).clamp_min(1e-8)
    error = (torch.linalg.vector_norm(actual - reference) / norm).item()
    cosine = (torch.dot(actual, reference) / (norm * torch.linalg.vector_norm(actual).clamp_min(1e-8))).item()
    return error, cosine


def packed_fixture(bridge, format_name, n, k, seed=17):
    source = next((raw for raw, packed in REPACKS.items() if packed == format_name), format_name)
    raw = make_raw_weight(source, n, k, seed)
    packed = raw
    if source != format_name:
        packed, actual = bridge.repack_weight_cpu(raw, source, n, k, allow_q6_a=(format_name == "Q6_A"))
        if actual != format_name:
            raise AssertionError(f"Expected repack to {format_name}, got {actual}")
    return raw, source, packed


class FixtureTests(unittest.TestCase):
    def test_raw_blocks_decode_to_finite_mixed_signs(self):
        for name in RAW_FORMATS:
            with self.subTest(format=name):
                raw = make_raw_weight(name, 33, 256)
                self.assertTrue(torch.equal(raw, make_raw_weight(name, 33, 256)))
                self.assertFalse(torch.equal(raw[0], raw[1]))
                dense = gguf_weight_fp32(raw, name)
                self.assertEqual(dense.shape, (33, 256))
                self.assertTrue(torch.isfinite(dense).all().item())
                self.assertLess(dense.min().item(), 0)
                self.assertGreater(dense.max().item(), 0)


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        add_comfyui_root()
        from fusionrt_comfy import ops_bridge

        cls.bridge = ops_bridge

    def test_fallback_format_metadata_matches_native_table(self):
        if not self.bridge.is_available():
            self.skipTest("FusionRT extension is required to verify the fallback format table")
        native = {entry["name"]: entry for entry in self.bridge._C.supported_formats()}
        fallback = {entry["name"]: entry for entry in self.bridge._fallback_format_table()}
        for name, geometry in fallback.items():
            self.assertEqual(geometry, {key: native[name][key] for key in geometry})
        self.assertEqual(self.bridge.supported_formats(), native)
        self.assertEqual({name: row["repacked_target"] for name, row in native.items() if row["repacked_target"]}, REPACKS)
        for target in REPACKS.values():
            self.assertIn(target, native)

    def _bridge_with_extension(self, extension, *, current_build=True):
        if current_build:
            extension.fusionrt_bridge_abi_version = self.bridge._NATIVE_BRIDGE_ABI_VERSION
            extension.fusionrt_build_manifest = lambda: json.dumps({
                "schema_version": "fusionrt.comfy_build.v1", **self.bridge._runtime_identity(),
            })
        spec = importlib.util.spec_from_file_location("fusionrt_comfy._test_bridge", self.bridge.__file__)
        bridge = importlib.util.module_from_spec(spec)
        with patch("importlib.import_module", return_value=extension):
            spec.loader.exec_module(bridge)
        return bridge

    def test_stale_extension_is_rejected_before_advertising_native_features(self):
        for extension in (SimpleNamespace(), SimpleNamespace(fusionrt_bridge_abi_version=0)):
            with self.subTest(extension=extension):
                bridge = self._bridge_with_extension(extension, current_build=False)
                self.assertFalse(bridge.is_available())
                self.assertRegex(bridge.load_error(), "extension ABI.*incompatible")
                self.assertEqual(bridge.FORMAT_IDS, {})
                self.assertEqual(bridge.row_bytes_for("Q6_K", 256), 210)

    def test_abi_marked_extension_without_manifest_is_rejected(self):
        extension = SimpleNamespace(fusionrt_bridge_abi_version=self.bridge._NATIVE_BRIDGE_ABI_VERSION)
        bridge = self._bridge_with_extension(extension, current_build=False)
        self.assertFalse(bridge.is_available())
        self.assertIn("no build manifest. Rebuild", bridge.load_error())

    def test_extension_without_format_export_keeps_gguf_geometry(self):
        bridge = self._bridge_with_extension(SimpleNamespace())
        self.assertTrue(bridge.is_available())
        self.assertEqual(bridge.GGML_QTYPE_TO_FORMAT[142], "PQ2_0")
        self.assertEqual(bridge.row_bytes_for("PQ2_0", 256), 68)
        self.assertEqual(bridge.FORMAT_IDS, {})

    def test_partial_format_table_rejects_unavailable_repack_target(self):
        rows = {row["name"]: row for row in self.bridge._fallback_format_table()}
        extension = SimpleNamespace(
            supported_format_table=lambda: [
                dict(rows["Q6_K"], format_id=9, int8_mmq=True, repacked_target="Q6_A"),
                dict(rows["PQ2_0"], format_id=28, int8_mmq=True, repacked_target=None, block_bytes=1),
            ],
            repacked_format=Mock(return_value=15),
            repack_weight_cpu=Mock(),
        )
        bridge = self._bridge_with_extension(extension)
        self.assertEqual(bridge.FORMAT_IDS, {"Q6_K": 9})
        self.assertEqual(bridge.row_bytes_for("PQ2_0", 256), 68)
        with self.assertRaisesRegex(RuntimeError, "unavailable repack format"):
            bridge.repacked_format("Q6_K", 32, 256, allow_q6_a=True)
        extension.repacked_format.assert_called_once_with(9, 32, 256, True)
        with self.assertRaisesRegex(RuntimeError, "PQ2_0"):
            bridge.dequantize_weight(torch.empty((1, 34), dtype=torch.uint8), "PQ2_0", 1, 128)

    def test_ambiguous_native_ids_do_not_enable_packed_formats(self):
        rows = {row["name"]: row for row in self.bridge._fallback_format_table()}
        extension = SimpleNamespace(supported_formats=lambda: [
            dict(rows["Q6_K"], format_id=9, int8_mmq=True, repacked_target=None),
            dict(rows["Q4_K"], format_id=9, int8_mmq=True, repacked_target=None),
            dict(rows["Q8_0"], format_id=3, int8_mmq=False, repacked_target=None),
        ])
        bridge = self._bridge_with_extension(extension)
        self.assertEqual(bridge.FORMAT_IDS, {"Q8_0": 3})
        self.assertEqual(bridge.row_bytes_for("Q4_K", 256), 144)

    def test_rebuild_warning_tracks_source_digest_across_commits(self):
        bridge = self.bridge
        with (
            patch.object(bridge, "fusionrt_build_fingerprint", return_value="git=old sha256=abc"),
            patch.object(Path, "is_file", return_value=True),
            patch.object(bridge, "source_fingerprint", side_effect=["git=new sha256=abc", "git=new sha256=def"]),
            patch.object(bridge._LOG, "warning") as warning,
        ):
            bridge._log_build_fingerprint()
            warning.assert_not_called()
            bridge._log_build_fingerprint()
            warning.assert_called_once()

    def test_fingerprint_read_error_does_not_log_source_path(self):
        from errno import EACCES

        bridge = self.bridge
        source = Path(__file__).resolve().parents[1]
        private_file = source / "include" / "private.h"
        with (
            patch.object(bridge, "fusionrt_build_fingerprint", return_value="git=unknown sha256=123"),
            patch.object(bridge, "fusionrt_source_dir", return_value=source),
            patch.object(Path, "is_file", return_value=True),
            patch.object(bridge, "source_fingerprint", side_effect=PermissionError(EACCES, "Denied", str(private_file))),
            self.assertLogs(bridge._LOG, "DEBUG") as log,
        ):
            bridge._log_build_fingerprint()
        self.assertNotIn(private_file.name, "\n".join(log.output))
        self.assertIn("PermissionError", "\n".join(log.output))

    def test_repack_dequantizes_bit_exactly(self):
        if not self.bridge.is_available():
            self.skipTest("FusionRT extension is required for CPU repack and decode")
        for source, target in REPACKS.items():
            with self.subTest(source=source, target=target):
                n, k = 33, 768
                raw, _, packed = packed_fixture(self.bridge, target, n, k)
                self.assertEqual(self.bridge.repacked_format(source, n, k, allow_q6_a=(target == "Q6_A")), target)
                self.assertEqual(packed.shape, (n, self.bridge.row_bytes_for(target, k)))
                self.assertEqual(packed.dtype, torch.uint8)
                self.assertTrue(packed.is_contiguous())
                self.assertEqual(packed.device.type, "cpu")
                self.assertFalse(torch.equal(packed, raw))
                exact = gguf_weight_fp32(raw, source)
                for weight, name in ((raw, source), (packed, target)):
                    dequant = self.bridge.dequantize_weight(weight, name, n, k, dtype=torch.float32)
                    torch.testing.assert_close(dequant, exact, rtol=0, atol=0)

    def test_row_geometry_rejects_unaligned_k(self):
        for name in BLOCK_256_FORMATS:
            for k in UNALIGNED_K:
                with self.subTest(format=name, k=k):
                    with self.assertRaises(ValueError):
                        self.bridge.row_bytes_for(name, k)

    def test_cuda_device_gate_rejects_cpu_invalid_index_and_pre_sm80(self):
        bridge = self.bridge
        with patch.object(bridge, "_C", SimpleNamespace()), patch.object(torch.cuda, "is_available", return_value=True):
            self.assertFalse(bridge.is_cuda_device_supported("cpu"))
            self.assertIn("CUDA device", bridge.cuda_device_unsupported_reason("cpu"))
            self.assertFalse(bridge.is_cuda_device_supported(-1))
            with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
                self.assertFalse(bridge.is_cuda_device_supported(0))
                self.assertIn("sm_80+", bridge.cuda_device_unsupported_reason(0))
            with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)):
                self.assertTrue(bridge.is_cuda_device_supported(0))
                self.assertEqual(bridge.cuda_device_unsupported_reason(0), "")

    def test_cuda_device_gate_reports_missing_compiled_image(self):
        bridge = self.bridge
        reason = "FusionRT extension contains no CUDA image for sm_89"
        extension = SimpleNamespace(is_cuda_device_supported=lambda device: False,
                                    cuda_device_unsupported_reason=lambda device: reason)
        with patch.object(bridge, "_C", extension), patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)):
            self.assertFalse(bridge.is_cuda_device_supported(torch.device("cuda:0")))
            self.assertEqual(bridge.cuda_device_unsupported_reason(0), reason)

    def test_loader_eligibility_rejects_unaligned_k(self):
        from fusionrt_comfy.loader import is_eligible_packed_linear

        key = "transformer_blocks.0.attn.to_q.weight"
        for name in BLOCK_256_FORMATS:
            with self.subTest(format=name, k=256):
                self.assertTrue(is_eligible_packed_linear(key, name, 33, 256))
            for k in UNALIGNED_K:
                with self.subTest(format=name, k=k):
                    self.assertFalse(is_eligible_packed_linear(key, name, 33, k))


class CudaNumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is required for packed DiT kernels")
        add_comfyui_root()
        from fusionrt_comfy import ops_bridge

        if not ops_bridge.is_available():
            raise unittest.SkipTest("FusionRT CUDA extension is unavailable")
        cls.bridge = ops_bridge
        cls.device = torch.device("cuda", torch.cuda.current_device())
        if not ops_bridge.is_cuda_device_supported(cls.device):
            raise unittest.SkipTest(ops_bridge.cuda_device_unsupported_reason(cls.device))

    def check_output(self, output, x, dense, bias, name):
        self.assertEqual(output.shape, (*x.shape[:-1], dense.shape[0]))
        self.assertEqual(output.device, x.device)
        self.assertEqual(output.dtype, x.dtype)
        self.assertTrue(torch.isfinite(output).all().item())
        if not output.numel():
            return None

        bias_fp32 = None if bias is None else bias.float()
        with fp32_matmul():
            original = F.linear(x.float(), dense, bias_fp32).to(x.dtype)
            kernel_x = q8_1_reference(x) if name in Q8_ACTIVATION_FORMATS else x.float()
            kernel_ref = F.linear(kernel_x, dense, bias_fp32).to(x.dtype)
        kernel_error, kernel_cosine = rel_l2_and_cos(output, kernel_ref)
        original_error, original_cosine = rel_l2_and_cos(output, original)
        self.assertLess(kernel_error, KERNEL_REL_L2[x.dtype], f"{name}: kernel rel_l2={kernel_error:.6g}")
        self.assertGreater(kernel_cosine, 0.995)
        self.assertLess(original_error, 0.02, f"{name}: original activation rel_l2={original_error:.6g}")
        self.assertGreater(original_cosine, 0.995)
        return kernel_error, original_error, original_cosine

    def test_formats_tail_empty_and_batch_sizes(self):
        n, k = 33, 256
        batches = (0, 1, 16, 32, 65)
        for name in (*RAW_FORMATS, *REPACKS.values()):
            raw, source, packed = packed_fixture(self.bridge, name, n, k)
            dense = gguf_weight_fp32(raw, source).to(self.device)
            packed = packed.to(self.device)
            for index, m in enumerate(batches):
                for dtype_index, dtype in enumerate(DTYPES):
                    with self.subTest(format=name, m=m, dtype=dtype):
                        shape = (2, 8, k) if m == 16 else (m, k)
                        x = make_activations(shape, dtype, self.device, seed=31 + index)
                        if m == 16:
                            interleaved = x.new_empty((*shape[:-1], 2 * k))
                            interleaved[..., ::2].copy_(x)
                            interleaved[..., 1::2].fill_(17)
                            x = interleaved[..., ::2]
                            self.assertFalse(x.is_contiguous())
                        bias = None
                        if m in (1, 16, 65):
                            bias_dtype = DTYPES[(index + dtype_index) % len(DTYPES)]
                            bias = torch.linspace(-0.7, 0.4, n, device=self.device, dtype=bias_dtype)
                        output = self.bridge.quantized_linear(x, packed, bias, n, name)
                        self.check_output(output, x, dense, bias, name)

    def test_model_shapes_including_image_sized_strip_mining(self):
        for model, name, m, k, n in MODEL_CASES:
            with self.subTest(model=model, format=name, m=m, k=k, n=n):
                raw, source, packed = packed_fixture(self.bridge, name, n, k)
                dense = gguf_weight_fp32(raw, source).to(self.device)
                x = make_activations((m, k), torch.bfloat16, self.device)
                bias = torch.linspace(-0.5, 0.25, n, device=self.device, dtype=torch.float16)
                output = self.bridge.quantized_linear(x, packed.to(self.device), bias, n, name)
                kernel, original, cosine = self.check_output(output, x, dense, bias, name)
                print(f"\n{model} {name} {m}x{k}x{n}: kernel rel_l2={kernel:.5g}, "
                      f"original rel_l2={original:.5g}, cosine={cosine:.6f}", flush=True)

    def test_two_streams_order_inputs_and_outputs(self):
        n, k = 33, 256
        raw = make_raw_weight("Q6_K", n, k)
        packed = raw.to(self.device)
        dense = gguf_weight_fp32(raw, "Q6_K").to(self.device)
        producer = torch.cuda.current_stream(self.device)
        streams = [torch.cuda.Stream(device=self.device) for _ in range(2)]
        results = []
        for index, stream in enumerate(streams):
            stream.wait_stream(producer)
            with torch.cuda.stream(stream):
                x = make_activations((65, k), torch.float32, self.device, seed=70 + index)
                output = self.bridge.quantized_linear(x, packed, None, n, "Q6_K")
                # Consume the result on the same stream before handing it back.
                results.append((x, output.clone()))
        for stream in streams:
            producer.wait_stream(stream)
        for x, output in results:
            self.check_output(output, x, dense, None, "Q6_K")
        self.assertFalse(torch.equal(results[0][1], results[1][1]))

    def test_q6_k_misaligned_packed_view_matches_aligned_copy(self):
        from fusionrt_comfy.quant import FusionRTOps, make_packed_tensor

        n, k = 33, 256
        raw = make_raw_weight("Q6_K", n, k)
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream):
            view = torch.empty(raw.numel() + 2, dtype=torch.uint8, device=self.device)[2:].view_as(raw)
            view.copy_(raw)
            self.assertEqual(view.storage_offset(), 2)
            self.assertTrue(view.is_contiguous())
            self.assertEqual(view.data_ptr() % 16, 2)

            x = make_activations((65, k), torch.float32, self.device)
            aligned = view.clone()
            expected = self.bridge.quantized_linear(x, aligned, None, n, "Q6_K")
            weight = make_packed_tensor(view, (n, k), x.dtype, "Q6_K")
            layer = FusionRTOps.Linear(k, n, bias=False, device=self.device, dtype=x.dtype)
            layer.load_state_dict({"weight": weight})
            self.assertEqual(layer.weight._qdata.data_ptr(), view.data_ptr())
            with patch.object(self.bridge, "dequantize_weight", side_effect=AssertionError("dense fallback")):
                torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)

    def test_nvfp4_matches_comfy_kitchen_and_fp32_linear(self):
        if not self.bridge.nvfp4_device_supported(self.device):
            self.skipTest("Native NVFP4 requires sm_120+ and FP4-capable cuBLASLt")
        import comfy_kitchen as kitchen
        from comfy_kitchen.backends.eager import quantize_nvfp4 as reference_quantize
        from comfy_kitchen.float_utils import to_blocked

        bridge = self.bridge
        n, k = 131, 80
        self.assertEqual(bridge.nvfp4_swizzled_scale_bytes(n, k), 256 * 8)
        global_scale = 0.5
        w_scale = torch.tensor(global_scale, device=self.device)
        fp4 = torch.tensor([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6, 0],
                           device=self.device)
        indices = torch.arange(n * k, device=self.device).view(n, k)
        linear_scales = (1 + (indices[:, ::16] // 16 % 4) * 0.25).to(torch.float8_e4m3fn)
        w = fp4[(indices + indices // 16) % 16] * linear_scales.float().repeat_interleave(16, 1) * w_scale

        qdata, scales = bridge.nvfp4_quantize_2d(w, global_scale)
        kitchen_qdata, kitchen_scales = kitchen.quantize_nvfp4(w, w_scale)
        expected_scales = to_blocked(linear_scales.view(torch.uint8))
        self.assertTrue(torch.equal(qdata, kitchen_qdata))
        self.assertTrue(torch.equal(scales, kitchen_scales.view(torch.uint8).flatten()))
        self.assertTrue(torch.equal(bridge.nvfp4_swizzle_scales(linear_scales), expected_scales))
        self.assertTrue(torch.equal(scales, expected_scales))
        dense = kitchen.dequantize_nvfp4(kitchen_qdata, w_scale, kitchen_scales, torch.float32)
        torch.testing.assert_close(bridge.nvfp4_dequantize_2d(qdata, scales, global_scale), dense, rtol=0, atol=0)
        torch.testing.assert_close(dense, w, rtol=0, atol=0)

        generator = torch.Generator(device=self.device).manual_seed(57)
        for input_dtype, activation_scale in ((torch.float16, 0.125), (torch.bfloat16, 0.0)):
            with self.subTest(dtype=input_dtype, activation_scale=activation_scale):
                x = torch.randn((3, 5, k * 2), device=self.device, generator=generator).to(input_dtype)[..., ::2]
                bias = torch.linspace(-0.5, 0.5, 2 * n, device=self.device)[::2]
                x_scale = torch.tensor(activation_scale or x.abs().max().item() / (6 * 448), device=self.device)
                xq, xs = reference_quantize(x.reshape(-1, k), x_scale)
                dx = kitchen.dequantize_nvfp4(xq, x_scale, xs, torch.float32).reshape_as(x)
                with fp32_matmul():
                    expected = F.linear(dx, dense, bias)
                value = bridge.nvfp4_linear(x, qdata, kitchen_scales, global_scale, bias, activation_scale, torch.float32)
                torch.testing.assert_close(value, expected, rtol=2e-5, atol=2e-5)
                rel_l2, _ = rel_l2_and_cos(value, expected)
                print(f"\nNVFP4 {input_dtype} scale={activation_scale}: rel_l2={rel_l2:.6g}", flush=True)

    def test_native_nvfp4_apply_bitwise_parity(self):
        if not self.bridge.nvfp4_device_supported(self.device):
            self.skipTest("Native NVFP4 requires sm_120+ and FP4-capable cuBLASLt")
        from comfy.model_patcher import ModelPatcher
        from fusionrt_comfy.nodes import FusionRTApplyOps

        for dtype in (torch.bfloat16, torch.float16):
            for n, k, fixed in ((160, 96, True), (131, 81, True), (144, 96, False)):
                with self.subTest(dtype=dtype, n=n, k=k, fixed=fixed):
                    gen = torch.Generator(device=self.device).manual_seed(1)
                    weight = torch.randn((n, k), dtype=dtype, device=self.device, generator=gen)
                    shape = (2, 13, k) if fixed else (37, k)
                    x = torch.randn(shape, dtype=dtype, device=self.device, generator=gen)
                    scale = torch.tensor(0.001, device=self.device) if fixed else None
                    smoothing = torch.linspace(0.8, 1.2, k, device=self.device) if fixed else None
                    if not fixed:
                        # Exact FP4 codes avoid differences at rounding ties in the two quantizers.
                        x = x.sign() * 6.0
                    layer = native_nvfp4_linear(weight, scale, pre_quant_scale=smoothing)
                    expected = layer(x)
                    patcher = ModelPatcher(layer, self.device, torch.device("cpu"))
                    (branch,) = FusionRTApplyOps().apply_ops(patcher, strict=True, nvfp4=True)
                    branch.inject_model()
                    try:
                        with patch.object(self.bridge, "nvfp4_linear", wraps=self.bridge.nvfp4_linear) as call:
                            actual = layer(x)
                            call.assert_called_once()
                            if fixed:
                                self.assertEqual(call.call_args.kwargs["x_global_scale"], scale.item())
                            else:
                                self.assertTrue(call.call_args.kwargs["round_dynamic_scale"])
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    finally:
                        branch.eject_model()

    @torch.inference_mode()
    def test_native_nvfp4_dynamic_scale_matches_host_corner_cases(self):
        if not self.bridge.nvfp4_device_supported(self.device):
            self.skipTest("Native NVFP4 requires sm_120+ and FP4-capable cuBLASLt")
        from comfy.model_patcher import ModelPatcher
        from fusionrt_comfy.nodes import FusionRTApplyOps

        for dtype in (torch.float16, torch.bfloat16):
            weight = torch.ones((16, 32), device=self.device, dtype=dtype)
            weight[1::2].neg_()
            layer = native_nvfp4_linear(weight)
            inputs = {}
            for name, value in (("nan", float("nan")), ("inf", float("inf")), ("negative_inf", -float("inf")),
                                ("zero", 0.0), ("tiny", 2.0**-20)):
                x = torch.zeros((16, 32), device=self.device, dtype=dtype)
                x[0, 0] = value
                inputs[name] = x
            expected = {name: layer(x) for name, x in inputs.items()}
            patcher = ModelPatcher(layer, self.device, torch.device("cpu"))
            (branch,) = FusionRTApplyOps().apply_ops(patcher, strict=True, nvfp4=True)
            branch.inject_model()
            try:
                for name, x in inputs.items():
                    with self.subTest(dtype=dtype, input=name):
                        with patch.object(self.bridge, "nvfp4_linear", wraps=self.bridge.nvfp4_linear) as native:
                            actual = layer(x)
                        native.assert_called_once()
                        self.assertTrue(native.call_args.kwargs["round_dynamic_scale"])
                        torch.testing.assert_close(actual, expected[name], rtol=0, atol=0, equal_nan=True)
                        inf = expected[name].isinf()
                        self.assertTrue(torch.equal(actual[inf].signbit(), expected[name][inf].signbit()))
            finally:
                branch.eject_model()

    def test_nvfp4_tiled_activation_uses_whole_input_scale(self):
        bridge = self.bridge
        if not bridge.nvfp4_device_supported(self.device):
            self.skipTest("Native NVFP4 requires sm_120+ and FP4-capable cuBLASLt")
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                weight = torch.randn((128, 96), device=self.device, dtype=dtype)
                x = torch.randn((4257, 96), device=self.device, dtype=dtype)
                x[-20:] *= 7
                packed, scales = bridge.nvfp4_quantize_2d(weight, 0.03125)
                rounded_scale = float(x.abs().amax() / 2688)
                expected = torch.cat([
                    bridge.nvfp4_linear(chunk, packed, scales, 0.03125, x_global_scale=rounded_scale)
                    for chunk in x.split(4096)
                ])
                actual = bridge.nvfp4_linear(x, packed, scales, 0.03125, round_dynamic_scale=True)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_nvfp4_rejects_invalid_tensors(self):
        bridge = self.bridge
        self.assertFalse(bridge.nvfp4_device_supported("cpu"))
        self.assertFalse(bridge.nvfp4_device_supported(-1))
        x = torch.zeros((4, 32), device=self.device, dtype=torch.float16)
        if not bridge.nvfp4_device_supported(self.device):
            qdata = torch.zeros((4, 16), device=self.device, dtype=torch.uint8)
            scales = torch.zeros(512, device=self.device, dtype=torch.uint8)
            with self.assertRaisesRegex(RuntimeError, "NVFP4.*(requires|without)|built without NVFP4"):
                bridge.nvfp4_linear(x, qdata, scales, 1.0)
            return

        qdata, scales = bridge.nvfp4_quantize_2d(x, 1.0)
        with self.assertRaisesRegex(RuntimeError, "swizzled scale size"):
            bridge.nvfp4_linear(x, qdata, scales[:-1], 1.0)
        with self.assertRaisesRegex(RuntimeError, "swizzled scale size"):
            bridge.nvfp4_dequantize_2d(qdata, scales[:-1], 1.0)
        with self.assertRaisesRegex(RuntimeError, "float16 or bfloat16 input"):
            bridge.nvfp4_linear(x.float(), qdata, scales, 1.0)
        with self.assertRaisesRegex(RuntimeError, "same CUDA device"):
            bridge.nvfp4_linear(x, qdata, scales.cpu(), 1.0)
        with self.assertRaisesRegex(RuntimeError, "strided CUDA matrix"):
            bridge.nvfp4_quantize_2d(x.cpu(), 1.0)
        with self.assertRaisesRegex(RuntimeError, "uint8 or float8_e4m3fn"):
            bridge.nvfp4_swizzle_scales(torch.zeros((4, 2), device=self.device))


if __name__ == "__main__":
    unittest.main()
