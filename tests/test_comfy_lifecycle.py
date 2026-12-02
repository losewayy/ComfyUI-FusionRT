"""Exercise packed weights through the installed ComfyUI patcher and casts."""

import importlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock
from weakref import ref

import gguf
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import test_numerics as numerics
else:
    import test_numerics as numerics


def import_comfyui_gguf(module, comfy_root):
    """Import a real add-on submodule without registering nodes or folder paths."""
    configured = os.environ.get("COMFYUI_GGUF_DIR")
    root = Path(configured) if configured else comfy_root / "custom_nodes" / "ComfyUI-GGUF"
    if not (root / f"{module}.py").is_file():
        raise FileNotFoundError(root / f"{module}.py")
    package = "_fusionrt_test_comfyui_gguf"
    if package not in sys.modules:
        namespace = ModuleType(package)
        namespace.__path__ = [str(root.resolve())]
        sys.modules[package] = namespace
    return importlib.import_module(f"{package}.{module}")


def comfy_test_root():
    root = numerics.add_comfyui_root()
    if root is not None:
        return root
    spec = importlib.util.find_spec("comfy")
    if spec is not None:
        for location in spec.submodule_search_locations or ():
            path = Path(location)
            if (path / "model_patcher.py").is_file():
                return path.parent
    return None


class SyntheticDiT(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.proj_in = linear(256, 33, bias=True, dtype=torch.float32)
        self.proj_out = linear(256, 33, bias=False, dtype=torch.float32)

    def forward(self, x):
        return self.proj_in(x) + self.proj_out(x)


class ComfyTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.comfy_root = comfy_test_root()
        if cls.comfy_root is None:
            raise unittest.SkipTest("Put the ComfyUI checkout on PYTHONPATH or set COMFYUI_DIR")
        from comfy import lora, model_management, ops
        from comfy.model_patcher import ModelPatcher
        from fusionrt_comfy import ops_bridge, quant

        cls.lora = lora
        cls.mm = model_management
        cls.ops = ops
        cls.patcher_type = ModelPatcher
        cls.bridge = ops_bridge
        cls.quant = quant
        cls.cpu = torch.device("cpu")

    def make_dit(self):
        model = SyntheticDiT(self.quant.FusionRTOps.Linear)
        raw = {key: numerics.make_raw_weight("Q6_K", 33, 256, seed=seed)
               for seed, key in enumerate(("proj_in.weight", "proj_out.weight"), start=21)}
        bias = torch.linspace(-0.25, 0.5, 33)
        weights = {key: self.quant.make_packed_tensor(weight, (33, 256), torch.float32, "Q6_K")
                   for key, weight in raw.items()}
        model.load_state_dict({**weights, "proj_in.bias": bias})
        return model, raw, bias

    def assert_packed(self, model, raw, device):
        for key, expected in raw.items():
            weight = model.get_parameter(key)
            self.assertIs(type(weight), self.quant.FusionRTGGUFTensor)
            self.assertTrue(self.quant.is_fusionrt_tensor(weight))
            self.assertEqual(weight.shape, (33, 256))
            self.assertEqual(weight.device, device)
            self.assertEqual(weight.dtype, torch.float32)
            self.assertEqual(weight.nbytes, expected.numel())
            self.assertTrue(torch.equal(weight._qdata.cpu(), expected))


class PackedWrapperTests(ComfyTestCase):
    def test_native_alias_parameter_and_state_dict_keep_packed_bytes(self):
        from comfy.quant_ops import QuantizedTensor
        from comfy_kitchen.tensor import QuantizedTensor as KitchenTensor

        self.assertIs(self.quant.FusionRTGGUFTensor, QuantizedTensor)
        self.assertIs(self.quant.FusionRTGGUFTensor, KitchenTensor)
        self.assertEqual(self.quant.FusionRTGGUFTensor.__name__, "QuantizedTensor")
        model, raw, _ = self.make_dit()
        self.assert_packed(model, raw, self.cpu)
        state = model.state_dict()
        self.assertEqual(set(state), {*raw, "proj_in.bias"})
        for key, packed in raw.items():
            weight = state[key]
            self.assertIs(type(weight), QuantizedTensor)
            self.assertTrue(torch.equal(weight._qdata, packed))
            weight.untyped_storage()  # The host's fast-disk metadata probe must succeed.
            self.assertEqual(weight._qdata.untyped_storage().nbytes(), packed.numel())
            clone = weight.detach().clone()
            self.assertNotEqual(clone.data_ptr(), weight.data_ptr())
            for copied in (clone, torch.empty_like(weight).copy_(weight), weight.to(torch.float16)):
                self.assertIs(type(copied), QuantizedTensor)
                self.assertTrue(torch.equal(copied._qdata, packed))
        self.assertEqual(self.mm.module_size(model), sum(w.numel() for w in raw.values()) + 33 * 4)

    def test_cpu_forward_uses_documented_dense_fallback(self):
        if not self.bridge.is_available():
            self.skipTest("FusionRT extension is required for CPU GGUF decode")
        model, raw, bias = self.make_dit()
        x = numerics.make_activations((2, 3, 256), torch.float32, self.cpu)
        expected = F.linear(x, numerics.gguf_weight_fp32(raw["proj_in.weight"], "Q6_K"), bias)
        expected += F.linear(x, numerics.gguf_weight_fp32(raw["proj_out.weight"], "Q6_K"))
        with mock.patch.object(self.bridge, "quantized_linear", side_effect=AssertionError("CPU CUDA dispatch")):
            torch.testing.assert_close(model(x), expected)
        self.assert_packed(model, raw, self.cpu)

    @torch.inference_mode()
    def test_functional_linear_keeps_packed_weight_through_aten_decomposition(self):
        raw = numerics.make_raw_weight("Q6_K", 3, 256)
        dense = numerics.gguf_weight_fp32(raw, "Q6_K")
        for dtype in numerics.DTYPES:
            weight = self.quant.make_packed_tensor(raw, dense.shape, dtype, "Q6_K")
            matrix = torch.randn(2, 256, dtype=dtype)
            batch = torch.randn(3, 2, 256, dtype=dtype).transpose(0, 1)
            for x in (matrix[0], matrix, batch.contiguous(), batch, batch.unsqueeze(1).expand(-1, 2, -1, -1)):
                for bias in (None, torch.randn(3, dtype=dtype)):
                    with self.subTest(dtype=dtype, shape=x.shape, strides=x.stride(), bias=bias is not None):
                        with (
                            mock.patch.object(self.quant, "_can_run_packed", return_value=True),
                            mock.patch.object(self.bridge, "dequantize_weight", side_effect=AssertionError("dequantized weight")),
                            mock.patch.object(self.bridge, "quantized_linear",
                                              side_effect=lambda a, _w, b, _n, _fmt: F.linear(a, dense.to(dtype), b)) as packed,
                        ):
                            actual = F.linear(x, weight, bias)
                        torch.testing.assert_close(actual, F.linear(x, dense.to(dtype), bias))
                        packed.assert_called_once()
                        self.assertEqual(packed.call_args.args[-2:], (3, "Q6_K"))
                        self.assertEqual(packed.call_args.args[1].data_ptr(), raw.data_ptr())

    def test_functional_linear_and_non_linear_addmm_keep_dense_fallback(self):
        raw = numerics.make_raw_weight("Q6_K", 3, 256)
        dense = numerics.gguf_weight_fp32(raw, "Q6_K")
        weight = self.quant.make_packed_tensor(raw, dense.shape, torch.float32, "Q6_K", strict=True)
        x = torch.randn(3, 2, 256).transpose(0, 1)
        bias = torch.randn(3)
        with (
            mock.patch.object(self.bridge, "dequantize_weight", return_value=dense),
            mock.patch.object(self.bridge, "quantized_linear", side_effect=AssertionError("packed dispatch")),
        ):
            torch.testing.assert_close(F.linear(x, weight, bias), F.linear(x, dense, bias))
            torch.testing.assert_close(weight.t().dequantize(), dense.t())
            with mock.patch.object(self.quant, "_can_run_packed", return_value=True):
                torch.testing.assert_close(
                    torch.addmm(bias, x[0], weight.t(), alpha=2, beta=3),
                    torch.addmm(bias, x[0], dense.t(), alpha=2, beta=3),
                )

    def test_public_lora_loader_rejects_dora_without_mutation(self):
        from fusionrt_comfy import loader

        dit, _, _ = self.make_dit()
        model = nn.Module()
        model.diffusion_model = dit
        model.model_config = SimpleNamespace(unet_config={})
        patcher = loader.FusionRTModelPatcher(model, self.cpu, self.cpu)
        prefix = "diffusion_model.proj_in"
        tensors = {f"{prefix}.lora_up.weight": torch.ones(33, 1),
                   f"{prefix}.lora_down.weight": torch.ones(1, 256),
                   f"{prefix}.dora_scale": torch.ones(33)}
        original = dit.proj_in.weight
        with mock.patch.object(loader.utils, "load_torch_file", return_value=tensors):
            with self.assertRaisesRegex(ValueError, "DoRA"):
                loader.apply_lora_bypass_to_model(patcher, "synthetic.safetensors", 1.0)
        self.assertIs(dit.proj_in.weight, original)
        self.assertNotIn("forward", vars(dit.proj_in))
        self.assertFalse(patcher.patches)
        self.assertFalse(patcher.injections)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the device gate")
    def test_unsupported_cuda_device_rejects_before_cast(self):
        model, raw, bias = self.make_dit()
        x = numerics.make_activations((2, 3, 256), torch.float32, torch.device("cuda"))
        with (
            mock.patch.object(self.bridge, "is_cuda_device_supported", return_value=False) as supported,
            mock.patch.object(self.bridge, "cuda_device_unsupported_reason", return_value="missing test image"),
            mock.patch.object(self.ops, "CastBiasWeightContext", side_effect=AssertionError("cast")),
            self.assertRaisesRegex(RuntimeError, "missing test image"),
        ):
            model(x)
        supported.assert_called_with(x.device)
        self.assert_packed(model, raw, self.cpu)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the runtime fallback policy")
    def test_runtime_cuda_dense_fallback_reports_or_raises(self):
        device = torch.device("cuda", torch.cuda.current_device())
        if not self.bridge.is_cuda_device_supported(device):
            self.skipTest(self.bridge.cuda_device_unsupported_reason(device))
        raw = numerics.make_raw_weight("Q6_K", 3, 256)
        dense = numerics.gguf_weight_fp32(raw, "Q6_K").to(device)
        x = torch.randn((2, 256), device=device)
        bias = torch.randn((3,), device=device)
        packed = self.quant.make_packed_tensor(raw.to(device), dense.shape, torch.float32, "Q6_K", strict=True)
        with mock.patch.object(self.bridge, "dequantize_weight", side_effect=AssertionError("dense decode")):
            with self.assertRaisesRegex(RuntimeError, "strict.*dense CUDA weight"):
                packed.t().dequantize()
            with self.assertRaisesRegex(RuntimeError, "strict.*addmm"):
                torch.addmm(bias, x, packed.t(), alpha=2)
            with self.assertRaisesRegex(RuntimeError, "strict.*transposed"):
                self.quant._dequantized_linear(x[:, :3], packed.t(), None)
        allowed = self.quant.make_packed_tensor(raw.to(device), dense.shape, torch.float32, "Q6_K")
        with mock.patch.object(self.bridge, "report_host_fallback") as fallback:
            torch.testing.assert_close(torch.addmm(bias, x, allowed.t(), alpha=2),
                                       torch.addmm(bias, x, dense.t(), alpha=2))
        fallback.assert_called_once_with("Direct GGUF dense fallback", "aten.addmm.default cannot use the packed kernel")

    def test_lora_sliced_delta_is_bounded_and_preserves_other_columns(self):
        a = torch.randn((2, 4))
        b = torch.randn((3, 2))
        x = torch.randn((2, 5, 4))
        record = self.quant.LoRABypassRecord(a, b, 0.5, slice_start=1, slice_len=3)
        for output in (torch.randn((2, 5, 6)), torch.randn((5, 2, 6)).transpose(0, 1)):
            expected = output.clone()
            expected[..., 1:4] += (x @ a.T * 0.5) @ b.T
            with (
                mock.patch.object(self.quant, "_LORA_DELTA_TILE_BYTES", 24),
                mock.patch.object(self.quant.F, "linear", wraps=F.linear) as linear,
            ):
                self.assertIs(record.apply(x, output), output)
            rows = [call.args[0].shape[0] for call in linear.call_args_list[1:]]
            self.assertEqual(sum(rows), 10)
            self.assertLessEqual(max(rows), 2)
            torch.testing.assert_close(output, expected)

    def test_lora_sliced_delta_preserves_leaf_and_gradients(self):
        a = torch.randn((2, 4), dtype=torch.float64, requires_grad=True)
        b = torch.randn((3, 2), dtype=torch.float64, requires_grad=True)
        x = torch.randn((2, 5, 4), dtype=torch.float64, requires_grad=True)
        output = torch.randn((5, 2, 6), dtype=torch.float64).transpose(0, 1).requires_grad_()
        initial = output.detach().clone()
        record = self.quant.LoRABypassRecord(a, b, -0.375, slice_start=1, slice_len=3)
        with torch.enable_grad(), mock.patch.object(self.quant, "_LORA_DELTA_TILE_BYTES", 48):
            actual = record.apply(x, output)
            independent_delta = (x @ a.T * -0.375) @ b.T
            expected = torch.cat((output[..., :1], output[..., 1:4] + independent_delta, output[..., 4:]), dim=-1)
            inputs = (a, b, x, output)
            actual_grads = torch.autograd.grad(actual.square().sum(), inputs)
            expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
        self.assertTrue(output.is_leaf)
        self.assertNotEqual(actual.data_ptr(), output.data_ptr())
        torch.testing.assert_close(output, initial, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)


class Nvfp4CacheTests(ComfyTestCase):
    def test_inference_scales_are_reread_before_the_linear_call(self):
        from fusionrt_comfy import nvfp4

        cache = nvfp4._WeightCache()
        with torch.inference_mode():
            params = SimpleNamespace(scale=torch.tensor(0.5), block_scale=torch.ones(512, dtype=torch.uint8))
            weight = torch.empty(())
            weight._params = params
            weight._qdata = torch.zeros(16, 16, dtype=torch.uint8)
            module = SimpleNamespace(input_scale=torch.tensor(0.25))
            x = torch.ones(2, 32, dtype=torch.float16)
            geometry = (16, 32, 32)
            with (
                mock.patch.object(self.ops, "CastBiasWeightContext", return_value=nullcontext((weight, None))),
                mock.patch.object(self.bridge, "nvfp4_linear_fp16", return_value=x[:, :16]) as linear,
            ):
                nvfp4._linear(module, x, weight, geometry, cache, dynamic=False)
                self.assertEqual(linear.call_args.args[-2:], (0.5, 0.25))
                module.input_scale.fill_(0.125)
                params.scale.fill_(0.75)
                nvfp4._linear(module, x, weight, geometry, cache, dynamic=False)
                self.assertEqual(linear.call_args.args[-2:], (0.75, 0.125))
                module.input_scale.zero_()
                self.assertIsNone(nvfp4._linear(module, x, weight, geometry, cache, dynamic=False))
                self.assertEqual(linear.call_count, 2)

    def test_inference_packed_copies_are_rebuilt_after_in_place_writes(self):
        from fusionrt_comfy.nvfp4 import _WeightCache

        cache = _WeightCache()
        with (
            torch.inference_mode(),
            mock.patch.object(self.bridge, "nvfp4_swizzle_scales", side_effect=lambda scales: scales.clone()) as swizzle,
            mock.patch.object(torch.cuda, "current_stream") as mocked_stream,
        ):
            params = SimpleNamespace(scale=torch.tensor(1.0), block_scale=torch.ones(16, 2, dtype=torch.uint8),
                                     swizzled=False)
            qdata = torch.zeros(16 * 16 + 1, dtype=torch.uint8)[1:].view(16, 16)
            weight = torch.empty(())
            weight._params, weight._qdata = params, qdata
            cache.refresh(weight, None)
            first = cache.packed(weight, cacheable=True)
            qdata.fill_(7)
            params.block_scale.fill_(2)
            cache.refresh(weight, None)
            second = cache.packed(weight, cacheable=True)
        self.assertEqual(first[0][0, 0].item(), 0)
        self.assertEqual(first[1][0, 0].item(), 1)
        self.assertEqual(second[0][0, 0].item(), 7)
        self.assertEqual(second[1][0, 0].item(), 2)
        self.assertEqual(swizzle.call_count, 2)
        mocked_stream.assert_not_called()


class LoaderRegressionTests(ComfyTestCase):
    def test_conv3d_load_unflattens_only_the_leading_dimensions(self):
        from fusionrt_comfy.loader import _GGUFLoadOps

        model = nn.Sequential(_GGUFLoadOps.Conv3d(3, 5, (2, 4, 6), bias=False))
        key = "0.weight"
        value = torch.arange(5 * 3 * 2 * 4 * 6, dtype=torch.float32).reshape(5, 3, 2, 4, 6)
        state = {key: value.flatten(0, 1)}
        for assign in (False, True):
            model.load_state_dict(state, assign=assign)
            torch.testing.assert_close(model[0].weight, value)
            self.assertEqual(state[key].shape, (15, 2, 4, 6))
        for wrong in (value.reshape(15, 4, 2, 6), state[key][:-1]):
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                model.load_state_dict({key: wrong})
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            nn.Conv3d(3, 5, (2, 4, 6), bias=False).load_state_dict({"weight": state[key]})

    def test_loader_uses_gguf_decoder_for_format_absent_from_native_table(self):
        from fusionrt_comfy import loader

        raw = numerics.make_raw_weight("Q6_K", 3, 256)
        key = "transformer_blocks.0.attn.to_q.weight"
        info = SimpleNamespace(name=key, qtype=14, format_name="Q6_K", shape=(3, 256),
                               storage_shape=(3, 256), row_bytes=210, nbytes=raw.nbytes)
        report = loader.LoadReport()
        with (
            mock.patch.object(loader, "FORMAT_IDS", {}),
            mock.patch.object(loader, "repacked_format", side_effect=AssertionError("native repack selection")),
            mock.patch.object(loader, "dequantize_weight", side_effect=AssertionError("native dequantization")),
        ):
            state = loader._materialize(SimpleNamespace(read_tensor=lambda _: raw), {key: info},
                                        "qwen_image", torch.float32, report, repack=True, allow_q6_a=True)
        torch.testing.assert_close(state[key], numerics.gguf_weight_fp32(raw, "Q6_K"))
        self.assertEqual(report.dense_fallback, 1)
        self.assertEqual(report.payload_bytes, raw.nbytes)
        self.assertGreater(report.timings_s["dense_decode"], 0)

    def test_repack_cache_keeps_native_codec_bytes_and_storage_lifetime(self):
        from fusionrt_comfy import loader

        if not self.bridge.is_available():
            self.skipTest(f"Native CPU codec unavailable: {self.bridge.load_error()}")
        fingerprint = self.bridge.fusionrt_build_fingerprint()
        self.assertTrue(fingerprint)
        raw = numerics.make_raw_weight("Q4_K", 3, 256)
        key = "transformer_blocks.0.attn.to_q.weight"
        unchanged = numerics.make_raw_weight("Q6_K", 3, 256)
        unchanged_key = "transformer_blocks.0.attn.to_k.weight"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.gguf"
            writer = gguf.GGUFWriter(path, "wave3_test")
            writer.add_tensor(key, raw.numpy(), raw_dtype=gguf.GGMLQuantizationType.Q4_K)
            writer.add_tensor(unchanged_key, unchanged.numpy(), raw_dtype=gguf.GGMLQuantizationType.Q6_K)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            cache = loader.RepackCache(directory, 1024**2, fingerprint, self.bridge.fusionrt_build_manifest())

            def materialize(repack=True):
                report = loader.LoadReport()
                with path.open("rb") as file:
                    reader = loader._GGUFReader(file)
                    entries = {info.name: info for info in reader.tensors}
                    weights = loader._materialize(reader, entries, "qwen_image", torch.float32,
                                                  report, repack=repack, allow_q6_a=False, repack_cache=cache)
                torch.testing.assert_close(weights[unchanged_key]._qdata, unchanged)
                return weights[key]._qdata, report

            with mock.patch.object(loader, "repack_weight_cpu", wraps=loader.repack_weight_cpu) as repack_calls:
                cold, cold_report = materialize()
                warm, warm_report = materialize()
                raw_weight, raw_report = materialize(repack=False)
                self.assertEqual(repack_calls.call_count, 1)
            self.assertEqual((cold_report.repacked, warm_report.repacked, warm_report.raw_packed), (1, 1, 1))
            self.assertEqual(raw_report.raw_packed, 2)
            self.assertEqual((cold_report.repack_cpu_calls, warm_report.repack_cpu_calls), (1, 0))
            self.assertEqual(cold_report.repack_cache_events, {"read_miss": 1, "write_stored": 1})
            self.assertEqual(warm_report.repack_cache_events, {"read_hit": 1})
            self.assertEqual(raw_report.repack_cache_events, {})
            self.assertEqual(warm_report.payload_bytes, raw.nbytes + unchanged.nbytes)
            self.assertGreater(warm_report.timings_s["payload_read"], 0)
            self.assertGreater(warm_report.timings_s["cache_lookup"], 0)
            self.assertEqual(warm_report.timings_s["repack_cpu"], 0)
            torch.testing.assert_close(raw_weight, raw)
        # The host can keep or cast cached weights after the files are closed and evicted.
        self.assertEqual(warm.data_ptr() % 16, 0)
        torch.testing.assert_close(warm.clone(), cold)

    def test_clip_node_passes_optional_projector_and_connector(self):
        from fusionrt_comfy import loader, nodes

        node = nodes.FusionRTGGUFCLIPLoader()
        clip = object()
        with (
            mock.patch.object(nodes.folder_paths, "get_filename_list", return_value=["encoder.gguf", "aux.gguf"]),
            mock.patch.object(nodes, "_gguf_path", side_effect=lambda _, name: name),
            mock.patch.object(loader, "load_gguf_text_encoder", return_value=(clip, loader.LoadReport())) as load,
        ):
            for name in ("projector_name", "connector_name"):
                choices, options = node.INPUT_TYPES()["optional"][name]
                self.assertEqual(choices, ["", "encoder.gguf", "aux.gguf"])
                self.assertEqual(options["default"], "")
            self.assertEqual(node.load_clip("encoder.gguf", "minimax", connector_name="aux.gguf"), (clip,))
            self.assertEqual(load.call_args.args, (["encoder.gguf", "aux.gguf"], "minimax"))
            node.load_clip("encoder.gguf", "minimax", projector_name="vision.gguf", connector_name="aux.gguf")
            self.assertEqual(load.call_args.args, (["encoder.gguf", "vision.gguf", "aux.gguf"], "minimax"))

    def test_fused_and_split_qwen3vl_load_through_host_clip_loader(self):
        from comfy import memory_management
        from comfy.text_encoders import minimax, qwen3vl, qwen_image21
        from fusionrt_comfy import loader

        cases = (
            ("qwen_image", "qwen3vl_8b", qwen3vl.Qwen3VL, qwen_image21, "QwenImage21Tokenizer"),
            ("minimax", "qwen3vl_32b", minimax.MiniMaxQwen3VL, minimax, "MiniMaxH3Tokenizer"),
            ("minimax", "qwen3vl_4b", minimax.PH3ImageQwen3VL, minimax, "PH3ImageTokenizer"),
        )
        meta = torch.device("meta")
        host_load = loader.sd.load_text_encoder_state_dicts

        def load_on_meta(state_dicts, *, model_options, **kwargs):
            return host_load(state_dicts, model_options={
                **model_options, "initial_device": meta, "load_device": self.cpu, "offload_device": self.cpu,
            }, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "encoder.gguf"
            path.touch()
            for family, model_name, transformer_type, tokenizer_module, tokenizer_name in cases:
                for fused in (False, True):
                    with self.subTest(model=model_name, fused=fused), ExitStack() as stack:
                        stack.enter_context(mock.patch.object(memory_management, "aimdo_enabled", False))
                        config = {"merged_qkv": fused, "merged_mlp": fused}
                        source = transformer_type(config, torch.float32, meta, self.ops.manual_cast).state_dict()
                        reader = SimpleNamespace(metadata={}, tensors=[
                            SimpleNamespace(name=key, shape=tuple(value.shape), format_name="F32")
                            for key, value in source.items()
                        ])
                        stack.enter_context(mock.patch.object(loader, "_GGUFReader", return_value=reader))
                        materialized = dict(source)
                        if model_name == "qwen3vl_32b":
                            key = "visual.patch_embed.proj.weight"
                            materialized[key] = source[key].flatten(0, 1)
                        stack.enter_context(mock.patch.object(loader, "_materialize", return_value=materialized))
                        stack.enter_context(mock.patch.object(tokenizer_module, tokenizer_name))
                        clip_load = stack.enter_context(mock.patch.object(loader.sd, "load_text_encoder_state_dicts",
                                                                          side_effect=load_on_meta))
                        clip, report = loader.load_gguf_text_encoder([path], family)
                        self.assertGreater(report.timings_s["headers"], 0)
                        self.assertGreater(report.timings_s["host_install"], 0)
                        self.assertIsInstance(clip.patcher, loader.FusionRTModelPatcher)
                        self.assertTrue(clip.patcher.is_clip)
                        self.assertEqual(clip.cond_stage_model.clip, model_name)
                        actual = getattr(clip.cond_stage_model, model_name).transformer
                        self.assertEqual(actual.model.layers[0].self_attn.merged_qkv, fused)
                        self.assertEqual(actual.model.layers[0].mlp.merged_mlp, fused)
                        self.assertEqual(actual.state_dict().keys(), source.keys())
                        self.assertEqual(actual.state_dict()["visual.patch_embed.proj.weight"].shape,
                                         source["visual.patch_embed.proj.weight"].shape)
                        if fused and model_name == "qwen3vl_32b":
                            host_state = clip_load.call_args.args[0][0]
                            self.assertNotIn("model.layers.49.self_attn.q_proj.weight", host_state.keys())

    def test_missing_extension_rejects_raw_q6_k_before_reading_payloads(self):
        from fusionrt_comfy import loader

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(self.bridge, "_C", None),
            mock.patch.object(self.bridge, "_LOAD_ERROR", "test DLL import failure\nextra detail"),
            mock.patch.object(loader._GGUFReader, "read_tensor", side_effect=AssertionError("read GGUF payload")) as read_tensor,
        ):
            for key, load in (
                ("txt_in.in_layer.weight", lambda path: loader.load_gguf_diffusion_model(path, allow_q6_a=False)),
                ("model.layers.0.self_attn.q_proj.weight",
                 lambda path: loader.load_gguf_text_encoder([path], "qwen_image", allow_q6_a=False)),
            ):
                with self.subTest(key=key):
                    path = Path(directory) / "weights.gguf"
                    writer = gguf.GGUFWriter(path, "wave4_test")
                    # A dense prefix must not be read before the missing extension is reported.
                    writer.add_tensor("model.embed_tokens.weight" if key.startswith("model.") else "txt_in.text_norm.weight",
                                      torch.ones((1, 256)).numpy())
                    raw = numerics.make_raw_weight("Q6_K", 2, 256)
                    writer.add_tensor(key, raw.numpy(), raw_dtype=gguf.GGMLQuantizationType.Q6_K)
                    writer.write_header_to_file()
                    writer.write_kv_data_to_file()
                    writer.write_tensors_to_file()
                    writer.close()
                    with self.assertRaisesRegex(RuntimeError, r"Q6_K.*test DLL import failure.*setup\.py build_ext --inplace.*restart ComfyUI"):
                        load(path)
                    path.unlink()
            read_tensor.assert_not_called()

    def test_minimax_rejects_metadata_before_reading_payloads(self):
        from fusionrt_comfy import loader

        shapes = {
            "video_patch_proj.weight": (8, 4),
            "condition_proj.weight": (8, 8),
            "final_layer.video_out.weight": (8, 8),
            "blocks.0.attn.q_norm.weight": (4,),
            "blocks.0.attn.qkv_proj.weight": (24, 8),
            "blocks.0.mlp.fc1.weight": (16, 8),
            "time_embedder.proj_in.weight": (8, 4),
            "time_embedder.proj_out.weight": (4, 8),
            "rope.inv_freq": (2,),
        }
        valid = {"pdd_steps": 2, "pdd_sigmas": [1.0, 0.3, 0.0]}
        cases = (
            ({"pdd_steps": 2}, "pdd_sigmas"),
            (dict(valid, pdd_steps=0), "pdd_steps"),
            (dict(valid, pdd_steps=3), "pdd_steps"),
            (dict(valid, pdd_steps=1, pdd_sigmas=[1.0, 0.0]), "pdd_steps"),
            (dict(valid, hidden_size=99), "hidden_size"),
            (dict(valid, num_layers=2), "num_layers"),
            (dict(valid, token_refiner_num_layers=1), "token_refiner_num_layers"),
            (dict(valid, text_dim=7), "text_dim"),
        )
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            loader._GGUFReader, "read_tensor", side_effect=AssertionError("read GGUF payload")
        ) as read_tensor:
            path = Path(directory) / "model.gguf"
            for config, field in cases:
                with self.subTest(field=field, config=config):
                    writer = gguf.GGUFWriter(path, "wave4_test")
                    writer.add_string("config", json.dumps({"transformer": config}))
                    for key, shape in shapes.items():
                        writer.add_tensor(key, torch.zeros(shape).numpy())
                    writer.write_header_to_file()
                    writer.write_kv_data_to_file()
                    writer.write_tensors_to_file()
                    writer.close()
                    with self.assertRaisesRegex(ValueError, rf"config\.transformer\.{field}"):
                        loader.load_gguf_diffusion_model(path)
                    path.unlink()
            read_tensor.assert_not_called()
        entries = {key: SimpleNamespace(shape=shape) for key, shape in shapes.items()}
        self.assertEqual(loader._minimax_config(entries, "minimax_h3_image", valid)["latents_dim"], 1)

    def test_lora_attention_config_is_counted_and_applied_by_host(self):
        from comfy.ldm.modules import attention
        from fusionrt_comfy import loader

        root = nn.Module()
        root.diffusion_model = nn.Module()
        original = attention.ComfyAttention()
        root.diffusion_model.attn = original
        root.model_config = SimpleNamespace(unet_config={})
        patcher = loader.FusionRTModelPatcher(root, self.cpu, self.cpu)
        config = {"attention": "comfy_kitchen_sol", "tau": 0.75}
        payload = torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)
        self.assertNotIn("diffusion_model.attn.config", root.state_dict())
        with (
            mock.patch.object(loader.utils, "load_torch_file", return_value={
                "diffusion_model.attn.config": payload,
                "diffusion_model.missing.config": payload,
            }),
            mock.patch.object(attention.comfy_kitchen, "sol_attn_is_available", return_value=True),
        ):
            clone, _, report = loader.apply_lora_bypass_to_model(patcher, "adapter.safetensors", 1.0)
        self.assertEqual((report["model_dense"], report["unmatched"]), (1, 1))
        self.assertFalse(clone.patches)
        self.assertIs(root.diffusion_model.attn, original)
        try:
            clone.patch_model(load_weights=False)
            self.assertEqual(root.diffusion_model.attn.config, config)
            self.assertEqual(root.diffusion_model.attn.method, "comfy_kitchen_sol")
        finally:
            clone.unpatch_model()
        self.assertIs(root.diffusion_model.attn, original)


class CudaLifecycleTests(ComfyTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is required for ComfyUI GPU offloading")
        super().setUpClass()
        if not cls.bridge.is_available():
            raise unittest.SkipTest("FusionRT CUDA extension is unavailable")
        cls.device = torch.device("cuda", torch.cuda.current_device())

    def setUp(self):
        self.addCleanup(torch.cuda.synchronize, self.device)
        self.addCleanup(self.mm.reset_cast_buffers)
        for owner, attr in ((self.quant.FusionRTGGUFLayout, "dequantize"),
                            (self.bridge, "dequantize_weight"), (self.lora, "calculate_weight")):
            self.enterContext(mock.patch.object(owner, attr, side_effect=AssertionError(f"unexpected packed {attr}")))
        self.enterContext(numerics.fp32_matmul())

    def make_patcher(self, model, *, fusionrt=True):
        from fusionrt_comfy.loader import FusionRTModelPatcher

        patcher_type = FusionRTModelPatcher if fusionrt else self.patcher_type
        patcher = patcher_type(model, self.device, self.cpu)
        self.addCleanup(patcher.unpatch_model, self.cpu)
        return patcher

    def exact_x(self):
        # Integer Q8 codes times powers of two give zero activation quantization error.
        return numerics.q8_1_reference(numerics.make_activations((2, 8, 256), torch.float32, self.device))

    def make_legacy_linear(self, k=256, name="Q6_K"):
        try:
            ggml = import_comfyui_gguf("ops", self.comfy_root)
        except FileNotFoundError:
            self.skipTest("Install ComfyUI-GGUF or set COMFYUI_GGUF_DIR to run legacy tests")
        layer = ggml.GGMLOps.Linear(k, 33, bias=False)
        raw = (torch.linspace(-0.5, 0.5, 33 * k).reshape(33, k).to(torch.bfloat16).view(torch.uint8)
               if name == "BF16" else numerics.make_raw_weight(name, 33, k))
        layer.weight = nn.Parameter(ggml.GGMLTensor(
            raw, tensor_type=gguf.GGMLQuantizationType[name],
            tensor_shape=torch.Size((33, k)), patches=[],
        ), requires_grad=False)
        return layer

    def test_packed_model_and_clip_saving_rejected_on_cpu_and_cuda(self):
        from comfy.sd import CLIP
        from fusionrt_comfy.loader import FusionRTModelPatcher

        dit, _, _ = self.make_dit()
        root = nn.Module()
        root.diffusion_model = dit
        model = self.make_patcher(root)
        clip = CLIP(no_init=True)
        encoder, _, _ = self.make_dit()
        clip.cond_stage_model = encoder
        clip.patcher = FusionRTModelPatcher(encoder, self.device, self.cpu)
        clip.patcher.is_clip = True
        self.addCleanup(clip.patcher.unpatch_model, self.cpu)
        target = "proj_in.weight"
        for device in (self.device, self.cpu):
            with self.subTest(device=device):
                root.to(device)
                encoder.to(device)
                self.assertIs(type(root.state_dict()["diffusion_model." + target]), self.quant.FusionRTGGUFTensor)
                self.assertIs(type(encoder.state_dict()[target]), self.quant.FusionRTGGUFTensor)
                with self.assertRaisesRegex(RuntimeError, r"diffusion_model\.proj_in\.weight.*safetensors.*GGUF"):
                    model.model_state_dict_for_saving(dit, "diffusion_model.")
                with self.assertRaisesRegex(RuntimeError, r"proj_in\.weight.*safetensors.*GGUF"):
                    clip.state_dict_for_saving()

        buffer_module = nn.Module()
        buffer_module.register_buffer("packed", dit.proj_in.weight.detach())
        with self.assertRaisesRegex(RuntimeError, r"packed.*safetensors"):
            self.make_patcher(buffer_module).model_state_dict_for_saving()
        self.assertTrue(self.quant.is_fusionrt_tensor(buffer_module.state_dict()["packed"]))

    def test_load_offload_cast_and_reload(self):
        model, raw, bias = self.make_dit()
        patcher = self.make_patcher(model)
        x = self.exact_x()
        x_before = x.clone()
        reference = F.linear(x, numerics.gguf_weight_fp32(raw["proj_in.weight"], "Q6_K").to(self.device), bias.to(self.device))
        reference += F.linear(x, numerics.gguf_weight_fp32(raw["proj_out.weight"], "Q6_K").to(self.device))
        packed_size = self.mm.module_size(model)

        # First isolate pageable transfers. Registration itself is checked separately.
        with mock.patch.object(self.mm, "MAX_PINNED_MEMORY", 0):
            patcher.patch_model(self.device)
            self.assertEqual(patcher.loaded_size(), packed_size)
            self.assert_packed(model, raw, self.device)
            torch.testing.assert_close(model(x), reference, rtol=1e-4, atol=2e-5)

            self.assertEqual(patcher.partially_load(self.device, extra_memory=-2 * packed_size), 0)
            self.assertEqual(patcher.loaded_size(), 0)
            self.assertTrue(model.model_lowvram)
            self.assert_packed(model, raw, self.cpu)

            for num_streams, cuda_malloc in ((0, False), (2, False), (2, True)):
                with (
                    self.subTest(num_streams=num_streams, cuda_malloc=cuda_malloc),
                    mock.patch.object(self.mm, "NUM_STREAMS", num_streams),
                    mock.patch.object(self.ops.args, "cuda_malloc", cuda_malloc),
                    mock.patch.object(self.mm, "get_cast_buffer", wraps=self.mm.get_cast_buffer) as gathered,
                    mock.patch.object(self.ops, "uncast_bias_weight", wraps=self.ops.uncast_bias_weight) as release,
                ):
                    layer = model.proj_in
                    ctx = self.ops.CastBiasWeightContext(
                        layer, dtype=layer.weight.dtype, device=x.device, bias_dtype=x.dtype, offloadable=True,
                    )
                    with ctx as (weight, staged_bias):
                        self.assertIs(type(weight), self.quant.FusionRTGGUFTensor)
                        self.assertEqual(weight.device, self.device)
                        self.assertEqual(weight.nbytes, raw["proj_in.weight"].numel())
                        self.assertTrue(torch.equal(weight._qdata.cpu(), raw["proj_in.weight"]))
                        torch.testing.assert_close(staged_bias.cpu(), bias, rtol=0, atol=0)
                        self.assertEqual(ctx.state[2][0] is not None, bool(num_streams))
                    self.assertEqual(gathered.called, bool(num_streams and not cuda_malloc))
                    release.assert_called_once()
                    for _ in range(2):
                        torch.testing.assert_close(model(x), reference, rtol=1e-4, atol=2e-5)
                    self.assert_packed(model, raw, self.cpu)
                    self.assertFalse(patcher.pinned)

            self.assertEqual(patcher.partially_load(self.device, extra_memory=2 * packed_size), packed_size)
            self.assertFalse(model.model_lowvram)
            self.assert_packed(model, raw, self.device)
            torch.testing.assert_close(model(x), reference, rtol=1e-4, atol=2e-5)
            torch.testing.assert_close(x, x_before, rtol=0, atol=0)

    def test_native_cpu_pin_registration_uses_packed_size(self):
        if self.mm.MAX_PINNED_MEMORY <= 0:
            self.skipTest("ComfyUI host pin registration is disabled")
        model, raw, _ = self.make_dit()
        patcher = self.make_patcher(model)
        key = "proj_in.weight"
        ptr = model.proj_in.weight.data_ptr()
        initial = self.mm.TOTAL_PINNED_MEMORY
        try:
            patcher.pin_weight_to_device(key)
            self.assertIn(key, patcher.pinned)
            self.assertEqual(self.mm.PINNED_MEMORY[ptr], raw[key].numel())
            self.assertEqual(self.mm.TOTAL_PINNED_MEMORY - initial, raw[key].numel())
            self.assert_packed(model, raw, self.cpu)
        finally:
            patcher.unpin_all_weights()
        self.assertNotIn(ptr, self.mm.PINNED_MEMORY)
        self.assertEqual(self.mm.TOTAL_PINNED_MEMORY, initial)

    def test_rank_one_stacked_and_offset_lora_clone_switching(self):
        from comfy.weight_adapter.bypass import BypassForwardHook
        from comfy.weight_adapter.lora import LoRAAdapter

        model, raw, bias = self.make_dit()
        patcher = self.make_patcher(model)
        layer = model.proj_in
        original = layer.forward.__func__
        x = self.exact_x()
        x_before = x.clone()
        weight = numerics.gguf_weight_fp32(raw["proj_in.weight"], "Q6_K").to(self.device)
        bias = bias.to(self.device)
        generator = torch.Generator().manual_seed(84)
        a1 = torch.randn((1, 256), generator=generator) * 0.05
        b1 = torch.randn((33, 1), generator=generator) * 0.05
        a2 = torch.randn((2, 256), generator=generator) * 0.05
        b2 = torch.randn((7, 2), generator=generator) * 0.05
        record = self.quant.LoRABypassRecord
        lora1 = record(a1, b1, strength=0.75, alpha=2.0)
        lora2 = record(a2, b2, strength=-0.5, alpha=3.0, slice_start=9, slice_len=7)
        one = self.quant.attach_lora_bypass(patcher, {"proj_in": [lora1]})
        two = self.quant.attach_lora_bypass(one, {"proj_in": [lora2]})
        self.assertIs(one.model, model)
        self.assertIs(two.model, model)
        for branch in (one, two):
            self.addCleanup(branch.unpatch_model, self.cpu)
            self.assertIs(type(branch), type(patcher))
            self.assertNotIn("proj_in.weight", branch.patches)
        self.assertFalse(patcher.clone_has_same_weights(one))
        self.assertFalse(one.clone_has_same_weights(two))

        delta1 = (b1 @ a1).to(self.device) * 1.5
        delta2 = torch.zeros_like(weight)
        delta2[9:16] = (b2 @ a2).to(self.device) * -0.75
        no_lora = F.linear(x, weight, bias)
        dense_mirror = nn.Linear(256, 33, device=self.device)
        with torch.no_grad():
            dense_mirror.weight.copy_(weight)
            dense_mirror.bias.copy_(bias)
        native = LoRAAdapter(set(), (b1, a1, 2.0, None, None, None))
        hook = BypassForwardHook(dense_mirror, native, multiplier=0.75)
        hook.inject()
        try:
            native_reference = dense_mirror(x)
        finally:
            hook.eject()

        for branch, delta in ((patcher, 0), (one, delta1), (two, delta1 + delta2), (one, delta1), (patcher, 0)):
            with mock.patch.object(self.mm, "MAX_PINNED_MEMORY", 0):
                branch.patch_model(self.device, lowvram_model_memory=1)
                try:
                    for _ in range(2):
                        actual = layer(x)
                        torch.testing.assert_close(actual, F.linear(x, weight + delta, bias), rtol=1e-4, atol=2e-5)
                        if branch is one:
                            torch.testing.assert_close(actual, native_reference, rtol=1e-4, atol=2e-5)
                        if branch is two:
                            outside = [*range(9), *range(16, 33)]
                            torch.testing.assert_close(actual[..., outside], native_reference[..., outside], rtol=1e-4, atol=2e-5)
                    self.assert_packed(model, raw, self.cpu)
                finally:
                    branch.unpatch_model(self.cpu)
            self.assertNotIn("forward", vars(layer))
            self.assertIs(layer.forward.__func__, original)
        self.assertGreater((native_reference - no_lora).abs().max().item(), 1e-3)
        torch.testing.assert_close(x, x_before, rtol=0, atol=0)

    def test_invalid_lora_rejected_before_changing_model(self):
        model, raw, _ = self.make_dit()
        patcher = self.make_patcher(model)
        layer = model.proj_in
        original = layer.weight
        record = self.quant.LoRABypassRecord
        a, b = torch.ones(1, 256), torch.ones(33, 1)
        good = record(a, b, 1.0)
        invalid = (record(a[:, :-1], b, 1.0), record(a, b, float("nan")), record(a, b, 1.0, slice_start=32, slice_len=2))
        for item in invalid:
            with self.subTest(record_shape=item.A.shape, strength=item.strength, offset=item.slice_start):
                with self.assertRaises(ValueError):
                    self.quant.attach_lora_bypass(patcher, {"proj_out": [good], "proj_in": [item]})
                self.assertFalse(patcher.injections)
                self.assertFalse(patcher.patches)
                self.assertIs(layer.weight, original)
                self.assertNotIn("forward", vars(model.proj_in))
                self.assertNotIn("forward", vars(model.proj_out))
                self.assert_packed(model, raw, self.cpu)
        with self.assertRaisesRegex(ValueError, "FusionRT LoRA Bypass"):
            patcher.add_patches({"proj_in.weight": ("diff", (torch.zeros(33, 256),))})
        self.assertFalse(patcher.patches)

    def test_apply_gguf_accelerates_and_restores_original_method(self):
        from fusionrt_comfy.nodes import apply_fusionrt_ops

        def new_linear(k, name):
            layer = self.make_legacy_linear(k, name)
            # Preserve the exact bound instance attribute through inject/eject.
            layer.forward_ggml_cast_weights = layer.forward_ggml_cast_weights
            return layer

        model = nn.ModuleDict({"eligible": new_linear(256, "Q6_K"), "patched": new_linear(256, "Q6_K"),
                               "unsupported": new_linear(256, "BF16"), "dtype_fallback": new_linear(256, "Q4_K")})
        model["patched"].weight.patches = [([], "patched.weight")]
        # An explicit different dequant dtype falls back at execution time, even
        # when the underlying bytes and geometry are supported at injection.
        model["dtype_fallback"].dequant_dtype = torch.float16
        original = {path: layer.forward_ggml_cast_weights for path, layer in model.items()}
        weights = {path: layer.weight for path, layer in model.items()}
        patcher = self.make_patcher(model, fusionrt=False)
        x = self.exact_x()
        x_before = x.clone()
        expected = {path: layer(x) for path, layer in model.items()}
        raw = weights["eligible"].as_subclass(torch.Tensor)
        exact = F.linear(x, numerics.gguf_weight_fp32(raw, "Q6_K").to(self.device))
        clone, stats = apply_fusionrt_ops(patcher, strict=True)
        self.addCleanup(clone.eject_model)
        self.assertIs(clone.model, model)
        self.assertEqual(stats["demoted"], 2)
        self.assertEqual(stats["eligible"], 2)
        self.assertIs(model["eligible"].forward_ggml_cast_weights, original["eligible"])

        with mock.patch.object(self.bridge, "quantized_linear", wraps=self.bridge.quantized_linear) as packed:
            try:
                clone.inject_model()
                accelerated = model["eligible"].forward_ggml_cast_weights
                self.assertIsNot(accelerated, original["eligible"])
                clone.inject_model()
                self.assertIs(model["eligible"].forward_ggml_cast_weights, accelerated)
                self.assertIs(model["patched"].forward_ggml_cast_weights, original["patched"])
                for path, layer in model.items():
                    actual = layer(x)
                    if path == "eligible":
                        torch.testing.assert_close(actual, exact, rtol=1e-4, atol=2e-5)
                        error, cosine = numerics.rel_l2_and_cos(actual, expected[path])
                        self.assertLess(error, 0.005)
                        self.assertGreater(cosine, 0.995)
                    else:
                        torch.testing.assert_close(actual, expected[path], rtol=0, atol=0)
                    self.assertIs(layer.weight, weights[path])
                packed.assert_called_once()

                model["eligible"].weight.patches = [([], "eligible.weight")]
                torch.testing.assert_close(model["eligible"](x), expected["eligible"], rtol=0, atol=0)
                packed.assert_called_once()
                model["eligible"].weight.patches = []

                # A foreign GGMLTensor cannot safely use the raw-byte path
                # when the host later assigns it a VBAR allocation.
                with mock.patch.object(model["eligible"], "_v", object(), create=True):
                    torch.testing.assert_close(model["eligible"](x), expected["eligible"], rtol=0, atol=0)
                    packed.assert_called_once()

                # The staging scope must release the weight even if the packed op fails.
                with mock.patch.object(self.ops, "uncast_bias_weight", wraps=self.ops.uncast_bias_weight) as release:
                    packed.side_effect = RuntimeError("injected packed kernel failure")
                    with self.assertRaisesRegex(RuntimeError, "injected packed kernel failure"):
                        model["eligible"](x)
                    release.assert_called_once()
            finally:
                clone.eject_model()
            for path, layer in model.items():
                self.assertIs(layer.forward_ggml_cast_weights, original[path])
                torch.testing.assert_close(layer(x), expected[path], rtol=0, atol=0)
        torch.testing.assert_close(x, x_before, rtol=0, atol=0)

    def test_legacy_apply_copies_misaligned_resident_packed_view(self):
        from fusionrt_comfy.nodes import apply_fusionrt_ops

        layer = self.make_legacy_linear()
        raw = layer.weight.as_subclass(torch.Tensor)
        view = torch.empty(raw.numel() + 2, dtype=torch.uint8, device=self.device)[2:].view_as(raw)
        view.copy_(raw)
        layer.weight = nn.Parameter(type(layer.weight)(
            view, tensor_type=layer.weight.tensor_type, tensor_shape=layer.weight.shape, patches=[],
        ), requires_grad=False)
        self.assertEqual(layer.weight.data_ptr() % 16, 2)

        x = self.exact_x()
        expected = self.bridge.quantized_linear(x, view.clone(), None, layer.out_features, "Q6_K")
        model = nn.ModuleDict({"proj": layer})
        branch, _ = apply_fusionrt_ops(self.make_patcher(model, fusionrt=False), strict=True)
        with mock.patch.object(layer, "forward_ggml_cast_weights", side_effect=AssertionError("dense fallback")):
            branch.inject_model()
            try:
                torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
            finally:
                branch.eject_model()

    def test_legacy_apply_uses_packed_forward_with_fp16_accumulation(self):
        from fusionrt_comfy.nodes import apply_fusionrt_ops

        backend = torch.backends.cuda.matmul
        self.addCleanup(setattr, backend, "allow_fp16_accumulation", backend.allow_fp16_accumulation)
        backend.allow_fp16_accumulation = True
        for prior_present in (False, True):
            with self.subTest(prior_present=prior_present):
                layer = self.make_legacy_linear()
                if prior_present:
                    layer.comfy_force_forward = None
                model = nn.ModuleDict({"proj": layer})
                branch, _ = apply_fusionrt_ops(self.make_patcher(model, fusionrt=False), strict=True)
                x = torch.randn((2, 512), device=self.device, dtype=torch.float16) * 0.1
                with (
                    mock.patch.object(self.ops, "linear_input_act_", side_effect=AssertionError("inlined dense Linear")),
                    mock.patch.object(self.bridge, "quantized_linear", wraps=self.bridge.quantized_linear) as packed,
                ):
                    self.assertTrue(self.ops._fp16_linear_wanted(x))
                    branch.inject_model()
                    try:
                        self.assertIs(vars(layer)["comfy_force_forward"], True)
                        out = self.ops.linear_input_act(layer, x, "swiglu")
                        self.assertEqual(out.shape, (2, 33))
                        packed.assert_called_once()
                    finally:
                        branch.eject_model()
                self.assertEqual("comfy_force_forward" in vars(layer), prior_present)
                if prior_present:
                    self.assertIsNone(vars(layer)["comfy_force_forward"])
                self.assertNotIn("forward_ggml_cast_weights", vars(layer))

    def test_failed_apply_and_bypass_roll_back_together(self):
        from fusionrt_comfy.nodes import apply_fusionrt_ops

        first, last = self.make_legacy_linear(), self.make_legacy_linear()
        original_method = first.forward_ggml_cast_weights
        first.forward_ggml_cast_weights = original_method
        first.comfy_force_forward = None
        model = nn.ModuleDict({"first": first, "last": last})
        base, _ = apply_fusionrt_ops(self.make_patcher(model, fusionrt=False), strict=True)
        record = self.quant.LoRABypassRecord(torch.ones((1, 256)), torch.ones((33, 1)), 1.0)
        branch = self.quant.attach_lora_bypass(base, {"first": [record], "last": [record]})
        self.addCleanup(branch.unpatch_model, self.cpu)
        pre_hook = last.register_forward_pre_hook(lambda _m, _args: None)
        try:
            with self.assertRaisesRegex(ValueError, "last.*forward override or hook"):
                branch.patch_model(load_weights=False)
        finally:
            pre_hook.remove()
        self.assertFalse(branch.is_injected)
        self.assertEqual(len(branch.injections), 1)
        self.assertIs(first.forward_ggml_cast_weights, original_method)
        self.assertIsNone(vars(first)["comfy_force_forward"])
        self.assertNotIn("comfy_force_forward", vars(last))
        self.assertNotIn("forward_ggml_cast_weights", vars(last))
        self.assertNotIn("forward", vars(first))
        self.assertNotIn("forward", vars(last))
        branch.patch_model(load_weights=False)
        self.assertIs(first.comfy_force_forward, True)
        self.assertIn("forward", vars(last))
        branch.eject_model()
        self.assertIs(first.forward_ggml_cast_weights, original_method)
        self.assertNotIn("forward", vars(last))

    def test_unsupported_cuda_device_uses_legacy_fallback(self):
        from fusionrt_comfy.nodes import apply_fusionrt_ops

        layer = self.make_legacy_linear()
        root = nn.ModuleDict({"proj": layer})
        patcher = self.make_patcher(root, fusionrt=False)
        branch, _ = apply_fusionrt_ops(patcher, strict=True)
        x = self.exact_x()
        expected = layer(x)
        with (
            mock.patch.object(self.bridge, "is_cuda_device_supported", return_value=False),
            mock.patch.object(self.bridge, "cuda_device_unsupported_reason", return_value="test GPU arch"),
            mock.patch.object(self.bridge, "quantized_linear", side_effect=AssertionError("packed dispatch")),
        ):
            with self.assertRaisesRegex(RuntimeError, "strict.*test GPU arch.*Disable strict"):
                apply_fusionrt_ops(patcher, strict=True)
            branch.inject_model()
            try:
                torch.testing.assert_close(layer(x), expected)
            finally:
                branch.eject_model()


class NativeNVFP4LifecycleTests(ComfyTestCase):
    def setUp(self):
        self.device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else self.cpu
        if not self.bridge.nvfp4_device_supported(self.device):
            self.skipTest("Native NVFP4 requires sm_120+ and FP4-capable cuBLASLt")
        self.addCleanup(self.mm.reset_cast_buffers)
        self.addCleanup(torch.cuda.synchronize, self.device)

    def make_linear(self, k=96, bias=False):
        gen = torch.Generator(device=self.device).manual_seed(27)
        w = torch.randn((160, k), device=self.device, dtype=torch.bfloat16, generator=gen)
        x = torch.randn((2, 12, k), device=self.device, dtype=w.dtype, generator=gen)
        scale = torch.tensor(0.001, device=self.device)
        return numerics.native_nvfp4_linear(w, scale, w[:, 0].contiguous() if bias else None), x

    def test_cache_reuses_prepared_storage_and_releases_it_on_partial_unload(self):
        from fusionrt_comfy.nodes import apply_fusionrt_ops

        layer, x = self.make_linear()
        root = nn.ModuleDict({"proj": layer})
        expected = layer(x)
        raw = layer.weight._qdata
        unaligned = torch.empty(raw.numel() + 1, dtype=torch.uint8, device=self.device)[1:].view_as(raw)
        unaligned.copy_(raw)
        layer.weight._qdata = unaligned
        patcher = self.patcher_type(root, self.device, self.cpu)
        branch, stats = apply_fusionrt_ops(patcher, strict=True, nvfp4=True)
        self.addCleanup(branch.unpatch_model, self.cpu)
        self.assertEqual(stats["by_format"], {"NVFP4": 1})
        branch.patch_model(device_to=self.device)

        with mock.patch.object(self.bridge, "nvfp4_linear", wraps=self.bridge.nvfp4_linear) as linear:
            for _ in range(2):
                torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
            first, second = linear.call_args_list
            packed = first.args[1]
            self.assertIs(packed, second.args[1])
            self.assertNotEqual(packed.data_ptr(), unaligned.data_ptr())
            cached = ref(packed)
            del first, second, packed
            linear.reset_mock()

            # In-place edits can preserve the wrapper identity and data pointer.
            layer.input_scale.fill_(0.0023)
            layer(x)
            self.assertEqual(linear.call_args.kwargs["x_global_scale"], layer.input_scale.item())
            self.assertIsNone(cached())
            cached = ref(linear.call_args.args[1])
            linear.reset_mock()

        branch.partially_unload(self.cpu, 1)
        self.assertIsNone(cached())
        self.assertEqual(layer.weight.device, self.cpu)
        self.assertIsInstance(layer.weight, self.ops.QuantizedTensor)

    def test_dit_swiglu_uses_native_weight_cast_for_cpu_offload(self):
        from fusionrt_comfy.nodes import apply_fusionrt_ops

        layer, x = self.make_linear()
        gate_up = torch.cat((x, x), dim=-1)
        layer.to(self.cpu)
        expected = self.ops.linear_input_act(layer, gate_up, "swiglu")
        patcher = self.patcher_type(layer, self.device, self.cpu)
        branch, _ = apply_fusionrt_ops(patcher, strict=True, nvfp4=True)
        branch.inject_model()
        try:
            with mock.patch.object(self.bridge, "nvfp4_linear", wraps=self.bridge.nvfp4_linear) as linear:
                torch.testing.assert_close(self.ops.linear_input_act(layer, gate_up, "swiglu"), expected, rtol=0, atol=0)
                linear.assert_called_once()
            self.assertEqual(layer.weight.device, self.cpu)
        finally:
            branch.eject_model()

    def test_lora_fallback_and_unpatch_restore(self):
        from fusionrt_comfy.nodes import apply_fusionrt_ops

        layer, x = self.make_linear()
        root = nn.ModuleDict({"proj": layer})
        original = layer.forward
        expected = layer(x)
        patcher = self.patcher_type(root, self.device, self.cpu)
        base, _ = apply_fusionrt_ops(patcher, strict=True, nvfp4=True)
        lora = base.clone()
        self.addCleanup(lora.unpatch_model, self.cpu)
        self.addCleanup(base.unpatch_model, self.cpu)
        delta = torch.full_like(layer.weight.dequantize(), 0.125)
        self.assertEqual(lora.add_patches({"proj.weight": ("diff", (delta,))}), ["proj.weight"])

        with mock.patch.object(self.bridge, "nvfp4_linear", wraps=self.bridge.nvfp4_linear) as linear:
            lora.patch_model(device_to=self.device)
            changed = layer(x)
            torch.testing.assert_close(changed, original(x), rtol=0, atol=0)
            self.assertFalse(torch.equal(changed, expected))
            linear.assert_not_called()
            lora.unpatch_model(self.cpu)
            self.assertNotIn("forward", vars(layer))
            self.assertNotIn("comfy_force_forward", vars(layer))
            base.patch_model(device_to=self.device)
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
            linear.assert_called_once()

    def test_ineligible_uses_native_linear_and_workspace_oom_propagates(self):
        from fusionrt_comfy.nodes import apply_fusionrt_ops

        layer, x = self.make_linear()
        narrow, _ = self.make_linear(k=80)
        biased, _ = self.make_linear(bias=True)
        root = nn.ModuleDict({"proj": layer, "narrow": narrow, "biased": biased})
        patcher = self.patcher_type(root, self.device, self.cpu)
        with mock.patch.object(self.bridge, "nvfp4_device_supported", return_value=False):
            disabled, stats = apply_fusionrt_ops(patcher, nvfp4=True)
            self.assertEqual(stats["injected"], 0)
            self.assertFalse(disabled.injections)
        disabled, _ = apply_fusionrt_ops(patcher)
        self.assertFalse(disabled.injections)

        branch, stats = apply_fusionrt_ops(patcher, strict=True, nvfp4=True)
        self.addCleanup(branch.eject_model)
        self.assertEqual((stats["eligible"], stats["injected"], stats["demoted"]), (1, 1, 2))
        expected_fp32 = layer(x.float())
        branch.inject_model()
        self.assertNotIn("forward", vars(narrow))
        self.assertNotIn("forward", vars(biased))
        with mock.patch.object(self.bridge, "nvfp4_linear", side_effect=torch.OutOfMemoryError("workspace")) as linear:
            torch.testing.assert_close(layer(x.float()), expected_fp32, rtol=0, atol=0)
            linear.assert_not_called()
            with self.assertRaisesRegex(torch.OutOfMemoryError, "workspace"):
                layer(x)
            linear.assert_called_once()


class MockSolAttention(nn.Module):
    heads = 32
    dim_head = 64

    def __init__(self):
        super().__init__()
        self.to_qkv = nn.Linear(2048, 6144, bias=False, device="meta")
        self.attention = self.attention

    def attention(self, q, k, v):
        weights = (q.float() @ k.float().transpose(-1, -2) / 8).softmax(dim=-1)
        return (weights @ v.float()).to(q.dtype).transpose(1, 2).reshape(q.shape[0], q.shape[2], 2048).nan_to_num()


class NonCausalViT3DDecoder(nn.Module):
    window, block, time_shift, num_global, heads, dim_head = 16, 5, 2, 5, 32, 64

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.ModuleDict({"attn": MockSolAttention()}) for _ in range(24)])

    def iter_decode(self):
        raise NotImplementedError("The mock exercises the attention hook entry point")


class MockSolVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = NonCausalViT3DDecoder()


class VAEWrapper:
    def __init__(self, patcher):
        self.first_stage_model = patcher.model
        self.patcher = patcher

    def clone(self):
        return VAEWrapper(self.patcher.clone())


class SolLifecycleTests(ComfyTestCase):
    def setUp(self):
        from comfy.ldm.minimax import vae as host_vae
        from fusionrt_comfy import vae_accel

        self.accel = vae_accel
        self.enterContext(mock.patch.multiple(host_vae, create=True, MiniMaxH3VideoVAE=MockSolVAE,
                                              NonCausalViT3DDecoder=NonCausalViT3DDecoder, Attention=MockSolAttention))

    def make_vae(self):
        return VAEWrapper(self.patcher_type(MockSolVAE(), self.cpu, self.cpu))

    def test_non_sol_and_incompatible_geometry_fail_before_injection(self):
        not_sol = SimpleNamespace(first_stage_model=nn.Identity())
        self.assertFalse(self.accel.probe_sol_vae_capabilities(not_sol)["is_sol_vae"])
        with self.assertRaisesRegex(RuntimeError, "Sol-H3-VAE"):
            self.accel.apply_sol_vae_acceleration(not_sol)
        vae = self.make_vae()
        vae.first_stage_model.decoder.blocks[0].attn.dim_head = 32
        self.assertFalse(self.accel.probe_sol_vae_capabilities(vae)["eligible_modules"])
        with self.assertRaisesRegex(RuntimeError, "geometry"):
            self.accel.apply_sol_vae_acceleration(vae)
        self.assertFalse(vae.patcher.injections)

    def test_no_candidate_returns_original_and_uses_native_attention(self):
        from fusionrt_comfy.nodes import FusionRTApplySolVAE

        vae = self.make_vae()
        layer = vae.first_stage_model.decoder.blocks[0].attn
        original = layer.attention
        with mock.patch.dict(self.accel._attention_kernels, clear=True), self.assertLogs(self.accel.__name__) as logs:
            out, = FusionRTApplySolVAE().apply_vae(vae)
        self.assertIs(out, vae)
        self.assertFalse(vae.patcher.injections)
        self.assertIs(layer.attention, original)
        self.assertIn("Using native Sol attention", "\n".join(logs.output))

    def test_sol_uses_shared_attention_capability_without_registration(self):
        from fusionrt_comfy import attention

        vae = self.make_vae()
        layer = vae.first_stage_model.decoder.blocks[0].attn
        original = layer.attention
        q = torch.randn(1, 32, 3, 64, dtype=torch.float16)
        k, v = (torch.randn(1, 32, 5, 64, dtype=q.dtype) for _ in range(2))
        fused = torch.zeros_like(q)
        with (
            mock.patch.object(attention, "_valid_input", return_value=True),
            mock.patch.object(self.bridge, "attention_capabilities", return_value=self.bridge.ATTENTION_NATIVE),
            mock.patch.object(self.bridge, "attention_noncausal", return_value=fused) as kernel,
        ):
            clone, _ = self.accel.apply_sol_vae_acceleration(vae)
            self.assertIsNot(clone, vae)
            clone.patcher.inject_model()
            try:
                torch.testing.assert_close(layer.attention(q, k, v), torch.zeros(1, 3, 2048, dtype=q.dtype))
                kernel.assert_called_once_with(q, k, v, scale=0.0, lowprec=False)
                kernel.return_value = None
                torch.testing.assert_close(layer.attention(q, k, v), original(q, k, v))
            finally:
                clone.patcher.eject_model()
        self.assertIs(layer.attention, original)

    def test_convrot_requires_explicit_override_and_compatible_candidate(self):
        vae = self.make_vae()
        name = "test_convrot"
        candidate = mock.Mock()
        with mock.patch.object(self.accel, "_is_convrot_int8", return_value=True):
            self.accel.register_sol_attention_kernel(name, candidate, supports=lambda *_: True)
            self.addCleanup(self.accel.unregister_sol_attention_kernel, name)
            self.assertIs(self.accel.apply_sol_vae_acceleration(vae)[0], vae)
            self.assertIs(self.accel.apply_sol_vae_acceleration(vae, allow_convrot_override=True)[0], vae)
            self.accel.unregister_sol_attention_kernel(name)
            self.accel.register_sol_attention_kernel(name, candidate, supports=lambda *_: True, supports_convrot=True)
            clone, _ = self.accel.apply_sol_vae_acceleration(vae, allow_convrot_override=True)
            self.assertIsNot(clone, vae)
            self.assertTrue(clone.patcher.injections)

    def test_mock_sol_hook_dispatch_and_exact_restore(self):
        vae = self.make_vae()
        layers = [block.attn for block in vae.first_stage_model.decoder.blocks]
        originals = [layer.attention for layer in layers]
        candidate = mock.Mock(side_effect=lambda q, k, v: F.scaled_dot_product_attention(q, k, v)
                              .transpose(1, 2).reshape(q.shape[0], q.shape[2], 2048))
        name = "test_rectangular_fp16"
        self.accel.register_sol_attention_kernel(name, candidate, supports=lambda q, k, v: q.is_contiguous())
        self.addCleanup(self.accel.unregister_sol_attention_kernel, name)
        clone, report = self.accel.apply_sol_vae_acceleration(vae)
        self.assertTrue(report["is_sol_vae"])
        self.assertEqual(len(report["eligible_modules"]), 24)
        self.assertIs(clone.first_stage_model, vae.first_stage_model)
        self.assertIsNot(clone.patcher, vae.patcher)
        self.assertFalse(vae.patcher.injections)
        layer = layers[0]
        try:
            clone.patcher.inject_model()
            for current, original in zip(layers, originals):
                self.assertIsNot(current.attention, original)
            q = torch.zeros(1, 32, 7, 64)
            k = v = torch.ones(1, 32, 12, 64)
            torch.testing.assert_close(layer.attention(q, k, v), originals[0](q, k, v), rtol=0, atol=0)
            candidate.assert_not_called()
            if torch.cuda.is_available():
                generator = torch.Generator(device="cuda").manual_seed(40)
                for lq, lk in ((7, 12), (12, 12)):
                    with self.subTest(lq=lq, lk=lk):
                        q, k, v = [torch.randn((1, 32, length, 64), device="cuda", dtype=torch.float16,
                                               generator=generator) for length in (lq, lk, lk)]
                        expected = originals[0](q, k, v)
                        actual = layer.attention(q, k, v)
                        torch.testing.assert_close(actual, expected, rtol=0.002, atol=0.002)
                        torch.testing.assert_close(actual.clamp(-1, 1), expected.clamp(-1, 1), rtol=0.002, atol=0.002)
                self.assertEqual(candidate.call_count, 2)
                q = q[:, :, ::2, :]
                self.assertFalse(q.is_contiguous())
                torch.testing.assert_close(layer.attention(q, k, v), originals[0](q, k, v), rtol=0, atol=0)
                self.assertEqual(candidate.call_count, 2)
        finally:
            clone.patcher.eject_model()
        for current, original in zip(layers, originals):
            self.assertIs(current.attention, original)


class NativeSolGeometryTests(unittest.TestCase):
    def test_shifted_clipped_windows_and_global_rows(self):
        if comfy_test_root() is None:
            self.skipTest("Set COMFYUI_DIR to a ComfyUI checkout")
        from comfy.ldm.minimax import vae

        decoder_type = getattr(vae, "NonCausalViT3DDecoder", None)
        if decoder_type is None:
            self.skipTest("COMFYUI_DIR does not provide native Sol-H3-VAE geometry")
        # The native index builder reads geometry only. No checkpoint is needed.
        decoder = SimpleNamespace(window=16, block=5, time_shift=2, num_global=5, ring=2, max_windows=64)
        h, w = 17, 19
        for frames in (1, 5, 6, 10):
            with self.subTest(frames=frames):
                geo = decoder_type._build_geometry(decoder, frames, h, w)
                slot_rows = 5 * h * w + 5
                block_count = (frames + 4) // 5
                self.assertEqual(geo["slot_rows"], slot_rows)
                self.assertEqual(len(geo["glob"]), 5 * block_count)
                for shift_index, shift in enumerate(geo["shifts"]):
                    temporal, spatial = (2, 8) if shift_index else (0, 0)
                    expected = {}
                    for t in range(frames):
                        base = (t // 5) * slot_rows + (t % 5) * h * w
                        for y in range(h):
                            for x in range(w):
                                cell = ((t + temporal) // 5, (y + spatial) // 16, (x + spatial) // 16)
                                expected.setdefault(cell, []).append(base + y * w + x)
                    actual = {}
                    for queued_block, groups in enumerate(shift["windows_at"]):
                        for queries, keys in groups:
                            for q, k in zip(queries.tolist(), keys.tolist()):
                                blocks = sorted({slot // slot_rows for slot in q})
                                self.assertEqual(queued_block, blocks[-1])
                                self.assertEqual(k[:len(q)], q)
                                global_keys = []
                                for block in blocks:
                                    start = block * slot_rows + min(5, frames - 5 * block) * h * w
                                    global_keys.extend(range(start, start + 5))
                                self.assertEqual(k[len(q):], global_keys)
                                self.assertNotIn(q[0], actual)
                                actual[q[0]] = q
                    self.assertEqual(actual, {q[0]: q for q in expected.values()})
                    self.assertTrue(torch.equal(shift["ids"][geo["glob"]], torch.zeros(5 * block_count, 3)))


if __name__ == "__main__":
    unittest.main()
