"""Exercise packed weights through the installed ComfyUI patcher and casts."""

import importlib
import os
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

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
        cls.comfy_root = numerics.add_comfyui_root()
        if cls.comfy_root is None:
            raise unittest.SkipTest("Set COMFYUI_DIR to a ComfyUI checkout")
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

        try:
            ggml = import_comfyui_gguf("ops", self.comfy_root)
        except FileNotFoundError:
            self.skipTest("Set COMFYUI_GGUF_DIR to the ComfyUI-GGUF add-on")

        def new_linear(k, name):
            layer = ggml.GGMLOps.Linear(k, 33, bias=False)
            raw = (torch.linspace(-0.5, 0.5, 33 * k).reshape(33, k).to(torch.bfloat16).view(torch.uint8)
                   if name == "BF16" else numerics.make_raw_weight(name, 33, k))
            layer.weight = nn.Parameter(ggml.GGMLTensor(
                raw, tensor_type=gguf.GGMLQuantizationType[name],
                tensor_shape=torch.Size((33, k)), patches=[],
            ), requires_grad=False)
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

    def test_mock_sol_hook_dispatch_and_exact_restore(self):
        vae = self.make_vae()
        layers = [block.attn for block in vae.first_stage_model.decoder.blocks]
        originals = [layer.attention for layer in layers]
        clone, report = self.accel.apply_sol_vae_acceleration(vae)
        self.assertTrue(report["is_sol_vae"])
        self.assertEqual(len(report["eligible_modules"]), 24)
        self.assertIs(clone.first_stage_model, vae.first_stage_model)
        self.assertIsNot(clone.patcher, vae.patcher)
        self.assertFalse(vae.patcher.injections)
        candidate = mock.Mock(side_effect=lambda q, k, v: F.scaled_dot_product_attention(q, k, v)
                              .transpose(1, 2).reshape(q.shape[0], q.shape[2], 2048))
        name = "test_rectangular_fp16"
        self.accel.register_sol_attention_kernel(name, candidate, supports=lambda q, k, v: q.is_contiguous())
        self.addCleanup(self.accel.unregister_sol_attention_kernel, name)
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
        if numerics.add_comfyui_root() is None:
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
