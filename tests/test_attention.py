"""Host override and FusionRT non-causal attention contract tests."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .test_comfy_lifecycle import ComfyTestCase
else:
    from test_comfy_lifecycle import ComfyTestCase


class AttentionTests(ComfyTestCase):
    def setUp(self):
        from comfy.ldm.modules import attention as host
        from fusionrt_comfy import attention, nodes

        self.host = host
        self.attention = attention
        self.nodes = nodes
        self.model = self.patcher_type(nn.Module(), self.cpu, self.cpu)
        self.options = self.model.model_options["transformer_options"]
        self.key = "optimized_attention_override"
        self.enterContext(mock.patch.object(attention, "_valid_input", lambda t: t.dtype == torch.float16))
        self.probe = self.bridge.attention_capabilities
        self.caps = self.enterContext(mock.patch.object(
            self.bridge, "attention_capabilities", return_value=self.bridge.ATTENTION_NATIVE | self.bridge.ATTENTION_INT8_QK,
        ))
        self.kernel = self.enterContext(mock.patch.object(
            self.bridge, "attention_noncausal", side_effect=lambda q, k, v, *, scale, lowprec:
            F.scaled_dot_product_attention(q, k, v, scale=scale or None),
        ))

    def test_node_hooks_arbitrary_model_and_runs_both_host_layouts(self):
        (clone,) = self.nodes.FusionRTApplyOps().apply_ops(self.model)
        options = clone.model_options["transformer_options"]
        self.assertNotIn(self.key, self.options)
        self.assertIn(self.key, options)
        for d in (64, 128):
            q = torch.randn(1, 9, 2 * d, dtype=torch.float16)
            k, v = (torch.randn(1, 11, 2 * d, dtype=q.dtype) for _ in range(2))
            for head_major in (False, True):
                args = (q, k, v)
                if head_major:
                    args = tuple(self.host.AttentionTensorContainer(t.unflatten(-1, (2, d)).transpose(1, 2)) for t in args)
                result = self.host.attention_pytorch(*args, 2, transformer_options=options, skip_reshape=head_major,
                                                     skip_output_reshape=head_major, scale=0.125)
                expected = self.host.attention_pytorch(q, k, v, 2, skip_output_reshape=head_major, scale=0.125)
                torch.testing.assert_close(result, expected)
                self.assertEqual(self.kernel.call_args.kwargs, {"scale": 0.125, "lowprec": False})
        self.assertEqual(self.kernel.call_count, 4)

    def test_fallback_and_override_composition(self):
        previous = mock.Mock(wraps=lambda original, *args, **kwargs: original(*args, **kwargs))
        self.options[self.key] = previous
        self.attention.configure_attention(self.model, "auto")
        self.assertIs(self.options[self.key], previous)
        self.attention.configure_attention(self.model, "fusionrt_lowprec")
        q = torch.randn(1, 5, 128, dtype=torch.float16)
        kwargs = {"transformer_options": self.options}
        self.host.attention_pytorch(q, q, q, 2, **kwargs)
        previous.assert_not_called()
        self.assertTrue(self.kernel.call_args.kwargs["lowprec"])
        self.kernel.reset_mock()
        for options in ({"mask": torch.ones(5, 5, dtype=torch.bool)}, {"enable_gqa": True},
                        {"low_precision_attention": False}, {"attn_precision": torch.float32}, {"scale": 0.0}):
            actual = self.host.attention_pytorch(q, q, q, 2, **kwargs, **options)
            torch.testing.assert_close(actual, self.host.attention_pytorch(q, q, q, 2, **options))
        self.host.attention_pytorch(q, q, q, 4, **kwargs)  # D=32
        self.kernel.assert_not_called()
        self.assertEqual(previous.call_count, 6)
        self.kernel.side_effect = None
        self.kernel.return_value = None  # Native layout/strides declined
        self.host.attention_pytorch(q, q, q, 2, **kwargs)
        self.assertEqual(previous.call_count, 7)
        self.attention.configure_attention(self.model, "default")
        self.assertIs(self.options[self.key], previous)

    def test_absent_extension_and_unavailable_low_precision_install_no_hook(self):
        self.caps.return_value = 0
        self.attention.configure_attention(self.model)
        self.assertNotIn(self.key, self.options)
        self.caps.return_value = self.bridge.ATTENTION_NATIVE
        self.attention.configure_attention(self.model, "fusionrt_lowprec")
        self.assertNotIn(self.key, self.options)
        self.attention.configure_attention(self.model, "fusionrt_fp8_pv")
        self.assertNotIn(self.key, self.options)
        check = mock.Mock(return_value=3)
        with mock.patch.object(self.bridge, "_C", SimpleNamespace(attention_capabilities=check)):
            self.assertEqual(self.probe(self.cpu), 0)
            check.assert_not_called()


class NativeAttentionTests(ComfyTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_native_bhld_and_blhd_on_current_stream(self):
        from fusionrt_comfy.attention import try_attention

        device = torch.device("cuda", torch.cuda.current_device())
        caps = self.bridge.attention_capabilities(device)
        if not caps & self.bridge.ATTENTION_NATIVE:
            self.skipTest("FusionRT built without the optional non-causal attention C API")
        for d, dtype in ((64, torch.float16), (128, torch.bfloat16)):
            for mode, capability, tolerance in (
                ("fusionrt", self.bridge.ATTENTION_NATIVE, 0.008),
                ("fusionrt_lowprec", self.bridge.ATTENTION_INT8_QK, 0.03),
                ("fusionrt_fp8_pv", self.bridge.ATTENTION_FP8_PV, 0.055),
            ):
                if not caps & capability:
                    continue
                with torch.cuda.stream(torch.cuda.Stream(device=device)):
                    q = torch.randn(2, 17, 3, d, device=device, dtype=dtype).transpose(1, 2)
                    k, v = (torch.randn(2, 23, 3, d, device=device, dtype=dtype).transpose(1, 2).contiguous()
                            for _ in range(2))
                    expected = F.scaled_dot_product_attention(q, k, v, scale=0.125)
                    actual = try_attention(q, k, v, 3, mode=mode, scale=0.125, skip_output_reshape=True)
                    self.assertIsNotNone(actual)
                    rel_error = (actual.float() - expected.float()).norm() / expected.float().norm()
                    self.assertLess(float(rel_error), tolerance)
                    bad_q = torch.empty((*q.shape[:-1], d + 1), device=device, dtype=dtype)[..., 1:]
                    self.assertIsNone(try_attention(bad_q, k, v, 3, mode=mode))
