"""Exercise packed AIMDO transfers and bypass injection in an isolated process."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import test_numerics as numerics
    from .test_comfy_lifecycle import ComfyTestCase
else:
    from test_comfy_lifecycle import ComfyTestCase
    import test_numerics as numerics


class DynamicVRAMTests(ComfyTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for AIMDO")
    def test_dynamic_packed_cast_lora_and_legacy_delegate(self):
        if not self.bridge.is_cuda_device_supported():
            self.skipTest("FusionRT packed CUDA is unavailable")
        # AIMDO installs native CUDA allocator hooks for the life of the process.
        result = subprocess.run([sys.executable, str(Path(__file__).resolve())], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=90,
                                env={**os.environ, "COMFYUI_DIR": str(self.comfy_root)})
        if result.returncode == 77:
            self.skipTest("AIMDO cannot initialize on this device")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@torch.no_grad()
def run_dynamic_worker():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    numerics.add_comfyui_root()
    import comfy_aimdo.control as aimdo

    if not aimdo.init():
        return 77
    from comfy import memory_management, model_management as mm, ops
    from comfy.model_patcher import ModelPatcher, ModelPatcherDynamic
    from fusionrt_comfy import loader, ops_bridge, quant

    device = torch.device("cuda", torch.cuda.current_device())
    cpu = torch.device("cpu")
    if not aimdo.init_devices([device.index]):
        return 77
    memory_management.aimdo_enabled = True
    mm.NUM_STREAMS = 2
    rows, cols = 129, 256  # Large enough that Dynamic does not force it resident.
    raw = numerics.make_raw_weight("Q6_K", rows, cols)

    def make_model():
        model = nn.Sequential(quant.FusionRTOps.Linear(cols, rows, bias=False, dtype=torch.float32))
        model.load_state_dict({"0.weight": quant.make_packed_tensor(raw, (rows, cols), torch.float32, "Q6_K")})
        return model

    def reload_model(*, disable_dynamic=False):
        model = make_model()
        cls = ModelPatcher if disable_dynamic else ModelPatcherDynamic
        native = cls(model, device, cpu)
        patcher = loader._adopt_native_patcher(native, reload_model, ())
        assert patcher is native
        return patcher

    base = reload_model()
    assert base.is_dynamic() and id(base) in base.model.dynamic_patchers
    delegate = base.get_non_dynamic_delegate()
    assert not delegate.is_dynamic() and delegate.model is not base.model
    with unittest.TestCase().assertRaisesRegex(ValueError, "LoRA Bypass"):
        delegate.add_patches({"0.weight": None})
    # Force-cast residents are still wrapped and are restored on unload.
    tiny = reload_model()
    tiny.patch_weight_to_device("0.weight", device, force_cast=True)
    assert tiny.model[0].weight.device == device and quant.is_fusionrt_tensor(tiny.model[0].weight)
    tiny.detach()
    assert tiny.model[0].weight.device == cpu

    a = torch.full((1, cols), 0.015625)
    b = torch.ones((rows, 1))
    branch = quant.attach_lora_bypass(base, {"0": [quant.LoRABypassRecord(a, b, 0.5)]})
    assert branch.is_dynamic() and branch.model is base.model
    module = branch.model[0]
    x = numerics.q8_1_reference(numerics.make_activations((3, cols), torch.float32, device))
    expected = F.linear(x, numerics.gguf_weight_fp32(raw, "Q6_K").to(device))
    delta = F.linear(F.linear(x, a.to(device)), b.to(device)) * 0.5
    branch.partially_load(device)
    try:
        assert hasattr(module, "_v") and module.weight.device == cpu
        with (mock.patch.object(ops, "cast_modules_with_vbar", wraps=ops.cast_modules_with_vbar) as cast,
              mock.patch.object(ops_bridge, "quantized_linear", wraps=ops_bridge.quantized_linear) as packed,
              mock.patch.object(ops_bridge, "dequantize_weight", side_effect=AssertionError("packed dequantized"))):
            torch.testing.assert_close(branch.model(x), expected + delta, rtol=1e-4, atol=2e-5)
            cast.assert_called_once()
            packed.assert_called_once()
            assert packed.call_args.args[1].device == device
            assert module.weight.device == cpu and len(mm.STREAMS[device]) == 2
    finally:
        torch.cuda.synchronize(device)
        branch.detach()
    base.partially_load(device)
    try:
        assert "forward" not in vars(module)
        torch.testing.assert_close(base.model(x), expected, rtol=1e-4, atol=2e-5)
    finally:
        torch.cuda.synchronize(device)
        base.detach()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_dynamic_worker())
