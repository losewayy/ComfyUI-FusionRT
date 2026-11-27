import logging

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, apply_fusionrt_ops
from .ops_bridge import is_available
from .vae_accel import (
    apply_sol_vae_acceleration,
    probe_sol_vae_capabilities,
    register_sol_attention_kernel,
    unregister_sol_attention_kernel,
)


def _extension_unavailable_message():
    from . import ops_bridge

    error = ops_bridge.load_error()
    detail = error.strip().splitlines()[0] if error and error.strip() else "import error unavailable"
    return (
        f"FusionRT _C extension could not be imported ({detail}). "
        "From the FusionRT project directory, run 'python setup.py build_ext --inplace' "
        "with ComfyUI's Python, then restart ComfyUI."
    )


if not is_available():
    logging.getLogger(__name__).warning("%s", _extension_unavailable_message())

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "apply_fusionrt_ops",
    "apply_sol_vae_acceleration",
    "probe_sol_vae_capabilities",
    "register_sol_attention_kernel",
    "unregister_sol_attention_kernel",
]
