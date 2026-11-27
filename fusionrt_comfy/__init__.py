import logging

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, apply_fusionrt_ops
from .ops_bridge import is_available, load_error
from .vae_accel import (
    apply_sol_vae_acceleration,
    probe_sol_vae_capabilities,
    register_sol_attention_kernel,
    unregister_sol_attention_kernel,
)

if not is_available():
    logging.getLogger(__name__).warning(
        "FusionRT nodes registered. Build the FusionRT _C extension for packed CUDA execution (%s).",
        load_error(),
    )

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "apply_fusionrt_ops",
    "apply_sol_vae_acceleration",
    "probe_sol_vae_capabilities",
    "register_sol_attention_kernel",
    "unregister_sol_attention_kernel",
]
