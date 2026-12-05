"""Process-wide device and floating-point settings through native library APIs."""

from typing import Literal

import jax
import pymc.sampling.jax  # noqa: F401 -- initialize PyMC's native CPU-chain setup before arrays
import pytensor
from jax._src.xla_bridge import backends_are_initialized
from jax.extend.backend import clear_backends


def set_platform(
    platform: str | None = None,
    *,
    precision: Literal["float32", "float64"] = "float64",
) -> None:
    """Choose device and precision before preparing data or building graphs.

    Existing arrays and initialized devices follow native JAX behavior.
    Failed updates restore the previous settings.

    Args:
        platform: JAX backend name. None preserves automatic device selection.
        precision: Floating-point precision for JAX and PyTensor.

    Raises:
        ValueError: The requested precision is unsupported.
        RuntimeError: JAX cannot use the requested backend.
    """
    if precision not in {"float32", "float64"}:
        raise ValueError("precision must be 'float32' or 'float64'")
    updates = {}
    if platform == "gpu":
        # An explicit GPU list requires every vendor backend; native preference
        # resolves the alias to an available GPU and also controls parallel sampling.
        updates.update(jax_platforms=None, jax_platform_name="gpu")
    elif platform is not None:
        updates.update(
            jax_platform_name="", jax_platforms="cpu" if platform == "cpu" else f"{platform},cpu"
        )
    previous = {name: jax.config.values[name] for name in (*updates, "jax_enable_x64")}
    previous_precision = pytensor.config.floatX
    may_initialize = platform is not None and not backends_are_initialized()
    try:
        for name, value in updates.items():
            jax.config.update(name, value)
        if platform is not None:
            jax.devices(platform)
        # Set PyTensor first. JAX's native precision update writes the global value.
        pytensor.config.floatX = precision
        jax.config.update("jax_enable_x64", precision == "float64")
    except BaseException:
        # Interrupts during backend initialization also require rollback.
        if pytensor.config.floatX != previous_precision:
            pytensor.config.floatX = previous_precision
        for name, value in previous.items():
            if jax.config.values[name] != value:
                jax.config.update(name, value)
        # Clear only clients created during this call.
        if may_initialize and backends_are_initialized():
            clear_backends()
        raise


set_platform()
