"""Device and precision updates must publish atomically."""

import jax
import pytensor
import pytest

from pyfcirt import config


@pytest.mark.parametrize("failure_stage", ["devices", "precision"])
def test_platform_failure_restores_native_settings(monkeypatch, failure_stage):
    names = ("jax_platforms", "jax_platform_name", "jax_enable_x64")
    previous = {name: jax.config.values[name] for name in names}
    previous_precision = pytensor.config.floatX
    precision = "float32" if previous_precision == "float64" else "float64"
    update = jax.config.update
    platform = "gpu" if previous["jax_platform_name"] != "gpu" else "cpu"

    def fail_devices(platform):
        assert any(jax.config.values[name] != previous[name] for name in names[:2])
        if failure_stage == "devices":
            raise RuntimeError("backend failure")

    def fail_precision(name, value):
        update(name, value)
        if name == "jax_enable_x64" and value != previous[name]:
            assert pytensor.config.floatX == precision
            raise RuntimeError("precision failure")

    monkeypatch.setattr(jax, "devices", fail_devices)
    if failure_stage == "precision":
        monkeypatch.setattr(jax.config, "update", fail_precision)

    with pytest.raises(RuntimeError, match="failure"):
        config.set_platform(platform, precision=precision)

    assert {name: jax.config.values[name] for name in names} == previous
    assert pytensor.config.floatX == previous_precision
