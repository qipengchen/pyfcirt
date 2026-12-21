"""Device selection, fresh-session precision and atomic configuration updates."""

import os
import subprocess
import sys
from pathlib import Path

import jax
import pytensor
import pytest

import pyfcirt as fc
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


def _subprocess_pythonpath():
    root = str(Path(__file__).resolve().parents[1])
    entries = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    return os.pathsep.join(dict.fromkeys([root, *(entry for entry in entries if entry)]))


def _backend_environment():
    return dict(
        os.environ,
        PYTHONPATH=_subprocess_pythonpath(),
        JAX_PLATFORMS="",
        JAX_PLATFORM_NAME="",
        PYTENSOR_FLAGS="cxx=,mode=FAST_COMPILE",
    )


@pytest.mark.parametrize("precision", [None, "float32", "float64"])
def test_platform_configures_real_jax_and_pytensor_precision_in_a_fresh_session(
    tmp_path, precision
):
    environment = dict(
        os.environ,
        PYTHONPATH=_subprocess_pythonpath(),
        JAX_PLATFORMS="cpu",
        JAX_ENABLE_X64="false",
        PYTENSOR_FLAGS="floatX=float32,cxx=,mode=FAST_COMPILE",
    )
    code = f"""
import jax
import pytensor
assert not jax.config.x64_enabled
assert pytensor.config.floatX == 'float32'
import pyfcirt as fc
assert jax.config.x64_enabled
assert pytensor.config.floatX == 'float64'
assert jax.config.jax_platforms == 'cpu'
assert 'set_platform' in fc.__all__
precision = {precision!r}
if precision is not None:
    fc.set_platform('cpu', precision=precision)
import jax.numpy as jnp
import pymc as pm
expected = precision or 'float64'
assert str(jnp.ones(1).dtype) == expected
assert jax.default_backend() == 'cpu'
assert jnp.ones(1).device == jax.devices('cpu')[0]
assert pm.Normal.dist().dtype == expected
assert pytensor.config.floatX == expected
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )


@pytest.mark.parametrize("platform", [None, "cpu", "gpu", "cuda", "rocm", "tpu"])
def test_platform_preserves_native_device_selection_and_keeps_cpu_for_accelerators(
    monkeypatch, platform
):
    import jax

    calls = []
    monkeypatch.setattr(jax.config, "update", lambda name, value: calls.append((name, value)))
    monkeypatch.setattr(jax, "devices", lambda backend: calls.append(("devices", backend)))
    fc.set_platform(platform)
    if platform is None:
        expected = []
    elif platform == "gpu":
        expected = [("jax_platforms", None), ("jax_platform_name", "gpu")]
    else:
        expected = [
            ("jax_platform_name", ""),
            ("jax_platforms", "cpu" if platform == "cpu" else f"{platform},cpu"),
        ]
    if platform is not None:
        expected.append(("devices", platform))
    expected.append(("jax_enable_x64", True))
    assert calls == expected


@pytest.mark.parametrize(
    ("platform", "available"),
    [
        ("gpu", "cuda"),
        ("gpu", "rocm"),
        ("cpu", "cuda"),
        ("cuda", "cuda"),
        ("rocm", "rocm"),
        ("tpu", "tpu"),
        ("gpu", "tpu"),
        ("rocm", "cuda"),
        ("not_a_backend", "cuda"),
    ],
)
def test_platform_native_backend_initialization_and_parallel_devices(tmp_path, platform, available):
    environment = _backend_environment()
    code = f"""
from types import SimpleNamespace
from unittest.mock import patch
import jax
import pytensor
import pyfcirt as fc
from jax._src import xla_bridge as xb
from jax._src.pmap import _get_mesh_devices

# Mock only the hardware clients; leave JAX initialization, aliases and default
# backend selection intact, including the mesh-selection path used by pmap.
def client(platform):
    device = SimpleNamespace(process_index=0, platform=platform)
    return SimpleNamespace(
        platform=platform, process_index=lambda: 0, device_count=lambda: 1,
        local_devices=lambda: [device], devices=lambda: [device],
    )

xb._discover_and_register_pjrt_plugins()
assert not xb._backends
platform, available = {platform!r}, {available!r}
cpu = client("cpu")
accelerator = client("tpu" if available == "tpu" else "gpu")
with patch.dict(xb._backend_factories, {{}}, clear=True), patch.object(
    xb.hardware_utils, "has_visible_nvidia_gpu", return_value=True
):
    xb.register_backend_factory("cpu", lambda: cpu, priority=0, fail_quietly=False)
    xb.register_backend_factory(available, lambda: accelerator, priority=200)
    if available != "tpu":
        # GPU preference must also win when a higher-priority TPU is present.
        xb.register_backend_factory("tpu", lambda: client("tpu"), priority=300)
    missing = platform not in {{"cpu", available}} and not (
        platform == "gpu" and available in {{"cuda", "rocm"}}
    )
    if missing:
        jax.config.update("jax_platforms", "cpu")
        keys = ("jax_platforms", "jax_platform_name", "jax_enable_x64")
        previous = [jax.config.values[name] for name in keys]
        precision = pytensor.config.floatX
        try:
            fc.set_platform(platform, precision="float32")
        except RuntimeError:
            pass
        else:
            raise AssertionError("An unavailable explicit accelerator must raise")
        assert [jax.config.values[name] for name in keys] == previous
        assert pytensor.config.floatX == precision
        assert jax.default_backend() == "cpu"
        assert jax.devices() == cpu.devices()
        with jax.enable_x64(False):
            try:
                fc.set_platform(platform, precision="float32")
            except RuntimeError:
                pass
            else:
                raise AssertionError("An unavailable initialized backend must raise")
        assert [jax.config.values[name] for name in keys] == previous
        assert pytensor.config.floatX == precision
        assert xb.get_backend() is cpu
    else:
        fc.set_platform(platform)
        fc.set_platform()  # Preserve the explicit choice when only resetting precision.
        selected = cpu if platform == "cpu" else accelerator
        assert jax.default_backend() == selected.platform
        assert jax.devices() == selected.devices()
        assert jax.devices("cpu") == cpu.devices()
        assert _get_mesh_devices(None, None, 1, None, True) == tuple(selected.devices())
        if platform == "gpu":
            # The absent GPU vendor must not become a required backend.
            assert set(xb.backends()) == {{"cpu", available, "tpu"}}
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )


def test_platform_validates_cuda_with_native_hardware_visibility(tmp_path):
    environment = _backend_environment()
    code = """
import jax
import pyfcirt as fc
from jax._src import xla_bridge as xb

assert not xb._backends
fc.set_platform()
assert not xb._backends
visible_gpu = xb.hardware_utils.has_visible_nvidia_gpu()
try:
    fc.set_platform("cuda")
except RuntimeError as error:
    assert "cuda" in str(error)
    if not visible_gpu:
        assert set(xb.backends()) == {"cpu"}
        assert jax.devices("cpu")
else:
    assert visible_gpu, "Explicit CUDA silently selected CPU on a CPU-only host"
    assert jax.default_backend() == "gpu"
    assert jax.devices("cuda")
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )


def test_platform_rejects_invalid_precision_before_changing_settings(monkeypatch):
    import jax

    monkeypatch.setattr(jax.config, "update", lambda *args: pytest.fail("settings changed"))
    with pytest.raises(ValueError, match="precision"):
        fc.set_platform("cpu", precision="float16")


def test_platform_restores_settings_after_interrupted_probe(monkeypatch):
    import jax
    import pytensor

    previous = dict(jax.config.values)
    precision = pytensor.config.floatX

    def interrupt(platform):
        raise KeyboardInterrupt(platform)

    monkeypatch.setattr(jax, "devices", interrupt)
    with pytest.raises(KeyboardInterrupt, match="gpu"):
        fc.set_platform("gpu", precision="float32")

    assert jax.config.values == previous
    assert pytensor.config.floatX == precision


@pytest.mark.parametrize("platform", [None, "cpu"])
def test_platform_restores_jax_settings_if_pytensor_precision_fails(monkeypatch, platform):
    import jax
    import pytensor

    previous = dict(jax.config.values)
    precision = pytensor.config.floatX
    requested = "float32" if precision == "float64" else "float64"

    def reject(value):
        assert value == requested
        assert jax.config.x64_enabled == previous["jax_enable_x64"]
        raise RuntimeError("precision refused")

    monkeypatch.setattr(jax, "devices", lambda backend: ())
    monkeypatch.setattr(vars(type(pytensor.config))["floatX"], "apply", reject)
    with pytest.raises(RuntimeError, match="precision refused"):
        fc.set_platform(platform, precision=requested)

    assert jax.config.values == previous
    assert pytensor.config.floatX == precision
