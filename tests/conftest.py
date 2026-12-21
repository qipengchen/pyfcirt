"""Ordinary tests never execute posterior MCMC."""

import os

import pytest

from tests.factories.inputs import mixed_model
from tests.factories.samples import supplied_posterior, workflow_point


@pytest.fixture(autouse=True)
def forbid_posterior_mcmc(request, monkeypatch):
    import pymc as pm

    from pyfcirt.inference import runner, task

    if request.node.get_closest_marker("mcmc"):
        if not request.node.get_closest_marker("slow"):
            pytest.fail("MCMC tests must also be marked slow")
        if os.environ.get("PYFCIRT_RUN_MCMC_SMOKE") != "1":
            pytest.skip("Set PYFCIRT_RUN_MCMC_SMOKE=1 to run MCMC smoke tests")
        return

    def forbidden(*args, **kwargs):
        raise AssertionError("Posterior MCMC is forbidden in ordinary tests")

    monkeypatch.setattr(pm, "sample", forbidden)
    monkeypatch.setattr(task, "warmup", forbidden)
    # The runner imports warmup directly. controlled_task replaces this binding with its stub.
    monkeypatch.setattr(runner, "warmup", forbidden)


@pytest.fixture
def supplied_model():
    model = mixed_model()
    return supplied_posterior(model, workflow_point(model), inference_method="mcmc")


@pytest.fixture
def graph_builds(monkeypatch):
    """Observe lazy native construction without depending on the cache implementation."""
    from unittest.mock import Mock

    from pyfcirt.models.assembly import ModelGraph

    build = Mock(wraps=ModelGraph.build)
    monkeypatch.setattr(ModelGraph, "build", build)
    return build


@pytest.fixture
def formulae():
    pytest.importorskip("formulae")


@pytest.fixture
def reference():
    model = mixed_model()
    return model, workflow_point(model)
