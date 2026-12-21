"""Fit options and native sampler forwarding with controlled results."""

import numpy as np
import pymc as pm
import pytest
import xarray as xr

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.assertions import runtime_snapshot
from tests.factories.inputs import mixed_inputs, mixed_model
from tests.factories.samples import theta_samples, workflow_point


@pytest.mark.parametrize("log_likelihood", ["response", ""])
def test_fit_rejects_bare_log_likelihood_names(monkeypatch, log_likelihood):
    model = mixed_model()
    before = model.idata
    monkeypatch.setattr(pm, "sample", lambda **kwargs: pytest.fail("Unexpected sampling"))

    with pytest.raises(TypeError, match="log_likelihood.*sequence of response names"):
        model.fit(nuts_sampler="pymc", idata_kwargs={"log_likelihood": log_likelihood})

    assert model.idata is before


@pytest.mark.parametrize("native_checks", [None, True])
@pytest.mark.parametrize("sampler", ["default", None, "pymc", "blackjax", "numpyro", "nutpie"])
def test_fit_forwards_native_options_and_invalidates_only_after_success(
    monkeypatch, native_checks, sampler
):
    import pandas as pd

    model = mixed_model()
    model.idata["information"] = xr.Dataset({"old": 1})
    model.idata.attrs.update(sampling="old GTUM record", sampling_previous=True, study="kept")
    graph = model.build()
    calls = []
    posterior = workflow_point(model).expand_dims(chain=["mock"], draw=[0, 1])
    prepared = model.prepared
    prepared_before = runtime_snapshot(prepared)
    bindings = dict(model_runtime(model).bindings.parameters)

    def capture(**kwargs):
        assert pm.modelcontext(None) is graph
        calls.append(kwargs)
        return xr.DataTree.from_dict(
            {"posterior": posterior, "sample_stats": xr.Dataset({"ok": 1})}
        )

    monkeypatch.setattr(pm, "sample", capture)
    conversion = {"log_likelihood": False, "coords": {"person": ["wrong"], "extra": ["kept"]}}
    returned = model.fit(
        draws=2,
        tune=0,
        chains=1,
        nuts={"chain_method": "vectorized"},
        progressbar=False,
        random_seed=17,
        idata_kwargs=conversion,
        **({} if sampler == "default" else {"nuts_sampler": sampler}),
        **({} if native_checks is None else {"compute_convergence_checks": native_checks}),
    )
    assert conversion == {
        "log_likelihood": False,
        "coords": {"person": ["wrong"], "extra": ["kept"]},
    }
    received = calls[0]["idata_kwargs"]
    assert received["log_likelihood"] is False
    assert received["coords"]["extra"] == ["kept"]
    assert received["coords"]["person"].tolist() == [1, 2]
    assert returned is model.idata
    expected_sampler = "blackjax" if sampler == "default" else sampler
    assert calls[0]["nuts_sampler"] == expected_sampler
    if expected_sampler is None:
        assert "sampling_nuts_sampler" not in model.idata.attrs
    else:
        assert model.idata.attrs["sampling_nuts_sampler"] == expected_sampler
    assert calls[0]["nuts"] == {"chain_method": "vectorized"}
    assert calls[0]["progressbar"] is False
    assert calls[0]["compute_convergence_checks"] is bool(native_checks)
    assert model.idata.attrs["sampling_draws"] == 2
    assert all(not name.endswith("_raw") for name in calls[0]["var_names"])
    assert model.idata.attrs["inference_method"] == "mcmc"
    assert "sampling" not in model.idata.attrs and "sampling_previous" not in model.idata.attrs
    assert model.idata.attrs["study"] == "kept"
    assert "information" not in model.idata
    assert model.idata.attrs["posterior_run_id"]
    with pytest.raises(ValueError, match="overwrite"):
        model.fit()
    coefficients, point = fc.coef(model, kind="stats"), fc.parameter_point(model)
    # The native sampler boundary supplies the same final arrays for each backend.
    # Downstream analysis must not need backend-specific naming or reconstruction.
    model.fit(nuts_sampler="pymc", draws=2, tune=0, chains=1, progressbar=False, overwrite=True)
    assert calls[-1]["nuts_sampler"] == "pymc"
    pd.testing.assert_frame_equal(fc.coef(model, kind="stats"), coefficients)
    xr.testing.assert_identical(fc.parameter_point(model), point)
    xr.testing.assert_identical(
        model.idata["posterior"].to_dataset(), prepared.annotate_coordinates(posterior)
    )
    assert model.prepared is prepared and model.build() is graph
    xr.testing.assert_identical(runtime_snapshot(prepared), prepared_before)
    assert model_runtime(model).bindings.parameters.keys() == bindings.keys()
    for key, binding in bindings.items():
        assert model_runtime(model).bindings.parameters[key] is binding
        assert binding is graph[binding.name]
    before = model.idata.copy(deep=True)

    def failure(**kwargs):
        raise RuntimeError("captured sampler failure")

    monkeypatch.setattr(pm, "sample", failure)
    with pytest.raises(RuntimeError, match="captured"):
        model.fit(overwrite=True)
    xr.testing.assert_identical(model.idata, before)


@pytest.mark.parametrize("seed", [None, np.int64(17), [3, 8], np.random.default_rng(4)])
def test_fit_records_serializable_native_seed_configuration_and_log_units(monkeypatch, seed):
    model = mixed_model()
    bindings = model_runtime(model).bindings
    posterior = workflow_point(model).expand_dims(chain=[0], draw=[0, 1])
    likelihood = xr.Dataset(
        {
            response.batch.response_name: xr.DataArray(
                np.full((1, 2, len(response.batch.y)), -0.5),
                dims=("chain", "draw", response.batch.obs_dim),
                coords={
                    "chain": [0],
                    "draw": [0, 1],
                    response.batch.obs_dim: model.prepared.coords[response.batch.obs_dim],
                },
            )
            for response in bindings.responses
        }
    )
    selected = ["theta"]

    def capture(**kwargs):
        assert kwargs["var_names"] == selected
        assert kwargs["random_seed"] is seed
        return xr.DataTree.from_dict(
            {"posterior": posterior, "log_likelihood": likelihood, "observed_data": xr.Dataset()}
        )

    monkeypatch.setattr(pm, "sample", capture)
    result = model.fit(var_names=selected, random_seed=seed)
    assert selected == ["theta"]
    assert result.attrs["sampling_draws"] == 1000
    if isinstance(seed, np.integer):
        assert type(result.attrs["sampling_random_seed"]) is int
        assert result.attrs["sampling_random_seed"] == int(seed)
    assert result["log_likelihood"].response.sizes["obs"] == 7
    assert result["log_likelihood"].response.attrs["complete_observations"]


@pytest.mark.parametrize("platform,expected", [("gpu", "vectorized"), ("cpu", "parallel")])
@pytest.mark.parametrize("sampler", ["blackjax", "numpyro", "pymc", "nutpie", None])
def test_fit_selects_only_jax_chain_defaults_and_preserves_core_detection(
    monkeypatch, platform, expected, sampler
):
    import jax

    model = mixed_model()
    calls = []
    monkeypatch.setattr(jax, "default_backend", lambda: platform)
    posterior = theta_samples(model)
    monkeypatch.setattr(pm, "sample", lambda **kwargs: calls.append(kwargs) or posterior)
    options = {"target_accept": 0.8}
    model.fit(nuts_sampler=sampler, nuts=options, nuts_sampler_kwargs=None)
    assert options == {"target_accept": 0.8}
    assert calls[0]["nuts_sampler_kwargs"] is None
    assert "cores" not in calls[0]
    if sampler == "blackjax" and platform == "gpu":
        assert calls[0]["progressbar"] is False
    else:
        assert "progressbar" not in calls[0]
    assert calls[0]["nuts"] == dict(
        options, **({"chain_method": expected} if sampler in {"blackjax", "numpyro"} else {})
    )


@pytest.mark.parametrize("given", [{}, {"chain_method": "vectorized"}])
def test_fit_preserves_native_legacy_sampler_options(monkeypatch, given):
    import jax

    model = mixed_model()
    calls = []
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    posterior = theta_samples(model)
    monkeypatch.setattr(pm, "sample", lambda **kwargs: calls.append(kwargs) or posterior)
    original = dict(given)
    model.fit(nuts_sampler_kwargs=given, progressbar=True)
    assert given == original
    assert calls[0]["progressbar"] is True
    assert "nuts" not in calls[0]
    assert calls[0]["nuts_sampler_kwargs"] == {
        "chain_method": given.get("chain_method", "parallel")
    }


def test_fit_rejects_foreign_native_model(monkeypatch):
    from dataclasses import replace

    fc_input, items = mixed_inputs()
    answers = items.responses.frame.assign(response=[0, 1, 1])
    other = fc.Model((fc_input, replace(items, responses=replace(items.responses, frame=answers))))
    model = mixed_model()
    graph, tree, prepared = model.build(), model.idata, model.prepared
    assert other.prepared.scoring_batch_identity != prepared.scoring_batch_identity
    calls = []

    def sample(**kwargs):
        calls.append(kwargs["model"])
        return theta_samples(model)

    monkeypatch.setattr(pm, "sample", sample)
    for options in ({"model": other.build()}, {"idata_kwargs": {"model": other.build()}}):
        with pytest.raises(TypeError, match="native model"):
            model.fit(**options)
        assert not calls and model.idata is tree
        assert model.prepared is prepared and model.build() is graph
    model.fit(var_names=["theta"])
    assert calls == [graph]


@pytest.mark.parametrize("sampler", ["pymc", "numpyro", "blackjax", "nutpie", None])
@pytest.mark.parametrize("key", ["nuts", "nuts_sampler_kwargs"])
@pytest.mark.parametrize(
    "direct,nested,target", [(None, None, 0.8), (0.91, None, 0.91), (None, 0.96, 0.96)]
)
def test_fit_preserves_nested_sampler_options(monkeypatch, sampler, key, direct, nested, target):
    model = mixed_model()
    options = {} if nested is None else {"target_accept": nested}
    original = options.copy()

    def normalize(**kwargs):
        nuts = kwargs[key]
        assert nuts is not options
        if "target_accept" in kwargs:
            assert "target_accept" not in nuts
            nuts["target_accept"] = kwargs.pop("target_accept")
        assert nuts.pop("target_accept") == target
        return theta_samples(model)

    monkeypatch.setattr(pm, "sample", normalize)
    result = model.fit(nuts_sampler=sampler, target_accept=direct, **{key: options})
    assert result.attrs["sampling_target_accept"] == target
    assert options == original


@pytest.mark.parametrize(
    "options",
    [
        {"nuts": {}, "nuts_sampler_kwargs": {}},
        {"target_accept": 0.8, "nuts": {"target_accept": 0.95}},
        {"target_accept": 0.9, "nuts_sampler_kwargs": {"target_accept": 0.9}},
    ],
)
def test_fit_rejects_duplicate_native_options(options):
    with pytest.raises(ValueError, match="both|defined twice"):
        mixed_model().fit(**options)


@pytest.mark.parametrize("flag", ["overwrite", "retain_calibration", "return_inferencedata"])
@pytest.mark.parametrize("value", [0, 1, "False", np.bool_(True), None])
def test_fit_rejects_invalid_lifecycle_flags(flag, value):
    model = mixed_model()
    before = model.idata
    with pytest.raises(TypeError, match=flag):
        model.fit(**{flag: value})
    assert model.idata is before
