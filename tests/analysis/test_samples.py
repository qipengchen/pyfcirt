"""Posterior provenance, labelled draws and joint state selection."""

import numpy as np
import pytest
import xarray as xr

import pyfcirt as fc
from tests.factories.inputs import ranking_input
from tests.factories.samples import ranking_samples


@pytest.mark.parametrize("indexed", [True, False])
def test_attachment_uses_original_labels_for_joint_state_selection(indexed):
    model = fc.Model(ranking_input())
    trace = ranking_samples(model)
    axes = dict(chain=[0.5, 1.5], draw=np.arange(6) + 0.25)
    for group in ("posterior", "sample_stats"):
        dataset = trace[group].to_dataset().assign_coords(axes).copy(deep=True)
        trace[group] = dataset if indexed else dataset.drop_indexes(["chain", "draw"])
    trace.posterior.theta.values[1, 4] += 0.7
    model.attach_samples(trace)

    draw = (1.5, 4.25)
    expected = trace.posterior.theta.sel(chain=draw[0], draw=draw[1], drop=True)
    actual = fc.parameter_point(model, draw=draw)
    xr.testing.assert_identical(
        actual.theta.reset_coords(drop=True), expected.reset_coords(drop=True)
    )
    with pytest.raises(ValueError, match="one posterior state"):
        fc.parameter_point(model, draw=([1.5], 4.25))


def test_explicit_summary_inputs_are_read_only():
    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    idata = ranking_samples(model)
    result = fc.coef(model, idata=idata, kind="stats")
    assert not result.empty
    assert "posterior" not in model.idata
    traits = fc.trait_summary(model, idata=idata, kind="stats")
    assert "trait_correlation" in traits


@pytest.mark.parametrize(
    "root,posterior,expected",
    [
        (None, None, "mcmc"),
        ("mcmc", None, "mcmc"),
        (None, "advi", "advi"),
        ("fullrank_advi", "fullrank_advi", "fullrank_advi"),
        ("map_laplace", None, "map_laplace"),
        ("mcmc", "advi", None),
    ],
)
def test_attachment_preserves_inference_provenance(root, posterior, expected):
    model = fc.Model(ranking_input())
    supplied = ranking_samples(model)
    if root is not None:
        supplied.attrs["inference_method"] = root
    if posterior is not None:
        supplied.posterior.attrs["inference_method"] = posterior
        supplied.posterior.attrs["approximate"] = 0
    before = model.idata
    if expected is None:
        with pytest.raises(ValueError, match="Conflicting.*inference_method"):
            model.attach_samples(supplied)
        assert model.idata is before
        return
    model.attach_samples(supplied)
    assert model.idata.attrs["inference_method"] == expected
    assert model.parameter_point().attrs["inference_method"] == expected
    result = model.reliability()
    assert result.attrs["inference_method"] == expected
    assert bool(result.attrs["approximate"]) == (expected != "mcmc")


def test_prediction_requires_genuine_nonempty_sample_axes():
    from pyfcirt.analysis.samples import posterior_samples

    cases = [
        xr.DataTree(),
        xr.DataTree.from_dict({"posterior": xr.Dataset({"theta": ("draw", [1.0])})}),
        xr.DataTree.from_dict({"posterior": xr.Dataset(coords={"chain": [0], "draw": []})}),
    ]
    for idata in cases:
        with pytest.raises(ValueError):
            posterior_samples(idata)


@pytest.mark.parametrize("draws", [0, -1, True, 1.5, 7])
def test_state_selection_rejects_invalid_or_unavailable_counts(draws):
    from pyfcirt.analysis.prediction import _select_states

    posterior = xr.Dataset(coords={"chain": ["a", "b"], "draw": [3, 8, 11]})
    with pytest.raises(ValueError, match="draws"):
        _select_states(posterior, draws, 1)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_balanced_selection_uses_unique_joint_labels_and_all_seed_words(backend):
    from pyfcirt.analysis.prediction import _select_states

    values = np.arange(15).reshape(3, 5)
    if backend == "jax":
        import jax.numpy as jnp

        values = jnp.asarray(values)
    posterior = xr.Dataset(
        {"value": (("chain", "draw"), values)},
        coords={"chain": ["a", "b", "c"], "draw": [2, 5, 9, 12, 20]},
    )
    chosen = _select_states(posterior, 8, 2**70 + 7)
    assert isinstance(chosen.value.data, type(values))
    xr.testing.assert_identical(chosen, _select_states(posterior, 8, 2**70 + 7))
    pairs = list(zip(chosen.source_chain.values, chosen.source_draw.values, strict=True))
    assert len(set(pairs)) == 8
    assert sorted(np.unique(chosen.source_chain, return_counts=True)[1]) == [2, 3, 3]
    for i, (chain, draw) in enumerate(pairs):
        assert chosen.value[0, i] == posterior.value.sel(chain=chain, draw=draw)
    assert _select_states(posterior, None, None) is posterior
    assert _select_states(posterior, 1, None).sizes["draw"] == 1


@pytest.mark.parametrize("method", ["advi", "fullrank_advi", "map_laplace"])
def test_posterior_only_provenance_controls_prediction_and_information(supplied_model, method):
    tree = supplied_model.idata
    del tree.attrs["inference_method"]
    tree.posterior.attrs["inference_method"] = method
    for operation in (supplied_model.posterior_predictive, supplied_model.log_likelihood):
        with pytest.raises(NotImplementedError, match="MCMC"):
            operation(progressbar=False)
    info = supplied_model.information(progressbar=False, store=False)
    assert info.attrs["inference_method"] == method
    tree.attrs["inference_method"] = "mcmc"
    for operation in (
        supplied_model.posterior_predictive,
        supplied_model.log_likelihood,
        supplied_model.information,
        supplied_model.reliability,
    ):
        with pytest.raises(ValueError, match="Conflicting.*inference_method"):
            operation()


@pytest.mark.parametrize(
    "root,posterior",
    [(None, "advi"), ("fullrank_advi", None), ("map_laplace", "map_laplace"), ("mcmc", "advi")],
)
def test_external_summary_provenance_agrees_across_consumers(supplied_model, root, posterior):
    source = supplied_model.idata.copy(deep=True)
    source.attrs.pop("inference_method")
    if root:
        source.attrs["inference_method"] = root
    if posterior:
        source.posterior.attrs["inference_method"] = posterior
    conflict = root and posterior and root != posterior
    for summary in (supplied_model.coef, supplied_model.trait_summary):
        with pytest.raises(
            ValueError if conflict else NotImplementedError,
            match="inference_method" if conflict else "MCMC",
        ):
            summary(idata=source, kind="stats")
    assert supplied_model.idata.attrs["inference_method"] == "mcmc"
