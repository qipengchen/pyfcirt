"""Calibration reuse across compatible graphs, predictors and respondent cohorts."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from pytensor.graph.traversal import ancestors
from scipy.special import expit
from scipy.stats import multivariate_normal, norm

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import pair_input
from tests.factories.scoring import attach_prior_draws


def test_scoring_graph_applies_fixed_input_inside_native_dependent_transform(monkeypatch):
    source = fc.load_example("single_binary", model=fc.DichotomousIRT(kind="4PL")).data
    table = pd.DataFrame({"person_id": "old", "item_id": source.design.item_id, "response": 1})
    source = replace(
        source, responses=fc.ResponseTable(table, format="item_long"), administration=None
    )
    reference = fc.Model(fc.PreparedData.from_inputs(source))
    native = reference.build()
    lower, upper = native["lower_asymptote"], native["upper_asymptote"]
    free = set(native.free_RVs)
    lower_rvs = free.intersection(ancestors([lower]))
    (upper_rv,) = free.intersection(ancestors([upper])) - lower_rvs
    (lower_rv,) = lower_rvs
    draws = pm.sample_prior_predictive(
        model=native,
        var_names=[lower_rv.name, upper_rv.name, lower.name, "loading", "item_intercept"],
        draws=24,
        random_seed=51,
    )["prior"].to_dataset()
    labelled = reference.prepared.annotate_coordinates(draws)
    reference.attach_samples(xr.DataTree.from_dict({"posterior": labelled}), assume_same_batch=True)
    fitted = reference.posterior_approximation(var_names=[upper_rv.name])
    c, d = draws[lower_rv.name].values, draws[upper_rv.name].values
    _, means, _ = fitted.densities[upper_rv.name]
    np.testing.assert_allclose(means[0], np.log((d - c) / (1 - d)).mean(axis=(0, 1)))

    new = fc.ResponseTable(
        source.responses.frame.iloc[:1].assign(person_id="new"), format=source.responses.format
    )
    with pytest.raises(TypeError, match="format is required"):
        reference.score_model(new.frame, calibration="posterior", approximation=fitted)
    model = reference.score_model(
        new.frame, format=new.format, calibration="posterior", approximation=fitted
    )
    scored = model.build()
    fixed = model.idata.fixed_parameters[lower.name]
    np.testing.assert_allclose(fixed, draws[lower.name].mean(("chain", "draw")))
    assert lower_rv.name not in scored.named_vars
    (latent,) = set(scored.free_RVs).intersection(ancestors([scored[upper.name]]))
    assert {rv.name for rv in scored.free_RVs} == {latent.name, "theta"}
    actual_lower, actual_upper, raw_draw = pm.draw(
        [scored[lower.name], scored[upper.name], latent], draws=20, random_seed=56
    )
    np.testing.assert_allclose(actual_lower, np.broadcast_to(fixed.values, actual_lower.shape))
    np.testing.assert_allclose(
        actual_upper, fixed.values + (1 - fixed.values) * expit(raw_draw), atol=1e-12
    )
    assert set(native.free_RVs) == free
    raw = np.linspace(-0.3, 0.3, len(fixed))
    theta = 0.2
    state = {scored.rvs_to_values[latent].name: raw, "theta": np.array([[theta]])}
    c = fixed.values[0]
    d = c + (1 - c) * expit(raw[0])
    loading = model.idata.fixed_parameters["loading"].values[0]
    intercept = model.idata.fixed_parameters["item_intercept"].values[0]
    probability = c + (d - c) * expit(loading * theta - intercept)
    _, mean, cholesky = fitted.densities[upper_rv.name]
    logp = multivariate_normal.logpdf(raw, mean=mean[0], cov=cholesky[0] @ cholesky[0].T)
    np.testing.assert_allclose(
        scored.compile_logp(mode="JAX")(state),
        logp + norm.logpdf(theta) + np.log(probability),
        atol=1e-10,
    )
    attach_prior_draws(model, upper_rv.name, seed=57)
    different = replace(
        fitted,
        fixed_parameters=fitted.fixed_parameters.assign(
            item_intercept=fitted.fixed_parameters.item_intercept + 0.2
        ),
    )
    other = reference.score_model(new, calibration="posterior", approximation=different)
    assert other.prepared.calibration_identity == model.prepared.calibration_identity
    trace = xr.DataTree.from_dict({"posterior": model.idata.posterior.to_dataset()})
    trace.attrs["scoring_batch_identity"] = model.idata.attrs["scoring_batch_identity"]
    with pytest.raises(ValueError, match="different prepared response batch"):
        other.attach_samples(trace)
    assert "posterior" not in other.idata
    native_do = pm.do
    conditioned = []

    def track_fixed_source(source, interventions, **kwargs):
        if lower.name in interventions:
            conditioned.append(source)
        return native_do(source, interventions, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pm, "do", track_fixed_source)
        next_prior = model.posterior_approximation(random_seed=58)
        repeated = model.posterior_approximation(random_seed=58)
    assert len(conditioned) == 1
    assert next_prior.var_names == fitted.var_names
    xr.testing.assert_identical(next_prior.fixed_parameters, repeated.fixed_parameters)
    xr.testing.assert_identical(next_prior.fixed_parameters[lower.name], fixed)
    next_responses = replace(new, frame=new.frame.assign(person_id="following"))
    following = model.score_model(next_responses, calibration="posterior", approximation=next_prior)
    assert following.build().coords["person"] == ("following",)
    for left, right in zip(
        next_prior.densities[upper_rv.name], repeated.densities[upper_rv.name], strict=True
    ):
        np.testing.assert_array_equal(left, right)

    lower_only = reference.posterior_approximation(var_names=[lower_rv.name])
    incompatible = fc.score_model(reference, new, calibration="posterior", approximation=lower_only)
    with pytest.raises(ValueError, match="Fixed parameters depend on selected native RVs"):
        incompatible.build()


def test_default_posterior_scoring_updates_jointly_and_reuses_subset(monkeypatch):
    example = fc.load_example("simulated_mgppm", model="MGPPM", n_persons=4)
    responses = example.data.responses.frame

    def response(person):
        return fc.ResponseTable(responses.loc[responses.person_id == person], format="block_long")

    def sample_fixture(*, var_names, **_):
        # Exercise Model.fit's public retention path with native draws.
        prior = pm.sample_prior_predictive(draws=160, var_names=var_names, random_seed=42)
        return xr.DataTree.from_dict({"posterior": prior.prior.to_dataset()})

    monkeypatch.setattr(pm, "sample", sample_fixture)
    initial = replace(example.data, responses=response(1))
    calibration = fc.Model().prepare(initial, theta_parameterization="noncentered")
    calibration.fit()
    with pytest.raises(ValueError, match=r"retain_calibration=True"):
        calibration.score_model(response(2), calibration="posterior")

    calibration.fit(retain_calibration=True, overwrite=True)
    assert "theta_raw" not in calibration.idata.posterior
    prior = calibration.posterior_approximation(joint=False)
    assert set(prior.groups) == {"loading", "statement_intercept", "trait_correlation"}
    assert sum(map(len, prior.groups.values())) == 3
    assert not prior.fixed_parameters.data_vars

    posterior = calibration.idata.posterior.to_dataset()
    masked_name = prior.var_names[0]
    with monkeypatch.context() as patch:
        patch.setattr(
            "pyfcirt.analysis.inputs.posterior_samples",
            lambda *a, **k: posterior.set_coords(masked_name),
        )
        with pytest.raises(ValueError, match=r"retain_calibration=True"):
            calibration.posterior_approximation()

    from pyfcirt.models.assembly import ModelGraph

    coordinates = ModelGraph.calibration_coordinates
    coordinate_checks = []

    def count_coordinates(prepared):
        coordinate_checks.append(prepared)
        return coordinates(prepared)

    with monkeypatch.context() as patch:
        patch.setattr(ModelGraph, "calibration_coordinates", staticmethod(count_coordinates))
        scored = calibration.score_model(response(2), calibration="posterior")
        assert len(coordinate_checks) == 1
    scored.fit()
    assert scored.build().coords["person"] == (2,)
    continued = scored.posterior_approximation()
    assert continued.groups == {"joint": prior.var_names}
    assert continued.diagnostics["requested_method"] == "auto"
    with pytest.raises(ValueError, match="absent from prior evidence"):
        scored.score_model(response(1), calibration="posterior")

    loading_prior = calibration.posterior_approximation(
        var_names={"loading": prior.groups["loading"]}
    )
    selected = calibration.score(response(2), calibration="posterior", approximation=loading_prior)
    assert set(selected.posterior_approximation().groups) == {"loading"}
    fixed = selected.score_model(response(3), calibration="posterior").idata.fixed_parameters
    assert {"statement_intercept", "covariance"}.issubset(fixed.data_vars)

    for selection in (prior.var_names, prior.groups):
        with pytest.raises(ValueError, match="omit var_names"):
            calibration.posterior_approximation(joint=True, var_names=selection)
    with pytest.raises(TypeError, match="joint must be a bool"):
        calibration.posterior_approximation(joint=1)

    joint = calibration.posterior_approximation()
    assert joint.groups == {"joint": prior.var_names}
    assert joint.diagnostics["requested_method"] == "auto"
    assert not joint.fixed_parameters.data_vars
    dimension = sum(prior.densities[kind][1].shape[-1] for kind in prior.groups)
    weights, mean, factor = joint.densities["joint"]
    assert weights.shape == (1,)
    assert mean.shape == (1, dimension)
    assert factor.shape == (1, dimension, dimension)

    incoming = scored.posterior_approximation(joint=True, random_seed=43)
    assert incoming.groups == joint.groups
    assert incoming.evidence_people > joint.evidence_people
    assert incoming.diagnostics["requested_method"] == "auto"
    assert scored.score_model(
        response(3), calibration="posterior", approximation=incoming
    ).build().coords["person"] == (3,)


def test_default_groups_dependent_asymptotes_by_native_owner():
    example = fc.load_example("single_binary", model=fc.DichotomousIRT(kind="4PL"))
    calibration = fc.Model().prepare(example.data)
    native = calibration.build()
    # This univariate model has exactly one person-trait RV outside the calibration.
    names = [rv.name for rv in native.free_RVs if rv.name != "theta"]
    attach_prior_draws(calibration, names, seed=31)
    prior = calibration.posterior_approximation(joint=False)
    assert set(prior.groups) == {"loading", "item_intercept", "lower_asymptote", "upper_asymptote"}
    for kind in ("lower_asymptote", "upper_asymptote"):
        assert len(prior.groups[kind]) == 1
    assert set(prior.var_names) == set(names)


def test_pyfcirt_rejects_person_rvs_before_reading_draws():
    source = pair_input(model=fc.TIRTRank(loading_anchors={"a": 1.0, "b": 0.8}))
    reference = fc.Model(fc.PreparedData.from_inputs(source))
    graph = reference.build()
    (theta,) = (
        rv for rv in graph.free_RVs if "person" in graph.named_vars_to_dims.get(rv.name, ())
    )
    draws = pm.sample_prior_predictive(
        model=graph, var_names=["statement_intercept"], draws=3, random_seed=15
    )["prior"].to_dataset()
    posterior = reference.prepared.annotate_coordinates(draws)
    reference.attach_samples(
        xr.DataTree.from_dict({"posterior": posterior}), assume_same_batch=True
    )
    assert theta.name not in reference.idata.posterior
    with pytest.raises(ValueError, match="Select shared calibration RVs"):
        reference.posterior_approximation(var_names={"person": [theta.name]})


def test_native_draw_reuse_checks_noncentered_coordinates(tmp_path, monkeypatch):
    pytest.importorskip("formulae")
    pytest.importorskip("h5netcdf")
    items = ["a", "b", "c"]
    responses = pd.DataFrame({"person_id": "old", "item_id": items, "response": [0, 1, 0]})
    source = fc.ItemInput(
        {"traits": {"A": items}},
        fc.ResponseTable(responses, format="item_long"),
    )
    features = pd.DataFrame({"item_id": items, "x": [0.0, 1.0, 2.0]})

    def configured(mean, *, scale=0.7):
        model = fc.Model(source)
        model.add_regressions(
            {
                ("items", "loading_magnitude"): fc.Regression(
                    "0 + x",
                    features,
                    id="item_id",
                    priors={"common": pm.Normal.dist(mu=mean, sigma=scale)},
                    parameter_residual_sd=0.6,
                    coefficient_noncentered=True,
                ),
            }
        )
        return model

    original = configured(0.4)
    changed = configured(1.4)
    assert original.prepared.scoring_batch_identity == changed.prepared.scoring_batch_identity
    native = original.build()
    altered = changed.build()
    (coefficient,) = set(native.free_RVs) & set(ancestors([native["regression_coefficient"]]))
    assert coefficient.name.endswith("_noncentered_raw")
    assert coefficient.name not in model_runtime(original).sampling_names()
    assert model_runtime(original).sampling_names([coefficient.name]) == [coefficient.name]
    assert native.eval_rv_shapes()[coefficient.name] == altered.eval_rv_shapes()[coefficient.name]
    for graph, location in ((native, 0.4), (altered, 1.4)):
        raw, final = pm.draw(
            [graph[coefficient.name], graph["regression_coefficient"]], random_seed=7
        )
        np.testing.assert_allclose(final.ravel(), location + 0.7 * raw.ravel())
    names = [*(rv.name for rv in native.free_RVs), "loading", "item_intercept"]
    samples = pm.sample_prior_predictive(
        model=native, var_names=names, draws=20, random_seed=8
    ).prior.to_dataset()
    monkeypatch.setattr(
        pm, "sample", lambda **kwargs: xr.DataTree.from_dict({"posterior": samples})
    )
    original.fit(var_names=names)
    approximation = original.posterior_approximation(var_names=[coefficient.name])
    new = fc.ResponseTable(responses.assign(person_id="next"), format="item_long")
    assert original.score_model(new, calibration="posterior", approximation=approximation).build()
    for candidate in (changed, configured(0.4, scale=1.4)):
        with pytest.raises(ValueError, match="native calibration coordinates"):
            candidate.score_model(new, calibration="posterior", approximation=approximation)

    # A prior on an ordinary centered variable can change its density without
    # changing the natural coordinates retained by the selected approximation.
    same_coordinates = configured(0.4)
    same_coordinates.set_priors({"items.intercept": pm.Normal.dist(mu=2.0, sigma=1.0)})
    same_coordinates.score_model(new, calibration="posterior", approximation=approximation).build()

    path = tmp_path / "native-draws.nc"
    original.idata.to_netcdf(path, engine="h5netcdf")
    with xr.open_datatree(path, engine="h5netcdf") as saved:
        matching = configured(0.4)
        matching.attach_samples(saved.load())
        matching.posterior_approximation(var_names=[coefficient.name])
        changed.attach_samples(saved, assume_same_batch=True)
        assert "loading" in changed.idata.posterior
        with pytest.raises(ValueError, match="native calibration coordinates"):
            changed.posterior_approximation(var_names=[coefficient.name])


def test_calibration_reuse_checks_frozen_item_predictors():
    pytest.importorskip("formulae")
    items = list("abcd")
    responses = pd.DataFrame({"person_id": "old", "item_id": items, "response": [0, 1, 0, 1]})
    source = fc.ItemInput(
        {"traits": {"A": items}},
        fc.ResponseTable(responses, format="item_long"),
        model="DichotomousIRT",
    )
    features = pd.DataFrame({"item_id": items, "x": [0.0, 1.0, 3.0, 6.0]})

    def reference(frame):
        model = fc.Model(fc.PreparedData.from_inputs(source))
        model.add_regressions("items.loading_magnitude ~ x", item_data=frame)
        return model

    training = reference(features)
    graph = training.build()
    ancestors_of_coefficients = set(ancestors([graph["regression_coefficient"]]))
    coefficient = next(rv.name for rv in graph.free_RVs if rv in ancestors_of_coefficients)
    loading_rvs = set(graph.free_RVs).intersection(ancestors([graph["loading"]]))
    residual = {rv.name for rv in loading_rvs if rv.name != coefficient}
    attach_prior_draws(training, [coefficient, "regression_sd", "item_intercept"], seed=54)
    with pytest.raises(ValueError, match="Missing calibration draws to fix native RV"):
        training.posterior_approximation(var_names=[coefficient])
    training = reference(features)
    attach_prior_draws(
        training, [coefficient, *sorted(residual), "regression_sd", "item_intercept"], seed=55
    )
    approximation = training.posterior_approximation(var_names=[coefficient], random_seed=56)
    new = fc.ResponseTable(responses.assign(person_id="next"), format="item_long")
    matched = fc.score_model(training, new, calibration="posterior", approximation=approximation)
    assert matched.prepared.calibration_identity == training.prepared.calibration_identity
    model = matched.build()
    assert {rv.name for rv in model.free_RVs} == {"theta", "calibrated_prior_0_raw"}
    assert {"regression_coefficient", "regression_sd"} <= model.named_vars.keys()
    assert set(matched.idata.fixed_parameters.data_vars) >= {"item_intercept"}
    reordered = reference(features.iloc[::-1])
    assert reordered.prepared.calibration_identity == training.prepared.calibration_identity

    changed = reference(features.assign(x=[0.0, 2.0, 2.0, 6.0]))
    np.testing.assert_array_equal(
        changed.prepared.parameters.regressions[0].design.term,
        training.prepared.parameters.regressions[0].design.term,
    )
    with pytest.raises(ValueError, match="different calibration design"):
        fc.score_model(changed, new, calibration="posterior", approximation=approximation)
    with pytest.raises(ValueError, match="different prepared response batch"):
        changed.attach_samples(training.idata)
    assert "posterior" not in changed.idata


def _dif_calibration_model(prior="laplace", **options):
    people = pd.DataFrame(dict(person_id=["a", "b"], site=["A", "B"]))
    frame = pd.DataFrame(dict(person_id=people.person_id, item_id="i", response=[0, 1]))
    source = fc.ItemInput({"traits": {"A": ["i"]}}, fc.ResponseTable(frame, format="item_long"))
    model = fc.Model(source)
    model.add_dif_terms(
        "items.intercept", groups="site", person_data=people, prior=prior, prior_options=options
    )
    return model


def _attach_dif_calibration(model):
    graph = model.build()
    names = [rv.name for rv in graph.free_RVs] + [
        "loading",
        "item_intercept",
        "regression_coefficient",
    ]
    draws = pm.sample_prior_predictive(
        model=graph, var_names=names, draws=60, random_seed=24
    ).prior.to_dataset()
    attached = model.prepared.annotate_coordinates(draws)
    model.attach_samples(xr.DataTree.from_dict({"posterior": attached}), assume_same_batch=True)
    return set(graph.free_RVs).intersection(ancestors([graph["regression_coefficient"]]))


def test_partial_spike_calibration_rejects_discrete_complement():
    model = _dif_calibration_model("spike_and_slab", inclusion_prob=0.6)
    dependencies = _attach_dif_calibration(model)
    (indicator,) = (rv for rv in dependencies if isinstance(rv.owner.op, pm.Bernoulli.rv_type))
    (slab,) = (rv for rv in dependencies if isinstance(rv.owner.op, pm.Normal.rv_type))
    before, graph, prepared = model.idata.copy(deep=True), model.build(), model.prepared
    posterior = before.posterior
    i, s = posterior[indicator.name].values, posterior[slab.name].values
    assert 0 < i.mean() < 1
    np.testing.assert_allclose(posterior.regression_coefficient, (i * s).reshape(1, 60, 1))
    for selection in (None, [slab.name]):
        with pytest.raises(ValueError, match="discrete"):
            model.posterior_approximation(var_names=selection, method="mean_field")
        assert model.prepared is prepared and model.build() is graph
        xr.testing.assert_identical(model.idata, before)
    (loading,) = set(graph.free_RVs).intersection(ancestors([graph["loading"]]))
    fitted = model.posterior_approximation(var_names=[loading.name], method="mean_field")
    np.testing.assert_allclose(fitted.fixed_parameters.regression_coefficient, [(i * s).mean()])


@pytest.mark.parametrize(
    ("source", "destination", "compatible"),
    [
        ({"b": 0.25}, {}, False),
        ({}, {"b": 0.25}, False),
        ({}, {"strength_prior": pm.Gamma.dist(3, 2)}, False),
        ({"strength_prior": pm.Gamma.dist(3, 2)}, {}, False),
        (
            {"strength_prior": pm.Uniform.dist(1, 4)},
            {"strength_prior": pm.Uniform.dist(1, 5)},
            False,
        ),
        ({"strength_prior": pm.Gamma.dist(3, 2)}, {"strength_prior": pm.Uniform.dist(1, 5)}, False),
        ({"strength_prior": pm.Gamma.dist(3, 2)}, {"strength_prior": pm.Exponential.dist(2)}, True),
        ({"b": 0.25}, {"b": 0.8}, True),
        ({"prior": "truncated_l1", "strength": 1.5}, {"prior": "truncated_l1"}, False),
        ({"prior": "truncated_l1"}, {"prior": "truncated_l1", "strength": 1.5}, False),
        (
            {"prior": "truncated_l1", "strength_prior": pm.Uniform.dist(1, 3)},
            {"prior": "truncated_l1", "strength_prior": pm.Uniform.dist(0.5, 3)},
            False,
        ),
        ({}, {}, True),
    ],
)
def test_dif_calibration_requires_matching_native_strength_map(source, destination, compatible):
    original = _dif_calibration_model(**source)
    dependencies = _attach_dif_calibration(original)
    (coefficient,) = (rv for rv in dependencies if rv.ndim > 0)
    fitted = original.posterior_approximation(var_names=[coefficient.name], method="mean_field")
    candidate = _dif_calibration_model(**destination)
    before = candidate.idata.copy(deep=True)
    people = pd.DataFrame(dict(person_id=["new"], site=["B"]))
    responses = fc.ResponseTable(
        people[["person_id"]].assign(item_id="i", response=1), format="item_long"
    )

    def transfer(approximation=fitted):
        return candidate.score_model(
            responses, person_data=people, calibration="posterior", approximation=approximation
        )

    if compatible:
        graph = transfer().build()
        assert len(graph.free_RVs) == 2
        if len(dependencies) > 1:
            (strength,) = dependencies - {coefficient}
            incomplete = fitted.fixed_parameters.drop_vars(strength.name)
            with pytest.raises(ValueError, match="Uncovered native calibration"):
                transfer(replace(fitted, fixed_parameters=incomplete)).build()
    else:
        with pytest.raises(ValueError, match="native calibration"):
            transfer()
    xr.testing.assert_identical(candidate.idata, before)
