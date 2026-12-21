"""Preparation, respondent replay and reuse of unchanged bindings."""

import gc
import weakref
from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal

import pyfcirt as fc
from pyfcirt.covariates.design import fit_design
from pyfcirt.covariates.model import build_regressions
from pyfcirt.data.generation import prepare_generation
from pyfcirt.data.prepare import prepare_regressions, prepare_scoring
from pyfcirt.models.priors import same_prior
from pyfcirt.runtime import model_runtime
from tests.assertions import assert_same_preparation, runtime_snapshot
from tests.factories.inputs import (
    expand_responses,
    item_design,
    item_input,
    mixed_inputs,
    mixed_model,
)
from tests.factories.samples import supplied_posterior, workflow_point


def test_dif_public_api_handles_crossed_groups_and_target_options(formulae):
    source = item_input(item_design("ab"))
    people = pd.DataFrame(
        {
            "person_id": [f"p{i}" for i in range(8)],
            "site": ["north"] * 4 + ["west"] * 4,
            "language": ["en", "en", "zh", "zh"] * 2,
            "age": [25, 44, 21, 35, 40, 30, 19, 56],
        }
    )
    source = expand_responses(source, people.person_id)
    model = fc.Model(source)
    with pytest.raises(ValueError, match="base model provides the intercept"):
        model.add_dif_terms(
            "items.intercept",
            person_data=people,
            groups="site",
            prior="hierarchical",
            prior_options={"priors": {"Intercept": pm.Normal.dist()}},
        )
    model.add_dif_terms(
        {
            "items.loading_magnitude": {},
            "items.intercept": {"prior": "truncated_l1", "pooling": "shared"},
        },
        person_data=people,
        groups=[("site", "language")],
        formula="age",
        reference_levels={"site": "west", "language": "zh"},
    )
    designs = [plan.design.X.copy() for plan in model.prepared.parameters.person_effect_regressions]
    model.set_priors({"items.intercept": pm.Normal.dist(sigma=0.3)})
    plans = model.prepared.parameters.person_effect_regressions
    for plan, original in zip(plans, designs, strict=True):
        xr.testing.assert_identical(plan.design.X, original)
    assert len(plans) == 4
    joint = next(plan for plan in plans if "group_basis" in plan.design.attrs)
    numeric = next(
        plan for plan in plans if plan.formula == "age" and plan.targets[0].kind == "item_intercept"
    )
    assert numeric.dif_strength is not None and numeric.dif_strength.squared
    assert all(isinstance(prior.owner.op, pm.Laplace.rv_type) for prior in numeric.priors.values())
    assert joint.coefficient_entries.shape == (1, 3)
    assert "DIF: item_intercept ~ site:language" in model.summary()
    assert "conditional Normal" not in model.summary()
    assert joint.design.attrs["group_levels"] == (
        ("west", "zh"),
        ("north", "en"),
        ("north", "zh"),
        ("west", "en"),
    )
    native = model.build()
    assert np.isfinite(native.compile_logp(mode="JAX")(native.initial_point()))
    predictions = fc.prior_predictive(model, draws=3, random_seed=22, store=False)
    posterior = predictions.prior.dataset
    model.attach_samples(xr.DataTree.from_dict({"posterior": posterior}))
    result = model.dif_summary(
        {"site:language": (("north", "en"), ("west", "zh"))},
        at={"age": 35},
    )
    assert set(result.parameter) == {"loading", "item_intercept"}
    assert result.reference.tolist() == [("north", "en")] * 4
    assert result.compared.tolist() == [("west", "zh")] * 4
    assert set(result.units) == {("a",), ("b",)}
    assert np.isfinite(result["mean"]).all()

    new_features = people.iloc[[2, 4]].assign(person_id=["new-zh", "new-en"])
    responses = source.responses.frame
    new_responses = responses.loc[responses.person_id.isin(["p2", "p4"])].assign(
        person_id=lambda frame: frame.person_id.map({"p2": "new-zh", "p4": "new-en"})
    )
    scoring = fc.score_model(
        model,
        fc.ResponseTable(new_responses, format=source.responses.format),
        person_data=new_features,
    )
    assert {rv.name for rv in scoring.build().free_RVs} == {"theta"}
    for training, replayed in zip(
        plans, scoring.prepared.parameters.person_effect_regressions, strict=True
    ):
        assert_allclose(replayed.design.X, training.design.X.values[[2, 4]])


def test_parameter_updates_share_frozen_response_and_batch_arrays(formulae, monkeypatch):
    source = item_input(item_design("ab"))
    people = pd.DataFrame({"person_id": ["p1", "p2"], "site": ["A", "B"]})
    answers = pd.concat(
        [source.responses.frame.assign(person_id=person) for person in people.person_id],
        ignore_index=True,
    )
    model = fc.Model(replace(source, responses=replace(source.responses, frame=answers)))
    original = model.prepared

    def unexpected_encoding(*args, **kwargs):
        pytest.fail("Parameter updates must reuse encoded responses")

    monkeypatch.setattr("pyfcirt.data.prepare.encode_observations", unexpected_encoding)
    model.add_regressions("items.intercept ~ 1", item_data=pd.DataFrame({"item_id": ["a", "b"]}))
    model.add_dif_terms("items.intercept", person_data=people, groups="site")
    model.set_priors({"items.intercept": pm.Normal.dist()})

    current = model.prepared
    assert (
        len(current.parameters.regressions)
        == len(current.parameters.person_effect_regressions)
        == 1
    )
    assert current.observations is original.observations
    for name, variable in original.observed_data.data_vars.items():
        updated = current.observed_data[name].values
        assert not variable.values.flags.writeable and not updated.flags.writeable
        if variable.size:
            assert np.shares_memory(variable.values, updated), name
    for before, after in zip(original.batches, current.batches, strict=True):
        for name in ("person", "y", "administration_index", "pair_index"):
            initial, updated = getattr(before, name), getattr(after, name)
            assert np.shares_memory(initial, updated) and not updated.flags.writeable, name


def test_regression_preparation_appends_without_refitting_existing_records(formulae, monkeypatch):
    source = item_input(item_design("abc"))
    state = fc.PreparedData.from_inputs(source)
    features = pd.DataFrame({"item": list("abc"), "x": [-1.0, 0.0, 1.0]})
    spec = fc.Regression("x", features, id="item")
    for options in (
        {"marginal_correlation": 1},
        {"regressions": {"theta": "x"}},
    ):
        with pytest.raises(TypeError):
            prepare_regressions(state, **options)
    frozen = prepare_regressions(state, {("items", "intercept"): spec})
    snapshot = runtime_snapshot(frozen)
    before = frozen.parameters.regressions[0]
    assert prepare_regressions(frozen) is frozen
    calls = []

    def record_fit(declaration, *args, **kwargs):
        calls.append(declaration)
        return fit_design(declaration, *args, **kwargs)

    monkeypatch.setattr("pyfcirt.covariates.design.fit_design", record_fit)
    features.loc[:, "x"] = [-100.0, 0.0, 100.0]
    appended = prepare_regressions(frozen, {("items", "loading_magnitude"): spec})
    assert calls == [spec]
    xr.testing.assert_identical(runtime_snapshot(frozen), snapshot)
    for original, updated in zip(frozen.batches, appended.batches, strict=True):
        for first, second in zip(original.slots, updated.slots, strict=True):
            assert (first.key, first.kind) == (second.key, second.kind)
            assert np.shares_memory(first.entry_index, second.entry_index)
    after = appended.parameters.regressions
    assert [plan.name for plan in after] == ["r0", "r1"]
    assert after[0].design.identical(before.design)
    assert after[0].priors is before.priors
    assert_array_equal(after[0].coefficient_positions, before.coefficient_positions)
    for old, new in zip(before.targets, after[0].targets, strict=True):
        assert old.binding_id == new.binding_id
        assert_array_equal(old.row_index, new.row_index)
        assert_array_equal(old.pool_index, new.pool_index)
    assert appended.parameters.regressions[0].name == frozen.parameters.regressions[0].name
    changed = prepare_regressions(appended, marginal_correlation=True)
    assert changed.parameters.marginal_correlation is True
    assert calls == [spec]
    xr.testing.assert_identical(changed.parameters.regressions[0].design, before.design)
    replaced = prepare_regressions(frozen, {("items", "intercept"): spec})
    assert [plan.name for plan in replaced.parameters.regressions] == ["r1"]
    assert "covariates/r0" not in runtime_snapshot(replaced)
    schedule = fc.ResponseTable(
        source.responses.frame.drop(columns="response"), format="item_schedule"
    )
    unobserved = fc.PreparedData.from_inputs(
        replace(source, responses=schedule), purpose="generate"
    )
    updated = prepare_regressions(unobserved, {("items", "intercept"): spec})
    assert updated.observations.purpose == "generate"
    assert len(updated.parameters.regressions) == 1


@pytest.mark.parametrize("result_group", ["posterior", "estimates", "fixed_parameters"])
def test_regression_binder_rejects_fitted_or_fixed_states(formulae, result_group):
    model = mixed_model()
    point = workflow_point(model)
    if result_group == "fixed_parameters":
        state = fc.PreparedData.from_inputs(mixed_inputs(), fixed_parameters=point)
        model = fc.Model(state)
        with pytest.raises(ValueError, match="fixed after estimation"):
            prepare_regressions(state, marginal_correlation=True)
        spec = fc.Regression("1", pd.DataFrame({"item_id": ["pair", "ordinal"]}), id="item_id")
        with pytest.raises(ValueError, match="before estimation or fixing"):
            prepare_regressions(state, {("items", "intercept"): spec})
    elif result_group == "posterior":
        supplied_posterior(model, point, inference_method="supplied")
    else:
        model.idata["estimates"] = point
    state = model.prepared
    graph = model.build()
    snapshot = model.idata.copy(deep=True)
    with pytest.raises(ValueError, match="before fitting or attaching"):
        model.add_regressions(
            "theta ~ x", person_data=pd.DataFrame({"person_id": [1, 2], "x": [1.0, 3.0]})
        )
    assert model.prepared is state and model.build() is graph
    xr.testing.assert_identical(model.idata, snapshot)


def test_regression_binder_failed_batch_leaves_all_prior_records_unchanged(formulae):
    source = item_input(item_design("abc"))
    spec = fc.Regression("1", pd.DataFrame({"id": list("abc")}), id="id")
    frozen = prepare_regressions(
        fc.PreparedData.from_inputs(source), {("items", "intercept"): spec}
    )
    snapshot = runtime_snapshot(frozen)
    invalid = fc.Regression("x", pd.DataFrame({"id": ["p"], "x": [None]}), id="id")
    with pytest.raises(ValueError, match="missing"):
        prepare_regressions(frozen, {("items", "loading_magnitude"): spec, "theta": invalid})
    after = runtime_snapshot(frozen)
    xr.testing.assert_identical(after, snapshot)
    assert "covariates/r1" not in after


@pytest.mark.parametrize("custom_ids", [False, True])
def test_public_regression_strings_and_mapping_share_frozen_designs(formulae, custom_ids):
    source = item_input(item_design("abc"))
    source = replace(
        source,
        responses=fc.ResponseTable(
            pd.concat(
                [source.responses.frame.assign(person_id=person) for person in ["p", "q", "r"]],
                ignore_index=True,
            ),
            format="item_long",
        ),
    )
    person_id, item_id = ("pid", "iid") if custom_ids else ("person_id", "item_id")
    people = pd.DataFrame({person_id: ["r", "p", "q"], "age": [30.0, 10.0, 20.0]})
    items = pd.DataFrame({item_id: ["c", "a", "b"], "x": [3.0, 1.0, 2.0]})
    settings = dict(
        standardize_predictors=True, parameter_residual_sd=0.4, coefficient_noncentered=True
    )
    state = fc.PreparedData.from_inputs(source)
    string_model = fc.Model(state)
    assert (
        string_model.add_regressions(
            "theta ~ age\nitems.loading_magnitude ~ x",
            person_data=people,
            item_data=items,
            id_columns={"person": person_id, "item": item_id},
            options={"items.loading_magnitude": settings},
        )
        is None
    )
    mapping_model = fc.Model(state)
    mapping_model.add_regressions(
        {
            "theta": fc.Regression("age", people, id=person_id),
            ("items", "loading_magnitude"): fc.Regression("x", items, id=item_id, **settings),
        }
    )
    assert string_model.idata.identical(mapping_model.idata)
    prepared = fc.PreparedData.from_inputs(
        source,
        regressions="theta ~ age\nitems.loading_magnitude ~ x",
        person_data=people,
        item_data=items,
        id_columns={"person": person_id, "item": item_id},
        regression_options={"items.loading_magnitude": settings},
    )

    assert_same_preparation(prepared, string_model.prepared)
    for actual, expected in zip(
        prepared.parameters.regressions, string_model.prepared.parameters.regressions, strict=True
    ):
        xr.testing.assert_equal(actual.design, expected.design)
        assert [target.noncentered for target in actual.targets] == [
            target.noncentered for target in expected.targets
        ]
        assert actual.blocks[0].noncentered == expected.blocks[0].noncentered
        for name in actual.priors:
            assert same_prior(actual.priors[name], expected.priors[name])
    direct = fc.Model(prepared).build()
    incremental = mapping_model.build()
    assert direct.named_vars_to_dims == incremental.named_vars_to_dims
    assert_allclose(
        direct.compile_logp()(direct.initial_point()),
        incremental.compile_logp()(incremental.initial_point()),
    )


def test_first_regression_preparation_compiles_and_publishes_once(formulae, monkeypatch):
    from pyfcirt.data import prepare

    constructed, compiled = [], []
    post_init = fc.PreparedData.__post_init__
    compile_parameters = prepare.compile_parameters

    def observe(prepared):
        constructed.append(prepared)
        post_init(prepared)

    def observe_compile(*args, **kwargs):
        plan = compile_parameters(*args, **kwargs)
        compiled.append(plan)
        return plan

    monkeypatch.setattr(fc.PreparedData, "__post_init__", observe)
    monkeypatch.setattr(prepare, "compile_parameters", observe_compile)
    person_data = pd.DataFrame({"person_id": [2, 1], "age": [30.0, 10.0]})
    prepared = fc.PreparedData.from_inputs(
        mixed_inputs(), regressions="theta ~ age", person_data=person_data
    )

    assert len(compiled) == 1 and compiled[0] is prepared.parameters
    assert len(constructed) == 1 and constructed[0] is prepared
    assert prepared.parameters.theta_regression.name == "r0"
    assert_array_equal(prepared.parameters.theta_regression.design.X.values[:, 0], [-10.0, 10.0])


def test_factory_mapping_retains_population_groups_and_final_fixed_coefficients(formulae):
    people = pd.DataFrame({"person_id": [1, 2], "age": [10.0, 30.0]})
    regressions = {"theta": fc.Regression("age", people, id="person_id")}
    inputs = mixed_inputs()
    reference = fc.Model(fc.PreparedData.from_inputs(inputs, regressions=regressions))
    point = workflow_point(reference)
    coefficient = reference.prepared.parameters.layouts["regression_coefficient"]
    point["regression_coefficient"] = xr.DataArray(
        [0.1, -0.2],
        dims=coefficient.dims,
        coords={dim: reference.prepared.coords[dim] for dim in coefficient.dims},
    )
    prepared = fc.PreparedData.from_inputs(inputs, regressions=regressions, fixed_parameters=point)
    assert "regression_coefficient" in prepared.fixed_parameters
    assert {rv.name for rv in fc.Model(prepared).build().free_RVs} == {"theta"}
    grouped_inputs = tuple(
        replace(
            source,
            responses=replace(
                source.responses,
                frame=pd.concat(
                    [
                        source.responses.frame,
                        source.responses.frame.assign(
                            person_id=source.responses.frame.person_id + 2
                        ),
                    ],
                    ignore_index=True,
                ),
            ),
        )
        for source in inputs
    )
    groups = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "age": [10.0, 30.0, 20.0, 40.0],
            "group": ["reference", "reference", "other", "other"],
        }
    )
    grouped = fc.PreparedData.from_inputs(
        grouped_inputs,
        population=fc.PopulationSpec(group="group", reference_group="reference"),
        person_data=groups,
        regressions={"theta": fc.Regression("age", groups, id="person_id")},
    )
    assert grouped.design.population.labels.tolist() == ["reference", "other"]
    assert_array_equal(
        grouped.parameters.regressions[0].design.X.values[:, 0], [-10.0, 10.0, 0.0, 20.0]
    )


@pytest.mark.parametrize("by_group", [False, True])
def test_theta_pool_order_replays_distinct_terms_traits_and_an_omitted_training_group(
    formulae, by_group
):
    from pyfcirt.data.generation import prepare_generation

    source = item_input(pd.DataFrame({"item_id": list("ab"), "trait": ["A", "B"]}))
    source = replace(
        source,
        responses=replace(
            source.responses,
            frame=pd.concat([source.responses.frame.assign(person_id=p) for p in range(6)]),
        ),
    )
    people = pd.DataFrame(
        {
            "person_id": range(6),
            "group": ["reference"] * 3 + ["other"] * 3,
            "x": [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0],
            "z": [1.0, 0.0, 1.0, 4.0, 0.0, 4.0],
        }
    )
    prepared = fc.PreparedData.from_inputs(
        source,
        person_data=people,
        population=fc.PopulationSpec(group="group", regression_by_group=by_group),
        regressions={"theta": fc.Regression("x + z", people.iloc[::-1], id="person_id")},
    )
    # Native B has (group, predictor, trait) axes; values distinguish every axis.
    B = np.array([[[0.2, -0.3], [0.7, 0.4]], [[-0.5, 0.6], [0.9, -0.8]]])
    coefficients = B if by_group else B[0]
    new_people = pd.DataFrame(
        {
            "person_id": ["first", "last"],
            "group": ["other", "other"],
            "x": [3.0, -1.0],
            "z": [9.0, 1.0],
        }
    )
    schedule = fc.generation_schedule(fc.Model(prepared), ["last", "first"], person_data=new_people)
    replay = prepare_generation(prepared, schedule)
    assert replay.calibration_identity == prepared.calibration_identity
    for current, expected_rows, expected_pools, groups, features in (
        (
            prepared,
            [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]],
            [[0, 1]] * 3 + ([[2, 3]] * 3 if by_group else [[0, 1]] * 3),
            [0, 0, 0, 1, 1, 1],
            people,
        ),
        (
            replay,
            [[0, 0], [1, 1]],
            [[2, 3] if by_group else [0, 1]] * 2,
            [1, 1],
            new_people.iloc[::-1],
        ),
    ):
        plan = current.parameters.regressions[0]
        target = plan.targets[0]
        assert_array_equal(target.row_index, expected_rows)
        assert_array_equal(target.pool_index, expected_pools)
        assert plan.coefficient_positions.shape == ((4, 2) if by_group else (2, 2))
        assert current.design.population.labels.tolist() == ["reference", "other"]
        layout = current.parameters.layouts["regression_coefficient"]
        entry_count = coefficients.size
        assert_array_equal(layout.entry_data.target_kind, ["theta"] * entry_count)
        assert_array_equal(layout.entry_data.scale, ["trait"] * entry_count)
        assert_array_equal(layout.entry_data.term, ["x", "x", "z", "z"] * (2 if by_group else 1))
        assert_array_equal(layout.entry_data.trait_index, [0, 1] * (entry_count // 2))
        assert_array_equal(
            layout.entry_data.population_group_index,
            np.repeat([0, 1], 4) if by_group else [-1] * entry_count,
        )
        assert_array_equal(
            current.coords["regression_coefficient_id"],
            prepared.coords["regression_coefficient_id"],
        )
        bindings, _ = build_regressions(
            current.parameters.regressions,
            {layout.kind: pt.as_tensor_variable(coefficients.ravel())},
        )
        actual = pytensor.function([], bindings[(-1, "theta")].mean, mode="JAX")()
        x = features[["x", "z"]].to_numpy() - [0.0, 2 / 3]
        expected = np.stack(
            [row @ B[group if by_group else 0] for row, group in zip(x, groups, strict=True)]
        )
        assert_allclose(actual, expected)


@pytest.mark.parametrize("person_id", ["pid", ("pid",)])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("mapping", [False, True])
def test_factory_person_id_forms_retain_group_and_formula_alignment(
    formulae, person_id, grouped, mapping, monkeypatch
):
    from pyfcirt.covariates import design as covariate_design
    from pyfcirt.data import design, regressions

    calls = []
    align = design.align_rows
    match = regressions.match_rows

    def count_alignment(data, keys, columns, context):
        calls.append(columns)
        return align(data, keys, columns, context)

    def count_match(source, wanted, columns, context):
        calls.append(columns)
        return match(source, wanted, columns, context)

    monkeypatch.setattr(design, "align_rows", count_alignment)
    monkeypatch.setattr(covariate_design, "align_rows", count_alignment)
    monkeypatch.setattr(regressions, "match_rows", count_match)
    source = item_input(item_design("abc"))
    source = replace(
        source,
        responses=replace(
            source.responses,
            frame=pd.concat([source.responses.frame.assign(person_id=p) for p in [1, 2, 3, 4]]),
        ),
    )
    people = pd.DataFrame(
        {
            "pid": [4, 1, 3, 2],
            "age": [40.0, 10.0, 30.0, 20.0],
            "group": ["other", "reference", "other", "reference"],
        }
    )
    population = fc.PopulationSpec(group="group", reference_group="reference") if grouped else None
    if mapping:
        arguments = dict(
            regressions={"theta": fc.Regression("age", people, id=person_id)},
            person_data=people.rename(columns={"pid": "person_id"}),
        )
    else:
        arguments = dict(
            regressions="theta ~ age", person_data=people, id_columns={"person": person_id}
        )
    state = fc.PreparedData.from_inputs(source, population=population, **arguments)
    expected = [("person_id",), ("pid",)] if mapping else [("person_id",)]
    assert calls == expected
    assert_array_equal(state.parameters.regressions[0].design.key_0, [1, 2, 3, 4])
    center = 15.0 if grouped else 25.0
    assert_allclose(
        state.parameters.regressions[0].design.X[:, 0],
        [10 - center, 20 - center, 30 - center, 40 - center],
    )
    assert_array_equal(state.cohort.person_group, [0, 0, 1, 1] if grouped else [0] * 4)
    if not mapping:
        with pytest.raises(ValueError, match="one column"):
            fc.PreparedData.from_inputs(
                source,
                population=population,
                regressions="theta ~ age",
                person_data=people,
                id_columns={"person": ("pid", "age")},
            )


def test_marginal_toggle_reuses_unchanged_preparation(formulae):
    model = mixed_model()
    people = pd.DataFrame(dict(person_id=[1, 2], x=[0, 2]))
    model.add_regressions("theta ~ x", person_data=people)
    before, graph = model.prepared, model.build()
    assert prepare_regressions(before, marginal_correlation=False) is before
    model_runtime(model).update_parameters(prepare_regressions, None, marginal_correlation=True)
    after = model.prepared
    assert after is not before and after.observations is before.observations
    assert after.parameters.spec_state.catalogue is before.parameters.spec_state.catalogue
    assert after.parameters.layouts is before.parameters.layouts
    assert after.parameters.regressions is before.parameters.regressions
    assert after.parameters.blocks is before.parameters.blocks
    assert after.parameters.uses is before.parameters.uses
    assert "theta_correlation_marginal" not in graph.named_vars
    assert model.build() is not graph and "theta_correlation_marginal" in model.build().named_vars


def test_first_preparation_compiles_once_and_publishes_the_encoded_plan(monkeypatch):
    from pyfcirt.data import prepare

    compiled, encoded = [], []
    compile_parameters = prepare.compile_parameters
    encode_observations = prepare.encode_observations

    def compile_once(*args, **kwargs):
        plan = compile_parameters(*args, **kwargs)
        compiled.append(plan)
        return plan

    def encode_once(design, cohort, plan, rows, **kwargs):
        assert len(compiled) == 1 and plan is compiled[0]
        observations = encode_observations(design, cohort, plan, rows, **kwargs)
        encoded.append(observations)
        return observations

    monkeypatch.setattr(prepare, "compile_parameters", compile_once)
    monkeypatch.setattr(prepare, "encode_observations", encode_once)
    prepared = fc.PreparedData.from_inputs(mixed_inputs())
    assert len(compiled) == len(encoded) == 1
    assert prepared.parameters is compiled[0] and prepared.observations is encoded[0]
    assert prepared.parameters.layouts["loading"].entry_data.sizes["loading_id"] == 11


def test_fitted_regressions_release_caller_tables_and_replay_training_transform():
    model = mixed_model()
    people = pd.DataFrame({"person_id": [1, 2], "x": [1.0, 3.0]})
    source = weakref.ref(people)
    model.add_regressions("theta ~ x", person_data=people)
    del people
    gc.collect()
    assert source() is None
    new = pd.DataFrame({"person_id": [4, 3], "x": [5.0, 9.0]})
    schedule = fc.generation_schedule(model, [3, 4], person_data=new)
    np.testing.assert_array_equal(schedule.predictors, [[7.0], [3.0]])


@pytest.mark.parametrize(
    "administration",
    [
        3,
        {"other": pd.DataFrame()},
        pd.DataFrame({"channel": ["other"]}),
        pd.DataFrame({"person_id": ["p"]}),
    ],
)
def test_scoring_administration_requires_known_channels(reference, administration):
    model, point = reference
    with pytest.raises((TypeError, ValueError)):
        fc.score_model(
            model,
            {"items": mixed_inputs()[1].responses},
            parameters=point.drop_dims("person"),
            administration=administration,
        )


@pytest.mark.parametrize(
    "responses", [3, {"other": 1}, {"items": pd.DataFrame()}, {}, mixed_inputs()[0].responses]
)
def test_new_responses_require_declared_channels_and_people(reference, responses):
    model, point = reference
    with pytest.raises((TypeError, ValueError)):
        fc.score_model(model, responses, parameters=point.drop_dims("person"))


def test_scoring_one_channel_marks_the_other_not_administered(reference):
    model, point = reference
    answers = mixed_inputs()[1].responses
    answers = replace(
        answers,
        frame=answers.frame.assign(person_id=answers.frame.person_id.map({1: "203", 2: "101"})),
    )
    admin = answers.frame[["person_id", "item_id"]].assign(status="answered", channel="items")
    design = model.prepared.design_dataset
    item_units = np.flatnonzero(design.unit_channel.values == "items")
    units = item_units[design.get_index("item").get_indexer(admin.item_id)]
    people = pd.Index(["203", "101"], dtype=object)
    indexed = xr.Dataset(
        {
            "administration_person": ("administration", people.get_indexer(admin.person_id)),
            "administration_unit": ("administration", units),
            "administration_status": ("administration", admin.status.to_numpy()),
        },
        coords={"person": people.to_numpy()},
    )
    scored, indexed_scored = (
        fc.score_model(
            model, {"items": answers}, parameters=point.drop_dims("person"), administration=rows
        )
        for rows in (admin, indexed)
    )
    observed = scored.prepared.observed_data
    xr.testing.assert_identical(indexed_scored.prepared.observed_data, observed)
    assert indexed_scored.prepared.scoring_batch_identity == scored.prepared.scoring_batch_identity
    assert indexed_scored.prepared.cohort.people.tolist() == ["203", "101"]
    assert (observed.administration_status.values == "not_administered").sum() == 6
    assert indexed_scored.prepared.design_dataset.sizes["obs"] == 3
    block = design.block.values[0]
    missing = pd.DataFrame({"person_id": ["203"], "block_id": [block], "status": ["missing"]})
    labelled = {"items": admin.drop(columns="channel"), "fc": missing}
    scored = fc.score_model(
        model, {"items": answers}, parameters=point.drop_dims("person"), administration=labelled
    )
    statuses = scored.prepared.observed_data.administration_status.values
    assert (statuses == "missing").sum() == 1
    assert (statuses == "not_administered").sum() == 5
    with pytest.raises(ValueError, match="has no response/schedule"):
        fc.score_model(
            model,
            {"items": answers},
            parameters=point.drop_dims("person"),
            administration=labelled | {"fc": missing.assign(status="answered")},
        )
    with pytest.raises(ValueError, match="absent from administration"):
        fc.score_model(
            model,
            {"fc": mixed_inputs()[0].responses, "items": answers},
            parameters=point.drop_dims("person"),
            administration=indexed,
        )


def test_person_block_prior_override_follows_resized_bindings():
    def answers(people):
        return fc.ResponseTable(
            pd.DataFrame({"triple": [[1, 2, 3]] * len(people)}, index=people), format="block_wide"
        )

    model = fc.Model(
        fc.FCInput(
            "[traits]\nA ~ a c\nB ~ b\n[blocks]\ntriple ~ a b c\nside + ~ a b c",
            answers(["p", "q"]),
            model=fc.GTUM(block_effect=True),
        )
    )
    prior = pm.Normal.dist(mu=0.25, sigma=0.8)
    model.set_priors({"fc.person_block_effect": prior})
    state = model.prepared
    for people in ([1, 2, 3], [4]):
        state = prepare_scoring(state, answers(people))
        (effect,) = state.parameters.blocks_by_kind["person_block_effect"]
        assert effect.priors["person_block_effect"] is prior
        assert tuple(effect.prior_shapes["person_block_effect"]) == (len(people),)
    np.testing.assert_array_equal(model.prepared.coords["person"], ["p", "q"])
    (original,) = model.prepared.parameters.blocks_by_kind["person_block_effect"]
    assert tuple(original.prior_shapes["person_block_effect"]) == (2,)


@pytest.mark.filterwarnings("ignore:^Statements without observed comparisons:UserWarning")
def test_new_people_reject_incompatible_native_person_block_effect_array():
    source = fc.FCInput(
        "[traits]\nA ~ a c\nB ~ b\n[blocks]\ntriple ~ a b c\nside + ~ a b c",
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p", "q"],
                    "block_id": ["triple", "triple"],
                    "statement_1": ["a", "a"],
                    "statement_2": ["b", "b"],
                    "response": [0, 1],
                }
            ),
            format="comparison_long",
        ),
        model=fc.GTUM(
            block_effect=True,
            priors={"person_block_effect": pm.Normal.dist(mu=[0.1, 0.2], sigma=1)},
        ),
        response_format=None,
        scale=fc.CategoryScale((0, 1, 2)),
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    before = model.idata.copy(deep=True)
    schedule = fc.generation_schedule(model, [1, 2, 3])
    with pytest.raises(ValueError, match="shape|broadcast"):
        prepare_generation(model.prepared, schedule)
    xr.testing.assert_identical(model.idata, before)


@pytest.mark.parametrize(
    "option,value", [("purpose", "unknown"), ("theta_parameterization", "raw")]
)
def test_bad_preparation_options(option, value):
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(mixed_inputs(), **{option: value})
