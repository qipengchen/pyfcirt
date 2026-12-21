"""Regression statistics, scales and group-specific context."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import mixed_inputs, mixed_model
from tests.factories.regressions import item_regression_draws, population_model, site_dif_model
from tests.factories.samples import workflow_point


@pytest.mark.parametrize("grouped", [False, True])
def test_regression_groups_are_coordinates_and_reference_uncertainty_is_na(grouped, graph_builds):
    model, _ = population_model(grouped=grouped, group_labels=("Group A", "Group B"))
    before = model.idata.copy(deep=True)
    result = fc.coef(model, component="regression")
    assert result.index.is_unique
    if grouped:
        assert result.index.get_level_values("population_group").unique().tolist() == [
            "Group A",
            "Group B",
        ]
    else:
        assert "population_group" not in result.index.names
    reference = fc.coef(
        model,
        component="regression",
        var_names=["population_mean"],
        coords={"population_group": ["Group A"]} if grouped else {},
        kind="stats",
    )
    assert len(reference) == 2 and reference["mean"].eq(0).all()
    assert reference[["sd", "hdi95_lb", "hdi95_ub"]].isna().all().all()
    measurement = fc.coef(model, var_names=["lower_asymptote"], kind="stats")
    assert "population_group" not in measurement.index.names and len(measurement) == 2
    xr.testing.assert_identical(model.idata, before)
    graph_builds.assert_not_called()


@pytest.mark.parametrize("groups", [None, ["Group A"], ["Group B"]])
def test_regression_group_filter_preserves_native_statistics(groups):
    import arviz_stats as azs

    model, _ = population_model(group_labels=("Group A", "Group B"))
    layout = next(
        p for p in model.prepared.parameters.layouts.values() if p.kind == "regression_coefficient"
    )
    metadata = layout.entry_data
    group_indices = [
        model.prepared.coords["population_group"].tolist().index(group)
        for group in (groups or ["Group A", "Group B"])
    ]
    positions = np.flatnonzero(
        (metadata.trait_index.values == 1)
        & np.isin(metadata.population_group_index.values, group_indices)
    )
    coords = {
        "regression_coefficient_trait_index": [1],
        "regression_coefficient_population_group_index": group_indices,
    }
    native = azs.summary(
        model.idata["posterior"].to_dataset()[[layout.kind]].isel({layout.dims[0]: positions}),
        kind="stats",
        ci_prob=0.95,
        ci_kind="hdi",
        round_to="none",
    )
    result = fc.coef(
        model, component="regression", var_names=[layout.kind], coords=coords, kind="stats"
    )
    actual_groups = (
        result.index.get_level_values("population_group").unique().tolist()
        if "population_group" in result.index.names
        else [result.attrs["population_group"]]
    )
    assert actual_groups == (groups or ["Group A", "Group B"])
    assert result.index.get_level_values("parameter").tolist() == ["x"] * len(result)
    np.testing.assert_allclose(result[native.columns], native)


def test_regression_coefficients_use_final_native_nodes_and_resolved_scales(
    monkeypatch, graph_builds
):
    import arviz_stats as azs

    model = item_regression_draws("mixed")
    prepared, graph = model.prepared, model.build()
    bindings = dict(model_runtime(model).bindings.parameters)
    before = model.idata.copy(deep=True)
    graph_builds.assert_called_once()
    graph_builds.reset_mock()
    monkeypatch.setattr(fc.Model, "build", lambda self: pytest.fail("summary assembled a graph"))
    layout = next(
        p for p in prepared.parameters.layouts.values() if p.kind == "regression_coefficient"
    )
    assert bindings[layout.kind] is graph[layout.kind]
    assert not any("::" in name for name in graph.named_vars)
    entries = layout.entry_data
    assert set(entries.target_kind.values) == {"theta", "loading"}
    result = fc.coef(model, component="regression", kind="stats")
    assert result.index.is_unique and set(result.index.get_level_values("target")) == {
        "theta",
        "loading",
    }
    assert result.loc[result.sd.isna(), "mean"].notna().all()
    positions = np.flatnonzero(entries.target_kind.values == "theta")
    coords = {layout.dims[0]: prepared.coords[layout.dims[0]][positions]}
    selected = fc.coef(
        model, component="regression", var_names=[layout.kind], coords=coords, kind="stats"
    )
    native = azs.summary(
        model.idata["posterior"].to_dataset()[[layout.kind]].isel({layout.dims[0]: positions}),
        kind="stats",
        ci_prob=0.95,
        ci_kind="hdi",
        round_to="none",
    )
    np.testing.assert_allclose(selected[native.columns], native)
    assert selected.attrs["scale"] == "trait"
    assert set(result.xs("loading", level="target")["scale"]) == {"log_loading"}
    for key, binding in bindings.items():
        assert (
            model_runtime(model).bindings.parameters[key] is binding
            and binding is graph[binding.name]
        )
    for selection in [dict(blocks=[]), dict(items=["pair"])]:
        with pytest.raises(ValueError, match="blocks/items"):
            fc.coef(model, component="regression", **selection)
    assert fc.coef(model, component="regression", var_names=[], kind="stats").empty
    xr.testing.assert_identical(model.idata, before)
    graph_builds.assert_not_called()


def test_grouped_population_and_shared_measurement_regressions_use_distinct_index_levels():
    model = item_regression_draws("mixed", population_groups=True)
    result = fc.coef(model, component="regression", kind="stats")
    assert result.index.is_unique and "population_group" in result.index.names
    assert "parameter_set_index" not in result.index.names
    theta = result.xs("theta", level="target")
    assert set(theta.index.get_level_values("population_group")) == {"Group A", "Group B"}
    shared = result.xs("loading", level="target")
    assert shared.index.get_level_values("population_group").isna().all()
    layout = next(
        p for p in model.prepared.parameters.layouts.values() if p.kind == "regression_coefficient"
    )
    entries = layout.entry_data
    positions = np.flatnonzero(entries.target_kind.values == "loading")
    selected = fc.coef(
        model,
        component="regression",
        var_names=[layout.kind],
        coords={layout.dims[0]: model.prepared.coords[layout.dims[0]][positions]},
        kind="stats",
    )
    assert "population_group" not in selected.index.names
    assert len(selected) == len(positions)
    np.testing.assert_allclose(
        selected["mean"],
        shared.loc[shared.index.get_level_values("parameter") == "Intercept", "mean"],
    )
    assert fc.coef(model, component="regression", var_names=[], kind="stats").empty


@pytest.mark.parametrize("mode", ["single", "groups", "mixed"])
def test_regression_index_and_text_follow_actual_independent_groups(
    mode, monkeypatch, graph_builds
):
    import arviz_stats as azs

    model = item_regression_draws(mode)
    before = model.idata.copy(deep=True)
    calls, native = [], azs.summary

    def capture(dataset, **kwargs):
        calls.append(tuple(dataset.data_vars))
        result = native(dataset, **kwargs)
        return result.isel({dim: slice(None, None, -1) for dim in result.dims if dim != "summary"})

    monkeypatch.setattr(azs, "summary", capture)
    result = fc.coef(model, component="regression", kind="stats")
    assert result.index.is_unique and len(calls) == 1
    measurement = result.xs("loading", level="target")
    labels = measurement.index.get_level_values("parameter")
    mean = np.mean(np.linspace(0.2, 0.9, 24) ** 3)
    np.testing.assert_allclose(measurement.loc[labels == "Intercept", "mean"].iloc[0], mean + 0.4)
    np.testing.assert_allclose(
        measurement.loc[labels == "regression_sd", "mean"].iloc[0], mean + 0.8
    )
    if mode == "groups":
        assert "trait" in result.index.names and set(
            measurement.index.get_level_values("trait")
        ) == {"A", "B"}
    elif mode == "mixed":
        assert set(result.index.get_level_values("model")) == {
            "Population",
            "DichotomousIRT",
            "GPCM",
        }
    text = model.summary()
    assert "log-loading" in text and "conditional LogNormal" in text
    assert "independent parameter pool(s)" in text
    xr.testing.assert_identical(model.idata, before)
    graph_builds.assert_not_called()


@pytest.mark.parametrize("kind", ["stats", "stats_median"])
def test_filtered_regression_statistics_keep_native_intervals_and_compact_context(kind):
    import arviz_stats as azs

    model = item_regression_draws("mixed")
    layout = next(
        p for p in model.prepared.parameters.layouts.values() if p.kind == "regression_coefficient"
    )
    entries = layout.entry_data
    position = np.flatnonzero(
        (entries.target_kind.values == "loading") & (entries.term.values == "Intercept")
    )[0]
    coords = {layout.dims[0]: [model.prepared.coords[layout.dims[0]][position]]}
    native = azs.summary(
        model.idata["posterior"].to_dataset()[[layout.kind]].isel({layout.dims[0]: [position]}),
        kind=kind,
        ci_prob=0.95,
        ci_kind="hdi",
        round_to="none",
    )
    result = fc.coef(
        model, component="regression", var_names=[layout.kind], coords=coords, kind=kind
    )
    assert len(result) == 1 and result.index.is_unique
    assert result.attrs["model"] == "DichotomousIRT"
    np.testing.assert_allclose(result[native.columns], native)
    assert all(pd.api.types.is_numeric_dtype(result[column]) for column in native.columns)
    assert ("eti95_lb" if kind == "stats_median" else "hdi95_lb") in result


def test_residual_sd_predictor_and_remaining_sd_have_distinct_semantic_labels():
    import pymc as pm

    model = item_regression_draws(
        formula="residual_sd",
        options={
            "priors": {"common": pm.HalfNormal.dist(sigma=0.4)},
            "parameter_residual_sd": pm.HalfNormal.dist(sigma=0.4),
        },
    )
    result = fc.coef(model, component="regression", kind="stats")
    measurement = result.xs("loading", level="target")
    labels = measurement.index.get_level_values("parameter")
    assert "residual_sd" in labels and "regression_sd" in labels and result.index.is_unique
    layout = next(
        p for p in model.prepared.parameters.layouts.values() if p.kind == "regression_coefficient"
    )
    assert "residual_sd" in layout.entry_data.term.values
    text = model.summary(details=True)
    assert "regression_coefficient" in text and "regression_sd" in text and "residual_sd" in text


def test_fixed_scoring_omits_inactive_item_regressions_before_context(monkeypatch):
    import arviz_stats as azs

    model = mixed_model()
    model.add_regressions(
        "theta ~ x\nitems.loading_magnitude ~ 1",
        person_data=pd.DataFrame({"person_id": [1, 2], "x": [-1.0, 1.0]}),
        item_data=pd.DataFrame({"item_id": ["pair", "ordinal"]}),
    )
    parameters = workflow_point(model)
    parameters["regression_coefficient"] = xr.zeros_like(parameters.regression_coefficient)
    fixed = fc.score_model(
        model,
        {"fc": mixed_inputs()[0].responses, "items": mixed_inputs()[1].responses},
        parameters=parameters,
        person_data=pd.DataFrame({"person_id": [1, 2], "x": [-1.0, 1.0]}),
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Fixed or empty regression output requested native statistics")

    monkeypatch.setattr(azs, "summary", forbidden)
    result = fc.coef(fixed, component="regression", kind="stats")
    assert result.index.is_unique and "population_group" not in result.index.names
    assert result.attrs["target"] == "theta"
    assert "Regression: loading" not in fixed.summary()
    assert "regression_sd" not in fixed.build().named_vars
    assert result["mean"].notna().all()
    assert result[["sd", "hdi95_lb", "hdi95_ub"]].isna().all().all()
    empty = fc.coef(fixed, component="regression", var_names=[], kind="stats")
    assert empty.empty and "parameter" in empty.index.names


@pytest.mark.parametrize("kind", ["population_mean", "regression_coefficient", "regression_sd"])
def test_regression_coef_canonical_kinds_follow_component_metadata(kind):
    model = item_regression_draws(mode="mixed")
    layout = next(p for p in model.prepared.parameters.layouts.values() if p.kind == kind)
    assert (layout.entry_data.component == "regression").all()
    actual = fc.coef(model, component="regression", var_names=[kind], kind="stats")
    assert len(actual) and actual.index.is_unique
    if kind == "regression_coefficient":
        assert set(actual.index.get_level_values("target")) == {"theta", "loading"}


def test_point_scoring_summary_reports_fixed_but_applied_respondent_dif():
    model = site_dif_model()
    people = pd.DataFrame({"person_id": [3, 4], "site": ["B", "A"]})
    responses = fc.ResponseTable(
        people[["person_id"]].assign(item_id="item", response=[1, 0]), format="item_long"
    )
    scored = fc.score_model(model, responses, person_data=people)
    (plan,) = scored.prepared.parameters.person_effect_regressions
    np.testing.assert_array_equal(plan.design.X.values[:, 0], [1, 0])
    assert model_runtime(scored).fixed_reference.regression_coefficient.item() == 1.5
    text = scored.summary()
    assert "DIF: item_intercept ~ site" in text
    assert "Reference levels: {'site': 'A'}" in text
    assert "Fixed coefficients applied to current respondent predictors" in text
    assert "regression_coefficient: supplied parameter values" in text
