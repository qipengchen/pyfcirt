"""Public declarations, preparation options and Model method bindings."""

import pandas as pd
import pymc as pm
import pytest
import xarray as xr

import pyfcirt as fc
from tests.factories.inputs import item_design, item_input, mixed_inputs


@pytest.mark.parametrize(
    "problem, error",
    [
        ("mapping_table", ValueError),
        ("mapping_ids", ValueError),
        ("mapping_options", ValueError),
        ("unknown_entity", ValueError),
        ("unknown_target", ValueError),
        ("unknown_option", ValueError),
        ("invalid_option", TypeError),
        ("wrong_id", ValueError),
        ("missing_table", ValueError),
    ],
)
def test_public_regression_declaration_rejects_mixed_or_invalid_inputs(formulae, problem, error):
    source = item_input(item_design("abc"))
    items = pd.DataFrame({"item_id": list("abc"), "x": [-1.0, 0.0, 1.0]})
    model = fc.Model(fc.PreparedData.from_inputs(source))
    formula = "items.intercept ~ x"
    kwargs = {"item_data": items}
    if problem.startswith("mapping_"):
        formula = {("items", "intercept"): fc.Regression("x", items, id="item_id")}
        kwargs = {
            "mapping_table": {"item_data": items},
            "mapping_ids": {"id_columns": {}},
            "mapping_options": {"options": {}},
        }[problem]
    elif problem == "unknown_entity":
        kwargs["id_columns"] = {"items": "item_id"}
    elif problem == "unknown_target":
        kwargs["options"] = {"items.location": {}}
    elif problem == "unknown_option":
        kwargs["options"] = {"items.intercept": {"standardized": True}}
    elif problem == "invalid_option":
        kwargs["options"] = {"items.intercept": {"standardize_predictors": 1}}
    elif problem == "wrong_id":
        kwargs["id_columns"] = {"item": "absent"}
    elif problem == "missing_table":
        kwargs = {}
    else:
        formula += "\nitems.intercept ~ 1"
    with pytest.raises(error):
        model.add_regressions(formula, **kwargs)


@pytest.mark.parametrize("old_name", ["standardize", "noncentered", "residual_sd"])
def test_removed_ambiguous_regression_names_are_rejected(old_name):
    with pytest.raises(TypeError, match=old_name):
        fc.Regression("1", pd.DataFrame({"id": [1]}), id="id", **{old_name: True})


def test_removed_preparation_aliases_are_not_exported():
    from pyfcirt import data

    removed = {
        "prepare_data",
        "PreparedInputs",
        "FCDesignMapping",
        "ItemDesignMapping",
        "BlockSpec",
        "ItemOverride",
    }
    for module in (fc, data):
        assert "PreparedData" in module.__all__ and module.PreparedData is fc.PreparedData
        assert removed.isdisjoint(module.__all__)
        assert all(not hasattr(module, name) for name in removed)


@pytest.mark.parametrize("channels", ["fc", "items", "mixed"])
def test_model_accepts_raw_declarations_and_reuses_prepared_inputs(channels, graph_builds):
    forced_choice, items = mixed_inputs()
    data = {"fc": forced_choice, "items": items, "mixed": (forced_choice, items)}[channels]
    prepared = fc.PreparedData.from_inputs(data)
    actual = fc.Model(data)
    assert not graph_builds.called
    assert fc.Model(prepared=prepared).prepared is prepared
    xr.testing.assert_equal(actual.prepared.design_dataset, prepared.design_dataset)
    xr.testing.assert_identical(actual.prepared.observed_data, prepared.observed_data)


def test_prepare_updates_the_same_model_only_after_success(graph_builds):
    inputs = mixed_inputs()
    model = fc.Model()
    empty = model.idata
    with pytest.raises(ValueError, match="Prepare the model"):
        model.build()
    with pytest.raises(ValueError, match="theta_parameterization"):
        model.prepare(inputs, theta_parameterization="invalid")
    assert model.idata is empty and not empty.children
    assert model.prepare(inputs, theta_parameterization="noncentered") is model
    assert not graph_builds.called
    assert model.prepared.parameters.population.theta_parameterization == "noncentered"
    assert model.data_coverage().equals(fc.data_coverage(model.prepared))
    assert isinstance(model.build(), pm.Model)
    prepared, results, graph = model.prepared, model.idata, model.build()
    with pytest.raises(ValueError, match="already prepared"):
        model.prepare(inputs)
    assert model.prepared is prepared and model.idata is results and model.build() is graph


def test_add_items_keeps_local_item_declared_options(graph_builds):
    _, item_input = mixed_inputs()
    model = (
        fc.Model()
        .add_items(
            item_input.design,
            item_input.responses.frame,
            format="item_long",
            model="DichotomousIRT",
            categories=(0, 1),
            items=item_input.items,
        )
        .prepare()
    )
    reference = fc.Model(item_input)
    xr.testing.assert_identical(model.prepared.observed_data, reference.prepared.observed_data)
    assert not graph_builds.called


def test_add_fc_uses_declared_table_layout_and_response_format(graph_builds):
    import pandas as pd

    design = "[traits]\nA ~ a\nB ~ b\n[blocks]\npair ~ a b"
    responses = pd.DataFrame({"respondent": ["a", "b"], "choice": [0, 1]})
    columns = (fc.ComparisonColumn("choice", "pair", "a", "b"),)
    tirt = fc.TIRT(loading_anchors={"a": 1.0, "b": 1.0})
    actual = (
        fc.Model()
        .add_fc(
            design,
            responses,
            format="comparison_wide",
            person_id_column="respondent",
            comparison_columns=columns,
            model=tirt,
            response_format=None,
        )
        .prepare()
    )
    table = fc.ResponseTable(
        responses,
        format="comparison_wide",
        person_id_column="respondent",
        comparison_columns=columns,
    )
    expected = fc.Model(fc.FCInput(design, table, model=tirt, response_format=None))
    assert not graph_builds.called
    assert actual.prepared.design.units[0].response_format is None
    xr.testing.assert_identical(actual.prepared.observed_data, expected.prepared.observed_data)


def test_registered_channels_prepare_together_and_can_be_corrected():
    forced_choice, items = mixed_inputs()
    model = fc.Model()
    empty = model.idata
    with pytest.raises(ValueError, match="Add response tables"):
        model.prepare()
    assert (
        model.add_fc(
            forced_choice.design,
            forced_choice.responses.frame,
            format="block_long",
            blocks=forced_choice.blocks,
        )
        is model
    )
    model.add_items(
        items.design, items.responses.frame.drop(columns="response"), format="item_long"
    )
    with pytest.raises(ValueError, match="after adding response tables"):
        model.prepare(items)
    with pytest.raises(ValueError, match="response"):
        model.prepare()
    assert model.idata is empty
    model.add_items(
        items.design,
        items.responses.frame,
        format="item_long",
        items=items.items,
    )
    assert model.prepare(theta_parameterization="noncentered") is model
    expected = fc.PreparedData.from_inputs(
        (forced_choice, items),
        theta_parameterization="noncentered",
    )
    xr.testing.assert_equal(model.prepared.design_dataset, expected.design_dataset)
    assert model.prepared.calibration_identity == expected.calibration_identity
    assert model.prepared.scoring_batch_identity == expected.scoring_batch_identity
    xr.testing.assert_identical(model.prepared.observed_data, expected.observed_data)
    assert model.data_coverage().equals(fc.data_coverage(expected))
    with pytest.raises(ValueError, match="already prepared"):
        model.add_items(items.design, items.responses.frame, format="item_long")


def test_registered_population_survives_late_prepare_failure(monkeypatch):
    _, items = mixed_inputs()
    people = pd.DataFrame({"person_id": [1, 2], "site": ["B", "A"]})
    model = (
        fc.Model()
        .add_items(items.design, items.responses.frame, format="item_long", items=items.items)
        .set_population(group="site", reference_group="A", person_data=people)
    )
    empty = model.idata

    def fail_publication(groups):
        assert "design" in groups
        raise RuntimeError("late metadata failure")

    with monkeypatch.context() as patch:
        patch.setattr(xr.DataTree, "from_dict", fail_publication)
        with pytest.raises(RuntimeError, match="late metadata failure"):
            model.prepare()
    assert model.idata is empty and not empty.children
    with pytest.raises(ValueError, match="Prepare the model"):
        _ = model.prepared
    assert model.prepare() is model
    assert set(model.prepared.coords["population_group"]) == {"A", "B"}
    assert model.prepared.parameters.population.reference_group == "A"
    model.add_dif_terms("items.intercept", formula="site")
    assert model.prepared.parameters.person_effect_regressions


def test_prepared_constructor_dif_requires_explicit_people():
    people = pd.DataFrame({"person_id": [1, 2], "site": ["B", "A"]})
    original = fc.Model().set_population(person_data=people).prepare(mixed_inputs())
    restored = fc.Model(original.prepared)
    with pytest.raises(ValueError, match="Supply person_data"):
        restored.add_dif_terms("items.intercept", formula="site")
    assert restored.prepared is original.prepared
    restored.add_dif_terms("items.intercept", formula="site", person_data=people)
    assert restored.prepared.parameters.person_effect_regressions
    assert not original.prepared.parameters.person_effect_regressions


def test_model_coef_binds_current_results(supplied_model, monkeypatch):
    from pyfcirt import runtime as runtime_module

    result = supplied_model.coef(blocks=["pair"], kind="stats")
    assert len(result) > 0
    assert result.equals(fc.coef(supplied_model, blocks=["pair"], kind="stats"))

    external = supplied_model.idata.copy(deep=False)
    validate = runtime_module.validate_attached_samples
    checked = []

    def check(prepared, idata, **options):
        checked.append(idata)
        return validate(prepared, idata, **options)

    monkeypatch.setattr(runtime_module, "validate_attached_samples", check)
    for idata in (supplied_model.idata, external):
        assert result.equals(supplied_model.coef(blocks=["pair"], kind="stats", idata=idata))
    assert len(checked) == 1 and checked[0] is external

    for name in (
        "coef",
        "posterior_predictive",
        "information",
        "reliability",
        "score",
        "score_model",
        "simulate",
    ):
        assert getattr(fc.Model, name) is getattr(fc, name)


@pytest.mark.parametrize("invalid", [{}, xr.DataTree()])
def test_model_rejects_old_or_incomplete_transport(invalid):
    with pytest.raises(TypeError, match="FCInput or ItemInput"):
        fc.Model(invalid)


def test_public_analysis_functions_and_model_methods_share_identity():
    for name in (
        "data_coverage",
        "response_data",
        "coef",
        "trait_summary",
        "parameter_point",
        "prior_predictive",
        "posterior_predictive",
        "log_likelihood",
        "chi_ppp",
        "residuals",
        "information",
        "reliability",
        "information_reliability",
    ):
        assert getattr(fc.Model, name) is getattr(fc, name), name
    for name in ("response_counts", "predictive_view", "waic", "dic"):
        assert callable(getattr(fc, name)), name
