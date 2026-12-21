"""Canonical measurement statistics, expansion and selected usage context."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pyfcirt as fc
from tests.factories.inputs import mixed_inputs, mixed_model
from tests.factories.samples import (
    attach_stored_draws,
    coefficient_model,
    prepared_point,
    supplied_posterior,
    workflow_point,
)


def test_coef_uses_fixed_reference_from_result_tree():
    model = coefficient_model()
    fixed = model.idata["posterior"].dataset[["item_intercept"]].mean(("chain", "draw"))
    fixed["item_intercept"] = xr.full_like(fixed.item_intercept, 1.25)
    model.idata["fixed_parameters"] = fixed

    table = fc.coef(model, var_names=["item_intercept"], kind="stats")
    np.testing.assert_array_equal(table["mean"], [1.25])
    assert table["sd"].isna().all()


def test_coef_native_statistics_fixed_rows_and_colliding_ids(graph_builds):
    model = coefficient_model()
    before = model.idata.copy(deep=True)
    table = fc.coef(model, kind="stats")
    pd.testing.assert_frame_equal(table, fc.coef(model, kind="stats"))
    assert {"channel", "unit", "parameter"} <= set(table.index.names)
    assert ("fc", "pair") in table.index.to_frame(index=False).set_index(["channel", "unit"]).index
    assert ("items", "pair") in table.index.to_frame(index=False).set_index(
        ["channel", "unit"]
    ).index
    uncertainty = ["sd", "hdi95_lb", "hdi95_ub"]
    assert {"fixed", "fixed_value"}.isdisjoint(table.columns)
    fixed = table.loc[table.sd.isna()]
    assert len(fixed) and fixed[uncertainty].isna().all().all()
    assert fixed["mean"].notna().all()
    assert all(np.isclose(v, [0.0, 0.2, -0.3, 1.0]).any() for v in table["mean"].dropna())
    import arviz_stats as azs

    native = azs.summary(
        model.idata["posterior"].to_dataset()[["item_intercept"]],
        kind="stats",
        ci_prob=0.95,
        ci_kind="hdi",
        round_to="none",
    )
    selected = fc.coef(model, items=["pair"], var_names=["item_intercept"], kind="stats")
    np.testing.assert_allclose(selected[["mean", *uncertainty]].values, native.values)
    xr.testing.assert_identical(model.idata, before)
    graph_builds.assert_not_called()


@pytest.mark.parametrize(
    "selection",
    [
        dict(blocks=["unknown"]),
        dict(items=["pair", "pair"]),
        dict(blocks="7"),
        dict(coords={"pair": [0]}),
        dict(fmt="long"),
        dict(group="prior"),
        dict(sample_dims=["draw"]),
    ],
)
def test_coef_rejects_unknown_selection_and_wrong_summary_modes(selection):
    with pytest.raises((ValueError, TypeError)):
        fc.coef(coefficient_model(), **selection)


def test_coef_requires_final_samples_and_explicit_mcmc_source():
    model = coefficient_model()
    model.idata.attrs["inference_method"] = "advi"
    with pytest.raises(NotImplementedError, match="MCMC"):
        fc.coef(model)
    model.idata.attrs["inference_method"] = "mcmc"
    model.idata["posterior"] = model.idata["posterior"].to_dataset().drop_vars("loading")
    with pytest.raises(ValueError, match="final"):
        fc.coef(model)


@pytest.mark.parametrize("channel", ["fc", "items"])
def test_single_channel_coef_uses_real_parameter_axes(channel, graph_builds):
    source = mixed_inputs()[0 if channel == "fc" else 1]
    model = fc.Model(fc.PreparedData.from_inputs(source))
    values = (
        {"loading": np.ones(9), "statement_intercept": np.zeros(9)}
        if channel == "fc"
        else {
            "loading": np.ones(2),
            "item_intercept": [0.25],
            "category_intercept": [0.0, -0.3, 0.2],
        }
    )
    supplied_posterior(
        model, prepared_point(model, values), inference_method="mcmc", draws=range(8)
    )
    result = fc.coef(model, kind="stats")
    assert "channel" not in result.index.names and result.attrs["channel"] == channel
    assert result["mean"].notna().any()
    if channel == "items":
        assert "category_intercept" in result.index.get_level_values("parameter")
        assert "trait" in result.index.names and "B" in result.index.get_level_values("trait")
    graph_builds.assert_not_called()


def test_coefficient_empty_selection_and_all_fixed_statistics_require_no_posterior(monkeypatch):
    import arviz_stats as azs

    def forbidden(*args, **kwargs):
        pytest.fail("Fixed/empty summaries must not request native statistics")

    monkeypatch.setattr(azs, "summary", forbidden)

    model = mixed_model()
    fixed = fc.Model(
        fc.PreparedData.from_inputs(mixed_inputs(), fixed_parameters=workflow_point(model))
    )
    table = fc.coef(fixed, kind="diagnostics_median")
    statistics = ["ess_median", "ess_tail", "r_hat", "mcse_median"]
    assert len(table) and table[statistics].isna().all().all()
    assert table["mean"].notna().all()
    assert table.columns.tolist() == ["mean", *statistics, "model_response_format"]
    assert fc.coef(fixed, blocks=[], items=[]).empty
    assert fc.coef(fixed, var_names=[]).empty
    for options in [dict(ci_kind="invalid"), dict(ci_prob=1), dict(kind="invalid")]:
        with pytest.raises(ValueError, match="Invalid"):
            fc.coef(fixed, **options)


@pytest.mark.parametrize("kind", ["all", "stats", "diagnostics"])
def test_coef_native_schema_for_free_fixed_mixed_and_empty_selections(kind):
    model = coefficient_model()
    posterior = model.idata["posterior"]
    posterior["item_intercept"] = posterior.item_intercept.copy(
        data=np.linspace(-0.4, 1.2, 24).reshape(2, 12, 1) ** 3
    )
    stats = ["mean", "sd", "hdi95_lb", "hdi95_ub"]
    diagnostics = ["ess_bulk", "ess_tail", "r_hat", "mcse_mean", "mcse_sd"]
    columns = {"all": stats + diagnostics, "stats": stats, "diagnostics": diagnostics}[kind]
    with_fixed = ["mean", *diagnostics] if kind == "diagnostics" else columns
    free = model.coef(var_names=["item_intercept"], kind=kind)
    fixed = model.coef(var_names=["lower_asymptote"], kind=kind)
    mixed = model.coef(var_names=["lower_asymptote", "item_intercept"], kind=kind)
    empty = model.coef(var_names=[], kind=kind)
    assert empty.empty and empty.index.names == ["unit", "parameter"]
    assert free.columns.tolist() == empty.columns.tolist() == columns
    assert fixed.columns.tolist() == mixed.columns.tolist() == with_fixed
    assert fixed["mean"].item() == 0 and fixed.drop(columns="mean").isna().all().all()
    pd.testing.assert_frame_equal(mixed.loc[fixed.index], fixed)
    pd.testing.assert_frame_equal(mixed.loc[free.index, columns], free)
    if kind == "diagnostics":
        assert mixed.loc[free.index, "mean"].isna().all()


def test_coef_selects_actual_parameter_labels_before_native_statistics():
    model = coefficient_model()
    layout = next(p for p in model.prepared.parameters.layouts.values() if p.kind == "loading")
    dimension = layout.dims[0]
    labels = model.prepared.coords[dimension][:1].tolist()
    selected = fc.coef(
        model, blocks=["pair"], var_names=[layout.kind], coords={dimension: labels}, kind="stats"
    )
    assert len(selected) == 1 and selected.index.get_level_values("parameter").tolist() == [
        "loading"
    ]


def test_coef_preserves_requested_typed_unit_order():
    result = fc.coef(
        coefficient_model(), blocks=["7", "pair"], items=["ordinal", "pair"], kind="stats"
    )
    selected_units = result.index.to_frame(index=False)[["channel", "unit"]].drop_duplicates()
    assert list(selected_units.itertuples(index=False, name=None)) == [
        ("fc", "7"),
        ("fc", "pair"),
        ("items", "ordinal"),
        ("items", "pair"),
    ]
    assert result.loc[("fc", "7"), "model_response_format"].eq("MGPPM / pick").all()


def test_coef_handles_many_parameter_axes_and_preserves_native_formatting(graph_builds):
    item_ids = [f"I{index:02d}" for index in range(70)]
    responses = pd.DataFrame(
        [
            (person, item, response)
            for person, response in (("P1", 0), ("P2", 1))
            for item in item_ids
        ],
        columns=["person_id", "item_id", "response"],
    )
    model = fc.Model(
        fc.PreparedData.from_inputs(
            fc.ItemInput(
                {"traits": {"trait": item_ids}},
                fc.ResponseTable(responses, format="item_long"),
                model=fc.GPCM(),
                categories=(0, 1, 2),
            )
        )
    )
    layouts = [
        p
        for p in model.prepared.parameters.layouts.values()
        if (p.entry_data.component == "measurement").any()
    ]
    assert len(layouts) == 2 and sum(p.fixed.size for p in layouts) == 4 * len(item_ids)
    values = {
        p.kind: np.broadcast_to(
            np.linspace(0.3, 1.4, 24).reshape(2, 12, 1), (2, 12, *p.shape)
        ).copy()
        for p in layouts
    }
    attach_stored_draws(model, layouts, values)
    before = model.idata.copy(deep=True)
    result = fc.coef(model, kind="stats", round_to="auto")
    assert len(result) == 4 * len(item_ids) and result.sd.isna().sum() == len(item_ids)
    fixed = result.loc[result.sd.isna()]
    assert fixed["mean"].eq(0).all()
    assert fixed[["hdi95_lb", "hdi95_ub"]].isna().all().all()
    for item in (item_ids[0], item_ids[-1]):
        selected = fc.coef(model, items=[item], kind="stats", round_to="auto")
        actual = result.loc[selected.index]
        pd.testing.assert_frame_equal(pd.DataFrame(actual), pd.DataFrame(selected))
        for column, formatting in selected._fmt_map.items():
            for index, value in formatting.items():
                assert result._fmt_map[column][index] == value
    xr.testing.assert_identical(model.idata, before)
    graph_builds.assert_not_called()


def test_shared_statement_statistics_are_computed_once_then_associated_with_blocks(
    monkeypatch, graph_builds
):
    import arviz_stats as azs

    data = fc.FCInput(
        {"traits": {"A": ["a", "c"], "B": ["b"]}, "blocks": {"pair": ["a", "b"], "7": ["a", "c"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {"person_id": [1, 1], "block_id": ["pair", "7"], "response": [[1, 2], [2, 1]]}
            ),
            format="block_long",
        ),
    )
    model = fc.Model(fc.PreparedData.from_inputs(data))
    layouts = [
        p
        for p in model.prepared.parameters.layouts.values()
        if (p.entry_data.component == "measurement").any()
    ]
    values = {
        layout.kind: np.broadcast_to(
            np.linspace(0.3, 1.4, 24).reshape(2, 12, 1), (2, 12, *layout.shape)
        ).copy()
        + np.arange(np.prod(layout.shape)).reshape(layout.shape) / 10
        + offset
        for offset, layout in enumerate(layouts)
    }
    attach_stored_draws(model, layouts, values)
    calls = []
    native = azs.summary

    def capture(dataset, **kwargs):
        calls.append(sum(value.isel(chain=0, draw=0).size for value in dataset.data_vars.values()))
        result = native(dataset, **kwargs)
        return result.isel({dim: slice(None, None, -1) for dim in result.dims if dim != "summary"})

    monkeypatch.setattr(azs, "summary", capture)
    assert "loading [3] ~" in model.summary()
    result = fc.coef(model, kind="stats")
    free = result.loc[result.sd.notna()]
    assert calls == [sum(len(layout.free_flat) for layout in layouts)]
    shared = free.xs("a", level="statement").xs("loading", level="parameter")
    assert len(shared) == 2
    loading = next(layout for layout in layouts if layout.kind == "loading")
    position = np.flatnonzero(loading.entry_data.statement_index.values == 0)
    from pyfcirt.analysis.output import select_posterior_draws

    selected = select_posterior_draws(
        model, ["loading"], {"block": ["7", "pair"], "statement": ["a"]}
    )
    xr.testing.assert_identical(
        selected.loading,
        model.idata["posterior"].loading.isel(loading_id=position),
    )
    native_shared = native(
        model.idata["posterior"].to_dataset()[[loading.kind]].isel({loading.dims[0]: position}),
        kind="stats",
        ci_prob=0.95,
        ci_kind="hdi",
        round_to="none",
    )
    np.testing.assert_allclose(
        shared[native_shared.columns], np.repeat(native_shared.values, 2, axis=0)
    )
    assert result.index.is_unique

    monkeypatch.setattr(azs, "summary", native)
    formatted = model.coef(kind="stats", round_to="auto")
    expected = native(selected, kind="stats", ci_prob=0.95, ci_kind="hdi", round_to="auto")
    shared_rows = result.index[
        (result.index.get_level_values("statement") == "a")
        & (result.index.get_level_values("parameter") == "loading")
    ]
    assert selected.sizes["loading_id"] == 1 and len(shared_rows) == 2
    for column, formatting in expected._fmt_map.items():
        assert [formatted._fmt_map[column][row] for row in shared_rows] == [
            formatting[expected.index[0]]
        ] * 2
    graph_builds.assert_not_called()


@pytest.mark.parametrize("count", [2, 3, 5])
@pytest.mark.parametrize(
    "names", [("a", "b", "c"), (11, 7, 23), ("S1 vs S2", "S3", "S4"), ("S1 > S2", "S3", "S4")]
)
@pytest.mark.parametrize("higher_prefers", ["first", "second"])
@pytest.mark.filterwarnings("ignore:^Statements without observed comparisons:UserWarning")
def test_comparison_coefficients_use_the_frozen_pair_dimension(count, names, higher_prefers):
    data = fc.FCInput(
        {"traits": {"A": [names[0], names[2]], "B": [names[1]]}, "blocks": {"triple": list(names)}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": [1],
                    "block_id": ["triple"],
                    "statement_1": [names[0]],
                    "statement_2": [names[1]],
                    "response": [1],
                }
            ),
            format="comparison_long",
        ),
        model=fc.TIRT(),
        response_format=None,
        scale=fc.CategoryScale(tuple(range(count)), higher_prefers=higher_prefers),
    )
    model = fc.Model(fc.PreparedData.from_inputs(data))
    design = model.prepared.design
    layout = next(p for p in model.prepared.parameters.layouts.values() if p.kind == "threshold")
    values = np.broadcast_to(
        layout.entry_data.threshold_position.values, (2, 12, *layout.shape)
    ).copy()
    attach_stored_draws(model, [layout], {"threshold": values})
    result = fc.coef(model, var_names=[layout.kind], kind="stats")
    assert result.index.names == (
        ["unit", "pair", "position", "parameter"] if count > 2 else ["unit", "pair", "parameter"]
    )
    assert result.attrs["channel"] == "fc"
    separator = " > " if higher_prefers == "first" else " < "
    labels = ("'S1 > S2'", "'S3'", "'S4'") if names[0] == "S1 > S2" else tuple(map(str, names))
    assert result.index.get_level_values("pair").drop_duplicates().tolist() == [
        separator.join((labels[0], labels[1])),
        separator.join((labels[0], labels[2])),
        separator.join(map(str, names[1:])),
    ]
    positions = design.pair_positions
    np.testing.assert_array_equal(positions, [[0, 1], [0, 2], [1, 2]])
    np.testing.assert_array_equal(
        np.column_stack((design.pair_statement_1, design.pair_statement_2)),
        design.fc_statement[0, positions],
    )
    observed = fc.response_data(model)
    assert observed.pair_label.unique().tolist() == [separator.join(labels[:2])]
    assert observed.pair.iloc[0] == names[:2]
    assert result.index.get_level_values("parameter").unique().tolist() == ["threshold"]
    assert layout.entry_data.pair_index.values.tolist() == np.repeat([0, 1, 2], count - 1).tolist()
    assert len(model.prepared.coords[layout.dims[0]]) == 3 * (count - 1)
    assert result.index.is_unique
    selected = fc.coef(
        model,
        var_names=[layout.kind],
        coords={"threshold_pair_index": [1]},
        kind="stats",
        idata=model.idata,
    )
    pd.testing.assert_frame_equal(
        selected,
        result.xs(separator.join((labels[0], labels[2])), level="pair"),
    )
    assert selected.attrs["pair"] == separator.join((labels[0], labels[2]))
    np.testing.assert_allclose(result["mean"], np.tile(np.arange(count - 1), 3))
    assert "model_response_format" not in result
    assert result.attrs["model_response_format"] == "TIRT"
    summary = fc.data_coverage(model, by="block", details=True)
    assert summary.loc["triple", "link"] == ("ordered_probit" if count > 2 else "probit")
    assert summary.loc["triple", "n_categories"] == count
    assert summary.loc["triple", "n_persons"] == 1


@pytest.mark.parametrize(
    "selection,channel,model_response_format",
    [
        ({}, None, None),
        ({"blocks": ["pair"]}, "fc", "MGPPM / rank"),
        ({"blocks": ["pair", "7"]}, "fc", None),
        ({"items": ["pair"]}, "items", "DichotomousIRT"),
        ({"items": ["pair", "ordinal"]}, "items", None),
        ({"var_names": ["item_intercept"]}, "items", "DichotomousIRT"),
        ({"var_names": ["item_intercept"], "filter_vars": "like"}, "items", "DichotomousIRT"),
    ],
)
def test_measurement_coef_context_uses_final_selection(selection, channel, model_response_format):
    model = coefficient_model()
    before = model.idata.copy(deep=True)
    result = fc.coef(model, kind="stats", **selection)
    assert result.attrs.get("channel") == channel
    assert ("channel" in result.index.names) == (channel is None)
    assert result.attrs.get("model_response_format") == model_response_format
    assert ("model_response_format" in result) == (model_response_format is None)
    assert result.index.is_unique
    assert all("::" not in label for label in result.index.get_level_values("parameter"))
    assert not any(
        label.startswith("theta") for label in result.index.get_level_values("parameter")
    )
    xr.testing.assert_identical(model.idata, before)


def test_measurement_coef_empty_context_is_not_inferred():
    result = fc.coef(coefficient_model(), var_names=[])
    assert result.empty and "parameter" in result.index.names
    assert "channel" not in result.attrs and "model_response_format" not in result.attrs


def test_measurement_coef_short_labels_preserve_native_variable_and_coord_filters():
    model = fc.Model(fc.PreparedData.from_inputs(fc.load_example("joint_fc", model="TIRT").data))
    coords = model.prepared.coords
    layout = next(
        p for p in model.prepared.parameters.layouts.values() if p.kind == "residual_variance"
    )
    values = np.broadcast_to(np.linspace(0.5, 1.5, 24).reshape(2, 12, 1), (2, 12, *layout.shape))
    attach_stored_draws(model, [layout], {"residual_variance": values})
    dimension = layout.dims[0]
    position = layout.free_flat[0]
    statement = coords[dimension][position]
    before = model.idata.copy(deep=True)
    result = fc.coef(model, var_names=[layout.kind], coords={dimension: [statement]}, kind="stats")
    short = fc.coef(
        model, var_names=["residual_variance"], coords={dimension: [statement]}, kind="stats"
    )
    pd.testing.assert_frame_equal(short, result)
    assert set(result.index.get_level_values("parameter")) == {"residual_variance"}
    np.testing.assert_allclose(result["mean"], 1.0)
    xr.testing.assert_identical(model.idata, before)


def test_measurement_coef_mixed_fc_families_keep_model_response_format_and_owner_rows():
    source = fc.FCInput(
        {"traits": {"A": ["a"], "B": ["b"]}, "blocks": {"pair": ["a", "b"], "7": ["a", "b"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": [1, 1],
                    "block_id": ["pair", "7"],
                    "response": [[1, 2], [2, 1]],
                }
            ),
            format="block_long",
        ),
        blocks={"pair": {"model": "TwoPLRank"}},
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    layouts = [
        p
        for p in model.prepared.parameters.layouts.values()
        if (p.entry_data.component == "measurement").any()
    ]
    values = {
        layout.kind: np.broadcast_to(
            np.linspace(0.3, 1.4, 24).reshape(2, 12, *([1] * len(layout.shape))),
            (2, 12, *layout.shape),
        )
        for layout in layouts
    }
    attach_stored_draws(model, layouts, values)
    loadings = [layout.kind for layout in layouts if layout.kind == "loading"]
    loading = next(p for p in layouts if p.kind == "loading")
    sets = loading.entry_data.parameter_set_index.values
    draws = model.idata["posterior"]["loading"].values.copy()
    draws[..., sets == sets.max()] += 1
    model.idata["posterior"]["loading"] = model.idata["posterior"]["loading"].copy(data=draws)
    result = fc.coef(model, var_names="loading", kind="stats")
    native = fc.coef(model, var_names=loadings, kind="stats")
    pd.testing.assert_frame_equal(result, native)
    assert result.attrs["channel"] == "fc" and "channel" not in result.index.names
    assert "model_response_format" not in result.attrs
    assert set(result.model_response_format) == {"TwoPLRank / rank", "MGPPM / rank"}
    assert result.index.is_unique
    loading_rows = result.loc[result.index.get_level_values("parameter").isin(["loading"])]
    assert loading_rows.groupby(level="unit", sort=False)["mean"].mean().nunique() == 2
    assert result.index.get_level_values("unit").unique().tolist() == ["pair", "7"]
    selected = fc.coef(model, blocks=["pair"], kind="stats")
    assert (
        "model_response_format" not in selected
        and selected.attrs["model_response_format"] == "TwoPLRank / rank"
    )


@pytest.mark.parametrize("selection", [{}, {"blocks": ["pair"]}, {"items": ["pair", "ordinal"]}])
@pytest.mark.parametrize("requested", ["loading", ["loading"], ["loading", "item_intercept"]])
def test_coef_canonical_names_select_matching_usage_entries(requested, selection):
    model = coefficient_model()
    before = model.idata.copy(deep=True)
    names = [requested] if isinstance(requested, str) else requested
    actual = fc.coef(model, var_names=requested, kind="stats", **selection)
    expected = fc.coef(model, var_names=names, kind="stats", **selection)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.index.is_unique
    assert set(actual.index.get_level_values("parameter")) <= set(names)
    xr.testing.assert_identical(model.idata, before)


@pytest.mark.parametrize(
    "unknown", ["loading_magnitude", "loading_raw", "o0::loading_magnitude", "not_a_parameter"]
)
def test_coef_canonical_matching_rejects_aliases_and_unknown_names(unknown):
    with pytest.raises(KeyError):
        fc.coef(coefficient_model(), var_names=[unknown], kind="stats")


def test_coef_exclusions_and_empty_selections_keep_native_semantics():
    model = coefficient_model()
    actual = fc.coef(model, var_names=["~loading"], kind="stats")
    names = [p.kind for p in model.prepared.parameters.layouts.values() if p.kind != "loading"]
    expected = fc.coef(model, var_names=names, kind="stats")
    pd.testing.assert_frame_equal(actual, expected)
    assert fc.coef(model, var_names=[], kind="stats").empty
    assert fc.coef(model, blocks=[], items=[], var_names=["loading"], kind="stats").empty
    assert fc.coef(model, blocks=["pair"], var_names=["category_intercept"], kind="stats").empty


@pytest.mark.parametrize("selection", ["exact", "like", "regex", "exclusion"])
def test_tirt_coef_omits_statement_effects_by_default_but_keeps_explicit_selection(
    graph_builds, selection
):
    model = fc.Model(
        fc.PreparedData.from_inputs(
            fc.FCInput(
                {"traits": {"A": ["a", "c"], "B": ["b"]}, "blocks": {"triple": ["a", "b", "c"]}},
                fc.ResponseTable(
                    pd.DataFrame(
                        {"person_id": [1], "block_id": ["triple"], "response": [[1, 2, 3]]}
                    ),
                    format="block_long",
                ),
                model=fc.TIRT(),
            )
        )
    )
    layouts = [
        p
        for p in model.prepared.parameters.layouts.values()
        if (p.entry_data.component == "measurement").any()
    ]
    values = {
        layout.kind: np.where(
            np.isnan(layout.fixed),
            np.broadcast_to(
                np.linspace(0.3, 1.4, 24).reshape(2, 12, *([1] * len(layout.shape))),
                (2, 12, *layout.shape),
            ),
            layout.fixed,
        )
        for layout in layouts
    }
    attach_stored_draws(model, layouts, values)
    before = model.idata.copy(deep=True)
    default = fc.coef(model, kind="stats")
    assert not default.index.get_level_values("parameter").isin(["statement_effect"]).any()
    pd.testing.assert_frame_equal(default, fc.coef(model, idata=model.idata, kind="stats"))
    pd.testing.assert_frame_equal(
        default, fc.coef(model, var_names=["~statement_effect"], kind="stats")
    )
    name = next(layout.kind for layout in layouts if layout.kind == "statement_effect")
    options = {
        "exact": {"var_names": [name]},
        "like": {"var_names": ["statement_effect"], "filter_vars": "like"},
        "regex": {"var_names": [r"^statement_effect$"], "filter_vars": "regex"},
        "exclusion": {"var_names": ["~loading"]},
    }[selection]
    selected = fc.coef(model, kind="stats", **options)
    effects = selected.loc[selected.index.get_level_values("parameter").isin(["statement_effect"])]
    assert len(effects) == 3
    np.testing.assert_allclose(effects["mean"], 0.85)
    xr.testing.assert_identical(model.idata, before)
    graph_builds.assert_not_called()


@pytest.mark.parametrize(
    "filter_vars,queries",
    [
        ("like", ["loading"]),
        ("like", ["~loading"]),
        ("regex", [r"^(loading|item_intercept)$"]),
        ("regex", [r"^loading$"]),
    ],
)
def test_coef_pattern_filtering_matches_native_canonical_names(filter_vars, queries):
    from arviz_base import extract

    model = coefficient_model()
    names = [p.kind for p in model.prepared.parameters.layouts.values()]
    selected = extract(
        xr.Dataset({name: 0 for name in names}),
        var_names=queries,
        filter_vars=filter_vars,
        sample_dims=[],
        combined=False,
        keep_dataset=True,
    )
    actual = fc.coef(model, var_names=queries, filter_vars=filter_vars, kind="stats")
    expected = fc.coef(model, var_names=list(selected.data_vars), kind="stats")
    pd.testing.assert_frame_equal(actual, expected)
