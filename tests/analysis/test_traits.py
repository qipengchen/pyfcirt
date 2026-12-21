"""Independent trait moment transformations and draw-level summaries."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pyfcirt as fc
from tests.factories.regressions import population_model
from tests.factories.samples import attach_stored_draws


def _reference_trait_draws(values, *, grouped, regression, by_group, x=None, groups=None):
    """Independent NumPy law of total covariance, with equal weights per current person."""
    groups = (
        np.array([0, 0, 0, 1, 1] if grouped else [0] * 5) if groups is None else np.array(groups)
    )
    x = (
        np.array([-5, 0, 5, 25, 35] if grouped else [-17, -12, -7, 13, 23])
        if x is None
        else np.array(x)
    )
    selections = (
        [np.flatnonzero(groups == group) for group in range(2)]
        if by_group
        else [np.arange(len(groups))]
    )
    output = {"trait_mean": [], "trait_sd": [], "trait_correlation": []}
    for selection in selections:
        means, sds, correlations = [], [], []
        for chain in range(2):
            for draw in range(12):
                person_means, person_covariances = [], []
                for person in selection:
                    group = groups[person]
                    mean = values["population_mean"][chain, draw, group].copy()
                    if regression:
                        slopes = (
                            values["B"][chain, draw, group, 0]
                            if grouped
                            else values["B"][chain, draw, 0]
                        )
                        mean += x[person] * slopes
                    person_means.append(mean)
                    cov = values["covariance"][chain, draw]
                    person_covariances.append(cov[group] if grouped else cov)
                marginal = np.mean(person_means, axis=0)
                total = sum(
                    cov + np.outer(mean - marginal, mean - marginal)
                    for mean, cov in zip(person_means, person_covariances, strict=True)
                ) / len(selection)
                sd = np.sqrt(np.diag(total))
                means.append(marginal)
                sds.append(sd)
                correlations.append(total / np.outer(sd, sd))
        for name, value in zip(output, [means, sds, correlations], strict=True):
            output[name].append(np.array(value).reshape(2, 12, *np.shape(value)[1:]))
    axes = {
        "trait_mean": ("trait",),
        "trait_sd": ("trait",),
        "trait_correlation": ("trait", "trait_aux"),
    }
    coordinates = {
        "chain": ["left", "right"],
        "draw": np.arange(12),
        "trait": ["A", "B"],
        "trait_aux": ["A", "B"],
    }
    if by_group:
        coordinates["population_group"] = ["ref", "other"]
    return xr.Dataset(
        {
            name: (
                ("chain", "draw", *(("population_group",) if by_group else ()), *axes[name]),
                np.stack(value, axis=2) if by_group else value[0],
            )
            for name, value in output.items()
        },
        coords=coordinates,
    )


@pytest.mark.parametrize("regression", [False, True])
@pytest.mark.parametrize("by_group", [False, True])
def test_trait_summary_transforms_each_draw_before_native_statistics(
    regression, by_group, monkeypatch, graph_builds
):
    import arviz_stats as azs

    model, values = population_model(regression=regression)
    before = model.idata.copy(deep=True)
    monkeypatch.setattr(
        fc, "parameter_point", lambda *a, **k: pytest.fail("summary used point means")
    )
    from pyfcirt.analysis import inputs

    monkeypatch.setattr(inputs, "read_parameter_point", lambda *a, **k: pytest.fail("point means"))
    draws = _reference_trait_draws(values, grouped=True, regression=regression, by_group=by_group)
    expected = azs.summary(
        draws, fmt="xarray", kind="stats", ci_prob=0.95, ci_kind="hdi", round_to="none"
    )
    for trait in ["A", "B"]:
        expected.trait_correlation.loc[dict(trait=trait, trait_aux=trait)] = np.nan
        expected.trait_correlation.loc[dict(trait=trait, trait_aux=trait, summary="mean")] = 1
    if by_group:
        expected.trait_mean.loc[dict(population_group="ref")] = np.nan
        expected.trait_mean.loc[dict(population_group="ref", summary="mean")] = 0
        if not regression:
            expected.trait_sd.loc[dict(population_group="ref")] = np.nan
            expected.trait_sd.loc[dict(population_group="ref", summary="mean")] = 1
    native_summary = azs.summary
    calls = []

    def capture(samples, **options):
        calls.append(set(samples.data_vars))
        return native_summary(samples, **options)

    monkeypatch.setattr(azs, "summary", capture)
    actual = fc.trait_summary(model, by_group=by_group, kind="stats")
    assert calls == [{"trait_mean", "trait_sd", "trait_correlation"}]
    expected = xr.Dataset(
        {name: expected[name].transpose(*value.dims) for name, value in actual.data_vars.items()}
    )
    xr.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
    xr.testing.assert_identical(actual, fc.trait_summary(model, by_group=by_group, kind="stats"))
    assert actual.attrs == {
        "target": "marginal_population",
        "reference_distribution": "current_persons",
    }
    xr.testing.assert_identical(model.idata, before)
    graph_builds.assert_not_called()


def test_trait_summary_native_filters_median_intervals_and_no_group_equivalence(monkeypatch):
    import arviz_stats as azs
    import jax

    model, values = population_model(grouped=False)
    compiled_shapes = []
    jit = jax.jit

    def compile(function):
        compiled = jit(function)

        def evaluate(*values):
            result = compiled(*values)
            compiled_shapes.append(tuple(value.shape for value in result))
            return result

        return evaluate

    monkeypatch.setattr(jax, "jit", compile)
    options = dict(
        kind="stats_median", ci_prob=0.8, var_names=["trait_sd"], coords={"trait": ["B"]}
    )
    result = fc.trait_summary(model, **options)
    draws = _reference_trait_draws(values, grouped=False, regression=True, by_group=False)
    expected = azs.summary(
        draws[["trait_sd"]].sel(trait=["B"]),
        fmt="xarray",
        kind="stats_median",
        ci_prob=0.8,
        ci_kind="hdi",
        round_to="none",
    )
    expected = expected.transpose("trait", "summary")
    xr.testing.assert_allclose(result, expected)
    assert result.summary.values.tolist() == ["median", "mad", "eti80_lb", "eti80_ub"]
    xr.testing.assert_identical(result, fc.trait_summary(model, by_group=True, **options))
    assert compiled_shapes and all(shapes == ((12, 1),) for shapes in compiled_shapes)


@pytest.mark.parametrize("by_group", [False, True])
@pytest.mark.parametrize(
    "options, names, coords",
    [
        (dict(var_names=[]), [], {}),
        (dict(filter_vars="like", var_names=["mean"]), ["trait_mean"], {}),
        (
            dict(filter_vars="regex", var_names=["mean|sd"]),
            ["trait_mean", "trait_sd"],
            {"trait": ["B", "A"]},
        ),
        (
            dict(var_names=["trait_correlation"]),
            ["trait_correlation"],
            {"trait": "B", "trait_aux": "A"},
        ),
        (dict(var_names=["~trait_correlation"]), ["trait_mean", "trait_sd"], {"trait": []}),
    ],
)
def test_trait_summary_selects_output_entries_before_retaining_draws(
    by_group, options, names, coords
):
    model, _ = population_model()
    complete = fc.trait_summary(model, by_group=by_group, kind="stats")
    expected = xr.Dataset({name: complete[name] for name in names}, attrs=complete.attrs)
    expected = expected.sel(coords).reset_coords(drop=True)
    actual = fc.trait_summary(model, by_group=by_group, kind="stats", coords=coords, **options)
    xr.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("integer_labels", [False, True])
@pytest.mark.parametrize("scalar_chain", [False, True])
def test_trait_summary_preserves_draw_selection_before_native_statistics(
    integer_labels, scalar_chain
):
    import arviz_stats as azs

    model, values = population_model()
    draws = _reference_trait_draws(values, grouped=True, regression=True, by_group=True)
    labels = {
        "chain": [1, 0] if integer_labels else ["left", "right"],
        "draw": [29, 4, 10, 7, 3, 81, 12, 2, 8, 1, 0, 19],
    }
    model.idata["posterior"] = model.idata["posterior"].to_dataset().assign_coords(labels)
    draws = draws.assign_coords(labels)
    selected = {"chain": [labels["chain"][1]], "draw": [19, 4, 2, 3, 0, 29]}
    expected = azs.summary(
        draws[["trait_mean"]].sel(population_group=["other"], trait=["B"], **selected),
        fmt="xarray",
        kind="stats",
        ci_prob=0.95,
        ci_kind="hdi",
        round_to="none",
    ).transpose("population_group", "trait", "summary")
    actual = fc.trait_summary(
        model,
        by_group=True,
        kind="stats",
        var_names=["trait_mean"],
        coords={
            "population_group": ["other"],
            "trait": ["B"],
            **selected,
            "chain": selected["chain"][0] if scalar_chain else selected["chain"],
        },
    )
    xr.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("axis,index", [("chain", 1), ("draw", 3)])
@pytest.mark.parametrize("container", ["numpy", "coordinate"])
def test_trait_summary_accepts_zero_dimensional_sample_labels(axis, index, container):
    import arviz_stats as azs

    model, values = population_model()
    before = model.idata.copy(deep=True)
    posterior = model.idata["posterior"].to_dataset()
    label = posterior[axis].isel({axis: index})
    if container == "numpy":
        label = label.values
    draws = _reference_trait_draws(values, grouped=True, regression=True, by_group=True)
    expected = azs.summary(
        draws[["trait_mean"]].sel(
            population_group=["other"], trait=["B"], **{axis: [label.item()]}
        ),
        fmt="xarray",
        kind="stats",
        ci_prob=0.95,
        ci_kind="hdi",
        round_to="none",
    ).transpose("population_group", "trait", "summary")
    actual = fc.trait_summary(
        model,
        by_group=True,
        kind="stats",
        var_names=["trait_mean"],
        coords={"population_group": ["other"], "trait": ["B"], axis: label},
    )
    xr.testing.assert_allclose(actual, expected)
    xr.testing.assert_identical(model.idata, before)


@pytest.mark.parametrize(
    "coords,error",
    [
        ({"chain": [1]}, KeyError),
        ({"draw": [99]}, KeyError),
        ({"chain": np.array("missing")}, KeyError),
        ({"draw": xr.DataArray(99)}, KeyError),
        ({"chain": []}, ValueError),
        ({"draw": []}, ValueError),
    ],
)
def test_trait_summary_rejects_unknown_or_empty_sample_labels(coords, error):
    model, _ = population_model()
    with pytest.raises(error):
        fc.trait_summary(model, kind="stats", coords=coords)


@pytest.mark.parametrize("axis", ["chain", "draw"])
def test_trait_summary_rejects_repeating_a_sample_label(axis):
    model, _ = population_model()
    label = model.idata["posterior"][axis].values[0]
    with pytest.raises(ValueError, match="unique chain and draw labels"):
        fc.trait_summary(model, kind="stats", coords={axis: [label, label]})


def test_trait_summary_no_regression_baseline_and_one_trait_fixed_diagonal():
    model, _ = population_model(regression=False, grouped=False)
    result = fc.trait_summary(model, kind="stats")
    np.testing.assert_array_equal(result.trait_mean.sel(summary="mean"), [0, 0])
    np.testing.assert_array_equal(result.trait_sd.sel(summary="mean"), [1, 1])
    assert result.trait_mean.sel(summary="sd").isnull().all()
    assert result.trait_sd.sel(summary="sd").isnull().all()
    unfitted = fc.Model(model.prepared)
    fixed_only = unfitted.trait_summary(kind="stats", var_names=["trait_mean", "trait_sd"])
    xr.testing.assert_identical(fixed_only, result[["trait_mean", "trait_sd"]])
    diagonal = unfitted.trait_summary(
        kind="stats", var_names="trait_correlation", coords={"trait": "A", "trait_aux": "A"}
    )
    assert diagonal.trait_correlation.sel(summary="mean").item() == 1
    assert diagonal.trait_correlation.drop_sel(summary="mean").isnull().all()
    with pytest.raises(ValueError, match="final.*covariance"):
        unfitted.trait_summary(kind="stats")
    data = fc.ItemInput(
        {"traits": {"T": ["a"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": [1], "item_id": ["a"], "response": [1]}), format="item_long"
        ),
    )
    fixed_model = fc.Model(fc.PreparedData.from_inputs(data))
    fixed = fc.trait_summary(fixed_model, kind="all")
    assert fixed.trait_correlation.shape == (1, 1, len(fixed.summary))
    assert fixed.trait_correlation.sel(summary="mean").item() == 1
    assert fixed.trait_correlation.drop_sel(summary="mean").isnull().all()
    with pytest.raises(ValueError, match="labelled posterior"):
        fc.trait_summary(fixed_model, coords={"chain": ["right"]})
    # Exercise label selection with axes alone, deliberately bypassing sample validation.
    fixed_model.idata["posterior"] = xr.Dataset(
        coords={"chain": ["left", "right"], "draw": np.arange(12)}
    )
    fixed_model.idata.attrs["inference_method"] = "mcmc"
    posterior = fixed_model.idata["posterior"].to_dataset()
    for coords in (
        {"chain": "right", "draw": 3},
        {"chain": np.array("right"), "draw": np.array(3)},
        {"chain": posterior.chain.isel(chain=1), "draw": posterior.draw.isel(draw=3)},
    ):
        selected = fc.trait_summary(fixed_model, kind="all", coords=coords)
        xr.testing.assert_identical(selected, fixed)
    with pytest.raises(KeyError):
        fc.trait_summary(fixed_model, coords={"chain": ["missing"]})


@pytest.mark.parametrize("inference_method", ["advi", "map", "laplace"])
def test_trait_summary_rejects_non_mcmc_and_missing_final_nodes(inference_method):
    model, _ = population_model()
    model.idata.attrs["inference_method"] = inference_method
    with pytest.raises(NotImplementedError, match="MCMC"):
        fc.trait_summary(model)
    model.idata.attrs["inference_method"] = "mcmc"
    means = model.trait_summary(var_names="trait_mean")
    full = model.idata["posterior"].to_dataset()
    model.idata["posterior"] = full.drop_vars("covariance")
    xr.testing.assert_identical(model.trait_summary(var_names="trait_mean"), means)
    model.idata["posterior"] = full.drop_vars("regression_coefficient")
    with pytest.raises(ValueError, match="final.*regression_coefficient"):
        fc.trait_summary(model)


def test_fixed_scoring_traits_use_current_people_and_frozen_training_center(graph_builds):
    reference, values = population_model()
    entries = {}
    for layout in reference.prepared.parameters.layouts.values():
        if not layout.fixed_for_scoring:
            continue
        name = layout.kind
        if name in reference.idata["posterior"]:
            value = reference.idata["posterior"][name].isel(chain=0, draw=0, drop=True)
        else:
            initial = 1.0 if name in {"loading", "upper_asymptote"} else 0.0
            value = xr.DataArray(
                np.where(np.isnan(layout.fixed), initial, layout.fixed),
                dims=layout.dims,
                coords={dim: reference.prepared.coords[dim] for dim in layout.dims},
            )
        entries[name] = value
    point = xr.Dataset(entries)
    people = pd.DataFrame(
        {"person_id": ["new0", "new1"], "group": ["other", "other"], "x": [50.0, 60.0]}
    )
    responses = fc.ResponseTable(
        pd.DataFrame({"person_id": people.person_id, "item_id": ["a", "a"], "response": [0, 1]}),
        format="item_long",
    )
    scored = fc.score_model(reference, responses, parameters=point, person_data=people)
    np.testing.assert_allclose(
        scored.prepared.parameters.regressions[0].design.X.values[:, 0], [35, 45]
    )
    result = fc.trait_summary(scored, kind="all")
    slope = values["B"][0, 0, 1, 0]
    mean = values["population_mean"][0, 0, 1] + 40 * slope
    total = values["covariance"][0, 0, 1] + 25 * np.outer(slope, slope)
    sd = np.sqrt(np.diag(total))
    np.testing.assert_allclose(result.trait_mean.sel(summary="mean"), mean)
    np.testing.assert_allclose(result.trait_sd.sel(summary="mean"), sd)
    np.testing.assert_allclose(
        result.trait_correlation.sel(summary="mean"), total / np.outer(sd, sd)
    )
    for value in result.data_vars.values():
        assert value.drop_sel(summary="mean").isnull().all()
    with pytest.raises(ValueError, match="ref.*no people"):
        fc.trait_summary(scored, by_group=True)
    regression = fc.coef(scored, component="regression", kind="stats")
    assert regression["mean"].notna().all()
    assert regression[["sd", "hdi95_lb", "hdi95_ub"]].isna().all().all()
    graph_builds.assert_not_called()


@pytest.mark.parametrize(
    "options",
    [
        dict(by_group=1),
        dict(fmt="wide"),
        dict(group="prior"),
        dict(sample_dims=["draw"]),
        dict(ci_prob=1),
    ],
)
def test_trait_summary_rejects_incompatible_native_modes(options):
    model, _ = population_model()
    with pytest.raises((TypeError, ValueError)):
        fc.trait_summary(model, **options)


@pytest.mark.parametrize("last", [0.1, np.nextafter(0.1, 1.0)])
def test_trait_sd_cancels_only_exactly_constant_noninteger_weights(last):
    people = pd.DataFrame(
        {
            "person_id": range(5),
            "group": ["ref"] * 2 + ["other"] * 3,
            "x": [-1.0, 1.0, 0.1, 0.1, last],
        }
    )
    data = fc.ItemInput(
        {"traits": {"A": ["a"]}},
        fc.ResponseTable(people[["person_id"]].assign(item_id="a", response=1), format="item_long"),
    )
    population = fc.PopulationSpec(
        group="group", reference_group="ref", theta_residual_scale="unit"
    )
    model = fc.Model(fc.PreparedData.from_inputs(data, person_data=people, population=population))
    model.add_regressions(
        {"theta": fc.Regression("x", people, id="person_id", center_predictors=False)}
    )
    options = dict(
        by_group=True, var_names=["trait_sd"], coords={"population_group": ["other"]}, kind="stats"
    )
    if last != 0.1:
        attach_stored_draws(
            model,
            model.prepared.parameters.layouts.values(),
            {"population_mean": np.zeros((2, 12, 2, 1))},
        )
        with pytest.raises(ValueError, match="final posterior node: regression_coefficient"):
            model.trait_summary(**options)
        return
    sd = model.trait_summary(**options).trait_sd
    assert sd.sel(summary="mean").item() == 1
    assert sd.drop_sel(summary="mean").isnull().all()
