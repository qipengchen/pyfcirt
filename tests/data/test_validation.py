"""Final parameter axes, mathematical support and fixed values."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

import pyfcirt as fc
from pyfcirt.data.validation import validate_parameters
from tests.factories.inputs import fixed_tirt_design, graded_input, mixed_inputs, pair_input


@pytest.mark.parametrize("operation", ["scoring", "simulation", "information"])
def test_explicit_point_conflicting_identities_fail_at_the_data_boundary(reference, operation):
    model, point = reference
    before = model.idata.copy(deep=True)
    supplied = model.prepared.annotate_coordinates(point)
    statement = supplied.loading_statement_index.values.copy()
    statement[0] += 1
    supplied = supplied.assign_coords(loading_statement_index=("loading_id", statement))
    with pytest.raises(ValueError, match="loading_statement_index: coordinate conflicts"):
        if operation == "scoring":
            responses = {
                name: data.responses
                for name, data in zip(("fc", "items"), mixed_inputs(), strict=True)
            }
            fc.score_model(model, responses, parameters=supplied.drop_dims("person"))
        elif operation == "simulation":
            fc.simulate(model, source="fixed", parameters=supplied, random_seed=37)
        else:
            fc.information(model, parameters=supplied, store=False)
    xr.testing.assert_identical(model.idata, before)


def test_reordered_point_identities_align_by_primary_labels_before_validation(reference):
    model, point = reference
    supplied = model.prepared.annotate_coordinates(point[["loading"]]).isel(
        loading_id=slice(None, None, -1)
    )
    checked = validate_parameters(model.prepared, supplied)
    xr.testing.assert_identical(checked, point[["loading"]])


def test_scoring_rejects_unknown_primary_point_labels_before_rebinding(reference):
    model, point = reference
    supplied = point.drop_dims("person").assign_coords(loading_id=np.arange(100, 111))
    responses = {
        name: data.responses for name, data in zip(("fc", "items"), mixed_inputs(), strict=True)
    }
    with pytest.raises(ValueError, match="labels must match the frozen design"):
        fc.score_model(model, responses, parameters=supplied)


@pytest.mark.parametrize(
    "problem",
    [
        "dims",
        "missing_coords",
        "duplicate_coords",
        "short_coords",
        "float_coords",
        "nonreal",
        "asymmetric",
    ],
)
def test_final_parameter_arrays_require_exact_labelled_domains(reference, problem):
    model, point = reference
    name = "covariance" if problem == "asymmetric" else "loading"
    value = point[name].copy(deep=True)
    if problem == "dims":
        value = value.rename(loading_id="wrong")
    elif problem == "missing_coords":
        value = value.drop_vars("loading_id")
    elif problem == "duplicate_coords":
        value = value.assign_coords(loading_id=["a"] * 11)
    elif problem == "short_coords":
        value = value.isel(loading_id=slice(1, None))
    elif problem == "float_coords":
        value = value.assign_coords(loading_id=value.loading_id.astype(float))
    elif problem == "nonreal":
        value = value.astype(complex)
    else:
        value.values[0, 1] = 0.1
    with pytest.raises(ValueError):
        validate_parameters(model.prepared, value.to_dataset(name=name))


def test_final_parameter_axes_can_be_reordered_and_transposed(reference):
    model, point = reference
    value = (
        point[["covariance"]].isel(trait=[1, 0], trait_aux=[1, 0]).transpose("trait_aux", "trait")
    )
    checked = validate_parameters(model.prepared, value)
    xr.testing.assert_identical(checked[["covariance"]], point[["covariance"]])
    with pytest.raises(TypeError):
        fc.PreparedData.from_inputs(mixed_inputs(), population={})


@pytest.mark.parametrize(
    "source",
    [
        replace(graded_input("equal"), model=fc.TwoPLRank()),
        replace(graded_input("equal"), model=fc.GGUMRank()),
        replace(graded_input("equal"), model=fc.TIRTRank()),
        replace(graded_input("equal"), model=fc.TIRT(link="beta_logit")),
        replace(graded_input(0.4, beta=True), model=fc.GTUM()),
        replace(
            pair_input(),
            design=fixed_tirt_design(),
            model=fc.MGPPM(),
            responses=fc.ResponseTable(
                pd.DataFrame({"person_id": ["p"], "block_id": ["b"], "response": [[1, 2]]}),
                format="block_long",
            ),
        ),
    ],
)
def test_model_support_is_checked_even_without_graph_construction(source):
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(source)


@pytest.mark.parametrize(
    "source,key,values",
    [
        (
            replace(graded_input("equal"), model=fc.TIRT(loading_anchors={"a": 1.0, "b": 1.2})),
            "thresholds",
            [[0.2, 0.1]],
        ),
        (
            replace(
                graded_input(0.4, beta=True),
                design="[traits]\nA~ a\nB~ b\n[blocks]\ngraded ~ a b\nside +~ a\nside -~ b",
            ),
            "response_precision",
            0.0,
        ),
        (
            replace(
                pair_input(),
                design="[traits]\nA~ a c\nB~ b\n[blocks]\npair ~ a b c",
                model=fc.TIRT(),
                responses=fc.ResponseTable(
                    pd.DataFrame(
                        {"person_id": ["p"], "block_id": ["pair"], "response": [[1, 2, 3]]}
                    ),
                    format="block_long",
                ),
            ),
            "residual_variance",
            [0.5, -0.1, 0.5],
        ),
        (
            replace(
                mixed_inputs()[1],
                items={},
                design={"traits": {"A": ["pair"]}},
                model=fc.DichotomousIRT(kind="4PL"),
                responses=replace(
                    mixed_inputs()[1].responses, frame=mixed_inputs()[1].responses.frame.iloc[:2]
                ),
            ),
            "lower_asymptote",
            [-0.1],
        ),
        (
            replace(
                mixed_inputs()[1],
                items={},
                design={"traits": {"A": ["pair"]}},
                model=fc.DichotomousIRT(kind="4PL"),
                responses=replace(
                    mixed_inputs()[1].responses, frame=mixed_inputs()[1].responses.frame.iloc[:2]
                ),
            ),
            "upper_asymptote",
            [1.1],
        ),
    ],
)
def test_fixed_parameter_mathematical_domains_are_enforced(source, key, values):
    prepared = fc.PreparedData.from_inputs(source)
    kind = "threshold" if key == "thresholds" else key
    layout = prepared.parameters.layouts[kind]
    dims = layout.dims
    value = xr.DataArray(
        np.asarray(values).reshape(layout.shape),
        dims=dims,
        coords={dim: prepared.coords[dim] for dim in dims},
    )
    with pytest.raises(ValueError):
        validate_parameters(prepared, value.to_dataset(name=layout.kind))


def test_final_loading_values_retain_a_user_prior_that_relaxes_orientation():
    source = fc.load_example(
        "single_binary",
        model=fc.DichotomousIRT(priors={"loading_magnitude": pm.Normal.dist()}),
        n_persons=1,
    ).data
    with pytest.warns(UserWarning, match="relaxes the default orientation"):
        prepared = fc.PreparedData.from_inputs(source)
    layout = prepared.parameters.layouts["loading"]
    values = np.where(np.isnan(layout.fixed), -0.7, layout.fixed)
    point = xr.DataArray(
        values, dims=layout.dims, coords={dim: prepared.coords[dim] for dim in layout.dims}
    ).to_dataset(name=layout.kind)
    xr.testing.assert_equal(validate_parameters(prepared, point)[[layout.kind]], point)


def test_unfolding_orientation_and_zero_baseline_are_enforced_with_free_steps():
    source = fc.load_example("single_unfolding", model="GGUM").data
    prepared = fc.PreparedData.from_inputs(source)
    location = prepared.parameters.layouts["location"]
    threshold = prepared.parameters.layouts["category_threshold"]
    first_category_entries = np.flatnonzero(threshold.entry_data.item_index.values == 0)
    valid_thresholds = np.where(np.isnan(threshold.fixed), 0.2, threshold.fixed)
    for layout, values in (
        (location, [[-1.0], [-1.0], [1.0], [-1.0], [1.0]]),
        (location, [[1.0], [1.0], [1.0], [-1.0], [1.0]]),
        (threshold, [0.1, 0.3, 0.5]),
        (threshold, [0.0, float("nan"), -0.4]),
    ):
        dims = layout.dims
        actual = np.asarray(values).reshape(-1)
        if layout.kind == "category_threshold":
            actual = valid_thresholds.copy()
            actual[first_category_entries] = values
        value = xr.DataArray(
            actual.reshape(layout.shape),
            dims=dims,
            coords={dim: prepared.coords[dim] for dim in dims},
        )
        with pytest.raises(ValueError):
            validate_parameters(prepared, value.to_dataset(name=layout.kind))
    for values in ([0.0, 0.3, 0.5], [0.0, -0.2, -0.4], [0.0, 0.3, -0.4]):
        actual = valid_thresholds.copy()
        actual[first_category_entries] = values
        point = xr.DataArray(
            actual,
            dims=threshold.dims,
            coords={dim: prepared.coords[dim] for dim in threshold.dims},
        ).to_dataset(name=threshold.kind)
        xr.testing.assert_identical(validate_parameters(prepared, point)[[threshold.kind]], point)


@pytest.mark.parametrize("lower,upper", [(0.5, 0.5), (0.7, 0.2), (0.1, 0.9), (0.0, 1.0)])
def test_fixed_asymptotes_must_form_an_ordered_probability_interval(lower, upper):
    source = fc.load_example("single_binary", model=fc.DichotomousIRT(kind="4PL")).data
    prepared = fc.PreparedData.from_inputs(source)
    layouts = prepared.parameters.layouts
    values = {}
    for key, value in (("lower_asymptote", lower), ("upper_asymptote", upper)):
        layout = layouts[key]
        dims = layout.dims
        values[layout.kind] = xr.DataArray(
            np.full(layout.shape, value),
            dims=dims,
            coords={dim: prepared.coords[dim] for dim in dims},
        )
    point = xr.Dataset(values)
    if lower >= upper:
        with pytest.raises(ValueError, match="below upper"):
            validate_parameters(prepared, point)
    else:
        xr.testing.assert_equal(validate_parameters(prepared, point)[list(point)], point)
    # A genuinely partial point has no linked endpoint to check, but a fixed
    # calibration value is available to the same check as an explicitly supplied endpoint.
    for name in point:
        partial = point[[name]]
        xr.testing.assert_equal(validate_parameters(prepared, partial)[[name]], partial)
        fixed = point.drop_vars(name)
        if lower >= upper:
            with pytest.raises(ValueError, match="below upper"):
                validate_parameters(prepared, partial, fixed_parameters=fixed)
        else:
            merged = validate_parameters(prepared, partial, fixed_parameters=fixed)
            xr.testing.assert_equal(merged[list(point)], point)


@pytest.mark.parametrize(
    "side,relaxed", [(0, False), (1, False), (-1, False), (1, True), (-1, True)]
)
def test_unfolding_location_support_preserves_active_and_inactive_sides(side, relaxed):
    from contextlib import nullcontext

    from pyfcirt.models.specification import IdentificationWarning

    source = fc.load_example("single_unfolding", model="GGUM").data
    role = "location_positive" if side > 0 else "location_negative" if side < 0 else "location_free"
    source = replace(source, design=source.design.assign(location_side=side))
    if relaxed:
        source = replace(source, model=fc.GGUM(priors={role: pm.Normal.dist()}))
    expected_warning = (
        pytest.warns(IdentificationWarning, match="orientation")
        if side == 0 or relaxed
        else nullcontext()
    )
    with expected_warning:
        prepared = fc.PreparedData.from_inputs(source)
    (location,) = prepared.parameters.blocks_by_kind["location"]
    assert role in location.priors
    entries = prepared.parameters.layouts["location"].entry_data
    assert bool(entries.orientation.any()) is (side != 0)
    assert bool(entries.strict_positive.all()) is (side > 0 and not relaxed)
    assert bool(entries.strict_negative.all()) is (side < 0 and not relaxed)
