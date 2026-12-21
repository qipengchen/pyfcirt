"""Posterior selection and lossless coordinate export to R."""

import pytest
import xarray as xr

from tests.factories.inputs import mixed_model
from tests.factories.samples import coefficient_model


@pytest.mark.parametrize("literal", [False, True])
def test_r_posterior_label_export_roundtrips_large_integers_and_literal_strings(literal):
    from types import SimpleNamespace

    from pyfcirt.analysis.output import draw_labels, select_posterior_draws

    boundary = 2**53
    draws = [boundary - 1, boundary, boundary + 1]
    tagged = ["integer:9007199254740992", "integer:9007199254740993"]
    people = tagged if literal else draws[1:]
    samples = xr.Dataset(
        {"theta": (("chain", "draw", "person"), [[[1, 2], [3, 4], [5, 6]]])},
        coords={"chain": [0], "draw": draws, "person": people},
    )
    model = SimpleNamespace(
        prepared=mixed_model().prepared, idata=xr.DataTree.from_dict({"posterior": samples})
    )
    assert draw_labels(samples.draw).tolist() == [boundary - 1, *tagged]
    assert draw_labels(samples.person).tolist() == tagged
    assert draw_labels(samples.person, format_names=True) == (
        [f'"{label}"' for label in tagged] if literal else list(map(str, people))
    )
    selected = select_posterior_draws(
        model, ["theta"], {"draw": tagged[::-1], "person": tagged[1:]}
    )
    xr.testing.assert_identical(selected, samples.isel(draw=[2, 1], person=[1]))
    for coords in ({"draw": [boundary, tagged[0]]}, {"person": [tagged[1], tagged[1]]}):
        with pytest.raises(ValueError, match="unique coordinate labels"):
            select_posterior_draws(model, ["theta"], coords)


def test_posterior_draw_selection_skips_parameter_without_unit_membership():
    from pyfcirt.analysis.output import select_posterior_draws

    model = coefficient_model()
    entry = model.idata["posterior"].item_intercept_id.values[0]
    with pytest.raises(ValueError, match="No posterior entries match"):
        select_posterior_draws(
            model, ["item_intercept"], {"block": ["pair"], "item_intercept_id": [entry]}
        )
