"""Native summary options and sample selection before statistics."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pyfcirt as fc
from tests.factories.samples import coefficient_model


@pytest.mark.parametrize("kind", ["stats", "stats_median"])
@pytest.mark.parametrize("round_to", ["none", 2, "auto"])
def test_coef_intervals_and_explicit_rounding_follow_native_arviz(kind, round_to):
    import arviz_stats as azs
    from arviz_base import rcParams

    model = coefficient_model()
    name = "item_intercept"
    values = np.linspace(-0.41, 1.17, 24).reshape(2, 12, 1) ** 3
    model.idata["posterior"][name] = model.idata["posterior"][name].copy(data=values)
    before = dict(rcParams)
    native = azs.summary(
        model.idata["posterior"].to_dataset()[[name]],
        kind=kind,
        ci_prob=0.95,
        ci_kind="hdi",
        round_to=round_to,
    )
    result = fc.coef(model, items=["pair"], var_names=[name], kind=kind, round_to=round_to)
    pd.testing.assert_frame_equal(
        pd.DataFrame(result[native.columns]).reset_index(drop=True),
        pd.DataFrame(native).reset_index(drop=True),
    )
    assert ("eti95_lb" if kind == "stats_median" else "hdi95_lb") in result
    if round_to == "auto":
        for column, formatting in native._fmt_map.items():
            assert result._fmt_map[column][result.index[0]] == formatting[native.index[0]]
    assert dict(rcParams) == before


@pytest.mark.parametrize(
    "chain,draw", [("right", [19, 4, 2, 29]), (["right", "left"], 7), (["left"], [3, 81, 4, 10, 0])]
)
def test_coef_selects_original_sample_labels_before_native_statistics(monkeypatch, chain, draw):
    import arviz_stats as azs

    model = coefficient_model()
    posterior = model.idata.posterior.to_dataset().assign_coords(
        chain=["left", "right"], draw=[29, 4, 10, 7, 3, 81, 12, 2, 8, 1, 0, 19]
    )
    posterior["item_intercept"] = posterior.item_intercept.copy(
        data=np.linspace(-0.4, 1.2, 24).reshape(2, 12, 1) ** 3
    )
    model.idata["posterior"] = posterior
    selected = posterior[["item_intercept"]].sel(
        chain=np.atleast_1d(chain), draw=np.atleast_1d(draw)
    )
    native = azs.summary
    expected = native(selected, kind="stats", ci_prob=0.95, ci_kind="hdi", round_to="none")

    def check_labels(data, **kwargs):
        for axis in ("chain", "draw"):
            xr.testing.assert_equal(data[axis], selected[axis])
        return native(data, **kwargs)

    monkeypatch.setattr(azs, "summary", check_labels)
    result = model.coef(
        var_names=["item_intercept"], coords={"chain": chain, "draw": draw}, kind="stats"
    )
    assert result.columns.tolist() == expected.columns.tolist()
    np.testing.assert_allclose(result, expected)


def test_coef_requires_nonempty_unique_sample_labels():
    model = coefficient_model()
    for coords in ({"draw": []}, {"chain": ["b", "b"]}):
        with pytest.raises(ValueError, match="at least one|unique"):
            model.coef(coords=coords)
