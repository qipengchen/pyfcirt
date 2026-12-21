"""Text descriptions of model declarations, priors and fixed values."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pyfcirt as fc
from tests.factories.inputs import mixed_inputs, mixed_model
from tests.factories.regressions import item_regression_draws, population_model, tirt_dif_model
from tests.factories.samples import workflow_point


def test_summary_explains_actual_regression_transforms_and_parameterizations(graph_builds):
    import pandas as pd

    model = fc.Model(fc.PreparedData.from_inputs(mixed_inputs()))
    model.add_regressions(
        {
            "theta": fc.Regression(
                "age",
                pd.DataFrame({"person": [1, 2], "age": [20, 40]}),
                id="person",
                coefficient_noncentered=True,
            ),
            ("fc", "loading_magnitude"): fc.Regression(
                "length + family",
                pd.DataFrame(
                    {
                        "statement": list("abcdefghi"),
                        "length": range(9),
                        "family": ["one", "two", "three"] * 3,
                    }
                ),
                id="statement",
            ),
        }
    )
    text = model.summary(details=True)
    assert "theta ~ age" in text and "coefficient_noncentered=True" in text
    assert "conditional LogNormal" in text and "noncentered=True" in text
    assert "log scale" in text and "theta_residual_scale='unit'" in text
    assert "loading ~ length + family" in text and "log-loading" in text
    assert "::" not in text
    graph_builds.assert_not_called()


def test_model_summary_exposes_native_prior_and_reference_without_refreezing():
    model = fc.Model(fc.PreparedData.from_inputs(mixed_inputs()[0]))
    text = model.summary()
    assert isinstance(text, str)
    assert "Normal" in text and "MGPPM" in text


def test_model_summary_reads_class_metadata_without_restoring_prior_graphs(
    monkeypatch, graph_builds
):
    model = mixed_model()

    def unexpected_reconstruction(*args, **kwargs):
        pytest.fail("Metadata-only summary reconstructed native priors or the model")

    with monkeypatch.context() as context:
        context.setattr(fc.PreparedData, "observed_data", property(unexpected_reconstruction))
        assert "MGPPM" in model.summary()
    assert fc.data_coverage(model, by="item", details=True).loc["pair", "link"] == "logit"
    graph_builds.assert_not_called()


def test_tirt_overview_is_compact_and_distinguishes_blocks_from_comparisons(graph_builds):
    model = fc.Model(fc.PreparedData.from_inputs(fc.load_example("tirt_study", model="TIRT").data))
    before = model.idata.copy(deep=True)
    text = model.summary()
    assert len(text.splitlines()) <= 28
    assert text.count("threshold [72] ~") == 1 and "entries" not in text
    assert "loading [72] ~" in text and "residual_variance [48] ~" in text
    assert "7,200 pair comparisons" in text and "72 statements" in text
    assert "residual_variance: fixed=0.5 [24 fixed]" in text
    assert "sigma=sqrt(residual_variance)" in text
    assert "theta ~ MvNormal(mu=0, cov=R)" in text and "R [4 x 4] ~ LKJCorr(n=4, eta=1)" in text
    for internal in (
        "scope=",
        "np.float",
        "native coordinates",
        "transform=",
        "response_format=None",
        "B24",
    ):
        assert internal not in text
    overview = fc.data_coverage(model)
    assert overview.columns.tolist() == ["n_blocks", "size", "n_persons", "n_answered", "n_missing"]
    assert overview.loc["TIRT"].tolist() == [24, 3, 100, 2400, 0]
    assert fc.data_coverage(model, details=True).loc["TIRT", "n_obs"] == 7200
    detailed = model.summary(details=True)
    assert "B24" in detailed and "Blocks/items:" in detailed and "fixed=0.5" in detailed
    xr.testing.assert_identical(model.idata, before)
    graph_builds.assert_not_called()


def test_joint_fc_summary_has_one_population_and_family_owned_priors():
    data = fc.FCInput(
        {
            "traits": {"A": ["a", "d"], "B": ["b", "e"], "C": ["c", "f"]},
            "blocks": {"dominance": ["a", "b", "c"], "preference": ["d", "e", "f"]},
        },
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": [1, 1, 2, 2],
                    "block_id": ["dominance", "preference"] * 2,
                    "response": [[1, 2, 3], [2, 1, 3], [3, 2, 1], [1, 3, 2]],
                }
            ),
            format="block_long",
        ),
        blocks={"dominance": {"model": "TIRT"}},
    )
    model = fc.Model(fc.PreparedData.from_inputs(data))
    text = model.summary()
    assert "TIRT / rank:" in text and "MGPPM / rank:" in text
    assert text.count("theta ~ MvNormal") == 1 and text.count("~ LKJCorr") == 1
    assert "6 pair comparisons; 2 block events" in text
    priors = text.split("Priors:", 1)[1].split("Constraints:", 1)[0]
    assert "  TIRT:" in priors and "  MGPPM:" in priors
    overview = fc.data_coverage(model)
    assert overview.n_persons.tolist() == [2, 2]
    assert overview.n_answered.tolist() == [2, 2]
    assert overview.n_blocks.sum() == 2


@pytest.mark.parametrize("difference", ["link", "prior", "categories"])
def test_distinct_measurement_laws_are_not_hidden_by_compact_grouping(difference):
    from dataclasses import replace

    import pymc as pm

    example = fc.load_example("tirt_study", model="TIRT", n_persons=2)
    model = fc.TIRT(
        link="logit" if difference == "link" else "probit",
        priors={"loading_magnitude": pm.LogNormal.dist(mu=0.25, sigma=0.3)}
        if difference == "prior"
        else None,
    )
    blocks = dict(example.data.blocks)
    blocks["B2"] = {**blocks["B2"], "model": model}
    if difference == "categories":
        blocks["B2"]["scale"] = fc.CategoryScale((0, 1, 2))
    analysis = fc.Model(fc.PreparedData.from_inputs(replace(example.data, blocks=blocks)))
    text = analysis.summary()
    overview = fc.data_coverage(analysis)
    if difference == "prior":
        assert "mu=0.25, sigma=0.3" in text and "scope=('B2',)" in text
        assert len(overview) == 1  # data counts are independent of parameter priors
    elif difference == "link":
        assert len(overview) == 2 and set(overview.link) == {"probit", "logit"}
        assert "link multiplier=1.702" in text
    else:
        assert len(overview) == 2 and set(overview.n_categories) == {2, 3}


@pytest.mark.parametrize("items", [("a",), ("a", "b")])
def test_model_summary_reports_sharing_across_distinct_items(items):
    model = (
        fc.Model()
        .add_items(
            "[traits]\nA ~ " + " ".join(items) + "\nB ~ " + " ".join(items),
            pd.DataFrame(
                {
                    "person_id": [1, 2] * len(items),
                    "item_id": np.repeat(items, 2),
                    "response": [1, 0] * len(items),
                }
            ),
            model=fc.DichotomousIRT(kind="1PL"),
            format="item_long",
        )
        .prepare()
    )
    slots = model.prepared.parameters.uses
    assert slots.slot_position.values[slots.kind.values == "loading"].tolist() == [0, 1] * len(
        items
    )
    text = model.summary(details=True)
    assert ("Parameters shared across blocks/items" in text) == (len(items) > 1)


@pytest.mark.parametrize("details", [False, True])
def test_model_summary_is_independent_of_coefficient_expansion(monkeypatch, graph_builds, details):
    import importlib

    import arviz_stats as azs

    module = importlib.import_module("pyfcirt.analysis.coefficients")
    model = item_regression_draws("mixed")
    before = model.idata.copy(deep=True)

    def forbidden(*args, **kwargs):
        pytest.fail("Model summary expanded coefficient tables, statistics or a graph")

    monkeypatch.setattr(module, "_select_entries", forbidden)
    monkeypatch.setattr(module, "_canonical_statistics", forbidden)
    monkeypatch.setattr(azs, "summary", forbidden)
    text = model.summary(details=details)
    assert "theta ~ MvNormal(mu=X @ regression_coefficient, cov=1)" in text
    assert "regression_coefficient" in text and "regression_sd" in text
    assert "conditional LogNormal" in text
    xr.testing.assert_identical(model.idata, before)
    graph_builds.assert_not_called()


def test_population_summary_does_not_substitute_posterior_estimates_for_free_parameters():
    model, _ = population_model(regression=False)
    text = model.summary()
    assert "mu=population_mean[group]" in text
    assert "cov=diag(population_sd[group]) @ R @ diag(population_sd[group])" in text
    assert "population_mean [2] ~ Normal" in text and "population_sd [2] ~ HalfNormal" in text


def test_scoring_summary_displays_supplied_population_values_without_unused_priors():
    model = mixed_model()
    point = workflow_point(model)
    covariance = "covariance"
    point[covariance].values[:] = [[1.0, 0.25], [0.25, 1.0]]
    scored = fc.score_model(
        model,
        {"fc": mixed_inputs()[0].responses, "items": mixed_inputs()[1].responses},
        parameters=point,
    )
    before = scored.idata.copy(deep=True)
    text = scored.summary()
    assert "theta ~ MvNormal(mu=0, cov=[[1.0, 0.25], [0.25, 1.0]])" in text
    assert "LKJCorr" not in text and "population_sd" not in text
    assert "supplied parameter values" in text
    xr.testing.assert_identical(scored.idata, before)


def test_description_reports_effective_dif_law():
    import pymc as pm

    fixed = tirt_dif_model("laplace", prior_options={"b": 0.25}).summary()
    assert "Laplace" in fixed and "scale=0.25" in fixed and "Shared strength" not in fixed
    learned = tirt_dif_model("laplace").summary()
    assert "Reference levels: {'site': 'A'}" in learned and "DIF anchors" in learned
    assert learned.count("Shared strength") == 2 and "lambda² ~ Gamma" in learned
    assert "Laplace scale = template scale / lambda" in learned
    direct = tirt_dif_model(
        "pairwise_l1", prior_options={"strength_prior": pm.Exponential.dist(2)}
    ).summary()
    assert "lambda ~ Exponential" in direct and "unit PairwiseL1 / lambda" in direct
    bounded = tirt_dif_model("truncated_l1").summary()
    assert (
        "conditional PairwiseL1" in bounded
        and "cutoff=0.5" in bounded
        and "base_sd=0.55" in bounded
    )
    model = tirt_dif_model("hierarchical", prior_options={"parameter_residual_sd": 0.3})
    people = pd.DataFrame(dict(person_id=range(12), x=[-1, 1] * 6, z=[-1, -1, 1, 1] * 3))
    model.add_dif_terms(
        "fc.thresholds",
        formula="x + z",
        person_data=people,
        prior="hierarchical",
        prior_options={"priors": {"z": pm.Normal.dist(0, 0.4)}},
    )
    text = model.summary()
    assert "Scaled by regression_sd: x" in text and "Fitted units: z" in text
    assert "fixed=0.3" in text
