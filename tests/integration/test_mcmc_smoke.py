"""Short native fits for the opt-in release smoke checks."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest

import pyfcirt as fc

pytestmark = pytest.mark.slow

N_PEOPLE = 12
PAIR_DESIGN = {"traits": {"A": ["a", "b"]}, "blocks": {"pair": ["a", "b"]}}
SAMPLE = dict(
    chains=2,
    tune=10,
    draws=10,
    nuts_sampler="numpyro",
    nuts={"chain_method": "vectorized"},
    progressbar=False,
)


@pytest.fixture
def forbid_posterior_mcmc():
    """Allow real sampling in this module alone."""


@pytest.fixture
def pair_responses():
    return pd.DataFrame(
        {
            "person_id": np.arange(N_PEOPLE),
            "block_id": "pair",
            "response": np.tile([[1, 2], [2, 1]], (N_PEOPLE // 2, 1)).tolist(),
        }
    )


def test_tirt_dif(pair_responses):
    design = {
        "traits": {"A": ["a", "b", "c", "d"]},
        "blocks": {"pair": ["a", "b"], "target": ["c", "d"]},
    }
    people = pd.DataFrame(
        {"person_id": pair_responses.person_id, "site": np.repeat(["A", "B"], N_PEOPLE // 2)}
    )
    responses = pd.concat([pair_responses, pair_responses.assign(block_id="target")])
    model = fc.Model().add_fc(
        design, responses, model=fc.TIRT(residuals="fixed"), format="block_long"
    )
    model.prepare()
    model.add_dif_terms(
        {"fc.thresholds": {"anchors": [("pair", "a", "b")]}},
        formula="site",
        person_data=people,
    )

    posterior = model.fit(**SAMPLE, random_seed=41).posterior
    assert posterior.threshold.dims == ("chain", "draw", "threshold_id")
    assert posterior.threshold.shape == (2, 10, 2)
    assert np.isfinite(posterior.threshold).all()
    coefficients = model.coef(kind="stats")
    assert {"loading", "threshold"} <= set(coefficients.index.get_level_values("parameter"))
    assert np.isfinite(coefficients["mean"]).all()

    dif = model.dif_summary({"site": ("A", "B")}, bayes_factor=True, prior_draws=60, random_seed=42)
    assert dif.parameter.tolist() == ["threshold"]
    assert dif.units.tolist() == [("target",)]
    assert np.isfinite(dif[["mean", "lower", "upper", "BF10", "BF01"]]).all().all()


def test_tirt_rank_predictions_and_log_likelihood():
    design = {"traits": {"A": ["a", "b", "c"]}, "blocks": {"rank": ["a", "b", "c"]}}
    responses = pd.DataFrame(
        {
            "person_id": np.arange(N_PEOPLE),
            "block_id": "rank",
            "response": list(permutations((1, 2, 3))) * 2,
        }
    )
    model = fc.Model().add_fc(
        design,
        responses,
        model=fc.TIRTRank(loading_anchors={"a": 1.0}),
        format="block_long",
        response_format="rank",
    )
    model.prepare()
    model.fit(**SAMPLE, random_seed=43)

    predicted = model.posterior_predictive(random_seed=44, progressbar=False)
    replicas = predicted.posterior_predictive.b0_response
    assert replicas.dims == ("chain", "draw", "b0_obs")
    assert replicas.shape == (2, 10, N_PEOPLE)
    assert np.isfinite(replicas).all()
    likelihood = model.log_likelihood(progressbar=False)
    assert likelihood.name == "response"
    assert likelihood.dims == ("chain", "draw", "obs")
    assert likelihood.shape == (2, 10, N_PEOPLE)
    assert np.isfinite(likelihood).all()


def test_gtum_posterior_check(pair_responses):
    design = pd.DataFrame(
        {
            "block_id": "pair",
            "position": [1, 2],
            "statement_id": ["a", "b"],
            "trait": "A",
            "keying": 1,
            "location_side": [-1, 1],
        }
    )
    model = fc.Model().add_fc(design, pair_responses, model=fc.GTUM(), format="block_long")
    model.prepare()
    posterior = model.fit(**SAMPLE, random_seed=45).posterior
    assert posterior.theta.dims == ("chain", "draw", "person", "trait")
    assert posterior.theta.shape == (2, 10, N_PEOPLE, 1)
    assert np.isfinite(posterior.theta).all()
    assert "Model: GTUM" in model.summary()

    check = model.chi_ppp(random_seed=46, progressbar=False)
    assert check.n_obs.item() == N_PEOPLE
    assert check.D_obs.dims == ("chain", "draw")
    assert check.D_obs.shape == (2, 10)
    assert np.isfinite(check[["D_obs", "D_rep", "PPP"]].to_array()).all()


def test_mixed_model_posterior_scoring(pair_responses):
    people = pair_responses.person_id
    items = pd.DataFrame({"person_id": people, "item_id": "item", "response": people % 2})
    model = fc.Model().add_fc(
        PAIR_DESIGN, pair_responses, model=fc.TIRT(residuals="fixed"), format="block_long"
    )
    model.add_items(
        {"traits": {"A": ["item"]}}, items, model=fc.DichotomousIRT(), format="item_long"
    )
    model.prepare()
    posterior = model.fit(**SAMPLE, random_seed=47, retain_calibration=True).posterior
    for name in ("threshold", "item_intercept"):
        assert posterior[name].dims == ("chain", "draw", f"{name}_id")
        assert posterior[name].shape == (2, 10, 1)
        assert np.isfinite(posterior[name]).all()
    approximation = model.posterior_approximation(method="mvn", random_seed=48)

    new_people = np.arange(N_PEOPLE, N_PEOPLE + 3)
    responses = {
        "fc": fc.ResponseTable(
            pair_responses.iloc[:3].assign(person_id=new_people), format="block_long"
        ),
        "items": fc.ResponseTable(items.iloc[:3].assign(person_id=new_people), format="item_long"),
    }
    scored = model.score(
        responses,
        calibration="posterior",
        approximation=approximation,
        **SAMPLE,
        random_seed=49,
    )
    theta = scored.idata.posterior.theta
    assert theta.dims == ("chain", "draw", "person", "trait")
    assert theta.shape == (2, 10, 3, 1)
    assert np.isfinite(theta).all()
    np.testing.assert_array_equal(theta.person, new_people)
