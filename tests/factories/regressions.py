"""Regression and DIF scenarios with explicit predictors and anchors."""

import numpy as np
import pandas as pd
import pytest

import pyfcirt as fc
from tests.factories.samples import labelled_point, supplied_posterior


def site_dif_model(order=(1, 2)):
    """Common answered form with an explicit nonzero site effect on the intercept."""
    people = pd.DataFrame({"person_id": [1, 2], "site": ["A", "B"]})
    responses = fc.ResponseTable(
        pd.DataFrame({"person_id": order, "item_id": "item", "response": np.array(order) - 1}),
        format="item_long",
    )
    model = fc.Model(fc.ItemInput({"traits": {"A": ["item"]}}, responses))
    model.add_dif_terms(
        "items.intercept", person_data=people, formula="site", reference_levels={"site": "A"}
    )
    point = labelled_point(
        model,
        {
            "theta": [[-0.5] if person == 1 else [0.8] for person in order],
            "covariance": [[1.0]],
            "population_mean": [[0.0]],
            "loading": [1.1],
            "item_intercept": [0.2],
            "lower_asymptote": [0.0],
            "upper_asymptote": [1.0],
            "regression_coefficient": [1.5],
        },
    )
    return supplied_posterior(model, point, inference_method="mcmc")


def tirt_dif_model(prior, *, prior_options=None, sites=("A", "B")):
    pytest.importorskip("formulae")
    blocks = ["B1", "B2", "B3"]
    traits = [("One", "Two"), ("One", "Three"), ("Two", "Three")]
    design = pd.DataFrame(
        [
            (block, pos, f"{block}_{pos}", pair[pos - 1], key)
            for block, pair in zip(blocks, traits, strict=True)
            for pos, key in ((1, 1), (2, -1))
        ],
        columns=["block_id", "position", "statement_id", "trait", "keying"],
    )
    people = pd.DataFrame({"person_id": np.arange(12), "site": np.repeat(sites, 12 // len(sites))})
    responses = pd.DataFrame(
        {
            "person_id": people.person_id.repeat(len(blocks)).to_numpy(),
            "block_id": blocks * len(people),
            "response": [
                1 if (person >= 6 and block == "B3") or (person % 2 == 0 and block != "B3") else 0
                for person in people.person_id
                for block in blocks
            ],
        }
    )
    model = fc.Model().add_fc(
        design,
        responses,
        model=fc.TIRT(residuals="fixed"),
        format="block_long",
        response_format=None,
    )
    model.prepare()
    model.add_dif_terms(
        {
            "fc.loading_magnitude": {"anchors": ["B1_1", "B1_2", "B2_1", "B2_2"]},
            "fc.thresholds": {"anchors": [("B1", "B1_1", "B1_2"), ("B2", "B2_1", "B2_2")]},
        },
        formula="site",
        person_data=people,
        prior=prior,
        prior_options=prior_options,
    )
    return model
