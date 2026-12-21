"""Regression and DIF scenarios with explicit predictors and anchors."""

import numpy as np
import pandas as pd
import pymc as pm
import pytest

import pyfcirt as fc
from tests.factories.samples import attach_stored_draws, labelled_point, supplied_posterior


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


def normal_arguments(prior):
    node = prior.owner
    assert isinstance(node.op, pm.Normal.rv_type)
    return node.op.dist_params(node)


def regression_pool_uses(state, plan):
    coefficient = state.parameters.layouts["regression_coefficient"]
    uses = state.parameters.uses
    mask = (uses.kind.values == coefficient.kind) & np.isin(
        uses.entry_index, plan.coefficient_entries
    )
    pool = coefficient.entry_data.pool_index.values[uses.entry_index.values[mask]]
    return np.unique(
        np.column_stack((pool, uses.unit_index.values[mask], uses.trait_index.values[mask])), axis=0
    )


def population_model(*, regression=True, grouped=True, group_labels=("ref", "other")):
    people = pd.DataFrame(
        {
            "person_id": ["p0", "p1", "p2", "p3", "p4"],
            "group": [group_labels[0]] * 3 + [group_labels[1]] * 2,
            "x": [10.0, 15.0, 20.0, 40.0, 50.0],
        }
    )
    data = fc.ItemInput(
        {"traits": {"A": ["a"], "B": ["b"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": np.repeat(people.person_id, 2),
                    "item_id": ["a", "b"] * len(people),
                    "response": [0, 1] * len(people),
                }
            ),
            format="item_long",
        ),
    )
    population = (
        fc.PopulationSpec(
            group="group",
            reference_group=group_labels[0],
            theta_residual_scale="group",
            regression_by_group=regression,
        )
        if grouped
        else fc.PopulationSpec()
    )
    model = fc.Model(fc.PreparedData.from_inputs(data, person_data=people, population=population))
    if regression:
        model.add_regressions("theta ~ x", person_data=people)
    u = np.linspace(-0.8, 1.1, 24).reshape(2, 12)
    # Unequal spacing gives a unique shortest interval despite backend roundoff.
    t = u + 0.05 * u**2
    means = np.zeros((2, 12, 2 if grouped else 1, 2))
    if grouped:
        means[:, :, 1] = np.stack([0.4 + t, -0.3 + t**2 / 2], axis=-1)
    covariance = np.broadcast_to(np.eye(2), (2, 12, 2, 2)).copy()
    covariance[:, :, 0, 1] = covariance[:, :, 1, 0] = 0.15 + 0.1 * t
    if grouped:
        other = covariance.copy()
        other[:, :, 0, 0], other[:, :, 1, 1] = 1.4 + 0.1 * t, 1.8 + 0.2 * t
        covariance = np.stack([covariance, other], axis=2)
    values = {"population_mean": means, "covariance": covariance}
    if regression:
        slopes = np.stack([0.04 + 0.02 * t, -0.03 + 0.01 * t], axis=-1)[:, :, None, :]
        if grouped:
            other = np.stack([-0.02 + 0.03 * t, 0.05 - 0.01 * t], axis=-1)[:, :, None, :]
            slopes = np.stack([slopes, other], axis=2)
        values["B"] = slopes
        expected_x = [-5, 0, 5, 25, 35] if grouped else [-17, -12, -7, 13, 23]
        np.testing.assert_allclose(
            model.prepared.parameters.regressions[0].design.X.values[:, 0], expected_x
        )
    published = {key: value for key, value in values.items() if key != "B"}
    if regression:
        published["regression_coefficient"] = values["B"].reshape(2, 12, -1)
    attach_stored_draws(model, model.prepared.parameters.layouts.values(), published)
    return model, values


def item_regression_draws(mode="single", *, formula="1", options=None, population_groups=False):
    """Three typed items and explicit draws, with no native model construction."""
    traits = (
        {"A": ["pair", "7"], "B": ["third"]} if mode == "groups" else {"A": ["pair", "7", "third"]}
    )
    items = {"third": {"model": fc.GPCM(), "categories": (0, 1, 2)}} if mode == "mixed" else {}
    responses = pd.DataFrame(
        {"person_id": [1, 2, 1], "item_id": ["pair", "7", "third"], "response": [0, 1, 0]}
    )
    if population_groups:
        responses.loc[len(responses)] = [3, "pair", 0]
        responses.loc[len(responses)] = [4, "third", 1]
    source = fc.ItemInput(
        {"traits": traits},
        fc.ResponseTable(responses, format="item_long"),
        items=items,
    )
    people = pd.DataFrame({"person_id": [1, 2], "x": [-1.0, 1.0]})
    population = None
    if population_groups:
        people.loc[2] = [3, 0.0]
        people.loc[3] = [4, 2.0]
        people["group"] = ["Group A", "Group B", "Group A", "Group B"]
        population = fc.PopulationSpec(
            group="group", reference_group="Group A", regression_by_group=True
        )
    model = fc.Model(fc.PreparedData.from_inputs(source, person_data=people, population=population))
    model.add_regressions(
        f"theta ~ x\nitems.loading_magnitude ~ {formula}",
        person_data=people,
        item_data=pd.DataFrame(
            {"item_id": ["pair", "7", "third"], "residual_sd": [-1.0, 0.0, 1.0]}
        ),
        options={"items.loading_magnitude": options} if options else None,
    )
    layouts = [
        p
        for p in model.prepared.parameters.layouts.values()
        if p.kind in {"population_mean", "regression_coefficient", "regression_sd"}
    ]
    values = {}
    for layout in layouts:
        t = np.linspace(0.2, 0.9, 24).reshape(2, 12, *([1] * len(layout.shape))) ** 3
        if layout.kind == "regression_coefficient":
            offset = np.where(layout.entry_data.target_kind.values == "theta", 0.1, 0.4)
        else:
            offset = 0.8 if layout.kind == "regression_sd" else 0
        positions = layout.entry_data.local_position.values.reshape(layout.shape)
        values[layout.kind] = t + offset + positions / 10
    attach_stored_draws(model, layouts, values)
    return model
