"""Golden prepared contracts captured on 0d7d42f (float64), before the data redesign."""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats

import pyfcirt as fc
from pyfcirt.covariates.pairwise import PairwiseL1RV
from pyfcirt.data.generation import prepare_generated, prepare_generation
from pyfcirt.data.prepare import prepare_priors, prepare_regressions, prepare_scoring
from pyfcirt.data.projection import identity_digest
from pyfcirt.data.responses import normalize_channel
from pyfcirt.data.validation import validate_parameters
from pyfcirt.models.assembly import ModelGraph

_TWO_TRAIT_POPULATION = {
    "parameter_data/trait_correlation": {"trait_correlation_entry": 4},
    "parameter_data/population_mean": {"population_mean_entry": 2},
    "parameter_data/population_sd": {"population_sd_entry": 2},
    "parameter_data/covariance": {"covariance_entry": 4},
}
_MIXED_SIZES = {
    **_TWO_TRAIT_POPULATION,
    "design": {
        "unit": 2,
        "statement": 2,
        "pair": 0,
        "block": 1,
        "position": 2,
        "item": 1,
        "trait": 2,
        "trait_aux": 2,
        "population_group": 1,
        "person": 2,
        "obs": 4,
        "observation_source": 4,
    },
    "categories": {"category_entry": 2},
    "response_support/b0": {"b0_category": 2},
    "response_support/b1": {"b1_category": 2, "b1_component": 2},
    "parameter_uses": {"parameter_use": 8},
    "parameter_data/loading": {"loading_id": 3},
    "parameter_data/item_intercept": {"item_intercept_id": 1},
    "parameter_data/lower_asymptote": {"lower_asymptote_id": 1},
    "parameter_data/upper_asymptote": {"upper_asymptote_id": 1},
    "parameter_data/statement_intercept": {"statement_intercept_id": 2},
}
_GTUM_SIZES = {
    **_TWO_TRAIT_POPULATION,
    "design": {
        "unit": 2,
        "statement": 7,
        "pair": 9,
        "block": 2,
        "position": 4,
        "item": 0,
        "trait": 2,
        "trait_aux": 2,
        "population_group": 1,
        "person": 2,
        "obs": 9,
        "observation_source": 9,
    },
    "categories": {"category_entry": 0},
    "response_support/b0": {"b0_category": 2},
    "response_support/b1": {"b1_category": 2},
    "parameter_uses": {"parameter_use": 29},
    "parameter_data/loading": {"loading_id": 7},
    "parameter_data/location": {"location_id": 7},
    "parameter_data/threshold": {"threshold_id": 9},
    "parameter_data/block_effect_scale": {"block_effect_scale_id": 2},
    "parameter_data/person_block_effect": {"person_block_effect_id": 4},
}
_POOLS_SIZES = {
    **_TWO_TRAIT_POPULATION,
    "design": {
        "unit": 4,
        "statement": 8,
        "pair": 4,
        "block": 4,
        "position": 2,
        "item": 0,
        "trait": 2,
        "trait_aux": 2,
        "population_group": 1,
        "person": 1,
        "obs": 4,
        "observation_source": 4,
    },
    "categories": {"category_entry": 9},
    "response_support/b0": {"b0_category": 2},
    "response_support/b1": {"b1_category": 2},
    "response_support/b2": {"b2_category": 3},
    "response_support/b3": {"b3_category": 2},
    "parameter_uses": {"parameter_use": 31},
    "parameter_data/loading": {"loading_id": 8},
    "parameter_data/location": {"location_id": 6},
    "parameter_data/statement_effect": {"statement_effect_id": 2},
    "parameter_data/residual_variance": {"residual_variance_id": 2},
    "parameter_data/threshold": {"threshold_id": 5},
    "parameter_data/regression_coefficient": {"regression_coefficient_id": 3},
    "parameter_data/regression_sd": {"regression_sd_id": 3},
}
_ITEMS_SIZES = {
    **_TWO_TRAIT_POPULATION,
    "design": {
        "unit": 2,
        "statement": 0,
        "pair": 0,
        "item": 2,
        "trait": 2,
        "trait_aux": 2,
        "block": 0,
        "population_group": 1,
        "person": 2,
        "obs": 4,
        "observation_source": 4,
    },
    "categories": {"category_entry": 4},
    "response_support/b0": {"b0_category": 2},
    "response_support/b1": {"b1_category": 2},
    "parameter_uses": {"parameter_use": 8},
    "parameter_data/loading": {"loading_id": 2},
    "parameter_data/item_intercept": {"item_intercept_id": 2},
    "parameter_data/lower_asymptote": {"lower_asymptote_id": 2},
    "parameter_data/upper_asymptote": {"upper_asymptote_id": 2},
}
_DIF_SIZES = {
    **_ITEMS_SIZES,
    "design": {**_ITEMS_SIZES["design"], "person": 4, "obs": 8, "observation_source": 8},
    "parameter_uses": {"parameter_use": 10},
    "parameter_data/regression_coefficient": {"regression_coefficient_id": 2},
}


def _assert_contract(state, *, calibration, batch, native, coords, uses, sizes):
    # Dataset digests cover variable names, dimensions, labels and values.
    assert state.calibration_identity == calibration
    assert state.scoring_batch_identity == batch
    assert ModelGraph.calibration_coordinates(state) == native
    assert identity_digest(state.output_coords) == coords
    assert identity_digest(state.parameters.uses) == uses
    metadata = state.result_metadata
    assert {name: dict(group.sizes) for name, group in metadata.items()} == sizes
    xr.testing.assert_identical(metadata["parameter_uses"], state.parameters.uses)


def _assert_items(state):
    _assert_contract(
        state,
        calibration="f127713ad1fefd73e7b541dd5367b3adab9cef2f86fd24a8cff60aadc8b17233",
        batch="f2e85057709d66ca198b1d6f7aa8147565ef02a8f231b3aafe15a8b0ac7956a8",
        native="f4b99e50fffa2ccfdd002cad82a809d225c55038fd2707927bb50ea5f372b6e2",
        coords="38cd538192cdee9810669f5421d5d352f34a0ec79a8462159893d76c0231cb79",
        uses="439eb115e6e8b8d016f18c3c10ed483c38266bdff4073b94be414348ef20f6d1",
        sizes=_ITEMS_SIZES,
    )


def _mixed():
    items = fc.ItemInput(
        {"traits": {"A": [1]}},
        fc.ResponseTable(pd.DataFrame({1: [0, 1]}, index=[9, 8]), format="item_wide"),
    )
    pairs = fc.FCInput(
        {"traits": {"A": ["1"], "B": ["2"]}, "blocks": {"1": ["1", "2"]}},
        fc.ResponseTable(pd.DataFrame({"1": [[1, 2], [2, 1]]}, index=[8, 9]), format="block_wide"),
    )
    state = fc.PreparedData.from_inputs((items, pairs))
    _assert_contract(
        state,
        calibration="c83f91f5a4a5a4c61f94b0f5363ada8fba0db8707b6dcc2d287f36f0289a9923",
        batch="dcdb0fddef2a289c088b92db8d81cf32c6881c138776ec8c5825e90f35a76751",
        native="6ee7dbcd68da6ae6190ba28b9246c4bb05ab74314db7ed0b2572bb52f462c3ff",
        coords="656ac5c9cbc9039f9753b04114b74ec8dd2b1bbe29c42db411a324ab2db556a6",
        uses="2a3b58e2268f63fb9639377b26d8d36bf222deb6a6bd6fa2ba6777f0f3a04dff",
        sizes=_MIXED_SIZES,
    )
    return state


def test_item_first_typed_catalogues():
    state = _mixed()
    design = fc.Model(state).idata["design"].to_dataset()
    assert state.design.unit_ids.tolist() == [1, "1"]
    assert state.design.statement_labels.tolist() == [1, "1", "2"]
    assert design.item.item() == 1 and design.block.item() == "1"
    assert_array_equal(design.statement, [1, 2])
    assert_array_equal(design.fc_statement, [[1, 2]])
    assert design.sel(statement=1).statement_label.item() == "1"
    assert design.sel(statement=2).statement_label.item() == "2"
    with pytest.raises(KeyError):
        design.sel(statement=0)
    assert_array_equal(state.output_coords.loading_statement_index, [-1, 1, 2])
    assert_array_equal(state.output_coords.obs_person_index, [0, 1, 1, 0])
    assert_array_equal(state.parameters.uses.entry_index, [0, 0, 0, 0, 1, 2, 0, 1])
    assert_array_equal(state.parameters.uses.unit_index, [0] * 4 + [1] * 4)


def test_shared_loadings_ordered_thresholds_and_dependent_bounds():
    pairs = fc.FCInput(
        {"traits": {"A": ["a", "c"], "B": ["b"]}, "blocks": {"ab": ["a", "b"], "bc": ["b", "c"]}},
        fc.ResponseTable(pd.DataFrame({"ab": [1], "bc": [3]}, index=["p"]), format="block_wide"),
        model=fc.TIRT(loading_anchors={"a": 0.9, "b": 1.1}),
        response_format=None,
        scale=fc.CategoryScale((0, 1, 2, 3)),
    )
    items = fc.ItemInput(
        pd.DataFrame(
            {"item_id": list("xyz"), "trait": ["A", "B", "A"], "fix_loading": [0.7, None, None]}
        ),
        fc.ResponseTable(
            pd.DataFrame({"x": [0], "y": [1], "z": [1]}, index=["p"]), format="item_wide"
        ),
        model=fc.DichotomousIRT(kind="1PL"),
        items={"z": {"model": fc.DichotomousIRT(kind="4PL")}},
    )
    state = fc.PreparedData.from_inputs((pairs, items))
    _assert_contract(
        state,
        calibration="fc560796f917dfc1c828713ab121f40bc26adbe81e728becab26400f42874b8f",
        batch="4614d2daca35e81755a9bd8cca08361fb6623233a6a8cc931b311c4ebccbf512",
        native="883795ac360e6593ec556f5d7ae381586deb200699166c217e52fd279132dc33",
        coords="e5d1bfaf0611167eb7d6d436515cc6055f82cfb5bfa2236cf254b7daf858b304",
        uses="9998ff0c37a93ed34ca72e7d57f7291d1de5b792991c577a2f43f317bc7972a3",
        sizes={
            **_TWO_TRAIT_POPULATION,
            "design": {
                "unit": 5,
                "statement": 3,
                "pair": 2,
                "block": 2,
                "position": 2,
                "item": 3,
                "trait": 2,
                "trait_aux": 2,
                "population_group": 1,
                "person": 1,
                "obs": 5,
                "observation_source": 5,
            },
            "categories": {"category_entry": 14},
            "response_support/b0": {"b0_category": 4},
            "response_support/b1": {"b1_category": 4},
            "response_support/b2": {"b2_category": 2},
            "response_support/b3": {"b3_category": 2},
            "response_support/b4": {"b4_category": 2},
            "parameter_uses": {"parameter_use": 30},
            "parameter_data/loading": {"loading_id": 5},
            "parameter_data/statement_effect": {"statement_effect_id": 3},
            "parameter_data/residual_variance": {"residual_variance_id": 3},
            "parameter_data/item_intercept": {"item_intercept_id": 3},
            "parameter_data/lower_asymptote": {"lower_asymptote_id": 3},
            "parameter_data/upper_asymptote": {"upper_asymptote_id": 3},
            "parameter_data/threshold": {"threshold_id": 6},
        },
    )
    uses = state.parameters.uses
    for kind in ("loading", "statement_effect", "residual_variance"):
        entries = uses.entry_index.values[uses.kind.values == kind]
        assert_array_equal(entries[:4], [0, 1, 1, 2])
    assert_array_equal(
        uses.entry_index.values[uses.kind.values == "loading"], [0, 1, 1, 2, 3, 3, 4]
    )
    loading = state.parameters.layouts["loading"]
    assert loading.fixed[3] == 0.7 and loading.entry_data.shared.values[3]
    thresholds = state.parameters.layouts["threshold"].entry_data
    assert_array_equal(thresholds.ordered_group_index, [0, 0, 0, 1, 1, 1])
    assert_array_equal(thresholds.threshold_position, [0, 1, 2] * 2)
    upper = state.parameters.layouts["upper_asymptote"].entry_data
    assert upper.lower_kind.values[2] == "lower_asymptote"
    assert upper.lower_entry_index.values[2] == 2
    point = xr.Dataset(
        {
            "threshold": ("threshold_id", [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0]),
            "lower_asymptote": ("lower_asymptote_id", [0.0, 0.0, 0.2]),
            "upper_asymptote": ("upper_asymptote_id", [1.0, 1.0, 0.8]),
        },
        coords={
            "threshold_id": range(6),
            "lower_asymptote_id": range(3),
            "upper_asymptote_id": range(3),
        },
    )
    validate_parameters(state, point)
    with pytest.raises(ValueError, match="below upper"):
        validate_parameters(
            state, point.assign(upper_asymptote=("upper_asymptote_id", [1.0, 1.0, 0.2]))
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_parameters(
            state, point.assign(threshold=("threshold_id", [-1.0, 0.0, 0.0, -2.0, 0.0, 2.0]))
        )


def test_reversed_pairs_and_partial_rankings():
    design = {"traits": {"A": list("ac"), "B": list("bd")}, "blocks": {"b": list("abcd")}}
    rows = pd.DataFrame(
        {
            "person_id": ["p"] * 3,
            "block_id": ["b"] * 3,
            "statement_1": ["b", "b", "a"],
            "statement_2": ["a", "c", "c"],
            "response": [0, 0, None],
        }
    )
    source = fc.FCInput(design, fc.ResponseTable(rows, format="comparison_long"))
    normalized = normalize_channel(source, purpose="observed")
    with pytest.warns(UserWarning, match="Statements without observed comparisons"):
        state = fc.PreparedData.from_inputs(source)
    _assert_contract(
        state,
        calibration="2904a03d8f84fce89421b8cf2a29b25877aaab41b63836996b46a37d99a78040",
        batch="0da9941db69afe3ef5d91ff032d51b8d48c4ab3e0f04c5c05799df31e26897a9",
        native="0363b80524df51b8adbab40e8510ab89595b16d7a87c134730929159e8ac215d",
        coords="a2f47803ec52eca0a8b4f30757b38284ef54cdb67e19110254e7c95b24ed5e99",
        uses="24f228cc6ba791c7bfc29ab73a89711a74a7f6f72f9045e1b713b095bc21e5b3",
        sizes={
            **_TWO_TRAIT_POPULATION,
            "design": {
                "unit": 1,
                "statement": 4,
                "pair": 0,
                "block": 1,
                "position": 4,
                "item": 0,
                "trait": 2,
                "trait_aux": 2,
                "population_group": 1,
                "person": 1,
                "obs": 1,
                "observation_source": 3,
            },
            "categories": {"category_entry": 0},
            "response_support/b0": {"b0_category": 4, "b0_pair": 2, "b0_pair_member": 2},
            "parameter_uses": {"parameter_use": 8},
            "parameter_data/loading": {"loading_id": 4},
            "parameter_data/statement_intercept": {"statement_intercept_id": 4},
        },
    )
    assert_array_equal(normalized.tables["responses"].pair_reversed, [True, False, False])
    assert_array_equal(state.observed_data.response_source_statement_1, [1, 1, 0])
    assert_array_equal(state.observed_data.response_statement_1, [0, 1, 0])
    support = state.result_metadata["response_support/b0"]
    assert_array_equal(support.pairs, [[0, 1], [1, 2]])
    assert_array_equal(support.pattern, [[0, 0], [0, 1], [1, 0], [1, 1]])
    assert_array_equal(support.pattern.values[state.batches[0].y], [[1, 0]])
    assert_array_equal(state.design_dataset.observation_source_obs_index, [0, 0, 0])
    partial = fc.FCInput(
        {"traits": design["traits"], "blocks": {"best": list("abcd"), "ends": list("abcd")}},
        fc.ResponseTable(
            pd.DataFrame(
                {"best": [[2, None, None, None]], "ends": [[3, None, None, 1]]}, index=["p"]
            ),
            format="block_wide",
        ),
        response_format="pick",
        blocks={"ends": {"response_format": "mole"}},
    )
    ranked = fc.PreparedData.from_inputs(partial)
    _assert_contract(
        ranked,
        calibration="b357945f651c7b57883132c0ef8d9b966f633e7543fdbc154d05be005e99cc30",
        batch="26e387f645808ca19b806419acc5a5b01a23198bcff4bd7dace956ee9cd3db1c",
        native="0363b80524df51b8adbab40e8510ab89595b16d7a87c134730929159e8ac215d",
        coords="8ac3d0895478362b37e27b542122198fbaf44049848692504aeacb603e7a716f",
        uses="08a221536e5381bd6689947987b1b08fe70587cc2d2e7769841bd11eea5241d7",
        sizes={
            **_TWO_TRAIT_POPULATION,
            "design": {
                "unit": 2,
                "statement": 4,
                "pair": 0,
                "block": 2,
                "position": 4,
                "item": 0,
                "trait": 2,
                "trait_aux": 2,
                "population_group": 1,
                "person": 1,
                "obs": 2,
                "observation_source": 2,
            },
            "categories": {"category_entry": 0},
            "response_support/b0": {"b0_category": 4, "b0_component": 4},
            "response_support/b1": {"b1_category": 12, "b1_component": 4},
            "parameter_uses": {"parameter_use": 16},
            "parameter_data/loading": {"loading_id": 4},
            "parameter_data/statement_intercept": {"statement_intercept_id": 4},
        },
    )
    pick, mole = ranked.batches
    assert pick.events.labels[pick.y.item()] == (2, None, None, None)
    assert mole.events.labels[mole.y.item()] == (3, None, None, 1)
    assert_array_equal(pick.events.membership.sum(axis=1), [6] * 4)
    assert_array_equal(mole.events.membership.sum(axis=1), [2] * 12)


def test_tirt_rank_observed_regions_and_marginal_support():
    state = fc.PreparedData.from_inputs(
        fc.FCInput(
            {"traits": {"T": list("abcd")}, "blocks": {"b": list("abcd")}},
            fc.ResponseTable(
                pd.DataFrame({"b": [[1, None, None, 4], [4, None, None, 1]]}, index=["p", "q"]),
                format="block_wide",
            ),
            model=fc.TIRTRank(loading_anchors={"a": 1.0}),
            response_format="mole",
        )
    )
    _assert_contract(
        state,
        calibration="6d9ccf13a652bd1b7b637d9c1099f56c080d7fe297c16328db330b953e69d00e",
        batch="38973a423f994569a6b25dc3ea01d920af04daac1f534af855b37888dec853a4",
        native="0f4d9a4be083352351d7bf573eb92d3120ca73d296c4a9fe26b5007d65a66b5d",
        coords="4339feafc9ea2148a61719af24e2a2177648715fd384e9c1ced903195a4a3a97",
        uses="5e41c0db6cc8dd03e579a1ff112f1fe47d9247031c3afb2b3a635100d56177f6",
        sizes={
            "design": {
                "unit": 1,
                "statement": 4,
                "pair": 0,
                "block": 1,
                "position": 4,
                "item": 0,
                "trait": 1,
                "trait_aux": 1,
                "population_group": 1,
                "person": 2,
                "obs": 2,
                "observation_source": 2,
            },
            "categories": {"category_entry": 0},
            "response_support/b0": {"b0_category": 12, "b0_component": 4},
            "parameter_uses": {"parameter_use": 12},
            "parameter_data/loading": {"loading_id": 4},
            "parameter_data/statement_intercept": {"statement_intercept_id": 4},
            "parameter_data/residual_variance": {"residual_variance_id": 4},
            "parameter_data/trait_correlation": {"trait_correlation_entry": 1},
            "parameter_data/population_mean": {"population_mean_entry": 1},
            "parameter_data/population_sd": {"population_sd_entry": 1},
            "parameter_data/covariance": {"covariance_entry": 1},
        },
    )
    (batch,) = state.batches
    events = batch.events
    assert batch.likelihood_kind == "rank" and batch.obs_slice == slice(0, 2)
    assert_array_equal(state.output_coords.obs_person_index, [0, 1])
    assert_array_equal(state.design_dataset.observation_source_obs_index, [0, 1])
    assert_array_equal(batch.y, [2, 9])
    # The two observed cones have distinct bases, with the middle statements unordered.
    eye = np.eye(4)
    assert_array_equal(events.basis, [eye[[1, 2, 0]] - eye[3], eye[[1, 2, 3]] - eye[0]])
    mask = [[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]]
    assert_array_equal(events.mask, [mask, mask])
    # Each marginal event sums exactly the complete orders with these endpoints.
    orders = list(permutations(range(4)))
    assert_array_equal(events.orders, orders)
    expected = [
        [(order[0], order[-1]) == ends for order in orders] for ends in permutations(range(4), 2)
    ]
    assert_array_equal(events.membership, expected)


def _items(people):
    return fc.ItemInput(
        pd.DataFrame({"item_id": list("ab"), "trait": ["A", "B"]}),
        fc.ResponseTable(
            pd.DataFrame({"a": [1] * len(people), "b": [0] * len(people)}, index=people),
            format="item_wide",
        ),
    )


def test_conditional_population_keeps_absent_group_grid():
    people = pd.DataFrame(
        {
            "person_id": range(6),
            "site": ["R"] * 3 + ["S"] * 3,
            "x": [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0],
            "z": [1.0, 0.0, 1.0, 4.0, 0.0, 4.0],
        }
    )
    pairs = fc.FCInput(
        {"traits": {"A": ["x"], "B": ["y"]}, "blocks": {"xy": ["x", "y"]}},
        fc.ResponseTable(
            pd.DataFrame({"xy": [[1, 2], [2, 1]] * 3}, index=range(6)), format="block_wide"
        ),
    )
    state = fc.PreparedData.from_inputs(
        (_items(range(6)), pairs),
        person_data=people,
        population=fc.PopulationSpec(group="site", reference_group="R", regression_by_group=True),
        regressions={"theta": fc.Regression("x + z", people.iloc[::-1], id="person_id")},
        theta_parameterization="conditional",
        centered_traits=["B"],
    )
    _assert_contract(
        state,
        calibration="9f58b701811ae9348ced9247ef10da0c7440ca71aa36e18b560cecd031c8260d",
        batch="5433c0e08d49c1d6614ddbbfe48e1113a995b0ca3979bee6d9aeb316d9ed3a5c",
        native="5bf60ab22f793611a03de77e05a18baf6b8e83321d0f12341397b20eb41bcecd",
        coords="aaa1b312e5939b05b164fb717c47e378a625139b956c541c2bd8a8c83b832f65",
        uses="e47f148926f73a968bd48be985b1c58c0d431506b29b4d6d7fc3d65c87299d75",
        sizes={
            "design": {
                "unit": 3,
                "statement": 2,
                "pair": 0,
                "block": 1,
                "position": 2,
                "item": 2,
                "trait": 2,
                "trait_aux": 2,
                "population_group": 2,
                "person": 6,
                "obs": 18,
                "observation_source": 18,
            },
            "categories": {"category_entry": 4},
            "response_support/b0": {"b0_category": 2},
            "response_support/b1": {"b1_category": 2},
            "response_support/b2": {"b2_category": 2, "b2_component": 2},
            "parameter_uses": {"parameter_use": 12},
            "parameter_data/loading": {"loading_id": 4},
            "parameter_data/item_intercept": {"item_intercept_id": 2},
            "parameter_data/lower_asymptote": {"lower_asymptote_id": 2},
            "parameter_data/upper_asymptote": {"upper_asymptote_id": 2},
            "parameter_data/statement_intercept": {"statement_intercept_id": 2},
            "parameter_data/trait_correlation": {"trait_correlation_entry": 8},
            "parameter_data/population_mean": {"population_mean_entry": 4},
            "parameter_data/population_sd": {"population_sd_entry": 4},
            "parameter_data/covariance": {"covariance_entry": 8},
            "parameter_data/regression_coefficient": {"regression_coefficient_id": 8},
        },
    )
    new = pd.DataFrame({"person_id": [7, 8], "site": ["S", "S"], "x": [3.0, -1.0], "z": [9.0, 1.0]})
    scored = prepare_scoring(state, {"items": _items([8, 7]).responses}, person_data=new)
    _assert_contract(
        scored,
        calibration="9f58b701811ae9348ced9247ef10da0c7440ca71aa36e18b560cecd031c8260d",
        batch="572edcec0486a3dea7e35b559b0049e21cf3b83bba36a73dff94e4ccb74f1ebf",
        native="5bf60ab22f793611a03de77e05a18baf6b8e83321d0f12341397b20eb41bcecd",
        coords="3026a2c7d9e2dac3c9b8905b914dfde83184371fcf483b6fd5b1bc5a0948eed0",
        uses="e47f148926f73a968bd48be985b1c58c0d431506b29b4d6d7fc3d65c87299d75",
        sizes={
            "design": {
                "unit": 3,
                "statement": 2,
                "pair": 0,
                "block": 1,
                "position": 2,
                "item": 2,
                "trait": 2,
                "trait_aux": 2,
                "population_group": 2,
                "person": 2,
                "obs": 4,
                "observation_source": 4,
            },
            "categories": {"category_entry": 4},
            "response_support/b0": {"b0_category": 2},
            "response_support/b1": {"b1_category": 2},
            "parameter_uses": {"parameter_use": 12},
            "parameter_data/loading": {"loading_id": 4},
            "parameter_data/item_intercept": {"item_intercept_id": 2},
            "parameter_data/lower_asymptote": {"lower_asymptote_id": 2},
            "parameter_data/upper_asymptote": {"upper_asymptote_id": 2},
            "parameter_data/statement_intercept": {"statement_intercept_id": 2},
            "parameter_data/trait_correlation": {"trait_correlation_entry": 8},
            "parameter_data/population_mean": {"population_mean_entry": 4},
            "parameter_data/population_sd": {"population_sd_entry": 4},
            "parameter_data/covariance": {"covariance_entry": 8},
            "parameter_data/regression_coefficient": {"regression_coefficient_id": 8},
        },
    )
    for current in (state, scored):
        population = current.parameters.population
        assert population.groups == ("R", "S") and population.reference_group == "R"
        assert population.regression_by_group and population.theta_parameterization == "conditional"
        assert_array_equal(population.centered_index, [1])
        assert_array_equal(population.noncentered_index, [0])
        assert_array_equal(
            current.parameters.theta_regression.coefficient_positions,
            [[0, 2], [1, 3], [4, 6], [5, 7]],
        )
        entries = current.parameters.layouts["regression_coefficient"].entry_data
        assert_array_equal(entries.regression_coefficient_id, range(8))
        assert_array_equal(entries.population_group_index, [0] * 4 + [1] * 4)
        assert_array_equal(entries.trait_index, [0, 1] * 4)
        assert_array_equal(entries.term, ["x", "x", "z", "z"] * 2)
    assert_array_equal(scored.cohort.person_group, [1, 1])
    assert_array_equal(scored.parameters.theta_regression.targets[0].pool_index, [[2, 3], [2, 3]])
    assert_allclose(
        scored.parameters.theta_regression.design.X.values, [[-1.0, 1 / 3], [3.0, 25 / 3]]
    )


def test_middle_pool_replacement_preserves_sparse_ids_and_prior_slices():
    blocks = ["one", "two", "three", "other"]
    source = fc.FCInput(
        """[traits]
A ~ a c e g
B ~ b d f h
[blocks]
one ~ a b
two ~ c d
three ~ e f
other ~ g h
side + ~ a b c d e f g h""",
        fc.ResponseTable(
            pd.DataFrame({key: [0] for key in blocks}, index=["p"]), format="block_wide"
        ),
        model=fc.GTUM(),
        response_format=None,
        blocks={
            "two": {"model": fc.TIRT(loading_anchors={"c": 0.9, "d": 1.1})},
            "three": {"scale": fc.CategoryScale((0, 1, 2))},
        },
    )
    features = pd.DataFrame(
        {"block_id": blocks, "statement_1": list("aceg"), "statement_2": list("bdfh")}
    )
    model = fc.Model(source)
    model.add_regressions(
        "fc.thresholds ~ 1",
        pair_data=features,
        options={
            "fc.thresholds": {
                "priors": {"Intercept": pm.Normal.dist(mu=[0.1, 0.4, 0.7], sigma=[0.2, 0.3, 0.5])},
                "parameter_residual_sd": pm.HalfNormal.dist(sigma=[0.2, 0.3, 0.5]),
            }
        },
    )
    before = model.prepared
    _assert_contract(
        before,
        calibration="ad2c44a5b083d3d3278faeb4e5b224f90541e521d8445561157b62e13d08e4ad",
        batch="b25e5363ea5a32e1036efe4857c09827879981b236ac862668a5939f61f1f6b5",
        native="348c53b58f9e9403872f85cce28fe763170fe115f66ba65c12a8a97ee921ad39",
        coords="e1f20c59834436a92dd33e65e607a0fed380f0b2cedfc63f3a8167977479b139",
        uses="1a2773d7c5553ba7b906571a24632554d48f72b35f487092106ca1c99ec0a7af",
        sizes=_POOLS_SIZES,
    )
    model.set_priors({"fc.TIRT.thresholds": pm.Normal.dist(mu=-0.3, sigma=0.8)})
    after = model.prepared
    _assert_contract(
        after,
        calibration="a475b9dbb59d57b77dd4fd4f314166ed73c08089fa5a3a5b9ad111494bfe9a59",
        batch="3e7a1517ee2cc0b857c6de4bab622a35ae2fe816f09890b22bd262874db88fef",
        native="d5bf1bcc7eee30be2dba82118b040f255491ce967ca9a99d806021c0f71413d8",
        coords="af293a87166776b7ffcdd4774f4a4e3ae739141bf425af0706fc7b92346d17c7",
        uses="7ecddfeefaf563f498df1c848dbd34d3e29b8431a59b1b4663c91efb691413ce",
        sizes={
            **_POOLS_SIZES,
            "parameter_uses": {"parameter_use": 29},
            "parameter_data/regression_coefficient": {"regression_coefficient_id": 2},
            "parameter_data/regression_sd": {"regression_sd_id": 2},
        },
    )
    for dim in ("regression_coefficient_id", "regression_sd_id"):
        assert_array_equal(before.coords[dim], [0, 1, 2])
        assert_array_equal(after.coords[dim], [0, 2])
    (original,) = before.parameters.regressions
    (remaining,) = after.parameters.regressions
    assert [t.pool_index.item() for t in original.targets] == [0, 1, 2, 0]
    assert [t.pool_index.item() for t in remaining.targets] == [0, 1, 0]
    assert [t.unit_indices for t in remaining.targets] == [(0,), (2,), (3,)]
    assert remaining.design.attrs["encoder"] is original.design.attrs["encoder"]
    coefficient, residual = remaining.blocks
    intercept = remaining.priors[coefficient.prior_role_index[0]]
    scale = remaining.priors[residual.prior_role]
    values = np.array([0.3, 0.6])
    assert_allclose(
        pm.logp(intercept, values).eval(), stats.norm.logpdf(values, [0.1, 0.7], [0.2, 0.5])
    )
    assert_allclose(pm.logp(scale, values).eval(), stats.halfnorm.logpdf(values, scale=[0.2, 0.5]))


def test_learned_pairwise_dif_with_fully_anchored_binding_and_replay():
    people = pd.DataFrame({"person_id": [1, 2, 3, 4], "site": ["A", "B", "C", "B"]})
    source = replace(_items(range(1, 5)), items={"a": {"model": fc.DichotomousIRT(kind="1PL")}})
    model = fc.Model(source)
    model.add_dif_terms(
        {"items.intercept": {"anchors": ["a"]}},
        person_data=people,
        formula="site",
        prior="pairwise_l1",
    )
    state = model.prepared
    _assert_contract(
        state,
        calibration="1ae3a5441e2ba5fd111b5b53381a4214234bb967b124b4aa896b50bc5767e5db",
        batch="3c0dc389203c761e9e485ed9e18deed24f05c9c8d65fcda5027f93f8db7050c5",
        native="01d387c7d6d0895ef66497e00de9538aff805fff44175c7be3912bb90c9e59c3",
        coords="582f14b461534cca2100f8ff1523c1d6722f89c98194d092d30157b74840d272",
        uses="326ae9a5a7a1c7cafb25dee629b6d4aa25a27635e2020889476b4f7d45daefc8",
        sizes=_DIF_SIZES,
    )
    scored = prepare_scoring(
        state,
        _items([6, 5]).responses,
        person_data=pd.DataFrame({"person_id": [5, 6], "site": ["C", "A"]}),
    )
    _assert_contract(
        scored,
        calibration="1ae3a5441e2ba5fd111b5b53381a4214234bb967b124b4aa896b50bc5767e5db",
        batch="442b57f05b391e3deaefccdecdc6bd2ce98b3d3a362856f63bbf4485188cb080",
        native="01d387c7d6d0895ef66497e00de9538aff805fff44175c7be3912bb90c9e59c3",
        coords="4f1f05c4e466b22026ac22890a8ed00cc6cee841db0f1ecbbbcf6fc05055092c",
        uses="326ae9a5a7a1c7cafb25dee629b6d4aa25a27635e2020889476b4f7d45daefc8",
        sizes={
            **_DIF_SIZES,
            "design": {**_DIF_SIZES["design"], "person": 2, "obs": 4, "observation_source": 4},
        },
    )
    for current in (state, scored):
        assert current.parameters.dif_anchors == {("intercept", "site"): ("a",)}
        (plan,) = current.parameters.person_effect_regressions
        (prior,) = plan.priors.values()
        assert isinstance(prior.owner.op, PairwiseL1RV)
        assert plan.dif_strength.squared
        assert isinstance(plan.dif_strength.prior.owner.op, pm.Gamma.rv_type)
        assert len(current.parameters.blocks_by_kind["item_intercept"]) == 2
        (target,) = plan.targets
        assert target.unit_indices == (1,)
        anchored, active = (
            next(s for s in b.slots if s.kind == "item_intercept") for b in current.batches
        )
        assert not anchored.effects
        assert_array_equal(active.effects[0].person, current.batches[1].person)
    training = state.parameters.person_effect_regressions[0].design
    replay = scored.parameters.person_effect_regressions[0].design
    assert replay.attrs["encoder"] is training.attrs["encoder"]
    assert_allclose(replay.X, training.X.values[[0, 2]])
    assert_allclose(replay.X, [[0.0, 0.0], [-np.sqrt(0.5), -np.sqrt(1.5)]])


def _gtum_responses(people):
    return fc.ResponseTable(
        pd.DataFrame(
            {
                "three": [[1, 2, 3]] * (len(people) - 1) + [None],
                "four": [[4, 3, 2, 1]] * (len(people) - 1) + [None],
            },
            index=people,
        ),
        format="block_wide",
    )


def test_gtum_person_block_effect_relabel_resize_and_incompatible_prior():
    source = fc.FCInput(
        "[traits]\nA ~ a c d f\nB ~ b e g\n[blocks]\n"
        "three ~ a b c\nfour ~ d e f g\nside + ~ a b c d e f g",
        _gtum_responses(["p", "q"]),
        model=fc.GTUM(block_effect=True),
    )
    state = fc.PreparedData.from_inputs(source)
    _assert_contract(
        state,
        calibration="664f7a779ac31cebba05dcd88bf89d9353526a49ae8cf6a153fcd0968a5f9561",
        batch="5810049471d2c3388fce124e3f597368265cef2fa6c6a5fed10f26a739bd2383",
        native="fbfa6c5316324889adb3f1a2b1ee412a6640eb6727083a61ad6ee242073a44b6",
        coords="3881c5d301fd1d97bed63dfb9f163636204b9c93113dc8e93983acf2809e0801",
        uses="167641a98193d62fc5c18a667ab33027b0b8f84c887ab35c5e52033af0087bc9",
        sizes=_GTUM_SIZES,
    )
    relabelled = prepare_scoring(state, _gtum_responses([7, 8]))
    _assert_contract(
        relabelled,
        calibration="664f7a779ac31cebba05dcd88bf89d9353526a49ae8cf6a153fcd0968a5f9561",
        batch="69fad3d8cb796cc88c0cccd5c63376ec14fc7b46de1056fc7b3486a93c63e452",
        native="fbfa6c5316324889adb3f1a2b1ee412a6640eb6727083a61ad6ee242073a44b6",
        coords="3863be8f80ec12ee87bc637883fcf44e7b211323256c9679bdf69be40202672b",
        uses="167641a98193d62fc5c18a667ab33027b0b8f84c887ab35c5e52033af0087bc9",
        sizes=_GTUM_SIZES,
    )
    resized = prepare_scoring(state, _gtum_responses([7, 8, 9]))
    _assert_contract(
        resized,
        calibration="664f7a779ac31cebba05dcd88bf89d9353526a49ae8cf6a153fcd0968a5f9561",
        batch="c4177fdf56ecc2ebcdf7e1ba101da7087d4a96edcab191d6aac07f0dc7110e95",
        native="fbfa6c5316324889adb3f1a2b1ee412a6640eb6727083a61ad6ee242073a44b6",
        coords="0d06ae50974b2b1a2f0e47c5fa731e750b54aae7b1ab997122c74cc858f43e3f",
        uses="a8532f2fe02df37d9a60e02608339951328fc933f1e20a9eb08d4e79f9883036",
        sizes={
            **_GTUM_SIZES,
            "design": {**_GTUM_SIZES["design"], "person": 3, "obs": 18, "observation_source": 18},
            "parameter_uses": {"parameter_use": 31},
            "parameter_data/person_block_effect": {"person_block_effect_id": 6},
        },
    )
    for current, labels in ((state, ["p", "q"]), (relabelled, [7, 8]), (resized, [7, 8, 9])):
        assert_array_equal(current.coords["person"], labels)
        count = len(labels)
        entries = current.parameters.layouts["person_block_effect"].entry_data
        assert_array_equal(entries.person_index, list(range(count)) * 2)
        assert_array_equal(entries.block_index, np.repeat([0, 1], count))
        assert current.cohort.person_keys[-1] not in current.observed_person_keys
        assert_array_equal(current.observed_data.administration_status.values[-2:], ["missing"] * 2)
        for index, batch in enumerate(current.batches):
            slot = next(s for s in batch.slots if s.kind == "person_block_effect")
            assert_array_equal(batch.person, np.repeat(range(count - 1), (3, 6)[index]))
            assert_array_equal(slot.entry_index, index * count + batch.person)
    assert (
        relabelled.parameters.layouts["person_block_effect"]
        is state.parameters.layouts["person_block_effect"]
    )
    vector = replace(
        source,
        model=fc.GTUM(
            block_effect=True,
            priors={
                "person_block_effect": pm.Normal.dist(mu=[0.1, 0.2], sigma=1),
            },
        ),
    )
    constrained = fc.PreparedData.from_inputs(vector)
    with pytest.raises(ValueError, match="shape|broadcast"):
        prepare_scoring(constrained, _gtum_responses([7, 8, 9]))


def test_statement_features_are_aligned_and_excluded_from_design():
    features = pd.DataFrame(
        {"statement_id": ["c", "a", "b"], "text": [None, "alpha", pd.NA], 7: [True, np.nan, 4]},
        dtype=object,
    )
    source = fc.FCInput(
        {"traits": {"A": list("ac"), "B": ["b"]}, "blocks": {"b": list("abc")}},
        fc.ResponseTable(pd.DataFrame({"b": [[1, 2, 3]]}, index=["p"]), format="block_wide"),
    )
    state = fc.PreparedData.from_inputs(replace(source, statement_features=features))
    _assert_contract(
        state,
        calibration="cea168a6da5e0c1d01684ff5d3b12ac8635e1f412f1de59c5cc25a9cffd20bfa",
        batch="b457cb0ac6ed2aaefef83fe08c75412f83d742f238b559daae801178692df354",
        native="b83cbfb30c4650e310405bf3405e737fa7231e9db4c21ee706da7d2d52b6142d",
        coords="eff0102821bb69d191e3b3a276eea490cb7984b49be58a580a4f2bc27905750f",
        uses="2f423e3412896c5315578e23605ae3fc5607e0921ee5015cd26b954e8f851aad",
        sizes={
            **_TWO_TRAIT_POPULATION,
            "design": {
                "unit": 1,
                "statement": 3,
                "pair": 0,
                "block": 1,
                "position": 3,
                "item": 0,
                "trait": 2,
                "trait_aux": 2,
                "population_group": 1,
                "person": 1,
                "obs": 1,
                "observation_source": 1,
            },
            "categories": {"category_entry": 0},
            "response_support/b0": {"b0_category": 6, "b0_component": 3},
            "parameter_uses": {"parameter_use": 6},
            "parameter_data/loading": {"loading_id": 3},
            "parameter_data/statement_intercept": {"statement_intercept_id": 3},
        },
    )
    plain = fc.PreparedData.from_inputs(source)
    assert plain.calibration_identity == state.calibration_identity
    columns = state.design.statement_features
    assert list(columns) == ["text", 7]
    assert columns["text"][0] == "alpha"
    assert_array_equal(pd.isna(columns["text"]), [False, True, True])
    assert pd.isna(columns[7][0])
    assert columns[7][1:].tolist() == [4, True]
    design = state.result_metadata["design"]
    assert "statement_features" not in design.attrs
    assert not any(name.startswith("statement_feature_") for name in design.variables)
    xr.testing.assert_identical(design, plain.result_metadata["design"])


def test_generation_schedule_round_trip():
    state = _mixed()
    schedule = fc.generation_schedule(fc.Model(state), [31, 30])
    template = prepare_generation(state, schedule)
    _assert_contract(
        template,
        calibration="c83f91f5a4a5a4c61f94b0f5363ada8fba0db8707b6dcc2d287f36f0289a9923",
        batch="75a76cdb4502c8c45b8ec8952055d557b80ff46a99c6e2694070f924b8e1ba1e",
        native="6ee7dbcd68da6ae6190ba28b9246c4bb05ab74314db7ed0b2572bb52f462c3ff",
        coords="0d8dd151d1cfb59a5e3df5d6d5b69c8b9a7d583220d681560c98f7c6bf8a8005",
        uses="2a3b58e2268f63fb9639377b26d8d36bf222deb6a6bd6fa2ba6777f0f3a04dff",
        sizes=_MIXED_SIZES,
    )
    answers = xr.Dataset({b.response_name: (b.obs_dim, [1, 0]) for b in template.batches})
    result = prepare_generated(template, answers)
    _assert_contract(
        result,
        calibration="c83f91f5a4a5a4c61f94b0f5363ada8fba0db8707b6dcc2d287f36f0289a9923",
        batch="0543bb075f976d28d0974ca110812b537bab02ddca83d10626b193dbd5c9d147",
        native="6ee7dbcd68da6ae6190ba28b9246c4bb05ab74314db7ed0b2572bb52f462c3ff",
        coords="0d8dd151d1cfb59a5e3df5d6d5b69c8b9a7d583220d681560c98f7c6bf8a8005",
        uses="2a3b58e2268f63fb9639377b26d8d36bf222deb6a6bd6fa2ba6777f0f3a04dff",
        sizes=_MIXED_SIZES,
    )
    assert_array_equal(schedule.schedule_person, [0, 0, 1, 1])
    assert_array_equal(schedule.schedule_unit, [0, 1, 0, 1])
    assert_array_equal(result.coords["person"], [31, 30])
    assert template.observations.purpose == "generate" and result.observations.purpose == "observed"
    assert all(b.y is None for b in template.batches)
    for batch in result.batches:
        assert_array_equal(batch.y, [1, 0])
    assert_array_equal(result.observed_data.response_status, ["answered"] * 4)
    assert_array_equal(result.design_dataset.observation_source_response_row_index, range(4))
    assert result.fixed_parameters is None


def test_input_mutation_and_prior_only_update_share_readonly_buffers():
    source = _items([1, 2])
    state = fc.PreparedData.from_inputs(source)
    _assert_items(state)
    source.design.loc[0, "trait"] = "changed"
    source.responses.frame.loc[1, "a"] = 0
    updated = prepare_priors(state, {"items.intercept": pm.Normal.dist(sigma=0.3)})
    _assert_items(updated)
    for current in (state, updated):
        assert_array_equal(current.coords["trait"], ["A", "B"])
        assert_array_equal(current.batches[0].y, [1, 1])
        assert not current.batches[0].y.flags.writeable
    for kind, layout in state.parameters.layouts.items():
        other = updated.parameters.layouts[kind]
        assert not layout.fixed.flags.writeable and not other.fixed.flags.writeable
        assert np.shares_memory(layout.fixed, other.fixed)
    for original, candidate in zip(state.batches, updated.batches, strict=True):
        for old, new in zip(original.slots, candidate.slots, strict=True):
            assert not old.entry_index.flags.writeable and not new.entry_index.flags.writeable
            assert np.shares_memory(old.entry_index, new.entry_index)


def test_failed_preparation_is_atomic():
    state = fc.PreparedData.from_inputs(_items([1, 2]))
    _assert_items(state)
    model = fc.Model(state)
    graph = model.build()
    before = model.idata.copy(deep=True)
    data = xr.DataTree.from_dict(
        {**state.result_metadata, "observed_data": state.observed_data}
    ).copy(deep=True)
    bad = {"items.intercept": pm.Normal.dist(), "items.typo": pm.Normal.dist()}
    features = pd.DataFrame({"item_id": list("ab"), "x": [1, 2], "twice": [2, 4]})
    regression = fc.Regression("x + twice", features, id="item_id")
    with pytest.raises(ValueError, match="typo"):
        prepare_priors(state, bad)
    with pytest.raises(ValueError, match="linearly dependent"):
        prepare_regressions(state, {("items", "intercept"): regression})
    with pytest.raises(ValueError, match="typo"):
        model.set_priors(bad)
    with pytest.raises(ValueError, match="linearly dependent"):
        model.add_regressions("items.intercept ~ x + twice", item_data=features)
    assert model.prepared is state and model.build() is graph
    xr.testing.assert_identical(model.idata, before)
    xr.testing.assert_identical(
        xr.DataTree.from_dict({**state.result_metadata, "observed_data": state.observed_data}), data
    )
    _assert_items(state)
