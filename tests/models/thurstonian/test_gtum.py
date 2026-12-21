"""GTUM likelihoods against the executed Stan reference and stable scalar law."""

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from pyfcirt.models.thurstonian.gtum import GTUMDistribution


def test_original_executed_stan_binary_and_graded_likelihood_values():
    from tests.reference import load_reference_json
    from tests.reference.thurstonian import gtum_log_probs

    reference = load_reference_json("gtum_stan_likelihood.json")
    groups = {group["name"]: group for group in reference["groups"]}
    pairs = reference["conventions"]["pairs_zero_based"]
    contract = reference["numerical_contract"]

    for row in reference["results"]:
        group = groups[row["group"].removesuffix("_whole")]
        original = row.get("original", row.get("whole"))
        person = row["person"]
        pair = row["pair"]
        index = np.array(pairs[pair])
        # Use the field names in the original Stan fixture.
        thresholds = group[f"{row['kind']}_thresholds"][pair]
        actual = GTUMDistribution.kernel(
            jnp.array(group["theta"][person])[index],
            jnp.array(group["loading"])[index],
            jnp.array(group["location"])[index],
            jnp.array(thresholds),
            group["native_person_block_effect"][person],
            1.0,
        )
        production = actual[row["category"]]
        assert_allclose(
            np.exp(production),
            np.exp(original),
            atol=contract["probability_atol"],
            rtol=contract["probability_rtol"],
        )
        low, high = contract["binary_well_conditioned_probability"]
        if row["kind"] == "graded" or low <= np.exp(original) <= high:
            assert_allclose(
                production,
                original,
                atol=contract["strict_log_atol"],
                rtol=contract["strict_log_rtol"],
            )
        # The author subtracts inv_logit from one; the stable scalar law retains tails.
        utility = -np.array(group["loading"])[index] * np.abs(
            np.array(group["theta"][person])[index] - np.array(group["location"])[index]
        )
        eta = utility[0] - utility[1] + group["native_person_block_effect"][person]
        stable = gtum_log_probs(eta, thresholds)[row["category"]]
        assert_allclose(production, stable, atol=contract["independent_stable_log_atol"], rtol=0)
