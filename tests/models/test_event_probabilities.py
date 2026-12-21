"""Independent enumeration checks row-specific partial ranking events and gradients."""

from itertools import combinations, permutations
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import logsumexp

from pyfcirt.models import mgppm, sequential
from pyfcirt.models.mgppm import MGPPMDistribution
from pyfcirt.models.sequential import GGUMRankDistribution, TwoPLRankDistribution
from tests.reference.rankings import order_arrays
from tests.reference.sequential import scalar_probabilities


def partition(patterns, pairs):
    """Enumerate binary signatures independently of the production adapter."""
    signatures = [tuple(int(p.index(a) < p.index(b)) for a, b in pairs) for p in patterns]
    events = sorted(set(signatures))
    return np.array([[signature == event for signature in signatures] for event in events])


def scalar_utilities(parameters, size, family):
    theta = parameters[: 4 * size].reshape(4, size)
    magnitude, intercept = parameters[4 * size : 6 * size].reshape(2, size)
    if family != "ggum":
        return theta * magnitude * np.where(np.arange(size) % 2, -1, 1) - intercept
    threshold = parameters[6 * size :]

    def log_cosh(x):
        return abs(x) + np.log1p(np.exp(-2 * abs(x))) - np.log(2)

    return np.array(
        [
            [
                -a * tau + log_cosh(a * (t - d) / 2) - log_cosh(3 * a * (t - d) / 2)
                for t, a, d, tau in zip(row, magnitude, intercept, threshold, strict=True)
            ]
            for row in theta
        ]
    )


def scalar_patterns(utilities, patterns, family):
    """Evaluate model equations with scalar loops, independent of event kernels."""
    result = []
    for row in utilities:
        if family == "mgppm":
            logits = [
                sum((len(p) - 1 - rank) * row[s] for rank, s in enumerate(p)) for p in patterns
            ]
            result.append(np.array(logits) - logsumexp(logits))
        else:
            result.append(
                [
                    sum(row[p[j]] - logsumexp([row[s] for s in p[j:]]) for j in range(len(p) - 1))
                    for p in patterns
                ]
            )
    return np.array(result)


@pytest.mark.parametrize("size", [2, 3, 4])
@pytest.mark.parametrize("family", ["mgppm", "two_pl", "ggum"])
def test_row_specific_partial_events_and_all_parameter_gradients(size, family):
    patterns = list(permutations(range(size)))
    partitions = [
        partition(patterns, list(combinations(range(size), 2))),
        partition(patterns, [(0, 1)]),
        partition(patterns, [(i, i + 1) for i in range(size - 1)]),
    ]
    membership = np.zeros((4, max(len(p) for p in partitions), len(patterns)), bool)
    for row, values in enumerate(partitions):
        membership[row, : len(values)] = values
    membership[3] = membership[0]
    point = np.r_[
        np.linspace(-0.8, 0.9, 4 * size), np.linspace(0.7, 1.3, size), np.linspace(-1.2, 1.1, size)
    ]
    if family == "ggum":
        point = np.r_[point, np.linspace(-0.4, 0.3, size)]
    selected = np.array([len(p) - 1 for p in partitions] + [len(partitions[0]) - 1])

    def reference(values):
        complete = scalar_patterns(scalar_utilities(values, size, family), patterns, family)
        return np.array(
            [
                [logsumexp(logs[mask]) for mask in masks]
                for logs, masks in zip(complete, membership, strict=True)
            ]
        )

    def production(values):
        theta = values[: 4 * size].reshape(4, size)
        loading, offset = values[4 * size : 5 * size], values[5 * size : 6 * size]
        if family != "ggum":
            loading = loading * jnp.where(jnp.arange(size) % 2, -1, 1)
        if family == "mgppm":
            return MGPPMDistribution.kernel(
                theta,
                loading,
                offset,
                scores=size - 1 - np.argsort(patterns, axis=-1),
                membership=membership,
            )
        cls = GGUMRankDistribution if family == "ggum" else TwoPLRankDistribution
        args = (values[6 * size :],) if family == "ggum" else ()
        return cls.kernel(
            theta, loading, offset, *args, orders=np.array(patterns), membership=membership
        )

    assert_allclose(production(jnp.array(point)), reference(point), atol=2e-13)

    def objective(x):
        return production(x)[jnp.arange(4), selected].sum()

    finite = []
    for delta in np.eye(len(point)) * 1e-5:
        hi, lo = reference(point + delta), reference(point - delta)
        finite.append((hi[np.arange(4), selected] - lo[np.arange(4), selected]).sum() / 2e-5)
    assert_allclose(jax.grad(objective)(jnp.array(point)), finite, atol=2e-9, rtol=2e-8)


@pytest.mark.parametrize("offset", [1e7, 1e8])
@pytest.mark.parametrize("family", [TwoPLRankDistribution, GGUMRankDistribution])
def test_sequential_large_common_offset_preserves_mass_and_gradient(offset, family):
    for size in (2, 3):
        orders = np.array(list(permutations(range(size))))
        first = orders[:, 0] == 0
        events = np.stack([first, ~first])

        def logs(utility, membership=None, orders=orders):
            zeros, ones = jnp.zeros_like(utility), jnp.ones_like(utility)
            args = (
                (zeros, ones, -utility)
                if family is TwoPLRankDistribution
                else (zeros, ones, zeros, -utility)
            )
            return family.kernel(*args, orders=orders, membership=membership)

        point = jnp.full(size, offset, dtype=jnp.float32)
        actual = logs(point)
        assert actual.dtype == jnp.float32
        assert_allclose(actual, -np.log(len(orders)), atol=3e-7)
        assert_allclose(jnp.exp(actual).sum(), 1, atol=2e-7)
        assert_allclose(logs(point), logs(jnp.zeros_like(point)), atol=2e-7)
        # Score of each choice is its indicator minus the suffix softmax.
        expected = np.zeros(orders.shape)
        for score, order in zip(expected, orders, strict=True):
            for k, winner in enumerate(order[:-1]):
                score[winner] += 1
                score[order[k:]] -= 1 / (size - k)
        assert_allclose(jax.jacrev(logs)(point), expected, atol=2e-7)
        assert_allclose(jnp.exp(logs(point, events)), [1 / size, 1 - 1 / size], atol=2e-7)
        assert_allclose(jax.jacrev(logs)(point, events)[0], expected[first].mean(0), atol=2e-7)


def test_sequential_suffix_ties_after_dominant_choice():
    from pyfcirt.models.sequential import sequential_log_probs

    orders = np.array(list(permutations(range(3))))
    point = jnp.array([1e8, 0.0, 0.0], dtype=jnp.float32)
    logs = sequential_log_probs(point, orders)
    assert_allclose(sequential_log_probs(point.astype(jnp.int32), orders), logs, atol=1e-7)
    assert_allclose(jnp.exp(logs), [0.5, 0.5, 0, 0, 0, 0], atol=1e-7)
    score = jax.grad(lambda x: sequential_log_probs(x, orders)[0])(point)
    assert_allclose(score, [0.0, 0.5, -0.5], atol=1e-7)


@pytest.mark.parametrize("size", [2, 3, 4])
@pytest.mark.parametrize("event", ["rank", "pick", "mole"])
def test_successive_choice_and_mgppm_event_aggregation(size, event):
    orders, _ = order_arrays(size)
    theta, loading = np.linspace(-0.6, 0.7, size), np.linspace(0.5, 1.3, size)
    intercept = np.linspace(-0.2, 0.4, size)
    utility = loading * theta - intercept
    if event == "rank":
        membership = np.eye(factorial(size), dtype=bool)
    elif event == "pick":
        membership = np.array([orders[:, 0] == item for item in range(size)])
    else:
        membership = np.array(
            [
                (orders[:, 0] == best) & (orders[:, -1] == worst)
                for best in range(size)
                for worst in range(size)
                if best != worst
            ]
        )
    complete = scalar_probabilities(utility)
    expected = np.array(
        [sum(p for p, keep in zip(complete, row, strict=True) if keep) for row in membership]
    )
    logs = sequential.sequential_log_probs(utility, orders, membership)
    assert_allclose(np.exp(logs), expected, atol=1e-12, rtol=1e-12)
    scores = np.argsort(orders, axis=-1)
    logits = np.array([sum(utility * score) for score in scores])
    complete = np.exp(logits - logsumexp(logits))
    expected = np.array(
        [sum(p for p, keep in zip(complete, row, strict=True) if keep) for row in membership]
    )
    assert_allclose(
        np.exp(
            mgppm.MGPPMDistribution.kernel(
                theta, loading, intercept, scores=scores, membership=membership
            )
        ),
        expected,
        atol=1e-12,
    )
