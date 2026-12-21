"""Native distribution exports, registration, shapes, densities and gradients."""

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from numpy.testing import assert_allclose
from scipy.special import expit, logsumexp
from scipy.stats import beta, norm

from pyfcirt.covariates.pairwise import PairwiseL1
from pyfcirt.models import dist, likert, mgppm, sequential
from pyfcirt.models.thurstonian import gtum, rank, tirt
from tests.reference.likert import subjective_log_probs
from tests.reference.rankings import order_arrays
from tests.reference.sequential import scalar_odds, scalar_probabilities
from tests.reference.thurstonian import gtum_log_probs, tirt_log_probs


def test_public_distribution_exports_use_native_classes():
    native = (
        PairwiseL1,
        likert.DichotomousIRTDistribution,
        likert.GGUMDistribution,
        likert.GPCMDistribution,
        sequential.GGUMRankDistribution,
        sequential.TwoPLRankDistribution,
        gtum.GTUMDistribution,
        mgppm.MGPPMDistribution,
        tirt.TIRTDistribution,
        rank.TIRTRankDistribution,
    )
    assert set(dist.__all__) == {klass.__name__ for klass in native}
    for klass in native:
        assert getattr(dist, klass.__name__) is klass


@pytest.mark.parametrize("family", ["mgppm", "sequential"])
@pytest.mark.parametrize("bad", ["patterns", "membership_type", "membership_count"])
def test_native_ranking_factories_reject_incoherent_event_support(family, bad):
    patterns = np.array([[0, 1], [1, 0]])
    membership = None
    if bad == "patterns":
        patterns = patterns[:1]
    elif bad == "membership_type":
        membership = np.ones((1, 2))
    else:
        membership = np.ones((1, 3), dtype=bool)
    factory = mgppm.MGPPMDistribution if family == "mgppm" else sequential.TwoPLRankDistribution
    support = {"scores" if family == "mgppm" else "orders": patterns}
    with pytest.raises(ValueError, match="patterns|counts|Boolean|pattern count"):
        factory.dist(np.zeros(2), np.ones(2), np.zeros(2), membership=membership, **support)


def test_native_sequential_requires_integer_orders_and_known_tensor_shapes():
    with pytest.raises(TypeError, match="integer"):
        sequential.TwoPLRankDistribution.dist(
            np.zeros(2), np.ones(2), np.zeros(2), orders=np.array([[0.0, 1.0], [1.0, 0.0]])
        )
    with pytest.raises(ValueError, match="shape"):
        sequential.TwoPLRankDistribution.dist(
            pt.matrix("unknown_shape"), np.ones(2), np.zeros(2), orders=np.array([[0, 1], [1, 0]])
        )


@pytest.mark.parametrize("family", ["tirt", "gtum"])
@pytest.mark.parametrize(
    "bad", ["link", "beta_precision", "category_precision", "thresholds", "beta_effect"]
)
def test_comparison_factories_enforce_link_specific_parameter_contracts(family, bad):
    kwargs = {"thresholds": np.array([0.0])}
    if family == "tirt":
        factory = tirt.TIRTDistribution
        args = (np.zeros(2), np.ones(2))
        kwargs.update(statement_effect=np.zeros(2), residual_variance=np.ones(2))
    else:
        factory = gtum.GTUMDistribution
        args = (np.zeros(2), np.ones(2), np.array([-1.0, 1.0]))
    if bad == "link":
        kwargs["link"] = "unsupported"
    elif bad in {"beta_precision", "beta_effect"}:
        kwargs["link"] = "beta_probit" if family == "tirt" else "beta_logit"
        if family == "tirt":
            kwargs.pop("statement_effect")
            kwargs.pop("residual_variance")
        if bad == "beta_effect":
            kwargs["precision"] = 2.0
            kwargs["statement_effect" if family == "tirt" else "person_block_effect"] = 1.0
    elif bad == "category_precision":
        kwargs["precision"] = 2.0
    else:
        kwargs["thresholds"] = np.array([])
    with pytest.raises((ValueError, TypeError)):
        factory.dist(*args, **kwargs)


@pytest.mark.parametrize("family", ["gpcm", "ggum"])
def test_single_item_factories_require_complete_category_axes(family):
    with pytest.raises(ValueError, match="category|threshold"):
        if family == "gpcm":
            likert.GPCMDistribution.dist(np.zeros(2), np.ones(2), np.zeros(1))
        else:
            likert.GGUMDistribution.dist(np.zeros(2), np.ones(2), np.ones(2), np.zeros(1))


@pytest.mark.parametrize("family", ["tirt", "gtum"])
@pytest.mark.parametrize("precision", [0.0, -2.0])
def test_comparison_beta_rejects_invalid_precision_in_direct_evaluation(family, precision):
    if family == "tirt":
        response = tirt.TIRTDistribution.dist(
            [0.0, 0.0], [1.0, 1.0], 0.0, link="beta_probit", precision=precision
        )
    else:
        response = gtum.GTUMDistribution.dist(
            [0.0, 0.0], [1.0, 1.0], [-1.0, 1.0], 0.0, link="beta_logit", precision=precision
        )
    with pytest.raises(ValueError, match="precision > 0"):
        response.eval()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"direction": 0.0}, "direction"),
        ({"thresholds": [0.2, 0.2]}, "thresholds must be strictly increasing"),
        ({"residual_variance": [-0.25, 1.0]}, "residual_variance > 0"),
    ],
)
def test_tirt_public_distribution_retains_model_constraints(options, message):
    parameters = {
        "thresholds": [0.0],
        "statement_effect": [0.0, 0.0],
        "residual_variance": [1.0, 1.0],
    }
    parameters.update(options)
    response = tirt.TIRTDistribution.dist([0.0, 0.0], [1.0, 1.0], **parameters)
    with pytest.raises(ValueError, match=message):
        pm.logp(response, 0).eval()


def test_gtum_beta_rejects_symbolic_block_effect():
    effect = pt.scalar("effect")
    response = gtum.GTUMDistribution.dist(
        [0.0, 0.0],
        [1.0, 1.0],
        [-1.0, 1.0],
        0.0,
        link="beta_logit",
        person_block_effect=effect,
        precision=10.0,
    )
    logp = pytensor.function([effect], pm.logp(response, 0.5))
    assert np.isfinite(logp(0.0))
    with pytest.raises(ValueError, match="person_block_effect"):
        logp(0.1)


CATEGORICAL = (
    "mgppm",
    "two_pl",
    "ggum_rank",
    "tirt_probit",
    "tirt_logit",
    "gtum",
    "normal_rank",
    "1pl",
    "2pl",
    "3pl",
    "4pl",
    "gpcm",
    "ggum",
)


BETA = ("tirt_beta_probit", "tirt_beta_logit", "gtum_beta")


GENERATION_CASES = ("gpcm", "tirt_beta_probit", "normal_rank")


def case(name, *, size=None, batch=False, ability=None, symbolic=None, observed=None):
    """Return a public dist and its independent probability/density reference.

    Batch rows deliberately differ, so transposed or silently repeated rows fail.
    Only scalar equations live here; the production JAX kernels are never references.
    """

    def construct(factory, *args, **kwargs):
        if observed is None:
            return factory.dist(*args, **kwargs)
        return factory("response", *args, observed=observed, dims="person", **kwargs)

    theta = np.array([[0.4, -0.2], [-0.5, 0.8]]) if batch else np.array([0.4, -0.2])
    loading, intercept = np.array([1.2, -0.7]), np.array([0.1, -0.3])
    locations, cuts = np.array([-0.6, 1.1]), np.array([-0.5, 0.8])
    if ability is not None:
        theta = np.array(ability)
    rows = theta if batch else theta[None, :]
    if symbolic is not None:
        theta = symbolic
    expected = []
    kwargs = {"size": size}
    if name == "mgppm":
        scores = np.array([[0, 2], [1, 1], [2, 0]])
        for row in rows:
            logits = [sum((loading * row - intercept) * score) for score in scores]
            expected.append(np.exp(logits - logsumexp(logits)))
        rv = construct(mgppm.MGPPMDistribution, theta, loading, intercept, scores=scores, **kwargs)
    elif name in {"two_pl", "ggum_rank"}:
        orders, _ = order_arrays(2)
        for row in rows:
            utility = (
                loading * row - intercept
                if name == "two_pl"
                else scalar_odds(row, abs(loading), locations, [-0.8, 0.3])
            )
            expected.append(scalar_probabilities(utility))
        if name == "two_pl":
            rv = construct(
                sequential.TwoPLRankDistribution, theta, loading, intercept, orders=orders, **kwargs
            )
        else:
            rv = construct(
                sequential.GGUMRankDistribution,
                theta,
                abs(loading),
                locations,
                [-0.8, 0.3],
                orders=orders,
                **kwargs,
            )
    elif name.startswith("tirt") or name.startswith("gtum"):
        is_beta = "beta" in name
        link = "probit" if "probit" in name else "logit"
        for row in rows:
            if name.startswith("tirt"):
                eta = sum(loading * row * [1, -1])
            else:
                utility = -(loading if is_beta else abs(loading)) * abs(row - locations)
                eta = utility[0] - utility[1]
            if is_beta:
                mean = norm.cdf(-(eta - 0.25)) if link == "probit" else expit(-(eta - 0.25))
                expected.append([mean * 7, (1 - mean) * 7])
            elif name.startswith("tirt"):
                eta = -(eta + 0.3 - (-0.1)) / np.sqrt(1.6)
                expected.append(np.exp(tirt_log_probs(eta, cuts / np.sqrt(1.6), link)))
            else:
                expected.append(np.exp(gtum_log_probs(-(eta + 0.35), cuts)))
        if name.startswith("tirt"):
            extra = (
                {"precision": 7}
                if is_beta
                else {"statement_effect": [0.3, -0.1], "residual_variance": [0.6, 1.0]}
            )
            rv = construct(
                tirt.TIRTDistribution,
                theta,
                loading,
                0.25 if is_beta else cuts,
                link=("beta_" if is_beta else "") + link,
                direction=-1,
                **extra,
                **kwargs,
            )
        else:
            extra = {"precision": 7} if is_beta else {"person_block_effect": 0.35}
            rv = construct(
                gtum.GTUMDistribution,
                theta,
                loading if is_beta else abs(loading),
                locations,
                0.25 if is_beta else cuts,
                link="beta_logit" if is_beta else "logit",
                direction=-1,
                **extra,
                **kwargs,
            )
    elif name == "normal_rank":
        orders, contrasts = order_arrays(2)
        for row in rows:
            mean = loading * row + intercept
            p = norm.cdf((mean[0] - mean[1]) / np.sqrt(1.6))
            expected.append([p, 1 - p])
        rv = construct(
            rank.TIRTRankDistribution,
            theta[..., None],
            loading[:, None],
            intercept,
            [0.6, 1.0],
            orders=orders,
            contrasts=contrasts,
            n_points=128,
            **kwargs,
        )
    elif name in {"1pl", "2pl", "3pl", "4pl"}:
        slopes = np.ones(2) if name == "1pl" else loading
        lower, upper = (0.15 if name in {"3pl", "4pl"} else 0), (0.9 if name == "4pl" else 1)
        for row in rows:
            p = lower + (upper - lower) * expit(sum(slopes * row) - 0.3)
            expected.append([1 - p, p])
        rv = construct(
            likert.DichotomousIRTDistribution,
            theta,
            slopes,
            0.3,
            lower=lower,
            upper=upper,
            **kwargs,
        )
    elif name == "gpcm":
        offsets = np.array([0, 0.7, -0.5])
        for row in rows:
            logits = np.array([k * sum(row * loading) + offset for k, offset in enumerate(offsets)])
            expected.append(np.exp(logits - logsumexp(logits)))
        rv = construct(likert.GPCMDistribution, theta, loading, offsets, **kwargs)
    elif name == "ggum":
        # A unidimensional subjective-state reference gives a distinct derivation.
        for row in rows:
            expected.append(np.exp(subjective_log_probs(row[0], 1.2, -0.6, [0, -1.1, -0.4])))
        rv = construct(
            likert.GGUMDistribution, theta[..., :1], [1.2], [-0.6], [0, -1.1, -0.4], **kwargs
        )
    else:
        raise AssertionError(name)
    expected = np.array(expected)
    return rv, expected if batch else expected[0]


@pytest.mark.parametrize("name", CATEGORICAL)
@pytest.mark.parametrize("batch", [False, True])
def test_native_categorical_density_and_support(name, batch):
    rv, probabilities = case(name, batch=batch)
    category_count = probabilities.shape[-1]
    values = np.arange(category_count)[:, None] if batch else np.arange(category_count)
    actual = pm.logp(rv, values).eval()
    assert_allclose(actual, np.log(probabilities).T, atol=2e-7, rtol=2e-7)
    assert_allclose(probabilities.sum(axis=-1), 1, atol=1e-12)
    invalid = np.array([-1, category_count])
    if batch:
        invalid = invalid[:, None]
    assert np.isneginf(pm.logp(rv, invalid).eval()).all()


@pytest.mark.parametrize("name", BETA)
@pytest.mark.parametrize("batch", [False, True])
def test_native_beta_density_and_support(name, batch):
    rv, shapes = case(name, batch=batch)
    values = np.array([0.13, 0.55, 0.91])
    if batch:
        values = values[:, None]
    expected = beta.logpdf(values, shapes[..., 0], shapes[..., 1])
    assert_allclose(pm.logp(rv, values).eval(), expected, atol=2e-7, rtol=2e-7)
    invalid = np.array([-0.1, 1.1])[:, None] if batch else np.array([-0.1, 1.1])
    assert np.isneginf(pm.logp(rv, invalid).eval()).all()


@pytest.mark.parametrize("name", GENERATION_CASES)
@pytest.mark.parametrize(
    "size,batch,shape", [(None, True, (2,)), (3, False, (3,)), ((2, 2), True, (2, 2))]
)
def test_native_random_size_batch_and_support(name, size, batch, shape):
    rv, expected = case(name, size=size, batch=batch)
    draws = pm.draw(rv, draws=2, random_seed=812, mode="FAST_COMPILE")
    assert draws.shape == (2, *shape)
    if name in BETA:
        assert np.all((draws > 0) & (draws < 1))
    else:
        assert np.issubdtype(draws.dtype, np.integer)
        assert np.all((draws >= 0) & (draws < expected.shape[-1]))


@pytest.mark.parametrize("name", ["mgppm", "normal_rank", "tirt_beta_probit"])
def test_native_mixture_and_observed_registration(name):
    component, reference = case(name)
    other = (
        pm.Beta.dist(2, 3)
        if name in BETA
        else pm.Categorical.dist(p=np.ones(len(reference)) / len(reference))
    )
    values = np.array([0.2, 0.7]) if name in BETA else np.array([0, 1])
    density = beta.pdf(values, *reference) if name in BETA else reference[values]
    other_density = beta.pdf(values, 2, 3) if name in BETA else np.ones(2) / len(reference)
    with pm.Model() as model:
        pm.Mixture("response", w=[0.3, 0.7], comp_dists=[component, other], observed=values)
    assert len(model.observed_RVs) == 1
    assert_allclose(
        model.compile_logp(mode="FAST_COMPILE")({}),
        np.log(0.3 * density + 0.7 * other_density).sum(),
        atol=2e-7,
        rtol=2e-7,
    )
    draws = pm.draw(model["response"], draws=2, random_seed=91, mode="FAST_COMPILE")
    assert draws.shape == (2, 2)


@pytest.mark.parametrize("name", CATEGORICAL + BETA)
def test_native_theta_gradient_matches_independent_density_difference(name):
    theta = pt.vector("theta", shape=(2,))
    point = np.array([0.4, -0.2])
    rv, _ = case(name, symbolic=theta)
    value = 0.55 if name in BETA else 1
    target = pm.logp(rv, value)
    evaluate = pytensor.function([theta], pt.grad(target, theta), mode="FAST_COMPILE")

    def reference(x):
        _, expected = case(name, ability=x)
        return beta.logpdf(value, *expected) if name in BETA else np.log(expected[value])

    finite = [
        (reference(point + delta) - reference(point - delta)) / 2e-5 for delta in np.eye(2) * 1e-5
    ]
    assert_allclose(evaluate(point), finite, atol=2e-8, rtol=2e-7)


@pytest.mark.parametrize("name", GENERATION_CASES)
def test_named_observations_preserve_native_registration_and_coordinates(name):
    observed = np.array([0.2, 0.7]) if name in BETA else np.array([0, 1])
    with pm.Model(coords={"person": ["p", "q"]}) as model:
        rv, _ = case(name, batch=True, observed=observed)
        assert model.observed_RVs == [rv]
        assert model.named_vars_to_dims["response"] == ("person",)
        generated = pm.sample_prior_predictive(draws=2, random_seed=92)
    draws = generated["prior_predictive"]["response"]
    assert draws.dims == ("chain", "draw", "person")
    assert draws.shape == (1, 2, 2)
    assert draws.person.values.tolist() == ["p", "q"]


def test_named_distribution_uses_native_shape_and_rejects_conflicting_size():
    with pm.Model():
        rv = likert.GPCMDistribution("rating", [0.2], [1.0], [0, 0.1, -0.2], shape=3)
    assert pm.draw(rv, random_seed=4).shape == (3,)
    with pytest.raises(ValueError, match="only one"):
        likert.GPCMDistribution.dist([0.2], [1.0], [0, 0.1], shape=3, size=2)
