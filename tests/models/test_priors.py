"""Native prior validation, symbolic rebinding and normalized densities."""

from dataclasses import replace

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from numpy.testing import assert_allclose
from pytensor.graph.traversal import ancestors
from scipy.stats import multivariate_normal, norm, t

import pyfcirt as fc
from pyfcirt.models.priors import bind_prior, prior_shape, same_prior, subset_prior, validate_prior
from tests.factories.inputs import graded_input, rebind_prior


@pytest.mark.parametrize("law", ["Normal", "StudentT", "HalfNormal", "HalfStudentT"])
def test_native_array_parameters_survive_records_and_match_density_and_gradient(law):
    mu, sigma = np.array([-0.3, 0.7]), np.array([0.4, 1.2])
    kwargs = {"sigma": sigma}
    if not law.startswith("Half"):
        kwargs["mu"] = mu
    if "StudentT" in law:
        kwargs["nu"] = np.array([4.0, 7.0])
    prior = getattr(pm, law).dist(**kwargs)
    validate_prior(prior, role="coefficient_or_scale", domain="real", shape=(2,))
    restored = rebind_prior(prior)
    assert same_prior(prior, restored)
    assert type(restored.owner.op) is type(prior.owner.op)
    assert prior_shape(prior) == ((2,), ())
    x = pt.dvector("x")
    density = pm.logp(restored, x).sum()
    evaluate = pytensor.function([x], [density, pt.grad(density, x)], mode="FAST_COMPILE")
    point = np.array([0.2, 1.1])
    center = 0 if law.startswith("Half") else mu
    delta = point - center
    if "StudentT" in law:
        nu = kwargs["nu"]
        expected = t.logpdf(point, nu, loc=center, scale=sigma)
        gradient = -(nu + 1) * delta / (nu * sigma**2 + delta**2)
    else:
        expected = norm.logpdf(point, loc=center, scale=sigma)
        gradient = -delta / sigma**2
    if law.startswith("Half"):
        expected += np.log(2)
    actual, actual_gradient = evaluate(point)
    assert_allclose(actual, expected.sum(), atol=1e-12)
    assert_allclose(actual_gradient, gradient, atol=1e-12)


@pytest.mark.parametrize(
    "prior, domain",
    [
        (pm.Normal.dist(), "unit"),
        (pm.Normal.dist(), "correlation"),
        (pm.Bernoulli.dist(p=0.5), "real"),
    ],
)
def test_native_domain_validation_never_samples(prior, domain, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Support must be established without drawing samples")

    monkeypatch.setattr(pm, "draw", forbidden)
    with pytest.raises(ValueError):
        validate_prior(prior, role="test", domain=domain, shape=())


def test_native_prior_folds_a_constant_graph_input_and_binds_its_original_law(monkeypatch):
    from pytensor.compile.builders import OpFromGraph

    from pyfcirt.data import prepare

    input_value = pt.dscalar()
    double = OpFromGraph([input_value], [2 * input_value])
    prior = pm.Normal.dist(mu=double(pt.constant(0.3, dtype="float64")), sigma=0.8)
    source = fc.load_example("single_binary", model="DichotomousIRT", n_persons=1).data
    model = fc.Model(source)
    previous = model.prepared

    compiled = []
    compile_parameters = prepare.compile_parameters

    def record_compilation(*args, **kwargs):
        assert kwargs["prev_plan"] is previous.parameters
        plan = compile_parameters(*args, **kwargs)
        compiled.append(plan)
        return plan

    def reject_encoding(*args, **kwargs):
        pytest.fail("A prior edit must reuse the observation plan")

    monkeypatch.setattr(prepare, "compile_parameters", record_compilation)
    monkeypatch.setattr(prepare, "encode_observations", reject_encoding)
    model.set_priors({"items.intercept": prior})
    assert len(compiled) == 1 and model.prepared.parameters is compiled[0]
    assert model.prepared.observations is previous.observations
    assert model.prepared.parameters.uses.identical(previous.parameters.uses)
    assert model.prepared.observed_data.identical(previous.observed_data)
    assert "mu=0.6" in model.summary()
    native = model.build()
    (intercept,) = set(native.free_RVs).intersection(ancestors([native["item_intercept"]]))
    density = pm.logp(intercept, pt.full(intercept.type.shape, 0.4)).eval()
    assert_allclose(density, norm.logpdf(0.4, loc=0.6, scale=0.8), atol=1e-12)


def test_native_templates_are_unnamed_and_have_constant_parameters():
    with pm.Model():
        named = pm.Normal("named")
        dependent = pm.Normal.dist(mu=named)
    with pytest.raises(ValueError, match="unnamed"):
        validate_prior(named, role="coefficient", domain="real", shape=())
    with pytest.raises(ValueError, match="random ancestors"):
        validate_prior(dependent, role="coefficient", domain="real", shape=())
    with pytest.raises(TypeError, match="native"):
        validate_prior("Normal", role="coefficient", domain="real", shape=())
    shared = pytensor.shared(np.arange(3.0), shape=(None,))
    with pytest.raises(ValueError, match="requires constant native parameters"):
        validate_prior(pm.Normal.dist(mu=shared), role="coefficient", domain="real", shape=(3,))


def test_joint_event_retains_covariance_and_rejects_partial_replacement():
    mean = np.array([0.2, -0.4])
    covariance = np.array([[1.0, 0.6], [0.6, 2.0]])
    prior = pm.MvNormal.dist(mu=mean, cov=covariance)
    validate_prior(prior, role="joint", domain="real", shape=(3, 2))
    assert prior_shape(prior) == ((), (2,))
    restored = rebind_prior(prior)
    point = np.array([[0.3, -0.2], [1.0, 0.7], [-0.5, 0.4]])
    actual = pytensor.function([], pm.logp(restored, point), mode="FAST_COMPILE")()
    assert_allclose(actual, multivariate_normal.logpdf(point, mean, covariance), atol=1e-12)
    with pytest.raises(ValueError, match="joint event"):
        validate_prior(prior, role="joint", domain="real", shape=(3,))
    with pytest.raises(ValueError, match="whole block"):
        subset_prior(prior, [0], (2,))
    assert subset_prior(prior, [0, 1], (2,)) is prior


def test_native_binding_has_independent_rngs_without_mutating_template():
    template = pm.Normal.dist(mu=np.array([0.1, 0.5]), sigma=0.7)
    before = rebind_prior(template)
    with pm.Model():
        left = bind_prior(template, name="left", shape=(2,))
        right = bind_prior(template, name="right", shape=(2,))
    assert template.name is None and same_prior(template, before)
    assert left is not right and left is not template
    rngs = [rv.owner.inputs[0] for rv in (template, left, right)]
    assert len({id(rng) for rng in rngs}) == 3
    left_draws, right_draws = pm.draw([left, right], draws=5, random_seed=93)
    assert left_draws.shape == right_draws.shape == (5, 2)
    assert not np.array_equal(left_draws, right_draws)


def test_symbolic_law_restriction_comes_from_the_native_graph():
    prior = pm.Interpolated.dist(
        x_points=np.array([-2.0, 0.0, 2.0]), pdf_points=np.array([0.1, 0.4, 0.1])
    )
    validate_prior(prior, role="ordinary", domain="real", shape=(2,))
    assert same_prior(prior, rebind_prior(prior))
    source = replace(
        graded_input("equal"),
        model=fc.TIRT(loading_anchors={"a": 1.0, "b": 1.0}),
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    model.set_priors({"fc.thresholds": prior})
    with pytest.raises(AttributeError, match="object has no attribute 'data'"):
        model.build().logp()


@pytest.mark.parametrize("family", ["beta", "uniform"])
def test_four_pl_native_truncation_preserves_itemwise_density_and_gradient(family):
    from scipy.stats import beta

    source = fc.load_example("single_binary", model=fc.DichotomousIRT(kind="4PL")).data
    model = fc.Model(source)
    count = model.prepared.design_dataset.sizes["item"]
    lower = np.linspace(0.12, 0.32, count)
    if family == "beta":
        alpha = np.linspace(2.0, 4.0, count)
        shape_b = np.linspace(1.0, 2.0, count)
        model.set_priors({"items.upper_asymptote": pm.Beta.dist(alpha=alpha, beta=shape_b)})
        point = lower + (1 - lower) * 0.45
        expected = beta.logpdf(point, alpha, shape_b) - beta.logsf(lower, alpha, shape_b)
        derivative = (alpha - 1) / point - (shape_b - 1) / (1 - point)
    else:
        floor, ceiling = np.linspace(0.05, 0.4, count), np.linspace(0.7, 0.9, count)
        model.set_priors(
            {
                "items.lower_asymptote": pm.Uniform.dist(lower=0.01, upper=0.5),
                "items.upper_asymptote": pm.Uniform.dist(lower=floor, upper=ceiling),
            }
        )
        width = ceiling - np.maximum(lower, floor)
        point = ceiling - width * 0.55
        expected, derivative = -np.log(width), np.zeros(count)
    graph = pm.do(model.build(), {"lower_asymptote": lower}, make_interventions_shared=False)
    (upper,) = set(graph.free_RVs).intersection(ancestors([graph["upper_asymptote"]]))
    value = pt.dvector("upper_value", shape=(count,))
    logp = pm.logp(upper, value)
    evaluate = pytensor.function([value], [logp, pt.grad(logp.sum(), value)])
    actual, gradient = evaluate(point)
    assert_allclose(actual, expected)
    assert_allclose(gradient, derivative)


def test_native_open_truncation_bounds_and_batch_subsets_preserve_parameters():
    prior = pm.TruncatedNormal.dist(
        mu=np.array([0.2, 0.8, 1.1]), sigma=np.array([0.5, 0.9, 1.4]), lower=0
    )
    validate_prior(prior, role="scale", domain="real", shape=(3,))
    assert same_prior(prior, rebind_prior(prior))
    subset = subset_prior(prior, [2, 0], (3,))
    expected = pm.TruncatedNormal.dist(mu=[1.1, 0.2], sigma=[1.4, 0.5], lower=0, shape=2)
    point = np.array([0.6, 0.4])
    actual = pytensor.function([], pm.logp(subset, point), mode="FAST_COMPILE")()
    reference = pytensor.function([], pm.logp(expected, point), mode="FAST_COMPILE")()
    assert_allclose(actual, reference, atol=1e-12)


@pytest.mark.parametrize("side", [-1, 1])
def test_truncated_normal_extreme_location_scale_gradients(side):
    from scipy.stats import truncnorm

    mu, sigma = pt.dscalars("mu", "sigma")
    bounds = {"lower": 0} if side == 1 else {"upper": 0}
    x = side * 0.03
    logp = pm.logp(pm.TruncatedNormal.dist(mu=mu, sigma=sigma, **bounds), np.float64(x))
    evaluate = pytensor.function([mu, sigma], [logp, *pt.grad(logp, [mu, sigma])])
    location, scale = -side * 40.0, 1.25

    def reference(loc, sd):
        a, b = (0, np.inf) if side == 1 else (-np.inf, 0)
        return truncnorm.logpdf(x, (a - loc) / sd, (b - loc) / sd, loc=loc, scale=sd)

    h = 1e-4
    expected = [
        reference(location, scale),
        (reference(location + h, scale) - reference(location - h, scale)) / (2 * h),
        (reference(location, scale + h) - reference(location, scale - h)) / (2 * h),
    ]
    assert_allclose(evaluate(location, scale), expected, rtol=1e-5, atol=1e-8)


def test_four_pl_truncated_beta_tail_normalizer_and_lower_gradient():
    import pandas as pd
    from pytensor.graph.replace import graph_replace
    from scipy.special import logit
    from scipy.stats import beta

    source = fc.ItemInput(
        {"traits": {"A": ["a", "b"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": [1, 1], "item_id": ["a", "b"], "response": [1, 0]}),
            format="item_long",
        ),
        model=fc.DichotomousIRT(
            kind="4PL",
            priors={
                "lower_asymptote": pm.Uniform.dist(0, 1),
                "upper_asymptote": pm.Beta.dist(alpha=2, beta=10),
            },
        ),
    )
    graph = fc.Model(source).build()
    free = set(graph.free_RVs)
    lower = graph["lower_asymptote"]
    (c_rv,) = free.intersection(ancestors([lower]))
    (d_rv,) = free.intersection(ancestors([graph["upper_asymptote"]], blockers=[lower]))
    c = pt.dvector("lower", shape=(2,))
    d = pt.dvector("upper", shape=(2,))
    natural = graph_replace(pm.logp(d_rv, d), replace={lower: c})
    c0 = np.array([0.99, 0.999])
    d0 = (1 + c0) / 2
    expected = beta.logpdf(d0, 2, 10) - beta.logsf(c0, 2, 10)
    slope = np.exp(beta.logpdf(c0, 2, 10) - beta.logsf(c0, 2, 10))
    for mode in ("FAST_COMPILE", "JAX"):
        evaluate = pytensor.function([c, d], [natural, pt.grad(natural.sum(), c)], mode=mode)
        value, gradient = evaluate(c0, d0)
        assert_allclose(value, expected, atol=2e-11)
        assert_allclose(gradient, slope, rtol=1e-10)
        assert np.isneginf(evaluate(c0, c0 - 0.001)[0]).all()

    # Check the entire transformed model, including the moving Jacobian and response.
    point = graph.initial_point(random_seed=51)
    c_name, d_name = (graph.rvs_to_values[rv].name for rv in (c_rv, d_rv))
    point[c_name], point[d_name] = logit(c0), np.zeros_like(d0)
    logp = graph.compile_logp(mode="JAX")
    gradient = graph.compile_dlogp(vars=[c_rv, d_rv], mode="JAX")(point)
    finite = []
    for name in (c_name, d_name):
        for step in np.eye(2) * 1e-5:
            right = logp({**point, name: point[name] + step})
            left = logp({**point, name: point[name] - step})
            finite.append((right - left) / 2e-5)
    assert_allclose(gradient, finite, rtol=2e-6, atol=2e-6)

    fixed = pm.do(graph, {lower: c0}, make_interventions_shared=False)
    draws = pm.draw(fixed["upper_asymptote"], draws=1024, random_seed=43)
    assert np.all((draws > c0) & (draws < 1))
    conditional_survival = np.exp(beta.logsf(draws, 2, 10) - beta.logsf(c0, 2, 10))
    assert_allclose(conditional_survival.mean(0), 0.5, atol=0.035)


def test_native_interval_coordinates_retain_supplied_endpoint_dtype():
    from pyfcirt.data.projection import identity_digest
    from pyfcirt.models.priors import prior_coordinates

    def identity(lower):
        prior = pm.TruncatedNormal.dist(lower=lower)
        return identity_digest(prior_coordinates(prior, noncentered=False))

    assert identity(np.float32(0.25)) != identity(np.float64(0.25))
    assert identity(np.float64(0.25)) != identity(np.float64(0.5))


def test_prior_preparation_reentry_and_exception_restoration():
    from pyfcirt.models.priors import PriorPreparation

    outer = PriorPreparation()
    with outer:
        original = PriorPreparation.default(pm.Normal.dist)
        with pytest.raises(RuntimeError, match="re-enter"), outer:
            pytest.fail("re-entry must fail before replacing the context")
        with pytest.raises(LookupError), PriorPreparation():
            assert PriorPreparation.default(pm.Normal.dist) is not original
            with pytest.raises(RuntimeError, match="re-enter"), outer:
                pytest.fail("re-entry through a nested context")
            raise LookupError
        assert PriorPreparation.default(pm.Normal.dist) is original
    assert PriorPreparation.default(pm.Normal.dist) is not original
    with pytest.raises(LookupError), outer:
        raise LookupError
    assert PriorPreparation.default(pm.Normal.dist) is not original
