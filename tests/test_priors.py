"""Native prior declarations, faithful records and independent graph ownership."""

from dataclasses import replace

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from numpy.testing import assert_allclose
from pymc.distributions.shape_utils import rv_size_is_none
from pytensor.graph.traversal import ancestors
from scipy.stats import multivariate_normal, norm, t

import pyfcirt as fc
from pyfcirt.models.priors import (
    bind_prior,
    prior_shape,
    prior_with_parameters,
    require_proper,
    same_prior,
    subset_prior,
    validate_prior,
)
from tests.data.test_schema import graded_input
from tests.helpers import mixed_inputs


def _callback_dist(prior):
    """Exercise symbolic rebinding using the original operator."""
    op, node = prior.owner.op, prior.owner
    size = op.size_param(node)
    return prior_with_parameters(
        prior, *op.dist_params(node), size=None if rv_size_is_none(size) else size
    )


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
    restored = _callback_dist(prior)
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


@pytest.mark.parametrize("sigma", [-1.0, np.nan])
def test_ordinary_prior_arguments_are_validated_by_native_logp(sigma):
    source = fc.load_example("single_binary", model="DichotomousIRT", n_persons=1).data
    model = fc.Model(fc.PreparedData.from_inputs(source))
    model.set_priors({"items.intercept": pm.Normal.dist(sigma=sigma)})
    native = model.build()
    assert np.isneginf(native.compile_logp()(native.initial_point()))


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


def test_direct_precision_prior_is_used_without_support_preflight():
    source = replace(
        graded_input(0.25, beta=True),
        design="[traits]\nA~ a\nB~ b\n[blocks]\ngraded ~ a b\nside +~ a\nside -~ b",
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    model.set_priors({"fc.response_precision": pm.Normal.dist(mu=3, sigma=1)})
    native = model.build()
    (precision,) = set(native.free_RVs).intersection(ancestors([native["response_precision"]]))
    logp = native.compile_logp()
    point = native.initial_point()
    assert np.isfinite(logp(point))
    point[precision.name] = np.asarray(-1.0)
    assert np.isneginf(logp(point))


@pytest.mark.parametrize("law", [pm.Flat, pm.HalfFlat])
def test_improper_laws_are_rejected_for_proper_roles(law):
    with pytest.raises(ValueError, match="proper"):
        require_proper(law.dist(), role="scale")


@pytest.mark.parametrize(
    "prior", [pm.Beta.dist(alpha=2, beta=3), pm.Uniform.dist(lower=0.1, upper=0.9)]
)
def test_unit_support_accepts_native_bounded_priors(prior):
    validate_prior(prior, role="asymptote", domain="unit", shape=(2,))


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
    restored = _callback_dist(prior)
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
    before = _callback_dist(template)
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
    assert same_prior(prior, _callback_dist(prior))
    source = replace(
        graded_input("equal"),
        model=fc.TIRT(loading_anchors={"a": 1.0, "b": 1.0}),
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    model.set_priors({"fc.thresholds": prior})
    with pytest.raises(AttributeError, match="object has no attribute 'data'"):
        model.build().logp()


def test_unknown_roles_and_non_native_values_fail_at_declaration():
    with pytest.raises(ValueError, match="Unknown prior"):
        fc.MGPPM(priors={"nonexistent": pm.Normal.dist()})
    with pytest.raises(TypeError):
        fc.MGPPM(priors={"ranking_intercept": "Normal"})
    assert not hasattr(fc, "Prior")


def test_signed_loading_warns_and_preserves_the_declared_density():
    source = mixed_inputs()[0]
    template = pm.Normal.dist(sigma=0.7)
    spec = fc.MGPPM(priors={"loading_magnitude": template})
    with pytest.warns(fc.IdentificationWarning):
        state = fc.PreparedData.from_inputs(replace(source, model=spec))
    (loading,) = state.parameters.blocks_by_kind["loading"]
    record = loading.priors["loading_magnitude"]
    assert same_prior(record, template)


def test_model_summary_exposes_native_prior_and_reference_without_refreezing():
    model = fc.Model(fc.PreparedData.from_inputs(mixed_inputs()[0]))
    text = model.summary()
    assert isinstance(text, str)
    assert "Normal" in text and "MGPPM" in text


@pytest.mark.parametrize(
    "constructor, options, error",
    [
        (fc.TIRT, {"link": "identity"}, ValueError),
        (fc.TIRT, {"residuals": "none"}, ValueError),
        (fc.TIRT, {"statement_effect_parameterization": "other"}, ValueError),
        (fc.GTUM, {"link": "probit"}, ValueError),
        (fc.GTUM, {"block_effect": 1}, TypeError),
        (fc.GTUM, {"link": "beta_logit", "block_effect": True}, ValueError),
        (fc.DichotomousIRT, {"kind": "5PL"}, ValueError),
        (fc.PopulationSpec, {"regression_by_group": 1}, TypeError),
        (fc.PopulationSpec, {"theta_residual_scale": "free"}, ValueError),
    ],
)
def test_model_declarations_reject_unsupported_options(constructor, options, error):
    with pytest.raises(error):
        constructor(**options)


@pytest.mark.parametrize(
    "spec, active, message",
    [
        (
            fc.MGPPM(priors={"graded_intercept": pm.Normal.dist()}),
            {"ranking_intercept"},
            "inactive roles",
        ),
        (fc.TIRT(link="beta_probit"), {"response_precision"}, "Explicit priors required"),
    ],
)
def test_resolved_priors_require_exactly_the_active_roles(spec, active, message):
    from pyfcirt.models.specification import resolve_spec

    with pytest.raises(ValueError, match=message):
        resolve_spec(spec, active_roles=frozenset(active))


def test_beta_gtum_uses_its_documented_loading_prior_scale():
    from pyfcirt.models.specification import resolve_spec

    resolved = resolve_spec(
        fc.GTUM(link="beta_logit"), active_roles=frozenset({"loading_magnitude"})
    )
    assert same_prior(resolved.priors["loading_magnitude"], pm.LogNormal.dist(mu=0.0, sigma=0.25))


@pytest.mark.parametrize(
    "lower, upper, valid",
    [
        (pm.Uniform.dist(lower=0.05, upper=0.2), pm.Uniform.dist(lower=0.4, upper=0.9), True),
        (pm.Beta.dist(alpha=1, beta=4), pm.Beta.dist(alpha=4, beta=1), True),
        (pm.Uniform.dist(lower=0.1, upper=0.9), pm.Uniform.dist(lower=0.2, upper=0.5), False),
        (pm.Normal.dist(mu=0.2, sigma=0.1), pm.Beta.dist(alpha=8, beta=2), False),
    ],
)
def test_four_pl_priors_require_unit_support_and_nonempty_conditional_domain(lower, upper, valid):
    import pandas as pd

    source = fc.ItemInput(
        {"traits": {"A": ["a"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": [1, 2], "item_id": ["a", "a"], "response": [0, 1]}),
            format="item_long",
        ),
        model=fc.DichotomousIRT(
            kind="4PL", priors={"lower_asymptote": lower, "upper_asymptote": upper}
        ),
    )
    if valid:
        model = fc.Model(fc.PreparedData.from_inputs(source))
        layouts = model.prepared.parameters.layouts
        graph = model.build()
        lower_name, upper_name = (
            layouts[key].kind for key in ("lower_asymptote", "upper_asymptote")
        )
        draws = pm.draw([graph[lower_name], graph[upper_name]], draws=8, random_seed=42)
        assert np.all(draws[0] < draws[1])
        text = model.summary()
        assert "lower=lower_asymptote, upper=1.0" in text
    else:
        with pytest.raises(ValueError, match="support|4PL"):
            fc.PreparedData.from_inputs(source)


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
    assert same_prior(prior, _callback_dist(prior))
    subset = subset_prior(prior, [2, 0], (3,))
    expected = pm.TruncatedNormal.dist(mu=[1.1, 0.2], sigma=[1.4, 0.5], lower=0, shape=2)
    point = np.array([0.6, 0.4])
    actual = pytensor.function([], pm.logp(subset, point), mode="FAST_COMPILE")()
    reference = pytensor.function([], pm.logp(expected, point), mode="FAST_COMPILE")()
    assert_allclose(actual, reference, atol=1e-12)


@pytest.mark.parametrize(
    "updates,valid",
    [
        ({"lower_asymptote": (0.1, 0.95)}, False),
        ({"upper_asymptote": (0.05, 0.15)}, False),
        ({"lower_asymptote": (0.1, 0.85)}, True),
        ({"upper_asymptote": (0.3, 0.4)}, True),
        ({"lower_asymptote": (0.9, 0.95), "upper_asymptote": (0.96, 0.99)}, True),
    ],
)
def test_four_pl_prior_replacement_checks_the_complete_candidate_pair(updates, valid):
    source = fc.load_example(
        "single_binary",
        model=fc.DichotomousIRT(
            kind="4PL",
            priors={
                "lower_asymptote": pm.Uniform.dist(lower=0.05, upper=0.2),
                "upper_asymptote": pm.Uniform.dist(lower=0.4, upper=0.9),
            },
        ),
        n_persons=1,
    ).data
    model = fc.Model(fc.PreparedData.from_inputs(source))
    previous = model.prepared
    priors = {f"items.{key}": pm.Uniform.dist(lower=a, upper=b) for key, (a, b) in updates.items()}
    if valid:
        model.set_priors(priors)
        for key in updates:
            (layout,) = model.prepared.parameters.blocks_by_kind[key]
            assert same_prior(layout.priors[key], priors[f"items.{key}"])
        floor, ceiling = updates.get("upper_asymptote", (0.4, 0.9))
        graph = model.build()
        lower, upper = pm.draw(
            [graph["lower_asymptote"], graph["upper_asymptote"]], draws=16, random_seed=43
        )
        assert np.all((upper > lower) & (upper >= floor) & (upper <= ceiling))
    else:
        with pytest.raises(ValueError, match="empty support"):
            model.set_priors(priors)
        assert model.prepared is previous


def test_four_pl_unsupported_joint_prior_does_not_publish_a_candidate(graph_builds):
    source = fc.load_example("single_binary", model=fc.DichotomousIRT(kind="4PL")).data
    prepared = fc.PreparedData.from_inputs(source)
    count = len(prepared.parameters.layouts["upper_asymptote"].free_flat)
    model = fc.Model(prepared)
    with pytest.raises(ValueError, match=r"support inside \[0, 1\]"):
        model.set_priors({"items.upper_asymptote": pm.Dirichlet.dist(a=np.ones(count))})
    assert model.prepared is prepared and not graph_builds.called


@pytest.mark.parametrize(
    "spec, role, center, intercept_sd, slope_sd, residual_sd",
    [
        *[
            (constructor(), "loading_magnitude", 0, 0.5, 0.25, 0.2)
            for constructor in (
                fc.MGPPM,
                fc.TwoPLRank,
                fc.GGUMRank,
                fc.TIRT,
                fc.GTUM,
                fc.TIRTRank,
                fc.DichotomousIRT,
                fc.GPCM,
                fc.GGUM,
            )
        ],
        (fc.GTUM(), "location_positive", 2, 1, 1, 1),
        (fc.GGUMRank(), "location_negative", -2, 1, 1, 1),
        (fc.GGUM(), "location_positive", 1, 1, 1, 1),
        (fc.GGUM(), "location_negative", -1, 1, 1, 1),
        (fc.GGUM(), "location_free", 0, 1, 1, 1),
        (fc.MGPPM(), "ranking_intercept", 0, 1, 1, 1),
        (fc.MGPPM(), "graded_intercept", 0, 1, 1, 1),
        (fc.GGUMRank(), "threshold", 0, 1, 1, 1),
        (fc.GGUM(), "threshold", 0, 1, 1, 1),
        (fc.TIRT(), "thresholds", 0, 1, 1, 1),
    ],
)
def test_uniform_regression_defaults_leave_ordinary_laws_and_conditionals_unchanged(
    spec, role, center, intercept_sd, slope_sd, residual_sd
):
    from pyfcirt.models.specification import (
        conditional_defaults,
        default_prior,
        regression_defaults,
    )

    ordinary = default_prior(spec, role)
    conditional = conditional_defaults(spec, role)
    intercept, scale, actual_slope_sd = regression_defaults(spec, role)
    assert same_prior(
        intercept, pm.Normal.dist(mu=0.0 if center == 0 else center, sigma=float(intercept_sd))
    )
    assert same_prior(scale, pm.HalfNormal.dist(sigma=float(residual_sd)))
    assert actual_slope_sd == slope_sd
    assert same_prior(default_prior(spec, role), ordinary)
    if isinstance(spec, (fc.DichotomousIRT, fc.GPCM)) and role == "loading_magnitude":
        assert same_prior(default_prior(spec, role), pm.LogNormal.dist(mu=0.25, sigma=0.5))
    assert conditional_defaults(spec, role) == conditional
    if role.startswith("location_"):
        assert conditional["family"] == ("Normal" if role == "location_free" else "TruncatedNormal")
        assert conditional["bounds"] == (
            [0, None]
            if role == "location_positive"
            else [None, 0]
            if role == "location_negative"
            else None
        )


def test_numpy_anchor_metadata_and_repeated_preparation_keep_independent_records():
    import pandas as pd

    design = pd.DataFrame(
        dict(
            block_id=["b"] * 3,
            position=[1, 2, 3],
            statement_id=[10, 20, 30],
            trait=["A", "B", "C"],
            keying=[1, -1, 1],
            fix_var=[0.5] * 3,
        )
    )
    source = fc.FCInput(
        design,
        fc.ResponseTable(
            pd.DataFrame(
                dict(person_id=[1, 2], block_id=["b", "b"], response=[[1, 2, 3], [3, 2, 1]])
            ),
            format="block_long",
        ),
        model=fc.TIRT(loading_anchors={np.int64(10): np.float64(1.0)}),
    )
    first = fc.PreparedData.from_inputs(source)
    (first_loading,) = first.parameters.blocks_by_kind["loading"]
    prior = first_loading.priors["loading_magnitude"]
    same_configuration = _callback_dist(prior)
    assert same_prior(prior, same_configuration)
    second = fc.PreparedData.from_inputs(source)
    (second_loading,) = second.parameters.blocks_by_kind["loading"]
    assert same_prior(second_loading.priors["loading_magnitude"], prior)
    np.testing.assert_array_equal(
        second.design_dataset.statement_label, first.design_dataset.statement_label
    )
    assert source.model.loading_anchors[np.int64(10)] == 1.0


def test_spike_slab_native_binding_and_rng_moments():
    from pyfcirt.covariates.spike_slab import spike_and_slab

    p, sigma = 0.35, 1.4
    template = spike_and_slab(p, sigma)
    with pm.Model(coords={"pool": range(3), "term": range(2)}) as graph:
        beta = bind_prior(template, name="beta", shape=(3, 2), dims=("pool", "term"))
    indicator, slab = graph.free_RVs
    assert isinstance(indicator.owner.op, pm.Bernoulli.rv_type)
    assert isinstance(slab.owner.op, pm.Normal.rv_type)
    assert all(
        graph.named_vars_to_dims[rv.name] == ("pool", "term") for rv in (indicator, slab, beta)
    )
    i, s, values = pm.draw([indicator, slab, beta], draws=12000, random_seed=317)
    np.testing.assert_array_equal(values, i * s)
    for sample in (values, pm.draw(spike_and_slab(p, sigma, size=(12000, 3, 2)), random_seed=912)):
        assert sample.shape == (12000, 3, 2)
        assert_allclose((sample == 0).mean(axis=0), 1 - p, atol=0.02)
        assert_allclose(sample.mean(axis=0), 0, atol=0.03)
        assert_allclose((sample**2).mean(axis=0), p * sigma**2, rtol=0.09)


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


def test_reference_statements_are_immutable():
    labels = [np.int64(7), "7"]
    spec = fc.MGPPM(reference_statements=labels)
    labels.clear()
    assert spec.reference_statements == (7, "7")
    assert fc.TIRTRank(reference_statements={"b", "a"}).reference_statements == ("a", "b")
    assert fc.TwoPLRank(reference_statements=("b", "a")).reference_statements == ("b", "a")
    for invalid in ("abc", b"abc", {"a": 1}, (True,), (1.5,), ("",)):
        with pytest.raises((TypeError, ValueError), match="reference_statements"):
            fc.MGPPM(reference_statements=invalid)
