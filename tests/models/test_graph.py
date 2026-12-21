"""Canonical parameter construction, constrained transforms and gradients."""

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from numpy.testing import assert_allclose
from pytensor.graph.replace import graph_replace
from scipy.stats import norm

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.factories.samples import labelled_point


@pytest.mark.parametrize("fixed", [False, True])
def test_native_four_pl_builds_ordered_asymptotes_and_fixed_scoring_target(fixed):
    import pandas as pd

    import pyfcirt as fc

    answers = fc.ResponseTable(
        pd.DataFrame({"person_id": [1, 2], "item_id": ["a", "a"], "response": [0, 1]}),
        format="item_long",
    )
    model = fc.Model(
        fc.PreparedData.from_inputs(
            fc.ItemInput(
                {"traits": {"A": ["a"]}},
                answers,
                model=fc.DichotomousIRT(kind="4PL"),
            )
        )
    )
    if fixed:
        point = labelled_point(
            model,
            {
                "population_mean": [[0.0]],
                "covariance": [[1.0]],
                "loading": [1.0],
                "item_intercept": [0.0],
                "lower_asymptote": [0.2],
                "upper_asymptote": [0.8],
            },
        )
        model = fc.score_model(model, answers, parameters=point)
    graph = model.build()
    logp = graph.compile_logp(mode="JAX")
    assert np.isfinite(logp(graph.initial_point(random_seed=91)))
    blocks = {block.kind: block for block in model.prepared.parameters.blocks}
    upper_rv = graph.named_vars.get(f"_parameter_{blocks['upper_asymptote'].binding_id}_raw")
    assert (upper_rv in graph.free_RVs) is not fixed
    if not fixed:
        gradient = graph.compile_dlogp(mode="JAX")
        for lower, upper in ((0.6, 0.9), (0.05, 0.3)):
            point = graph.initial_point(random_seed=91)
            lower_rv = graph[f"_parameter_{blocks['lower_asymptote'].binding_id}_raw"]
            upper_rv = graph[f"_parameter_{blocks['upper_asymptote'].binding_id}_raw"]
            point[graph.rvs_to_values[lower_rv].name] = np.array([np.log(lower / (1 - lower))])
            point[graph.rvs_to_values[upper_rv].name] = np.array(
                [np.log((upper - lower) / (1 - upper))]
            )
            assert np.isfinite(logp(point))
            assert np.isfinite(gradient(point)).all()


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("all_fixed", [False, True])
def test_canonical_parameter_scatter_preserves_precision_and_fixed_entries(precision, all_fixed):
    import pandas as pd
    from pytensor.graph.traversal import ancestors

    import pyfcirt as fc

    with pytensor.config.change_flags(floatX=precision):
        common = fc.DichotomousIRT(kind="1PL")
        source = fc.ItemInput(
            pd.DataFrame(
                {
                    "item_id": ["a", "b", "c"],
                    "trait": ["T"] * 3,
                    "fix_loading": [1.25, np.nan, 0.75 if all_fixed else np.nan],
                }
            ),
            fc.ResponseTable(
                pd.DataFrame(
                    {"person_id": [1] * 3, "item_id": ["a", "b", "c"], "response": [0, 1, 0]}
                ),
                format="item_long",
            ),
            items={"a": {"model": common}, "b": {"model": common}},
        )
        model = fc.Model(fc.PreparedData.from_inputs(source))
        graph = model.build()
        binding = model_runtime(model).bindings.parameters["loading"]
        blocks = [block for block in model.prepared.parameters.blocks if block.kind == "loading"]
        assert len(blocks) == 2 and [block.shared for block in blocks] == [True, False]
        assert binding.type.shape == (2,)
        assert all(
            parameter.dtype == precision
            for parameter in model_runtime(model).bindings.parameters.values()
        )
        # Supply native free draws explicitly; evaluating known entries needs no RNG or JAX mode.
        dependencies = set(ancestors([binding]))
        inputs = [rv for rv in graph.free_RVs if rv in dependencies]
        assert len(inputs) == (0 if all_fixed else 1)
        evaluate = pytensor.function(inputs, binding, mode="FAST_COMPILE")
        actual = evaluate(*[np.full(rv.type.shape, 2.25, dtype=precision) for rv in inputs])
        assert actual.dtype == np.dtype(precision)
        assert_allclose(actual, np.asarray([1.25, 0.75 if all_fixed else 2.25], dtype=precision))
        layout = model.prepared.parameters.layouts["loading"]
        assert_allclose(actual[layout.fixed_flat], layout.fixed_value.astype(precision))


def test_ordered_prior_native_resize_keeps_normalized_density_and_support():
    from pymc.distributions.shape_utils import change_dist_size
    from scipy.special import gammaln

    from pyfcirt.models.graph import ParameterFactory

    with pm.Model():
        ordered = ParameterFactory.ordered(
            "cuts", pm.StudentT.dist(nu=5, mu=0.2, sigma=0.8), rows=2, count=6
        )
    expanded = change_dist_size(ordered, new_size=(4, 2), expand=False)
    draws = pm.draw(expanded, draws=3, random_seed=45, mode="FAST_COMPILE")
    assert draws.shape == (3, 4, 2, 6) and (np.diff(draws, axis=-1) > 0).all()
    native = pm.logp(expanded, draws[0])
    actual = pytensor.function([], native, mode="JAX")()
    # The prior law belongs to native PyMC; independently verify the ordering
    # normalizer without asserting upstream StudentT constants equal SciPy.
    base = pm.logp(pm.StudentT.dist(nu=5, mu=0.2, sigma=0.8), draws[0])
    expected = pytensor.function([], base, mode="JAX")().sum(axis=-1) + gammaln(7)
    assert_allclose(actual, expected, atol=2e-13, rtol=0)
    invalid = pm.logp(expanded, draws[0, ..., ::-1])
    assert np.isneginf(pytensor.function([], invalid, mode="JAX")()).all()


@pytest.mark.parametrize("count", [1, 3])
def test_ordered_conditional_density_and_gradient_include_iid_normalizer(count):
    from scipy.special import gammaln

    from pyfcirt.models.graph import ParameterFactory

    mean = pt.tensor("mean", dtype="float64", shape=(2,))
    scale = pt.tensor("scale", dtype="float64", shape=(2,))
    value = pt.dmatrix("value")
    with pm.Model():
        cuts = ParameterFactory.ordered(
            "cuts",
            pm.Normal.dist(mu=mean, sigma=scale),
            rows=2,
            count=count,
        )
    logp = pm.logp(cuts, value).reshape((2,))
    evaluate = pytensor.function(
        [value, mean, scale], [logp, *pt.grad(logp.sum(), [value, mean, scale])], mode="JAX"
    )
    means, scales = np.array([-0.5, 1.2]), np.array([0.6, 1.3])
    point = means[:, None] + scales[:, None] * np.linspace(-0.7, 0.9, count)
    residual = point - means[:, None]
    expected = (
        norm.logpdf(point, means[:, None], scales[:, None]).sum(axis=-1) + gammaln(count + 1),
        -residual / scales[:, None] ** 2,
        (residual / scales[:, None] ** 2).sum(axis=1),
        (residual**2 / scales[:, None] ** 3 - 1 / scales[:, None]).sum(axis=1),
    )
    for actual, reference in zip(evaluate(point, means, scales), expected, strict=True):
        assert_allclose(actual, reference, atol=1e-12, rtol=1e-10)
    fixed = graph_replace(
        cuts, replace={mean: pt.as_tensor_variable(means), scale: pt.as_tensor_variable(scales)}
    )
    draws = pm.draw(fixed, draws=3, random_seed=63, mode="JAX")
    assert draws.shape == (3, 2, count)
    assert np.isfinite(draws).all()
    assert (np.diff(draws, axis=-1) > 0).all()
    if count > 1:
        assert np.isneginf(evaluate(point[:, ::-1], means, scales)[0]).all()
        ties = point.copy()
        ties[:, 1] = ties[:, 0]
        assert np.isneginf(evaluate(ties, means, scales)[0]).all()
        with pytest.raises((AssertionError, ValueError), match="[Ss]hape"):
            evaluate(point[:, :-1], means, scales)


@pytest.mark.parametrize("upper_only", [False, True])
def test_ordered_native_bounds_align_with_threshold_rows(upper_only):
    from pyfcirt.models.graph import ParameterFactory

    prior = (
        pm.TruncatedNormal.dist(upper=[-1.0, 3.0])
        if upper_only
        else pm.Uniform.dist(lower=[-6.0, 0.0], upper=[-1.0, 3.0])
    )
    point = np.array([[-4.3, -2.2, -1.7], [0.8, 1.9, 2.2]])
    with pm.Model() as model:
        cuts = ParameterFactory.ordered("cuts", prior, rows=2, count=3)
    transform = model.rvs_to_transforms[cuts]
    raw = transform.forward(pt.as_tensor_variable(point), *cuts.owner.inputs)
    recovered = transform.backward(raw, *cuts.owner.inputs)
    jacobian = transform.log_jac_det(raw, *cuts.owner.inputs)
    values, logdet = pytensor.function([], [recovered, jacobian], mode="JAX")()
    assert_allclose(values, point, rtol=0, atol=1e-12)
    assert np.isfinite(logdet).all()


@pytest.mark.parametrize("side", ["positive", "negative", "free"])
def test_location_conditionals_include_truncation_normalizer(side):
    from types import SimpleNamespace

    from scipy.special import log_ndtr

    from pyfcirt.covariates.model import RegressionBinding
    from pyfcirt.models.graph import ParameterFactory

    mean = np.array([-0.8, 0.6])
    scale = np.array([0.7, 1.1])
    bounds = {"positive": [0, None], "negative": [None, 0], "free": None}[side]
    family = "Normal" if side == "free" else "TruncatedNormal"
    binding = RegressionBinding(
        mean=pt.as_tensor_variable(mean),
        scale=pt.as_tensor_variable(scale),
        conditional={"family": family, "bounds": bounds},
        noncentered=False,
    )
    layout = SimpleNamespace(binding_id=0, ordered=False)
    with pm.Model():
        location = ParameterFactory.regression(
            layout, role=f"location_{side}", size=2, binding=binding
        )
    x = pt.dvector("x")
    logp = pm.logp(location, x).sum()
    evaluate = pytensor.function([x], [logp, pt.grad(logp, x)], mode="FAST_COMPILE")
    point = np.array([0.2, 1.0]) * (-1 if side == "negative" else 1)
    expected = norm.logpdf(point, mean, scale)
    if side != "free":
        expected -= log_ndtr((mean if side == "positive" else -mean) / scale)
    actual, gradient = evaluate(point)
    native = (
        pm.Normal.dist(mu=mean, sigma=scale)
        if side == "free"
        else pm.TruncatedNormal.dist(mu=mean, sigma=scale, lower=bounds[0], upper=bounds[1])
    )
    native_density = pytensor.function([], pm.logp(native, point).sum(), mode="FAST_COMPILE")()
    assert_allclose(actual, native_density, rtol=0, atol=1e-12)
    # PyMC's native log-CDF folds sqrt(2.0) as float32; its independent SciPy
    # comparison therefore uses that constant's precision, not a different law.
    assert_allclose(actual, expected.sum(), rtol=0, atol=np.finfo(np.float32).eps)
    assert_allclose(gradient, -(point - mean) / scale**2, atol=1e-12)
    if side != "free":
        assert np.isneginf(evaluate(-point)[0])


@pytest.mark.parametrize("batched", [False, True])
def test_centered_affine_student_t_preserves_density_jacobian_and_gradient(batched):
    from scipy.stats import t

    from pyfcirt.models.graph import ParameterFactory

    nu, mu, sigma = 5.0, 0.3, 0.8
    scale = np.array([0.5, 1.7]) if batched else np.array(1.7)
    offset = np.array([-0.2, 1.0]) if batched else np.array(-0.2)
    with pm.Model():
        rv = ParameterFactory.scaled(
            "affine",
            pm.StudentT.dist(nu=nu, mu=mu, sigma=sigma),
            pt.as_tensor_variable(scale),
            offset=pt.as_tensor_variable(offset),
            shape=(2,),
            noncentered=False,
        )
    x = pt.dvector("x")
    logp = pm.logp(rv, x).sum()
    evaluate = pytensor.function([x], [logp, pt.grad(logp, x)], mode="FAST_COMPILE")
    point = np.array([0.1, 0.6])
    z = (point - offset) / scale
    expected = (t.logpdf(z, nu, loc=mu, scale=sigma) - np.log(scale)).sum()
    expected_gradient = -(nu + 1) * (z - mu) / (nu * sigma**2 + (z - mu) ** 2) / scale
    actual, gradient = evaluate(point)
    assert_allclose(actual, expected, atol=1e-12)
    assert_allclose(gradient, expected_gradient, atol=1e-12)


def test_centered_affine_bounds_follow_intervened_scale_and_offset():
    from pyfcirt.models.graph import ParameterFactory

    with pm.Model() as model:
        scale = pm.LogNormal("scale", shape=2)
        offset = pm.Normal("offset", shape=2)
        ParameterFactory.scaled(
            "x",
            pm.Uniform.dist(lower=[-1.0, 2.0], upper=[3.0, 5.0]),
            scale,
            offset=offset,
            shape=(2,),
            noncentered=False,
        )
    fixed = pm.do(model, {"scale": [0.5, 3.0], "offset": [1.0, -2.0]})
    node = fixed["x"]
    transformed = fixed.rvs_to_transforms[node].backward(pt.zeros(2), *node.owner.inputs)
    assert_allclose(pytensor.function([], transformed, mode="JAX")(), [1.5, 8.5], atol=1e-12)


def test_mixed_binary_graph_uses_canonical_bounds_without_reading_local_constraints(monkeypatch):
    items = ["a", "b", "c", "d"]
    source = fc.ItemInput(
        {"traits": {"A": items}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": [1] * 4, "item_id": items, "response": [0, 1, 1, 0]}),
            format="item_long",
        ),
        model=fc.DichotomousIRT(kind="2PL"),
        items={item: {"model": fc.DichotomousIRT(kind="4PL")} for item in ("b", "d")},
    )
    model = fc.Model(source)

    def unexpected_constraint(*args, **kwargs):
        pytest.fail("Native construction read a preparation-only constraint")

    with monkeypatch.context() as patch:
        patch.setattr("pyfcirt.data.prepare.resolve_structure", unexpected_constraint)
        patch.setattr("pyfcirt.data.prepare.compile_parameters", unexpected_constraint)
        model.build()

    lower, upper = (
        model.prepared.parameters.layouts[name].entry_data
        for name in ("lower_asymptote", "upper_asymptote")
    )
    blocks = model.prepared.parameters.blocks_by_kind["upper_asymptote"]
    (block,) = (block for block in blocks if len(block.free_flat))
    lower_kind, indices, limit = block.bounds
    assert (lower_kind, limit) == ("lower_asymptote", 1.0)
    np.testing.assert_array_equal(
        lower.item_index.values[indices], upper.item_index.values[block.entry_index]
    )
    np.testing.assert_array_equal(lower.item_index.values[indices], [1, 3])
    assert not indices.flags.writeable
