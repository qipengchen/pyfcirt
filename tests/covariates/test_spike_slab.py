"""Native spike-and-slab binding and draw moments."""

import numpy as np
import pymc as pm
from numpy.testing import assert_allclose

from pyfcirt.models.priors import bind_prior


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
