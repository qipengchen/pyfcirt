# Experimental continuous comparisons

TIRT and GTUM with Beta links model **recorded continuous pair ratings** strictly
between zero and one. They are separate experimental mean models, with different
observations and parameterizations from categorical TIRT and GTUM. They do not
convert rankings, PICK/MOLE selections or ordinal categories into continuous data.
Declare `response_format=None` and `UnitIntervalScale` explicitly; a Beta link does not infer
the response format or response scale.

For each answered comparison,

$$
Y_{pij}\sim\operatorname{Beta}(\kappa\mu_{pij},\kappa(1-\mu_{pij})),
\qquad \operatorname{Var}(Y_{pij}\mid\mu_{pij},\kappa)
=\frac{\mu_{pij}(1-\mu_{pij})}{\kappa+1}.
$$

There is one positive precision parameter per model. Its proper prior must be
specified explicitly; PyFCIRT does not select a default precision prior.
The public prior role is `response_precision`:

```python
import pymc as pm
import pyfcirt as fc

spec = fc.TIRT(
    link="beta_logit",
    priors={"response_precision": pm.Gamma.dist(alpha=2, beta=0.1)},
)
blocks = {"ratings": {"model": spec, "response_format": None, "scale": fc.UnitIntervalScale()}}
```

Pass `blocks` to `FCInput` or `model.add_fc()` for a block named `ratings`.
After preparation, `model.prepared.parameters.layouts["comparison_offset"]`
contains one entry per pair. The `response_precision` layout identifies the
shared precision. The observation index in `model.prepared.observations.index`
links each answered comparison to its person, unit and pair.

GTUM Beta uses the same prior key with `fc.GTUM(link="beta_logit", priors=...)`.
The example Gamma has mean 20; choose a proper prior for the rating dispersion
appropriate to your application.

Abilities have a centered multivariate normal prior with unit marginal variances.
The mean-link scale is fixed at one. There are no additional statement offsets,
estimated residual SDs or person/block effects in this baseline.

Let $a_i$ be the positive loading magnitude, $q_i$ the design keying sign,
and $\gamma_{ij}$ the pair intercept for the canonical first statement.
TIRT Beta uses

$$
z_{pij}=\lambda_i\theta_{p,t(i)}-\lambda_j\theta_{p,t(j)}-\gamma_{ij},
\qquad \lambda_i=q_i a_i.
$$

Choose `TIRT(link="beta_probit")` or `TIRT(link="beta_logit")` explicitly. The mean is
$\Phi(hz)$ or $\operatorname{logit}^{-1}(hz)$, respectively, where $h=1$
when higher ratings prefer statement 1 and $h=-1$ otherwise. The logit is
unscaled. Direction applies to the whole contrast, including the intercept.

GTUM Beta uses an unscaled logit mean with

$$
z_{pij}=-a_i\left|\theta_{p,t(i)}-\delta_i\right|
       +a_j\left|\theta_{p,t(j)}-\delta_j\right|-\gamma_{ij}.
$$

GTUM uses the same location-side declarations and location priors for both links.
For `GTUM(link="beta_logit")`, the default `loading_magnitude` prior is
$\operatorname{LogNormal}(0,0.25)$, narrower than the categorical GTUM default
of $\operatorname{LogNormal}(0,0.5)$. Each comparison intercept is a scalar
offset specific to its block and pair. Reused statements share their loadings
and, in GTUM, their locations across blocks.
