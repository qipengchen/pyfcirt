# Choose a backend and estimation method

## What the estimators return

Let $\mathbf y$ be the recorded answers, $\boldsymbol\theta$ the trait
scores, and $\boldsymbol\phi$ the remaining model parameters. Calibration
combines the [TIRT response probabilities](../tutorials/tirt_workflow.ipynb#model-the-comparisons)
with the priors:

$$
p(\boldsymbol\theta,\boldsymbol\phi\mid\mathbf y)
\propto
p(\mathbf y\mid\boldsymbol\theta,\boldsymbol\phi)\,
p(\boldsymbol\theta,\boldsymbol\phi).
$$

The first term on the right is the likelihood of the recorded answers.
For new respondents, this example fixes $\boldsymbol\phi$ at the calibration
posterior means and updates just the new trait scores using their answers.

NUTS and SMC produce draws or particles from the posterior target.
Variational inference fits an approximate distribution. MAP finds a mode
$\hat{\boldsymbol\theta}$ of the scoring posterior. A Laplace approximation
uses the mode as its center and covariance $\mathbf H^{-1}$, where
$\mathbf H$ is the Hessian of the **negative** log posterior at that mode.
The square roots of its covariance diagonal give the approximate score SDs.

## Choose a method and configure the sampler

| Method or sampler | Use it when | Speed considerations | Uncertainty |
| --- | --- | --- | --- |
| NUTS · BlackJAX (default) | You have a continuous model and want JAX sampling on CPU or GPU. | JAX compiles up front. GPUs can run vectorized chains. | Posterior draws. Check convergence, effective sample sizes and divergences. |
| NUTS · NumPyro | You already use NumPyro or want to compare JAX samplers on a continuous model. | Compiles up front and supports vectorized GPU chains. | Same posterior target and diagnostic requirements as BlackJAX. |
| NUTS · PyMC | You need PyMC's native sampling workflow, including compound steps for models with discrete parameters. | Runtime depends on the compiled graph, step methods and CPU parallelism. | Same posterior target. Check diagnostics for all sampled variables. |
| NUTS · nutpie | You want to try compiled CPU sampling for a continuous model. | Compilation adds startup time. Compare effective draws per second on your model. | Same posterior target and diagnostic requirements as the other NUTS samplers. |
| MAP + Laplace | You need a mode and local score SDs for a small scoring problem. | One optimization followed by a Hessian calculation. The Hessian can be costly for many parameters. | Local Gaussian approximation. It can miss skew and other modes. |
| Variational inference (VI) | You want approximate posterior draws under a limited compute budget. | Often cheaper than NUTS. Full-rank ADVI fits a dense covariance. | Accuracy depends on the approximating family and optimizer. Check against a reference fit when uncertainty matters. |
| Sequential Monte Carlo (SMC) | You have generative priors and want to explore a posterior that may have multiple modes. | Multiple tempering stages move many particles and can be expensive. | Posterior approximation from a finite particle population. Check that independent runs cover the same modes. |

When comparing sampler speed, use the same model, hardware, and chain settings.
Measure compilation separately from sampling, and compare effective draws per second.

Use `Model.fit()` for NUTS calibration and `Model.score()` for NUTS scoring.
Set `nuts_sampler` to `"blackjax"`, `"numpyro"`, `"pymc"`, or `"nutpie"`.
Install NumPyro with the `pyfcirt[numpyro]` extra, or install nutpie as a
separate package. The `backend` argument selects graph compilation.
See the [PyMC sampling options](https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.sample.html).

PyFCIRT defaults to 1,000 warmup iterations and 1,000 retained draws per
chain, with target acceptance 0.8. PyMC chooses the chain count. For BlackJAX
and NumPyro, PyFCIRT selects parallel chains on CPU and vectorized chains
on GPU. See [GPU setup](gpu.md).

## Compare estimators on held-out responses

Use NUTS to calibrate the model, then compare methods on the same held-out
scoring target. Each method conditions on the calibration posterior means.

### Calibrate with NUTS

Start with the data and model declaration from the [TIRT example](../tutorials/tirt_workflow.ipynb).

```python
import pyfcirt as fc

example = fc.load_example("hexaco_fc3", model="TIRT", n_persons=120, random_seed=42)
calibration = fc.Model()
calibration.add_fc(
    example.data.design,
    example.data.responses.frame,
    format="block_long",
    response_format="mole",
    model="TIRT",
)
calibration.prepare()
```

Fit the calibration model with BlackJAX.

```python
calibration.fit(draws=1200, tune=1800, chains=4, random_seed=43)
```

For nutpie with JAX gradients, use this fit call in place of the preceding one.

```python
calibration.fit(
    nuts_sampler="nutpie",
    backend="jax",
    compile_kwargs={"gradient_backend": "jax"},
    draws=1200,
    tune=1800,
    chains=4,
    random_seed=43,
)
```

### Prepare held-out respondents

Select three people whose responses were absent from calibration. In your
own study, this step uses the new response table with the same block and
statement IDs as the calibration design.

```python
source = fc.load_example("hexaco_fc3", model="TIRT")
responses = source.data.responses.frame
seen = example.data.responses.frame.person_id
held_out = responses.loc[~responses.person_id.isin(seen)]
people = held_out.person_id.drop_duplicates().head(3)
new = fc.ResponseTable(held_out.loc[held_out.person_id.isin(people)], format="block_long")
```

### Score with NUTS

Choose the scoring sampler in the same way as for calibration. This call
conditions on the calibrated parameter means and estimates the new trait
scores. The results are on `scored.idata`.

```python
scored = calibration.score(new, nuts_sampler="numpyro", backend="jax", random_seed=45)
```

### Score with MAP and Laplace uncertainty

For native estimation, create the same scoring target and build its PyMC
model. Its only free variable is the centered trait array
`theta(person, trait)`. Request the inverse Hessian with
[`pm.find_MAP()`](https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.find_MAP.html).

```python
import pymc as pm

target = calibration.score_model(new)
native = target.build()
with native:
    result = pm.find_MAP(
        compute_hessian=True,
        return_inferencedata=True,
        jitter=True,
        random_seed=46,
        backend="jax",
        progressbar=False,
    )
```

Check whether the optimizer succeeded and whether the inverse Hessian is
finite and positive definite before using the Laplace approximation. For
this centered scoring target, the covariance is already on the trait scale.
Select its rows and columns in person–trait order, then take the square roots
of the diagonal entries to get local approximate SDs.

```python
import numpy as np
import xarray as xr

success = bool(result["optimizer_result"]["success"].item())
print("Optimizer succeeded:", success)
if not success:
    raise RuntimeError("MAP optimization failed.")

theta = result.posterior.theta.isel(chain=0, draw=0, drop=True)
theta = theta.transpose("person", "trait")
labels = [
    f"theta[{person},{trait}]" for person in theta.person.values for trait in theta.trait.values
]
cov = result.fit.covariance_matrix.sel(rows=labels, columns=labels).values
if not np.isfinite(cov).all() or np.linalg.eigvalsh(cov).min() <= 0:
    raise ValueError("The Laplace covariance must be finite and positive definite.")
sd = theta.copy(data=np.sqrt(np.diag(cov)).reshape(theta.shape))
scores = xr.Dataset({"MAP": theta, "Laplace SD": sd})
print(scores.sel(trait="honestyhumility").to_dataframe().drop(columns="trait").round(2))
```

```text
Optimizer succeeded: True
         MAP  Laplace SD
person
2       0.50        0.41
4       0.33        0.39
8      -0.34        0.41
```

The table shows Honesty–Humility scores at the posterior mode. The SD measures
local uncertainty around that mode, conditional on the fixed calibration.

### Score with variational inference or SMC

Run either native estimator with the same `native` model. For calibration
instead of scoring, build an independent calibration model and use that
PyMC context. Use [`pm.fit()`](https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.fit.html)
for VI.

```python
with native:
    approx = pm.fit(n=20000, method="fullrank_advi", backend="jax", random_seed=47)
    vi = approx.sample(draws=1000, random_seed=48)
```

Full-rank ADVI estimates a joint Gaussian approximation in PyMC's internal
coordinates. The sampled `vi.posterior.theta` gives trait scores on their
reported scale. Use
[`pm.sample_smc()`](https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.smc.sample_smc.html)
to return posterior particles. The TIRT model here uses generative priors
suitable for SMC.

```python
with native:
    smc = pm.sample_smc(draws=2000, chains=4, backend="jax", random_seed=49)
```

### Reuse results for information and reliability

For VI or SMC, use the mean and variance of the final `theta` samples for
[empirical reliability](../reference/generated/pyfcirt.empirical_reliability.md).
For MAP, use the mode and the Laplace variance calculated above.
For [information](../reference/generated/pyfcirt.information.md), pass a final
parameter point. A scoring point combines the estimated scores with the
model's fixed calibration parameters.
