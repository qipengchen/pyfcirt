# Runtime posterior approximation

A nonnegative integer `random_seed` makes the fit reproducible. Each parameter
group and mixture fit receives an independent stream.

Fit an incoming calibration prior from saved posterior draws and use it to
score a new batch. Posterior-approximation scoring and recursive calibration
are experimental. `Model.posterior_approximation()` defaults to one joint
density across the automatically selected shared parameters and uses
`method="auto"` to select its family. Use `joint=False` on the initial
calibration to fit a separate density for each parameter kind.

## Statistical target

Posterior scoring combines the approximate calibration prior with the new
likelihood. The first round selects all supported free shared variables
by default, and later rounds reuse that selection and grouping. Shared variables outside
an explicit selection are fixed at their calibration values. New-person
traits and response auxiliaries retain their native laws. Previously included respondents are rejected before fitting.
If an update changes a 4PL lower asymptote, its dependent upper asymptote
must also be allowed to vary.

Only continuous native variables can be approximated. An update that leaves
a stochastic discrete dependency in the native complement fails, including
automatic or slab-only selection for spike-and-slab DIF. Leave the entire
coefficient fixed or use point scoring, which averages the paired products
of indicator and slab draws.

Transfer requires matching native dependencies, transforms and support.
For learned DIF strengths this includes the coefficient binding, direct or
squared strength, and any bounds. A fixed strength cannot replace a learned
one. Centered prior densities may differ when the native value map stays the same.
Direct PyMC transfer checks ordered dimension names and typed labels, dtype,
event geometry, natural and transformed shapes, and the value transforms
with their bound inputs. An explicit override travels with the fit. The
underlying support must still agree. Natural draws must survive the forward
and inverse transforms within floating-point precision. For example,
Dirichlet components must already sum to one.

## Approximation methods

| Method | Distribution for each group |
| --- | --- |
| `mvn` | One full-covariance Gaussian |
| `mean_field` | Independent Gaussian coordinates |
| `gmm` | Full-covariance Gaussian mixture, requiring eligible held-out chains |
| `auto` (Model default) | Gaussian mixture when it clears the held-out threshold; otherwise one full-covariance Gaussian |

Every coordinate must have finite positive variation that can be resolved
at its numerical precision. Full covariance also requires more states than
coordinates and full numerical rank after standardization. These checks
apply separately to the training subset and the final fit. Covariance
regularization acts in standardized units.

Use `components` to supply candidate mixture sizes. Comparison requires
at least four independently labelled chains. All but the last two train
the candidates. For `auto`, one
held-out chain selects the candidate and another assesses the gain.
The mixture must improve mean held-out log density by more than both
0.01 and twice the block standard error. Both densities are evaluated
against the same held-out posterior draws. The chosen density is refitted
on all available draws. The Model default repeats the audit on each round.
Fitting requires `pyfcirt[posterior]`.

## Scoring and saving

Use [Model.posterior_approximation()](generated/pyfcirt.Model.posterior_approximation.md)
to fit a prior that carries the PyFCIRT design and evidence. Keep the native
calibration RVs needed for the next update when saving samples. Because the
fitted prior is a runtime object, save the posterior together with
`fixed_parameters` and `calibration_evidence`, then restore compatible
samples into a matching model for analysis or to fit the next approximation.
Without the live incoming prior, pass the original groups as `var_names`
and supply custom `transforms` again. Use `{}` for a deliberate reset.
The saved history identifies covered respondents and batches. It cannot
recreate a PyMC transform or determine which grouping to use next.
The live prior returns a copy of its fixed parameters. Deliberately replacing
them creates a new fit identity.

Rebuilding a previous scoring graph for estimation or prior prediction
requires that round's original incoming approximation. For an example
with five successive batches, see [recursive scoring](../tutorials/recursive_scoring.ipynb).

## API entries

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~pyfcirt.Model.posterior_approximation
   ~pyfcirt.PosteriorApproximation
```
