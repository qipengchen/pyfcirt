# New-respondent scoring

Prepare a new person's responses with the calibrated design and response
coding. `score_model()` prepares a separate model. `score()` also fits it.

## Choose the calibration law

- **Fixed calibration point** is the default. Provide final parameters,
  use an existing fixed snapshot, or condition on the fitted posterior means.
- **Posterior calibration (experimental)** carries a distribution for selected shared
  parameters. The first round pools all supported free shared parameters
  into one group by default. Later rounds reuse that selection and grouping.
  The `auto` method chooses a density family each round. The new respondents
  get their own ability scores and must be outside the earlier evidence.

Supply any group labels or covariates required by the fitted reference.
Supply mixed responses as a mapping with `"fc"` and/or `"items"` keys and
one `ResponseTable` per supplied channel.

With group-specific scales and a shared correlation matrix, averaging the
covariance matrices can yield different correlations across groups even
when every draw satisfies the constraint. If the mean fails the shared
correlation check, pass a valid joint point from
`fc.parameter_point(reference, draw=(chain, draw), include_person=False)`
as `parameters` for point scoring.

## Retain calibration uncertainty

Posterior-approximation scoring and recursive calibration are experimental.
Install PyFCIRT with the `posterior` extra to fit these approximations.

Calibrate with `Model.fit(retain_calibration=True)`, then call
`score_model(..., calibration="posterior")` or `score(..., calibration="posterior")`.
To update a subset, pass an explicit `approximation` from
`Model.posterior_approximation(var_names=...)`.
The posterior-calibrated graph retains named report variables that survive
conditioning, including inferred `dif_strength_*` values.
Transfer requires matching native value maps. For spike-and-slab DIF, fix the
whole coefficient to avoid a discrete dependency in the continuous update.
See [posterior approximation](posterior_approximation.md#statistical-target).
See [the recursive scoring example](../tutorials/recursive_scoring.ipynb)
for how one update supplies the prior for the next batch.

## API entries

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~pyfcirt.score
   ~pyfcirt.score_model
```
