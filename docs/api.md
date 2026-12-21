# API reference

For a first fit, follow the [Quick start](guide/getting_started.md).
For R, see the [R API reference](reference/r_api.md).

(workflow-overview)=
## Prepare data

| API | Purpose |
| --- | --- |
| [`fc.Model()`](reference/generated/pyfcirt.Model.md) | Start an analysis. |
| [`fc.load_example()`](reference/generated/pyfcirt.load_example.md) | Load bundled data for an example or practice analysis. |
| [`model.add_fc()`](reference/generated/pyfcirt.Model.md#add-a-forced-choice-response-table) | Register a forced-choice design and its responses. |
| [`model.add_items()`](reference/generated/pyfcirt.Model.md#add-an-individual-item-response-table) | Register a design and responses for binary or rating items. |
| [`model.prepare()`](reference/generated/pyfcirt.Model.md#prepare-data) | Validate the design and responses and prepare the model for fitting. |
| [`fc.PreparedData.from_inputs()`](reference/generated/pyfcirt.PreparedData.from_inputs.md) | Prepare one or both channels independently of a model. |
| [`model.prepared`](reference/generated/pyfcirt.PreparedData.md) | Inspect the frozen design, cohort, parameter plan and observations. |
| [`model.data_coverage()`](reference/generated/pyfcirt.data_coverage.md) | Check respondents, administrations, and missing responses, with link before category counts when shown. |
| [`model.response_data()`](reference/generated/pyfcirt.response_data.md) | Inspect observed response records. |

Use dictionaries keyed by block or item ID for per-unit options. See
[`FCInput.blocks`](reference/generated/pyfcirt.FCInput.md) and
[`ItemInput.items`](reference/generated/pyfcirt.ItemInput.md). A missing
`response_format` inherits the block setting. An explicit `None` clears it.

See [observed response distributions](reference/summaries.md#observed-response-distributions)
for counts, proportions, and plots.

## Configure and fit a model

| API | Purpose |
| --- | --- |
| [`model.summary()`](reference/generated/pyfcirt.Model.summary.md) | Review model settings, including respondent DIF applied in point scoring. |
| [`model.set_priors()`](reference/generated/pyfcirt.Model.set_priors.md) | Override selected default priors within each parameter's support. |
| [`model.available_covariate_targets()`](reference/generated/pyfcirt.Model.available_covariate_targets.md) | Find the parameters that can use covariates and the tables they need. |
| [`model.add_regressions()`](reference/generated/pyfcirt.Model.add_regressions.md) | Add covariates to trait scores or measurement parameters. |
| [`model.set_population()`](reference/population.md#register-a-grouped-population) | Snapshot the person table and register group-specific trait distributions. |
| [`model.add_dif_terms()`](reference/dif.md#add-dif-terms) | Add respondent predictors to selected measurement parameters, with hierarchical or fixed-strength shrinkage, or a point-zero spike-and-slab prior (experimental). |
| [`model.prior_predictive()`](reference/generated/pyfcirt.prior_predictive.md) | Check prior response patterns. Stored results change only after all returned groups pass validation. |
| [`model.fit()`](reference/generated/pyfcirt.Model.fit.md) | Sample the prepared graph and replace results after validation. Retain the final nodes for requested ordinary log likelihoods. |

Ranking models with a `reference_statements` option accept tuples, sets and frozensets. See the [measurement model reference](reference/measurement.md).

DIF group names follow the same identifier rules as formula predictors.
`Intercept` is reserved for the formula intercept. Numeric predictors must
vary in the training reference rows. Regression SD priors require positive support.
When a DIF formula includes numeric predictors, pairwise priors fall back to
Laplace shrinkage and reject pairwise-only options.
See [DIF group and formula options](reference/dif.md#add-dif-terms).

`Regression.id_columns` exposes the declared identifier columns as a tuple.
Noncentered coefficient priors require finite, strictly positive Normal scales.
See the [Regression reference](reference/generated/pyfcirt.Regression.md).

The experimental [GTUM sampler](reference/generated/pyfcirt.sample_gtum.md)
requires shared statement locations. Use `model.fit()` for location DIF.

## Check sampling and model fit

| API | Purpose |
| --- | --- |
| [`model.posterior_predictive()`](reference/generated/pyfcirt.posterior_predictive.md) | Generate replicated responses to compare with observed answers. |
| [`fc.predictive_view()`](reference/generated/pyfcirt.predictive_view.md) | Select observed and replicated answers for one block or item. |
| [`model.chi_ppp()`](reference/generated/pyfcirt.chi_ppp.md) | Check categorical responses using a Pearson discrepancy at explicitly labelled posterior states. |
| [`fc.plot_ppp()`](reference/generated/pyfcirt.plot_ppp.md) | Plot results of the posterior predictive check, with group counts when panels are truncated. |
| [`model.residuals()`](reference/generated/pyfcirt.residuals.md) | Calculate observed-minus-expected responses, re-evaluating invalid cached inputs. |

For convergence diagnostics, use [ArviZ summary](https://python.arviz.org/en/stable/api/generated/arviz.summary.html)
or [rank and distribution plots](https://python.arviz.org/projects/plots/en/stable/api/generated/arviz_plots.plot_rank_dist.html)
with `model.idata`.

## Compare models

| API | Purpose |
| --- | --- |
| [`model.log_likelihood()`](reference/generated/pyfcirt.log_likelihood.md) | Obtain pointwise log likelihoods for actual responses, reusing cached factors with verified observation identities. |
| [`fc.waic()`](reference/generated/pyfcirt.waic.md) | Estimate expected predictive accuracy from pointwise log likelihoods. |
| [`fc.dic()`](reference/generated/pyfcirt.dic.md) | Compute the deviance information criterion from pointwise log likelihoods. |

Use the same observations and likelihood units when comparing models. Saved log
likelihood is reused only for the posterior run that produced it.

## Interpret and report results

| API | Purpose |
| --- | --- |
| [`model.coef()`](reference/generated/pyfcirt.coef.md) | Summarize measurement or regression parameters at selected chain and draw labels. |
| [`model.dif_summary()`](reference/dif.md#summarize-dif) | Summarize posterior DIF contrasts between nonmissing endpoints and optionally report per-parameter Bayes factors for a two-group TIRT contrast (experimental). |
| [`model.trait_summary()`](reference/generated/pyfcirt.trait_summary.md) | Summarize `trait_mean`, `trait_sd`, and `trait_correlation` from uniquely labelled samples. |
| [`model.idata.posterior["theta"]`](reference/results.md#inspect-or-export-results) | Access the posterior draws for each respondent's trait scores. |
| [`model.parameter_point()`](reference/generated/pyfcirt.parameter_point.md) | Extract posterior means or one joint draw as labelled final parameter values. |
| [`fc.plot_ridge()`](reference/generated/pyfcirt.plot_ridge.md) | Plot selected trait scores from a posterior dataset or a tree containing a `posterior` group. |
| [`model.information()`](reference/generated/pyfcirt.information.md) | Evaluate how much measurement information the responses provide at a trait level. |
| [`model.reliability()`](reference/generated/pyfcirt.reliability.md) | Estimate score reliability from posterior trait scores and their uncertainty. |
| [`model.information_reliability()`](reference/generated/pyfcirt.information_reliability.md) | Approximate reliability for a common form without active respondent DIF. |

Analysis uses prepared fixed values first. A tree-only `fixed_parameters` group
is an analysis fallback that a successful full-prior fit clears.
DIF summaries preserve typed category labels and fractional effects. Continuous
Bayes factors require finite marginal density at zero. Empty spike-and-slab
DIF summaries retain their Bayes factor status and posterior inclusion probability columns.

The [R DIF interface](reference/r_api.md) supports the same Bayes factor options.

## Score new respondents or simulate data

Each of `fc.score_model`, `fc.score` and `fc.simulate` returns an independent
model. With an existing model, pass it first or call the corresponding method.
For an automatic design, call `fc.simulate()` without a model.

| API | Purpose |
| --- | --- |
| [`model.score()`](reference/generated/pyfcirt.score.md) | Estimate trait scores for new respondents using an existing calibration. |
| [`model.score_model()`](reference/generated/pyfcirt.score_model.md) | Build a new-respondent scoring model for inspection or a chosen estimator. |
| [`model.posterior_approximation()`](reference/generated/pyfcirt.Model.posterior_approximation.md) | Fit a runtime calibration prior. Specify the selection and any custom transforms again after restoring a scoring round. |
| [`model.generation_schedule()`](reference/generated/pyfcirt.generation_schedule.md) | Prepare administration and population inputs for simulating new respondents. |
| [`model.simulate()`](reference/generated/pyfcirt.simulate.md) | Generate responses using the current design and specified parameter source. |

Posterior scoring requires matching native dependencies and transforms, and
retains inferred DIF strengths. A partial update cannot average a discrete
indicator. See [calibration uncertainty](reference/scoring.md#retain-calibration-uncertainty).
Schedules carrying theta or DIF predictors require the originating calibration identity.

## Save and reuse results

| API | Purpose |
| --- | --- |
| [`model.idata.to_netcdf()`](reference/results.md#save-and-restore-samples) | Save posterior draws and stored analysis outputs. |
| [`model.attach_samples()`](reference/generated/pyfcirt.Model.attach_samples.md) | Check inference provenance and calibration history, then attach isolated draws to a matching prepared model. |

## Advanced modeling

- Use [population and covariate specifications](reference/population.md) for groups and regression formulas.
- Use [`model.build()`](reference/generated/pyfcirt.Model.build.md) and [measurement distributions](reference/distributions.md) to work with native PyMC models.
- See [posterior approximation](reference/posterior_approximation.md) for experimental scoring with calibration uncertainty and recursive updates.

## Developer reference

The [parameter and coordinate contract](reference/parameter_contract.md) describes
prepared layouts, parameter identities and stored coordinates for integrations.

See [troubleshooting](reference/troubleshooting.md) for installation and runtime errors.

<span id="full-api-index"></span>

```{toctree}
:maxdepth: 1
:hidden:

reference/r_api
reference/data
reference/measurement
reference/construction
reference/summaries
reference/prediction
reference/information
reference/scoring
reference/simulation
reference/results
reference/population
reference/dif
reference/distributions
reference/posterior_approximation
reference/parameter_contract
reference/troubleshooting
```
