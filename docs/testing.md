# Testing PyFCIRT

Ordinary pytest must not run posterior MCMC. Use deterministic inputs, independent
mathematical references, sampler mocks and reusable saved draws. Real calibration
and new-person scoring require explicit authorization. Each sampling smoke test
carries both `slow` and `mcmc` and skips unless `PYFCIRT_RUN_MCMC_SMOKE=1` is set.
CI sets this variable only in the manually requested smoke job.

## Routine checks

Run the tests for the code you changed. The CI selector uses an explicit ownership
map in `scripts/ci.py`, including downstream scoring, composition and persistence
checks for shared data/model changes. It prints every changed path and its selection
reason, and retains `ci-plan.json` with the test report. To inspect a selection locally:

```console
python scripts/ci.py --base main --plan ../ci-plan.json
python -m pytest tests/analysis/test_summary.py -m "not slow and not reference and not recovery"
python -m unittest discover -s .github/tests -v
```

For pull requests targeting `main`, **Checks** compares the complete change with
the merge base. A renamed production file selects consumers of both owners.
Adding, modifying or renaming an ordinary test selects the destination file.
A deleted test, shared test support change, missing mapping, unknown scope,
change to `pyproject.toml` or unavailable baseline selects the full ordinary suite.
The plan records the fallback reason. For a manual affected run, provide `base`.

Pushes to `main` and manual runs with `full=true` request full checks,
including packaging, formatting and R integration without MCMC. On affected
runs, packaging and R checks have independent triggers. A fallback to the full
ordinary suite alone does not enable either job or posterior MCMC.
Work-branch pushes do not launch a second copy of PR checks. Superseded runs
for a PR or branch are cancelled. Manual runs have distinct concurrency groups.

For changes confined to `docs/`, `README.md` or `PROJECT_RULES.md`, the selector
checks Python example syntax and local links. It parses notebook magics using
IPython without executing cells.
The separate **Documentation** workflow builds Sphinx with notebook execution
disabled. Affected formatting checks target changed Python files and notebooks.

To request the complete ordinary suite directly:

```console
python -m pytest -m "not slow and not reference and not recovery"
```

The slow notebook checks can run independently of the sampling smoke tests.

```console
python -m pytest tests/integration/test_notebook_runner.py -m slow
```

Use the installed development dependencies and inspect skips and warnings.
Reference checks may require separately configured reference executables or
frozen outputs; saved-result checks require compatible current-format fixtures.
Keep routine fixtures small and single-process. Posterior sampling must remain
mocked or guarded in ordinary tests, including optional sampler entry points.

## Finding and adding tests

Place each check with the behavior it verifies. Pytest uses importlib mode and
package-qualified module names, so domains can reuse a filename.

- `tests/common/` covers shared validation. `tests/data/` covers normalization,
  typed identities, identification, parameter binding and observation encoding.
  `tests/covariates/` covers formula syntax, frozen transforms and regression laws.
- `tests/models/` checks native graph construction, probabilities, gradients,
  support and priors. `tests/models/thurstonian/` includes the external GTUM
  likelihood comparison. `tests/inference/` checks tasks and runner conversion
  with controlled transitions.
- `tests/analysis/` checks selection, publication, summaries, prediction,
  likelihood, information and reliability. `tests/scoring/` checks fixed targets,
  approximation, transfer and continuation from saved calibration history.
- Root modules exercise the public interface, fit forwarding, configuration,
  runtime, plotting and simulation. `tests/integration/` covers persistence,
  installer behavior, notebooks and the separately guarded sampling smoke tests.
  Clear stale notebook outputs when examples change. Execution metadata must
  describe the source and inputs that produced the displayed results.

Keep single-module helpers local. Put shared builders in `tests/factories/`,
shared checks in `tests/assertions.py` and scoped fixtures in `conftest.py`.
Never import another collected module. Keep independent equations and frozen
numerical inputs in `tests/reference/`. Update `scripts/ci.py` and its checks in
`.github/tests/test_ci.py` together when adding owners or downstream consumers.

Expected values must come from independent equations, numerical integration or
versioned external reference outputs. Do not generate a test's expected answer
with the implementation under test. Keep independent scalar references even when
production calculations are vectorized. Preserve category direction, parameter
mapping, observation unit, source versions, checksums and numerical tolerances.
For Gaussian ranking models, distinguish the augmented fitting target from the
marginal observed-event likelihood and predictive generator.

## Numerical agreement and statistical evidence

Check probabilities, log likelihoods, derivatives and information at matched
parameter values before interpreting recovery. Posterior comparisons additionally
require the same likelihood, priors, identification, transformations and data;
compare uncertainty and convergence, not only point estimates. Agreement at
ordinary parameter values does not establish agreement in extreme tails.

A numerical check, a successful sampler call and adequate inference are separate
findings. Record divergences, R-hat, ESS and Monte Carlo error for manual fits.
Prior prediction checks response plausibility; it does not demonstrate recovery.
Information criteria require the same observed events and predictive target.
A product of comparison probabilities is not a normalized joint ranking law.

## Optional recovery

The `recovery` marker is reserved. The repository has no pytest recovery runner.
For a separately authorized investigation, select a specific condition and specify
the population, seeds, priors, identification, budgets and criteria before execution.
Use bounded jobs and retain source/input checksums, environments, truth,
posterior results and complete diagnostic reports. Preserve failures. Do not
rerun seeds or relax criteria after seeing results. See
[recovery investigations](recovery.md) for interpretation and limitations.

## Installation and coverage

Use a separate environment for distribution checks; test installed imports,
resources, documented calls and current-format persistence outside the checkout.
Optional JAX compilation and device checks belong to the relevant backend profile.
They do not establish posterior convergence. See [installation](installation.md).

Report line and branch coverage with test results, skips and source checksums.
The manual **Checks** workflow's `full` input defaults to false. Whenever the
selector reports `full=true`, including automatic fallbacks, the Linux job
requires at least 90% branch coverage (covered branches divided by valid branches).
The ordinary suite uses PyTensor's `numpy+floatX` casting policy. Full Linux
runs also check `tests/data/test_redesign_golden.py` in a fresh process with
`custom`. CI retains the reports and uploads available Linux coverage to Codecov
only on non-PR runs. To inspect a local full selection, run
`python scripts/ci.py --full --plan ../ci-plan.json`.
Keep expensive compilation, external references and full worked examples in
bounded batches. Merge coverage only for identical source snapshots; measure
process memory before claiming a supported runner budget. No posterior MCMC
belongs in ordinary CI or ordinary coverage runs.
