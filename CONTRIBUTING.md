# Contributing to PyFCIRT

1. Search [GitHub Issues](https://github.com/qipengchen/pyfcirt/issues) for existing
   reports. For a bug, include a minimal example and the package versions you used.
2. Fork and clone the repository, then create a branch for your change.
3. Run the checks relevant to your change and open a pull request that explains
   why the change is needed, what it does and how you verified it.

## Development setup

Create and activate an isolated environment with Python 3.12 or later. Install
the project and its development tools from the repository root:

```shell
python -m pip install -e ".[test,lint,release,io,plots,covariates,posterior]"
```

The test extra includes pytest, parallel workers and coverage tools. Plotting,
documentation, IO and NumPyro have separate extras. BlackJAX is a core dependency.
R2jags and ArviZ 0.22.0 belong to isolated reference environments.

Run checks according to the change:

```shell
python -m ruff check .
python -m ruff format --check .
python -m pytest -m "not slow and not reference and not recovery"
python -m unittest discover -s .github/tests -v
```

Ordinary tests never run posterior MCMC. Sampler forwarding uses mocks; result
checks reuse fixed arrays or supplied saved traces. Real sampling smoke tests
require `PYFCIRT_RUN_MCMC_SMOKE=1` and carry both `slow` and `mcmc` markers.
Use existing sampling evidence rather than repeat a fit for every downstream
change. Full empirical notebook execution and multi-seed recovery are optional
manual investigations, not v0.1 acceptance gates.

## Test design

Follow Bambi's practical testing patterns: share data and model fixtures, test model
construction without MCMC, mock sampler calls when checking argument forwarding,
and reuse representative fitted results for prediction, summaries and persistence.
Use pytest fixtures and monkeypatch or standard-library mocks; do not import PyMC's
internal testing helpers or introduce another test framework.

Pull requests use affected checks. Pushes to `main` and manual full runs request
all ordinary tests, packaging and R integration. Full ordinary selections,
including fallbacks, enforce the Linux branch coverage gate. See the
[testing guide](docs/testing.md) for selection rules and local commands.

For authorized manual fits, prefer configured GPU workers when available and
retain CPU compatibility. Reuse a saved fit for unchanged downstream analyses.

Place tests under the matching package domain, with public interface checks at
the root of `tests/` and cross-system workflows in `tests/integration/`. Keep local
helpers beside their tests. Share builders through `tests/factories/`, assertions
through `tests/assertions.py` and fixtures through the appropriate `conftest.py`.
Never import a collected test module. Copy or rebuild mutable draws and models
for each test. Update `scripts/ci.py` and `.github/tests/test_ci.py` together.

Parameterize meaningful task, block-size and encoding differences. Avoid repeating
the same contract test for every future model, reproducing dependency test suites,
or testing implementation details without a public behavior or statistical invariant.
Retain independent FC likelihood, normalization, gradient and encoding checks:
these cover mathematics implemented here. Long recovery is excluded from ordinary
tests and CI. The `recovery` marker is reserved. Plan each separately authorized
[recovery investigation](docs/recovery.md) with explicit conditions and budgets.

Reference: [Bambi tests](https://github.com/bambinos/bambi/tree/main/tests).
Adopt its testing patterns rather than matching file names or test counts.

Build distributions and check them before a release:

```shell
python -m build
python -m twine check dist/*
```

Install both wheel and source archive in fresh environments and import outside
the repository. The existing `scripts/install_env.py` automates dependency,
model/prior-prediction and native xarray save/open checks; see
[installation](docs/installation.md).
Its device check does not run posterior MCMC or certify sampler convergence.
Check that `py.typed` and required resources are included. Follow
[the development roadmap](docs/roadmap.md) and [the testing specification](docs/testing.md) for the
model-specific acceptance gates. Publishing and pushing releases are separate
actions.

## Documentation

Install the `docs` extra. Sphinx uses MyST-NB for Markdown and notebooks and
autodoc for installed-package docstrings. Keep conceptual guides and runnable
examples alongside the generated API reference.

```shell
python -m sphinx -W --keep-going -b html docs /path/to/results/docs
```

The default documentation build does not execute notebooks. To execute a tutorial
in a fresh kernel, use `scripts/execute_tutorial.py --notebook <path> --output <new-directory>`.
The runner uses the native asynchronous kernel manager with the current
interpreter and inherited environment, writes
`<source-name>.executed.ipynb` and records hashes, timing and execution status in
`execution.json`, including when a cell fails or times out. It does not consume
`analysis-acceptance.json` or inject workflow-specific environment variables.
`analysis_accepted` remains null: assess convergence and model checks from the
notebook's results. A completed execution alone is not scientific acceptance.
Full empirical MCMC is not a v0.1 acceptance gate.
Alternatively, execute through Sphinx with `-D nb_execution_mode=force`.
Choose one execution route; do not repeat MCMC merely to render documentation.
Render the resulting executed notebook with execution disabled when reusing that
run. Keep executed notebooks, temporary files and build output in the configured
external storage directory. A nonexecuting build alone is not workflow acceptance.

## Optional storage on Windows networks

Keep the Python environment on a local disk. To put caches and runtime files
on a NAS, run the command through the developer launcher with the path to
your share. For example, if you mapped it to `Z:`:

```powershell
python scripts/dev.py --storage-root 'Z:\PyFCIRT' -- python -m pytest -m 'not slow and not reference and not recovery'
```

The launcher configures the child process and separates compiled caches by
host, interpreter and dependency versions. It also redirects pytest, IPython
and Jupyter caches. Explicit pytest arguments take precedence over defaults
from `PYTEST_ADDOPTS`.

For UNC storage, the launcher disables PyTensor's optional legacy C compiler
unless you set `cxx` explicitly. This avoids a UNC library-path failure during
PyMC initial-point construction. Numba execution remains available.
