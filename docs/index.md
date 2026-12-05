---
html_theme.sidebar_secondary.remove: true
---

# PyFCIRT

Analyze forced-choice and Likert responses with PyMC and ArviZ. Define a design,
fit a model, and inspect parameter estimates, model fit and score precision.

New here? [Install PyFCIRT](guide/getting_started.md#installation) or
[start an analysis in R](guide/getting_started.md#quick-start-in-r).

## Start an analysis

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Quick start
:link: guide/getting_started
:link-type: doc

Fit your first model to bundled data and inspect one block's estimates.
:::

:::{grid-item-card} Examples
:link: examples
:link-type: doc

Follow a research question from response data to interpreted results.
:::

:::{grid-item-card} API reference
:link: api
:link-type: doc

Look up function signatures, arguments and returned objects.
:::

::::

Browse [Models](models/index.md) for measurement laws and
[Datasets](datasets.md) for study data and simulated responses.

```{toctree}
:maxdepth: 2
:hidden:

guide/getting_started
examples
api
Models <models/index>
Datasets <datasets>
```
