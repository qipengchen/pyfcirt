"""Native ArviZ selection, statistics and display policy for labelled summaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from inspect import signature
from typing import Any, Literal

import pandas as pd
import xarray as xr

from pyfcirt.analysis.samples import SAMPLE_AXES, SampleSource, select_sample_axes


@dataclass(frozen=True, slots=True)
class SummarySpec:
    """Options for the selected draws, with entry selectors kept out of native statistics."""

    var_names: str | Sequence[str] | None
    filter_vars: str | None
    coords: Mapping[str, Any]
    options: Mapping[str, Any]
    statistics: tuple[str, ...]
    auto_format: bool

    @classmethod
    def prepare(
        cls, source: SampleSource, kwargs: Mapping, *, fmt: Literal["wide", "xarray"]
    ) -> tuple[SampleSource, SummarySpec]:
        from arviz_stats import summary

        options = dict(kwargs)
        if options.pop("fmt", fmt) != fmt or options.pop("group", "posterior") != "posterior":
            raise ValueError(f"This entrance returns a {fmt} posterior summary")
        dims = options.pop("sample_dims", None)
        if dims is not None and tuple(dims) != SAMPLE_AXES:
            raise ValueError("Summaries require sample_dims=['chain', 'draw']")
        options.setdefault("round_to", "none")
        signature(summary).bind(None, fmt=fmt, sample_dims=list(SAMPLE_AXES), **options)
        posterior, coords = select_sample_axes(source.posterior, options.pop("coords", None))
        auto = fmt == "wide" and options["round_to"] == "auto"
        if auto:
            options["round_to"] = "none"
        spec = cls(
            var_names=options.pop("var_names", None),
            filter_vars=options.pop("filter_vars", None),
            coords=coords,
            options=options,
            statistics=tuple(_empty_statistics(options)),
            auto_format=auto,
        )
        return replace(source, posterior=posterior), spec

    def select_variables(self, dataset: xr.Dataset) -> xr.Dataset:
        from arviz_base import extract

        return extract(
            dataset,
            var_names=self.var_names,
            filter_vars=self.filter_vars,
            sample_dims=[],
            combined=False,
            keep_dataset=True,
        )

    def columns(self, *, fixed: bool) -> list[str]:
        if fixed and "mean" not in self.statistics:
            return ["mean", *self.statistics]
        return list(self.statistics)

    def summarize(self, draws: xr.Dataset) -> xr.Dataset:
        from arviz_stats import summary

        return summary(draws, fmt="xarray", sample_dims=list(SAMPLE_AXES), **self.options)

    def formatting(self, stats: pd.DataFrame):
        """Infer display precision on canonical estimates before membership expansion."""
        if not self.auto_format:
            return None
        from arviz_base import rcParams
        from arviz_stats.summary import _build_fmt_map

        return _build_fmt_map(stats, rcParams["stats.round_to"]) if not stats.empty else {}


def format_table(entries, levels, formatting):
    """Remap ArviZ's per-entry display precision to the final labelled index."""
    result = entries.set_index(levels)
    if formatting is None:
        return result
    from arviz_stats.summary import SummaryDataFrame

    mapped = {}
    for column, labels in formatting.items():
        values = pd.Series(labels).reindex(entries.index)
        values.index = result.index
        mapped[column] = values.dropna().to_dict()
    return SummaryDataFrame(result, fmt_map=mapped)


def _empty_statistics(options):
    """Provide native column names when selected entries are all fixed or empty."""
    from arviz_base import rcParams

    kind = options.get("kind", "all")
    ci = options.get("ci_kind") or rcParams["stats.ci_kind"]
    probability = options.get("ci_prob")
    probability = rcParams["stats.ci_prob"] if probability is None else probability
    if ci not in {"hdi", "eti"} or not 0 < probability < 1:
        raise ValueError("Invalid credible interval settings")
    percent = int(100 * probability)
    columns = {
        "stats": ["mean", "sd", f"{ci}{percent}_lb", f"{ci}{percent}_ub"],
        "diagnostics": ["ess_bulk", "ess_tail", "r_hat", "mcse_mean", "mcse_sd"],
        "stats_median": ["median", "mad", f"eti{percent}_lb", f"eti{percent}_ub"],
        "diagnostics_median": ["ess_median", "ess_tail", "r_hat", "mcse_median"],
        "mc_diagnostics": ["mcse_mean", "ess_mean", "min_ss"],
    }
    columns["all"] = columns["stats"] + columns["diagnostics"]
    columns["all_median"] = columns["stats_median"] + columns["diagnostics_median"]
    if kind not in columns:
        raise ValueError("Invalid summary kind")
    return columns[kind]
