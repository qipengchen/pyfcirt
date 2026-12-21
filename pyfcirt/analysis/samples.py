"""Labelled posterior states and canonical final values independent of the model runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

from pyfcirt.common.validation import has_labelled_axes

if TYPE_CHECKING:
    from pyfcirt.data.prepare import PreparedData

APPROXIMATE_METHODS = {"advi", "fullrank_advi", "map_laplace"}
SOURCE_COORDS = ("source_chain", "source_draw")
SAMPLE_AXES = ("chain", "draw")


@dataclass(frozen=True, slots=True)
class SampleSource:
    """One analysis's prepared layouts, labelled draws and calibration reference."""

    prepared: PreparedData
    posterior: xr.Dataset
    fixed: xr.Dataset | None
    inference_method: str | None

    def entry_draws(self, kind: str, entries: np.ndarray) -> np.ndarray:
        """Read selected final entries as (state, *entries.shape), broadcasting constants."""
        layout = self.prepared.parameters.layouts[kind]
        source, _, dimensions = next(final_parameter_sources(self, {kind: layout}))
        values = source[kind].transpose(*dimensions, *layout.dims)
        flat = values.stack(parameter_entry=layout.dims, create_index=False)
        selected = flat.isel(parameter_entry=compact_indexer(entries.ravel())).values
        states = self.posterior.sizes["chain"] * self.posterior.sizes["draw"]
        if not dimensions:
            return np.broadcast_to(selected.reshape(entries.shape), (states, *entries.shape))
        return selected.reshape(states, *entries.shape)


def inference_method(idata: xr.DataTree) -> str:
    """Honor both provenance locations and retain the untagged archive default."""
    root = idata.attrs
    posterior = idata["posterior"].attrs if "posterior" in idata else {}
    methods = [
        attrs["inference_method"] for attrs in (root, posterior) if "inference_method" in attrs
    ]
    if any(not isinstance(method, str) or not method for method in methods):
        raise ValueError("inference_method must be a nonempty string")
    if len(set(methods)) > 1:
        raise ValueError("Conflicting root and posterior inference_method declarations")
    return methods[0] if methods else "mcmc"


def require_mcmc(method: str) -> None:
    if method != "mcmc":
        raise NotImplementedError("This operation requires MCMC posterior samples")


def posterior_samples(idata, *, mcmc=False):
    """Read the posterior with its original, unique chain and draw labels."""
    if not isinstance(idata, xr.DataTree):
        raise TypeError("idata must be a DataTree")
    if "posterior" not in idata:
        raise ValueError("This operation requires standard posterior samples")
    if mcmc:
        require_mcmc(inference_method(idata))
    posterior = idata["posterior"].to_dataset()
    if not has_labelled_axes(posterior, SAMPLE_AXES):
        raise ValueError("posterior requires nonempty unique chain/draw sample labels")
    return posterior


def select_sample_axes(posterior: xr.Dataset, coords) -> tuple[xr.Dataset, dict]:
    """Select original sample labels, leaving parameter selectors for the caller."""
    remaining = dict(coords or {})
    selection = {axis: remaining.pop(axis) for axis in SAMPLE_AXES if axis in remaining}
    if not selection:
        return posterior, remaining
    if not has_labelled_axes(posterior, SAMPLE_AXES):
        raise ValueError("Sample selection requires a labelled posterior")
    selected = posterior.sel(selection)
    # Scalar selection retains a coordinate. Restore only the axes it dropped.
    selected = selected.expand_dims([axis for axis in SAMPLE_AXES if axis not in selected.dims])
    if any(selected.sizes[axis] == 0 for axis in SAMPLE_AXES):
        raise ValueError("Sample selection must retain at least one chain and draw")
    if not has_labelled_axes(selected, SAMPLE_AXES):
        raise ValueError("Sample selection requires unique chain and draw labels")
    return selected, remaining


def take_states(posterior, positions, *, chains, draws):
    """Select the stacked sample axis and keep its original labels."""
    selected = posterior.stack(state=("chain", "draw"), create_index=False).isel(state=positions)
    return (
        selected.assign_coords(
            state=draws,
            source_chain=selected.variables["chain"],
            source_draw=selected.variables["draw"],
        )
        .drop_vars(["chain", "draw"])
        .rename(state="draw")
        .expand_dims(chain=chains)
    )


def source_coords(values):
    return {name: values[name] for name in SOURCE_COORDS if name in values.coords}


def _same_sample_labels(values, posterior):
    return all(values.indexes[axis].equals(posterior.indexes[axis]) for axis in SAMPLE_AXES)


def prediction_positions(posterior, replicas):
    """Match full or paired predictive draws against the validated posterior axes."""
    if not has_labelled_axes(replicas, SAMPLE_AXES):
        raise ValueError("Prediction sample labels must be explicit and unique")
    sources = source_coords(replicas)
    positions = None
    if sources:
        if len(sources) != len(SOURCE_COORDS) or replicas.sizes["chain"] != 1:
            raise ValueError(
                "Selected predictions require paired source_chain/source_draw coordinates"
            )
        if any(value.dims != ("draw",) for value in sources.values()):
            raise ValueError("Predictive source labels must use the draw dimension")
        chain = posterior.indexes["chain"].get_indexer(replicas.source_chain.values)
        draw = posterior.indexes["draw"].get_indexer(replicas.source_draw.values)
        if ((chain < 0) | (draw < 0)).any():
            raise ValueError("Prediction source labels do not match the posterior")
        positions = chain * posterior.sizes["draw"] + draw
        if np.unique(positions).size != positions.size:
            raise ValueError("Predictions repeat a source posterior state")
    elif not _same_sample_labels(replicas, posterior):
        raise ValueError("Prediction sample labels do not match the posterior")
    return positions


def matches_cached_samples(values, posterior, run, cached_run):
    """Check full sample labels and provenance before reusing an output."""
    return (
        run is not None
        and run == cached_run
        and has_labelled_axes(values, SAMPLE_AXES)
        and _same_sample_labels(values, posterior)
    )


def compact_indexer(positions):
    if len(positions) and np.all(np.diff(positions) == 1):
        return slice(positions[0], positions[-1] + 1)
    return positions


def entries_by_kind(relations):
    return relations.index.to_frame(index=False).groupby("kind", sort=False).entry_index.unique()


def fixed_entries(layout, fixed):
    """Read the sole constraint template, overridden by an explicit conditioning point."""
    if fixed is not None and layout.kind in fixed:
        values = fixed[layout.kind].transpose(*layout.dims).values
        return values.astype(layout.fixed.dtype, copy=False), np.ones(layout.shape, dtype=bool)
    return layout.fixed, ~np.isnan(layout.fixed)


def final_parameter_sources(samples: SampleSource, layouts, *, draw=None):
    """Yield final node sources in precedence order, retaining lazy labelled arrays."""
    prepared, posterior = samples.prepared, samples.posterior
    sample_dims = SAMPLE_AXES
    if draw is not None:
        if not isinstance(draw, tuple) or len(draw) != 2:
            raise ValueError("draw must be a (chain_label, draw_label) pair")
        posterior = posterior.sel(chain=draw[0], draw=draw[1], drop=True)
        if set(SAMPLE_AXES).intersection(posterior.sizes):
            raise ValueError("draw must select one posterior state")
        sample_dims = ()
    pending = dict(layouts)
    for source, dimensions in ((samples.fixed, ()), (posterior, sample_dims)):
        if source is None:
            continue
        selected = {name: pending.pop(name) for name in tuple(pending) if name in source}
        if selected:
            yield source, selected, dimensions
    if unresolved := sorted(
        name for name, layout in pending.items() if layout is None or len(layout.free_flat)
    ):
        raise ValueError(f"Missing required final posterior nodes: {unresolved}")
    if pending:
        yield (
            xr.Dataset(
                {
                    name: xr.DataArray(
                        layout.fixed,
                        dims=layout.dims,
                        coords={dim: prepared.coords[dim] for dim in layout.dims},
                    )
                    for name, layout in pending.items()
                }
            ),
            pending,
            (),
        )
