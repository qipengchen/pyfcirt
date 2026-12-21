"""Validate labelled output groups and build complete replacement result trees."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from uuid import uuid4

import numpy as np
import pandas as pd
import xarray as xr

from pyfcirt.analysis.samples import (
    compact_indexer,
    inference_method,
    posterior_samples,
    require_mcmc,
)
from pyfcirt.common.validation import fixed_values_match, identifiers
from pyfcirt.data.validation import _require_finite_real, validate_parameter_support
from pyfcirt.models.population import population_output_attrs

_SAMPLE_GROUPS = (
    "posterior",
    "unconstrained_posterior",
    "sample_stats",
    "log_likelihood",
    "log_prior",
)
SAMPLER_GROUPS = (*_SAMPLE_GROUPS, *(f"warmup_{name}" for name in _SAMPLE_GROUPS))
POSTERIOR_DEPENDENT_GROUPS = (
    "predictions",
    "predictions_constant_data",
    "posterior_predictive",
    "response_probabilities",
    "response_parameters",
    "posterior_predictive_checks",
    "discrepancy",
    "information",
)


def prepare_output(prepared, dataset, name, *, attached=False):
    """Validate result labels and attach their prepared identities."""
    if not isinstance(dataset, xr.Dataset):
        raise TypeError(f"{name}: output must be an xarray.Dataset")
    positions = {}
    for dim in dataset.dims:
        if dim not in prepared.coords:
            continue
        message = (
            f"{dim}: sample coordinates differ from the current model"
            if attached
            else f"{name}: output coordinate {dim!r} differs from this analysis"
        )
        if dim not in dataset.coords:
            raise ValueError(message)
        if attached:
            identifiers(dataset[dim].values, f"{name}.{dim}")
        subset = (name == "log_likelihood" and dim == "obs") or (
            name in {"posterior_predictive_checks", "discrepancy"}
            and dim in {"person", "block", "item", "pair", "unit", "obs"}
        )
        if subset:
            labels = dataset.get_index(dim)
            expected = pd.Index(prepared.coords[dim])
            matches = expected.equals(labels)
            if not matches:
                positions[dim] = expected.get_indexer(labels)
                matches = labels.is_unique and np.all(positions[dim] >= 0)
        else:
            matches = np.array_equal(dataset[dim], prepared.coords[dim])
        if not matches:
            raise ValueError(message)
    result = prepared.annotate_coordinates(dataset, positions=positions, require=attached)
    for variable, attrs in population_output_attrs(len(prepared.cohort.people)).items():
        if variable in result.data_vars:
            result[variable] = result[variable].assign_attrs(attrs)
    return result


def _posterior_structure(prepared, idata, *, attached=False):
    """Validate the axes of retained variables without requiring a full selection."""
    posterior = posterior_samples(idata)
    dimensions = {name: layout.dims for name, layout in prepared.parameters.layouts.items()}
    dimensions["theta"] = ("person", "trait")
    for name, dims in dimensions.items():
        if name in posterior.coords:
            raise ValueError(f"{name}: canonical parameters must be data variables")
        if name in posterior.data_vars:
            if posterior[name].dims != ("chain", "draw", *dims):
                raise ValueError(f"{name}: sample dimensions differ from the current model")
        elif attached and dims == (f"{name}_id",) and dims[0] in posterior.dims:
            raise ValueError(f"{dims[0]} requires its canonical parameter variable {name!r}")
    if not posterior.data_vars or not all(
        {"chain", "draw"} <= set(v.dims) and v.size for v in posterior.data_vars.values()
    ):
        raise ValueError("posterior requires nonempty draws with chain and draw dimensions")
    return posterior


def validate_attached_samples(prepared, idata, *, fixed=None, detach=False):
    """Validate and annotate externally supplied posterior arrays once."""
    posterior = _posterior_structure(prepared, idata, attached=True)
    if detach:
        # Snapshot external buffers before validation and prepared-coordinate assignment.
        # xarray retains lazy backends without materializing the entire result tree.
        posterior = posterior.copy(deep=True)
    layouts = prepared.parameters.layouts
    for name, value in posterior.data_vars.items():
        canonical = name == "theta" or name in layouts
        kind = value.dtype.kind
        if canonical:
            _require_finite_real(
                value, f"{name}: posterior draws must contain only finite real values"
            )
        elif kind not in "biufc" or (kind in "fc" and not np.isfinite(value.data).all()):
            raise ValueError(f"{name}: posterior draws must contain only finite numeric values")
    posterior = prepare_output(prepared, posterior, "posterior", attached=True)
    for name in posterior.data_vars.keys() & layouts.keys():
        layout = layouts[name]
        if len(layout.fixed_flat) and not fixed_values_match(
            posterior[name].data, layout.fixed, layout.fixed_flat
        ):
            raise ValueError(f"{name}: sample values conflict with fixed entries")
    if fixed is not None:
        for name in sorted(posterior.data_vars.keys() & fixed.data_vars.keys()):
            if not fixed_values_match(posterior[name].data, fixed[name].data):
                raise ValueError(f"{name}: sample values conflict with fixed calibration values")
    validate_parameter_support(posterior, layouts, fixed=fixed)
    if "sample_stats" in idata:
        stats = idata["sample_stats"].to_dataset()
        for axis in ("chain", "draw"):
            if axis not in stats.coords or not stats[axis].equals(posterior[axis]):
                raise ValueError("sample_stats must use the posterior chain/draw coordinates")
    return posterior


def replace_output_groups(idata, groups, *, remove=(), attrs=None):
    """Build the final tree once, retaining local coordinates and replacing whole subtrees."""
    replacements = {f"/{name.lstrip('/')}": dataset for name, dataset in groups.items()}
    replaced = replacements.keys() | {f"/{name.lstrip('/')}" for name in remove}
    nodes = {}
    for node in idata.subtree:
        path = node.path
        # DataTree visits parents first, so excluded branches need only one lookup.
        if path in replaced or path.rpartition("/")[0] in replaced:
            replaced.add(path)
        else:
            nodes[path] = node.to_dataset(inherit=node is idata)
    if attrs is not None:
        nodes["/"].attrs = attrs
    return xr.DataTree.from_dict(nodes | replacements, name=idata.name)


def prepare_outputs(
    prepared,
    idata: xr.DataTree,
    groups: Mapping[str, xr.Dataset] | None = None,
    *,
    remove: Sequence[str] = (),
    attrs: Mapping | None = None,
    verified_groups: Mapping[str, xr.Dataset] | None = None,
) -> xr.DataTree:
    """Prepare the complete next result tree before publication."""
    candidates = dict(verified_groups or {})
    if groups:
        candidates.update(
            (name, prepare_output(prepared, dataset, name)) for name, dataset in groups.items()
        )
    return replace_output_groups(idata, candidates, remove=remove, attrs=attrs)


def pool_log_likelihood(prepared, values, *, cached=None, positions=None):
    """Pool native batches and retained spans of the canonical observation axis."""
    arrays = []
    start = 0

    def retain(stop):
        if cached is not None and start < stop:
            arrays.append(cached.isel(obs=compact_indexer(positions[start:stop])))

    for batch in prepared.batches:
        if batch.response_name in values:
            retain(batch.obs_slice.start)
            arrays.append(values[batch.response_name].rename({batch.obs_dim: "obs"}))
            start = batch.obs_slice.stop
    size = len(prepared.coords["obs"])
    retain(size)
    if not arrays:
        return None
    result = (
        arrays[0]
        if len(arrays) == 1
        else xr.concat(arrays, dim="obs", join="exact", coords="minimal", compat="equals")
    )
    result = result.rename("response").transpose("chain", "draw", "obs")
    result.attrs = dict(
        inference_method="mcmc",
        observation_unit="prepared actual events",
        complete_observations=int(result.sizes["obs"] == size),
    )
    return result


def replace_configuration_metadata(idata, previous, candidate) -> xr.DataTree:
    """Discard graph-derived results while preserving generation truth and user groups."""
    return replace_output_groups(
        idata,
        candidate.result_metadata,
        remove=(
            *previous.result_metadata,
            "prior",
            "prior_predictive",
            "sample_stats_prior",
            "observed_data",
            *SAMPLER_GROUPS,
            *POSTERIOR_DEPENDENT_GROUPS,
        ),
    )


def calibration_attrs(prepared) -> dict[str, str]:
    attrs = {}
    if (calibration := prepared.calibration) is not None:
        if calibration.uncertainty is not None:
            attrs["calibration_uncertainty"] = calibration.uncertainty
        if calibration.point_source is not None:
            attrs["point_source"] = calibration.point_source
    return attrs


def finalize_samples(
    prepared,
    idata,
    sampled: xr.DataTree,
    *,
    sampling_attrs: Mapping,
    evidence: xr.Dataset | None,
    attached_posterior: xr.Dataset | None = None,
    posterior_batch_verified: bool = True,
) -> xr.DataTree:
    """Publish one complete posterior replacement for attachment or either sampler."""
    remove = [*SAMPLER_GROUPS, "calibration_evidence"]
    verified = {}
    attrs = {
        key: value
        for key, value in idata.attrs.items()
        if key
        not in {
            "sampling",
            "point_source",
            "calibration_uncertainty",
            "scoring_batch_identity",
        }
        and not key.startswith("sampling_")
    }
    if attached_posterior is None:
        posterior = _posterior_structure(prepared, sampled)
        require_mcmc(inference_method(sampled))
        outputs = {
            name: sampled[name].to_dataset()
            for name in SAMPLER_GROUPS
            if name in sampled and name != "posterior"
        }
        outputs["posterior"] = posterior
        if "log_likelihood" in outputs:
            pooled = pool_log_likelihood(prepared, outputs.pop("log_likelihood"))
            if pooled is not None:
                outputs["log_likelihood"] = pooled.to_dataset()
        attrs.update(inference_method="mcmc", posterior_run_id=uuid4().hex)
        if "log_likelihood" in outputs:
            outputs["log_likelihood"].attrs["posterior_run_id"] = attrs["posterior_run_id"]
        # An analysis-only tree reference cannot constrain a new full-prior fit.
        remove.extend(
            (*POSTERIOR_DEPENDENT_GROUPS, "estimates", "optimizer_result", "fixed_parameters")
        )
    else:
        # A fresh receiver may already have information evaluated at an explicit point.
        verified["posterior"] = attached_posterior
        outputs = {}
        if "sample_stats" in sampled:
            outputs["sample_stats"] = sampled["sample_stats"].to_dataset().copy(deep=True)
    if (fixed := prepared.result_metadata.get("fixed_parameters")) is not None:
        verified["fixed_parameters"] = fixed
    if evidence is not None:
        verified["calibration_evidence"] = evidence
    attrs.update(calibration_attrs(prepared))
    attrs.update(sampling_attrs)
    if posterior_batch_verified:
        attrs["scoring_batch_identity"] = prepared.scoring_batch_identity
    return prepare_outputs(
        prepared, idata, outputs, remove=remove, attrs=attrs, verified_groups=verified
    )
