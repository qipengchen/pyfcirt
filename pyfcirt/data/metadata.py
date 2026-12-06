"""Project stable prepared identities and labelled result metadata."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import fields

import numpy as np
import xarray as xr

from pyfcirt.data.arrays import freeze_arrays
from pyfcirt.data.coordinates import (
    PARAMETER_INDEX_FIELDS,
)


def _scalar_categories(values, dimension):
    """Project validated integer/string category codes into native storage types."""
    integer = np.asarray([not isinstance(value, str) for value in values], dtype=bool)
    limits = np.iinfo(np.int64)
    native_integer = [
        known and limits.min <= value <= limits.max
        for value, known in zip(values, integer, strict=True)
    ]
    return xr.Dataset(
        {
            "value_is_integer": (dimension, integer),
            "value_integer": (
                dimension,
                np.asarray(
                    [
                        value if known else 0
                        for value, known in zip(values, native_integer, strict=True)
                    ],
                    dtype=np.int64,
                ),
            ),
            "value_text": (
                dimension,
                np.asarray(
                    [
                        "" if known else str(value)
                        for value, known in zip(values, native_integer, strict=True)
                    ],
                    dtype=str,
                ),
            ),
        },
        coords={dimension: np.arange(len(values), dtype=np.int64)},
    )


def person_key(label):
    """Encode a normalized respondent ID for the persisted evidence history."""
    return hashlib.sha256(json.dumps(_semantic_identity_value(label)).encode()).hexdigest()


def identity_digest(value):
    encoded = json.dumps(_semantic_identity_value(value), separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _semantic_identity_value(value):
    if isinstance(value, xr.Dataset):
        return _semantic_identity_value(value.variables)
    if isinstance(value, xr.Variable):
        return _semantic_identity_value((value.dims, value.values))
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "biuf":
            dtype = value.dtype.newbyteorder("<")
            flat = np.asarray(value, dtype=dtype).ravel()
            return ["array", list(value.shape), dtype.str, hashlib.sha256(flat).hexdigest()]
        if value.dtype.kind == "U":
            return ["text", list(value.shape), value.ravel().tolist()]
        return ["array", list(value.shape), [_semantic_identity_value(v) for v in value.ravel()]]
    if isinstance(value, np.generic):
        return _semantic_identity_value(value.item())
    if isinstance(value, Mapping):
        entries = [
            (_semantic_identity_value(key), _semantic_identity_value(item))
            for key, item in value.items()
        ]
        return ["mapping", sorted(entries, key=lambda entry: json.dumps(entry[0], sort_keys=True))]
    if isinstance(value, (tuple, list)):
        return ["sequence", [_semantic_identity_value(item) for item in value]]
    if value is None:
        return ["none"]
    if type(value) in {str, int, bool}:
        return [type(value).__name__, value]
    if isinstance(value, float):
        return ["float", value if np.isfinite(value) else str(value)]
    raise TypeError(f"Unsupported calibration semantic value: {type(value).__name__}")


def output_coords(prepared) -> xr.Dataset:
    """Label the prepared identity columns on their authoritative axes."""
    result = {}
    for layout in prepared.parameters:
        kind, dims = layout.kind, layout.dims
        # Population matrices already carry their mathematical identity axes.
        if dims != (f"{kind}_id",):
            continue
        for field in ("parameter_set_index", *PARAMETER_INDEX_FIELDS):
            name = f"{kind}_{field}"
            value = layout.entry_data.variables[field]
            if np.any(value.values >= 0):
                result[name] = value
    for name, value in prepared.constant_data.variables.items():
        if name.startswith("obs_") and value.dims == ("obs",):
            field = name.removeprefix("obs_")
            public = f"obs_{field}_index" if field in {"person", "unit", "pair", "batch"} else name
            result[public] = value
    axes = {dim for variable in result.values() for dim in variable.dims}
    return xr.Dataset(result, coords={dim: prepared.constant_data.variables[dim] for dim in axes})


def scoring_batch_identity(prepared) -> str:
    """Identify the prepared likelihood, person inputs and fixed calibration."""
    batches = [
        (
            batch.unit_index,
            prepared.coords[batch.obs_dim],
            batch.person,
            batch.statement,
            batch.trait,
            # Keep the implicit positive direction in the existing batch-v2 digest.
            np.broadcast_to(1.0, batch.person.shape),
            batch.category_order,
            batch.administration_index,
            tuple(getattr(batch.events, field.name) for field in fields(batch.events)),
            batch.y,
        )
        for batch in prepared.batches
    ]
    return identity_digest(
        (
            "batch-v2",
            prepared.calibration_identity,
            prepared.person_keys,
            prepared.population.person_group,
            prepared.population.predictors,
            *(
                ([plan.design.X.values for plan in prepared.person_effect_regressions],)
                if prepared.person_effect_regressions
                else ()
            ),
            batches,
            prepared.fixed_parameters,
        )
    )


def calibration_identity(prepared) -> str:
    """Identify the frozen statistical design independently of the current responses."""
    design, categories = prepared._measurement_catalog
    catalog = dict(design.variables)
    catalog.update(
        {
            name: prepared.constant_data.variables[name]
            for name in ("unit_id", "item_statement", "item_location_side")
            if name in prepared.constant_data
        }
    )
    specifications = [
        (
            type(spec).__name__,
            {
                field.name: getattr(spec, field.name)
                for field in fields(spec)
                if field.name not in {"priors", "statement_effect_parameterization"}
            },
        )
        for spec in prepared.measurement_specs
    ]
    recipe = prepared.population.recipe
    population = {
        name: recipe[name]
        for name in (
            "group",
            "groups",
            "reference_group",
            "regression_by_group",
            "theta_residual_scale",
        )
    }
    predictors = []
    for regression in prepared.regressions:
        design = regression.design
        encoding = {
            name: design.attrs[name]
            for name in (
                "formula",
                "id_columns",
                "feature_records",
                "center_predictors",
                "standardize",
                "include_intercept",
                "compiler_version",
            )
        }
        if regression.targets[0].kind != "theta":
            if regression.person_effects:
                encoding["person_effects"] = regression.standardized_coefficients
                encoding.update(
                    {
                        name: design.attrs[name]
                        for name in ("group_basis", "group_columns", "group_levels")
                        if name in design.attrs
                    }
                )
            else:
                encoding["rows"] = design[
                    ["X", *(f"key_{i}" for i in range(len(encoding["id_columns"])))]
                ]
            targets = []
            for target in regression.targets:
                block = target.block
                shape = block.shape[:-1] if block.ordered else block.shape
                # Hash the logical layout so packing a runtime binding preserves saved identity.
                indices = np.full((2, *shape), -1, dtype=np.int64)
                indices.reshape(2, -1)[:, target.local_position] = (
                    target.row_index,
                    target.pool_index,
                )
                targets.append(
                    (
                        target.kind,
                        target.prior_role,
                        block.entry_index,
                        *indices,
                        target.noncentered,
                    )
                )
            encoding["targets"] = targets
        predictors.append((design.term.values, encoding))
    entry_fields = [
        "unit_index",
        "block_index",
        "statement_index",
        "item_index",
        "trait_index",
        "trait_aux_index",
        "pair_index",
        "category_index",
        "threshold_position",
        "population_group_index",
        "term",
        "target_kind",
        "scale",
        "pool_index",
        "fixed_value",
        "shared",
        "ordered_group_index",
        "lower_kind",
        "lower_entry_index",
        "upper_limit",
        "point_parameter",
        "fixed_for_scoring",
    ]
    parameters = {
        layout.kind: (
            {dim: prepared.coords[dim] for dim in layout.dims},
            layout.entry_data[entry_fields],
        )
        for layout in prepared.shared_parameters
    }
    uses = prepared.parameter_uses
    if "kind" in uses:
        uses = uses.isel(parameter_use=uses.kind.isin(list(parameters)))
    return identity_digest(
        (
            "calibration-v2",
            catalog,
            categories,
            specifications,
            [unit["scale"] for unit in prepared.constant_data.attrs["units"]],
            population,
            predictors,
            parameters,
            uses,
        )
    )


def measurement_catalog(prepared):
    """Freeze the measurement variables used by identity and publication."""
    constant = prepared.constant_data
    names = [
        name
        for name, value in constant.variables.items()
        if (
            name.startswith("unit_")
            and value.dims == ("unit",)
            or name
            in {
                "statement_label",
                "statement_channel",
                "statement_trait",
                "statement_keying",
                "statement_location_side",
            }
            or name.startswith("pair_")
            and value.dims == ("pair",)
        )
        and name != "unit_id"
    ]
    names.extend(
        name for name in ("fc_statement", "fc_size", "item_q") if name in constant.variables
    )
    design = xr.Dataset(
        {name: constant.variables[name] for name in names}, attrs={"parameter_contract": 1}
    )
    entity_dims = (
        "trait",
        "trait_aux",
        "block",
        "item",
        "statement",
        "unit",
        "population_group",
    )
    design = design.assign_coords(
        {dim: constant[dim].variable for dim in entity_dims if dim in constant.coords}
    )
    design = design.set_coords([name for name in names if name in constant.coords])
    # Public entity domains stay separate; the internal kernel axis also has items.
    design = design.isel(statement=np.flatnonzero(constant.statement_channel.values == "fc"))
    units = constant.attrs["units"]
    for field in ("kind", "higher_prefers"):
        design[f"unit_scale_{field}"] = (
            "unit",
            np.asarray([unit["scale"][field] for unit in units], dtype=str),
        )
    categories = [
        (index, position, value)
        for index, unit in enumerate(units)
        for position, value in enumerate(unit["scale"]["categories"])
    ]
    scalar = _scalar_categories([row[2] for row in categories], "category_entry")
    for position, field in enumerate(("unit_index", "position")):
        scalar[field] = (
            "category_entry",
            np.asarray([row[position] for row in categories], dtype=np.int64),
        )
    return design, scalar


def result_metadata(prepared) -> dict[str, xr.Dataset]:
    """Publish the current parameter groups alongside the frozen response design."""
    result = {
        "parameter_uses": prepared.parameter_uses.copy(deep=False),
        **{
            f"parameter_data/{layout.kind}": layout.entry_data.copy(deep=False)
            for layout in prepared.parameters
        },
    }
    if prepared.fixed_parameters is not None:
        result["fixed_parameters"] = prepared.annotate_coordinates(prepared.fixed_parameters)
    for dataset in result.values():
        freeze_arrays(dataset)
    return {**prepared.response_metadata, **result}


def response_metadata(prepared) -> Mapping[str, xr.Dataset]:
    if prepared._response_projection is not None:
        return prepared._response_projection
    constant = prepared.constant_data
    design, categories = prepared._measurement_catalog
    observations = {
        name: value
        for name, value in constant.variables.items()
        if name == "person_group"
        or name.startswith("obs_")
        and value.dims == ("obs",)
        or name.startswith("observation_source_")
    }
    design = design.assign(observations).assign_coords(
        person=constant.person.variable, obs=constant.obs.variable
    )
    design = design.set_coords([name for name in observations if name in constant.coords])
    result = {"design": design, "categories": categories.copy(deep=False)}
    models = constant.unit_model.values.tolist()
    for batch_index, batch in enumerate(prepared.batches):
        events, dimension = batch.events, batch.category_dim
        pairs = batch.projected_pairs
        if events.orders is None:
            support = _scalar_categories(events.labels, dimension)
        else:
            component = pairs.dims[0] if pairs is not None else f"{batch.name}_component"
            pattern = [[-1 if value is None else value for value in row] for row in events.labels]
            support = xr.Dataset(
                {"pattern": ((dimension, component), np.asarray(pattern, dtype=np.int64))},
                coords={dimension: constant[dimension]},
            )
            if pairs is not None:
                support["pairs"] = pairs
            support.attrs["pattern_kind"] = (
                "ranking_positions" if pairs is None else "comparison_signature"
            )
        unit = constant.attrs["units"][batch.unit_index]
        kind = unit["scale"]["kind"]
        support.attrs.update(
            batch_index=batch_index,
            model=models[batch.unit_index],
            response_format=events.response_format or "",
            response_kind=kind,
            likelihood_kind=batch.likelihood_kind,
            response_name=batch.response_name,
            obs_dim=batch.obs_dim,
            category_dim=dimension,
        )
        result[f"response_support/{batch.name}"] = support
    for dataset in result.values():
        freeze_arrays(dataset)
    return result
