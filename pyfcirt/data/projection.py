"""Project stable prepared identities and labelled result metadata."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, fields

import numpy as np
import xarray as xr

from pyfcirt.data.design import MeasurementDesign, freeze_arrays, readonly
from pyfcirt.data.parameters import PARAMETER_INDEX_FIELDS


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


def graph_coords(prepared) -> Mapping[str, np.ndarray]:
    """Expose only the axes used by construction, response support and results."""
    design, plan, index = prepared.design, prepared.parameters, prepared.observations.index
    theta = plan.theta_regression
    axes = dict(
        person=prepared.cohort.people,
        trait=design.traits,
        trait_aux=design.traits,
        centered_trait=design.centered_traits,
        noncentered_trait=design.noncentered_traits,
        statement=design.statements,
        block=design.blocks,
        item=design.items,
        unit=np.arange(len(design.units)),
        pair=np.arange(len(design.pair_unit)),
        population_group=design.population.labels,
        theta_predictor=np.array([], dtype=object) if theta is None else theta.design.term.values,
        obs=index.labels,
    )
    for layout in plan.layouts.values():
        if layout.dims == (f"{layout.kind}_id",):
            (dim,) = layout.dims
            axes[dim] = layout.entry_data[dim].values
    for batch in prepared.observations.batches:
        axes[batch.obs_dim] = index.labels[batch.obs_slice]
        axes[batch.category_dim] = np.arange(len(batch.events.labels), dtype=np.int64)
        if batch.events.basis is not None:
            axes[f"{batch.name}_difference"] = np.arange(
                batch.events.basis.shape[1], dtype=np.int64
            )
    return {name: readonly(values) for name, values in axes.items()}


def observed_data(observations) -> xr.Dataset:
    """Label administration, source rows and native response values."""
    admin, rows = observations.administration, observations.responses
    parents = rows.administration_index
    coords = dict(administration=np.arange(len(admin.person)), response_row=np.arange(len(parents)))
    values = dict(
        administration_person=("administration", admin.person),
        administration_unit=("administration", admin.unit),
        administration_status=("administration", admin.status),
        response_person=("response_row", admin.person[parents]),
        response_unit=("response_row", admin.unit[parents]),
        response_status=("response_row", rows.status),
        response_administration_index=("response_row", parents),
    )
    for prefix, statements in (
        ("response", rows.statements),
        ("response_source", rows.source_statements),
    ):
        for side, column in enumerate(statements.T, 1):
            values[f"{prefix}_statement_{side}"] = ("response_row", column)
    for batch in observations.batches:
        coords[batch.obs_dim] = observations.index.labels[batch.obs_slice]
        if batch.y is not None:
            values[batch.response_name] = batch.obs_dim, batch.y
    result = xr.Dataset(values, coords=coords)
    freeze_arrays(result)
    return result


def _observation_columns(prepared):
    design, cohort, index = prepared.design, prepared.cohort, prepared.observations.index
    units = index.unit
    return dict(
        person=index.person,
        unit=units,
        pair=index.pair,
        native_position=index.native_position,
        batch=index.batch,
        input_event_index=index.input_event_index,
        person_id=cohort.people[index.person],
        population_group_index=cohort.person_group[index.person],
        channel=design.unit_channels[units],
        model=design.unit_models[units],
        response_format=design.response_formats[units],
        block_index=design.unit_block[units],
        item_index=design.unit_item[units],
    )


def output_coords(prepared) -> xr.Dataset:
    """Label the prepared identity columns on their authoritative axes."""
    result = {}
    for layout in prepared.parameters.layouts.values():
        kind, dims = layout.kind, layout.dims
        # Population matrices already carry their mathematical identity axes.
        if dims != (f"{kind}_id",):
            continue
        for field in ("parameter_set_index", *PARAMETER_INDEX_FIELDS):
            name = f"{kind}_{field}"
            value = layout.entry_data.variables[field]
            if np.any(value.values >= 0):
                result[name] = value
    for field, values in _observation_columns(prepared).items():
        public = (
            f"obs_{field}_index" if field in {"person", "unit", "pair", "batch"} else f"obs_{field}"
        )
        result[public] = xr.Variable("obs", values)
    axes = {dim for variable in result.values() for dim in variable.dims}
    dataset = xr.Dataset(result, coords={dim: prepared.coords[dim] for dim in axes})
    freeze_arrays(dataset)
    return dataset


def annotate_coordinates(
    identities: xr.Dataset,
    dataset: xr.Dataset,
    *,
    positions: Mapping[str, np.ndarray] | None = None,
    require: bool = False,
) -> xr.Dataset:
    """Attach prepared identities using labels or already resolved positions."""
    names = [name for name in identities if identities.variables[name].dims[0] in dataset.dims]
    if require:
        for name in names:
            if name not in dataset.coords:
                raise ValueError(f"Missing prepared parameter identity coordinate: {name}")
    selected = identities[names]
    if positions is None:
        if missing := selected.sizes.keys() - dataset.coords.keys():
            raise ValueError(
                f"Result labels must match the frozen design: missing {sorted(missing)}"
            )
        try:
            selected = selected.sel({dim: dataset[dim].values for dim in selected.dims})
        except KeyError as error:
            raise ValueError(
                f"Result labels must match the frozen design: {error.args[0]}"
            ) from None
    elif positions:
        selected = selected.isel({dim: positions[dim] for dim in positions if dim in selected.dims})
    coordinates = {name: selected.variables[name] for name in names}
    for name, expected in coordinates.items():
        if name in dataset.coords and not dataset.variables[name].equals(expected):
            raise ValueError(f"{name}: coordinate conflicts with the prepared parameter contract")
    return dataset.assign_coords(coordinates)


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
            prepared.cohort.person_keys,
            prepared.cohort.person_group,
            np.empty((len(prepared.cohort.people), 0))
            if prepared.parameters.theta_regression is None
            else prepared.parameters.theta_regression.design.X.values,
            *(
                ([plan.design.X.values for plan in prepared.parameters.person_effect_regressions],)
                if prepared.parameters.person_effect_regressions
                else ()
            ),
            batches,
            prepared.fixed_parameters,
        )
    )


def calibration_identity(prepared) -> str:
    """Identify the frozen statistical design independently of the current responses."""
    design = prepared.design
    catalog = dict(prepared._measurement_catalog.variables)
    catalog.update(
        unit_id=xr.Variable("unit", design.unit_ids),
        item_statement=xr.Variable("item", design.item_statement),
        item_location_side=xr.Variable(("item", "trait"), design.item_location_side),
    )
    categories = prepared._categories
    specifications = [
        (
            type(spec).__name__,
            {
                field.name: getattr(spec, field.name)
                for field in fields(spec)
                if field.name not in {"priors", "statement_effect_parameterization"}
            },
        )
        for spec in (measurement.specification for measurement in prepared.parameters.measurements)
    ]
    recipe = prepared.design.population.recipe()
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
    for regression in prepared.parameters.regressions:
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
        for layout in prepared.parameters.shared_parameters
    }
    uses = prepared.parameters.uses
    if "kind" in uses:
        uses = uses.isel(parameter_use=uses.kind.isin(list(parameters)))
    return identity_digest(
        (
            "calibration-v2",
            catalog,
            categories,
            specifications,
            [asdict(unit.scale) for unit in prepared.design.units],
            population,
            predictors,
            parameters,
            uses,
        )
    )


def measurement_catalog(design: MeasurementDesign) -> xr.Dataset:
    """Select FC statements by global position so their saved labels retain item offsets."""
    columns = dict(
        unit_model=("unit", design.unit_models),
        unit_response_format=("unit", design.response_formats),
        unit_block=("unit", design.unit_block),
        unit_item=("unit", design.unit_item),
        statement_trait=("statement", design.statement_trait),
        statement_keying=("statement", design.statement_keying),
        statement_location_side=("statement", design.statement_location_side),
        pair_unit=("pair", design.pair_unit),
        pair_statement_1=("pair", design.pair_statement_1),
        pair_statement_2=("pair", design.pair_statement_2),
        item_q=(("item", "trait"), design.item_q),
    )
    if len(design.blocks):
        columns.update(
            fc_statement=(("block", "position"), design.fc_statement),
            fc_size=("block", design.fc_size),
        )
    for field in ("kind", "higher_prefers"):
        columns[f"unit_scale_{field}"] = (
            "unit",
            np.array([getattr(u.scale, field) for u in design.units], dtype=str),
        )
    coords = dict(
        trait=design.traits,
        trait_aux=design.traits,
        block=design.blocks,
        item=design.items,
        statement=design.statements,
        unit=np.arange(len(design.units), dtype=np.int64),
        population_group=design.population.labels,
        unit_channel=("unit", design.unit_channels),
        statement_label=("statement", design.statement_labels),
        statement_channel=("statement", design.statement_channels),
    )
    result = xr.Dataset(columns, coords=coords, attrs={"parameter_contract": 1}).isel(
        statement=np.flatnonzero(design.statement_channels == "fc")
    )
    freeze_arrays(result)
    return result


def category_catalog(design: MeasurementDesign) -> xr.Dataset:
    categories = [
        (index, position, value)
        for index, unit in enumerate(design.units)
        for position, value in enumerate(unit.scale.categories)
    ]
    scalar = _scalar_categories([row[2] for row in categories], "category_entry")
    for position, field in enumerate(("unit_index", "position")):
        scalar[field] = (
            "category_entry",
            np.asarray([row[position] for row in categories], dtype=np.int64),
        )
    freeze_arrays(scalar)
    return scalar


def design_dataset(prepared) -> xr.Dataset:
    """Saved measurement and observation identities, with no private construction state."""
    index = prepared.observations.index
    design = prepared._measurement_catalog.assign(
        person_group=("person", prepared.cohort.person_group),
        observation_source_obs_index=("observation_source", index.source_obs_index),
        observation_source_response_row_index=(
            "observation_source",
            index.source_response_row_index,
        ),
        **{
            f"obs_{name}": ("obs", values)
            for name, values in _observation_columns(prepared).items()
        },
    ).assign_coords(
        person=prepared.cohort.people,
        obs=index.labels,
        observation_source=np.arange(len(index.source_obs_index), dtype=np.int64),
    )
    freeze_arrays(design)
    return design


def response_support(observations) -> tuple[xr.Dataset, ...]:
    """Project the invariant support once per encoded batch."""
    datasets = []
    for batch in observations.batches:
        events, dimension = batch.events, batch.category_dim
        pairs = batch.projected_pairs
        if events.orders is None:
            support = _scalar_categories(events.labels, dimension)
        else:
            component = f"{batch.name}_pair" if pairs is not None else f"{batch.name}_component"
            pattern = [[-1 if value is None else value for value in row] for row in events.labels]
            support = xr.Dataset(
                {"pattern": ((dimension, component), np.asarray(pattern, dtype=np.int64))},
                coords={dimension: np.arange(len(events.labels), dtype=np.int64)},
            )
            if pairs is not None:
                support["pairs"] = (component, f"{batch.name}_pair_member"), pairs
            support.attrs["pattern_kind"] = (
                "ranking_positions" if pairs is None else "comparison_signature"
            )
        freeze_arrays(support)
        datasets.append(support)
    return tuple(datasets)


def result_metadata(prepared) -> dict[str, xr.Dataset]:
    """Publish the current parameter groups alongside the frozen response design."""
    result = {
        "parameter_uses": prepared.parameters.uses.copy(deep=False),
        **{
            f"parameter_data/{layout.kind}": layout.entry_data.copy(deep=False)
            for layout in prepared.parameters.layouts.values()
        },
    }
    if prepared.fixed_parameters is not None:
        result["fixed_parameters"] = prepared.annotate_coordinates(prepared.fixed_parameters)
    result = {
        "design": prepared.design_dataset,
        "categories": prepared._categories.copy(deep=False),
        **result,
    }
    observations = prepared.observations
    for batch_index, (batch, template) in enumerate(
        zip(observations.batches, observations.response_support, strict=True)
    ):
        unit = prepared.design.units[batch.unit_index]
        result[f"response_support/{batch.name}"] = template.assign_attrs(
            batch_index=batch_index,
            model=type(unit.model).__name__,
            response_format=batch.events.response_format or "",
            response_kind=unit.scale.kind,
            likelihood_kind=batch.likelihood_kind,
            response_name=batch.response_name,
            obs_dim=batch.obs_dim,
            category_dim=batch.category_dim,
        )
    for dataset in result.values():
        freeze_arrays(dataset)
    return result
