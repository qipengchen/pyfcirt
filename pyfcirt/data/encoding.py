"""Encode prepared response events and project their labelled provenance."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from itertools import combinations, permutations, repeat
from math import factorial
from typing import TYPE_CHECKING
from warnings import warn

import numpy as np
import pandas as pd
import xarray as xr

from pyfcirt.data.arrays import LayoutBuilder, merge_prepared, readonly
from pyfcirt.data.coordinates import EventLayout, MeasurementLayout, PreparedBatch, SlotRef
from pyfcirt.data.normalization import (
    _PAIR_FIELDS,
    _PAIR_POSITIONS,
    _RESPONSE_STATES,
    _comparison_member_positions,
    _integer,
    _records,
    frozen_statement_order,
)

if TYPE_CHECKING:
    from pyfcirt.data.prepare import PreparedInputs


def _pair_row(first, second, size):
    """Position of an ordered pair in the lexicographic upper triangle."""
    return first * (2 * size - first - 1) // 2 + (second - first - 1)


def _known_pairs(order, response_format, *, pairs=None):
    """Project a native event onto its known comparisons, leaving middle orders unknown."""
    if pairs is not None:
        yield from ((int(a), int(b), int(bit)) for (a, b), bit in zip(pairs, order, strict=True))
        return
    ranks = {position: rank for rank, position in enumerate(order) if position is not None}
    for first, second in combinations(range(1, len(order) + 1), 2):
        if response_format == "rank":
            yield first - 1, second - 1, int(ranks[first] < ranks[second])
        elif response_format == "pick":
            if first == order[0] or second == order[0]:
                yield first - 1, second - 1, int(first == order[0])
        elif response_format == "mole":
            if first == order[0] or second == order[-1]:
                yield first - 1, second - 1, 1
            elif second == order[0] or first == order[-1]:
                yield first - 1, second - 1, 0


def response_category_count(unit):
    """Count complete declared answers without allocating the ranking catalogue."""
    size = unit["size"]
    match unit["response_format"]:
        case "rank":
            return factorial(size)
        case "pick":
            return size
        case "mole":
            return size * (size - 1)
        case None:
            return len(unit["scale"]["categories"]) or None


def _ranking_geometry(size):
    orders = np.asarray(tuple(permutations(range(size))), dtype=np.int64)
    scores = (size - 1 - np.argsort(orders, axis=-1)).astype(np.float64)
    eye = np.eye(size, dtype=np.float64)
    return dict(orders=orders, scores=scores, contrasts=eye[orders[:, :-1]] - eye[orders[:, 1:]])


def _ranking_catalog(geometry, response_format, pairs):
    """Partition the existing complete orders by task or recorded comparisons."""
    orders, scores = geometry["orders"], geometry["scores"]
    size = orders.shape[-1]
    if pairs:
        first, second = np.asarray(pairs, dtype=np.int64).T
        signatures = (scores[:, first] > scores[:, second]).astype(np.int8)
        patterns, codes = np.unique(signatures, axis=0, return_inverse=True)
        labels = tuple(map(tuple, patterns.tolist()))
        membership = np.arange(len(labels))[:, None] == codes
    elif response_format == "rank":
        labels = tuple(tuple(int(v) + 1 for v in row) for row in orders)
        membership = None  # Complete orders already are the response categories.
    elif response_format in {"pick", "mole"}:
        if response_format == "pick":
            labels = tuple((first, *([None] * (size - 1))) for first in range(1, size + 1))
        else:
            labels = tuple(
                (first, *([None] * (size - 2)), last)
                for first, last in permutations(range(1, size + 1), 2)
            )
        constraints = np.asarray([[0 if v is None else v for v in event] for event in labels])
        membership = np.all(
            (constraints[:, None] == 0) | (constraints[:, None] == orders[None] + 1), axis=-1
        )
    result = dict(
        labels=labels, codes={label: index for index, label in enumerate(labels)}, **geometry
    )
    if membership is not None:
        result["membership"] = membership
    return result


class ResponseEncoding:
    """Own reusable event tables and immutable ID fragments for one encoding call."""

    def __init__(self):
        self.geometry = {}
        self.catalogs = {}
        self.signatures = {}
        self.constraints = {}
        self.fragments = {}

    def catalog(self, size, response_format, pairs=()):
        pairs = tuple(pairs)
        key = size, pairs or response_format
        if key not in self.catalogs:
            if size not in self.geometry:
                self.geometry[size] = _ranking_geometry(size)
            self.catalogs[key] = _ranking_catalog(self.geometry[size], response_format, pairs)
        return dict(self.catalogs[key], response_format=response_format, pairs=pairs)

    def native_codes(self, size, response_format):
        """Index the exact comparison signatures for category-shaped observations."""
        key = size, response_format
        if key not in self.signatures:
            codes = {}
            for event, code in self.catalog(size, response_format)["codes"].items():
                signature = [-1] * (size * (size - 1) // 2)
                for a, b, bit in _known_pairs(event, response_format):
                    signature[_pair_row(a, b, size)] = bit
                codes[tuple(signature)] = code
            self.signatures[key] = codes
        return self.signatures[key]

    def augmentation(self, distribution, size, edges):
        """Resolve distinct order regions, then gather geometry in observation order."""
        patterns = dict.fromkeys(edges)
        regions = []
        for index, pattern in enumerate(patterns):
            patterns[pattern] = index
            key = distribution, size, pattern
            if key not in self.constraints:
                self.constraints[key] = distribution.observed_region(size, pattern)
            regions.append(self.constraints[key])
        basis, mask = distribution.observed_contrasts(*map(np.stack, zip(*regions, strict=True)))
        rows = np.fromiter(map(patterns.__getitem__, edges), dtype=np.intp, count=len(edges))
        return basis[rows], None if mask is None else mask[rows]

    def observation_ids(self, channel, unit, people, pairs):
        def fragment(value):
            key = type(value), value
            if key not in self.fragments:
                self.fragments[key] = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            return self.fragments[key]

        prefix, middle = "[" + fragment(channel) + ",", "," + fragment(unit) + ","
        pair_keys = repeat(None, len(people)) if pairs is None else map(tuple, pairs.tolist())
        return [
            prefix + fragment(person) + middle + fragment(pair) + "]"
            for person, pair in zip(people, pair_keys, strict=True)
        ]


def _graded_catalog(categories):
    scores = np.zeros((len(categories), 2), dtype=np.float64)
    half = len(categories) // 2
    scores[:half, 1] = np.arange(half, 0, -1)
    scores[-half:, 0] = np.arange(1, half + 1)
    return dict(
        response_format=None,
        labels=tuple(categories),
        scores=scores,
    )


@dataclass(frozen=True, slots=True)
class _EncodedEvents:
    # All columns follow likelihood order. A source of -1 denotes a joint
    # comparison event, whose provenance includes the administration's rows.
    parents: np.ndarray
    sources: np.ndarray
    y: np.ndarray | None
    pairs: np.ndarray | None = None
    edges: tuple | None = None


def _unit_events(unit, rows, *, specification, generate, encoding):
    """Encode aligned factor columns from validated unit-local rows."""
    response_format, scale = unit["response_format"], unit["scale"]
    pairs = rows.loc[:, list(_PAIR_POSITIONS)].to_numpy(dtype=np.int64)
    comparison_input = bool((pairs >= 0).any())
    if comparison_input and (pairs < 0).any():
        raise ValueError("One unit cannot mix block events and comparison rows")

    parents, sources = (
        rows[key].to_numpy(dtype=np.int64) for key in ("parent_index", "source_row")
    )
    values = rows.response.to_numpy()
    ranking = response_format is not None
    categories = (0, 1) if ranking else tuple(scale["categories"])
    catalog = dict(response_format=response_format, labels=categories)
    if specification.comparison_based:
        if not comparison_input and ranking:
            if generate:
                raise ValueError("Comparison models require comparison_schedule for generation")
            codes, orders = pd.factorize(values, sort=False)
            projection = np.asarray(
                [tuple(_known_pairs(order, response_format)) for order in orders], dtype=np.int64
            )
            count = projection.shape[1]
            projected = projection[codes].reshape(-1, 3)
            return [
                (
                    catalog,
                    _EncodedEvents(
                        parents.repeat(count),
                        sources.repeat(count),
                        projected[:, 2],
                        projected[:, :2],
                    ),
                )
            ]
        if not comparison_input:
            pairs = np.broadcast_to((0, 1), pairs.shape)
    elif unit["channel"] == "items":
        pairs = None
    elif specification.graded_events and scale["kind"] == "category" and not ranking:
        catalog, pairs = _graded_catalog(categories), None
    elif comparison_input:
        return _joint_comparison_events(
            unit, parents, pairs, values, specification, generate, encoding
        )
    else:
        catalog, pairs = encoding.catalog(unit["size"], response_format), None

    y, edges = None, None
    if not generate:
        if "native_response" in rows and rows.native_response.iat[0]:
            # Each generated unit uses one support. Direct item and comparison
            # outcomes are already expressed on that native support.
            y = values.astype(np.float64 if scale["kind"] == "unit_interval" else np.int64)
        elif scale["kind"] == "unit_interval":
            y = values.astype(np.float64)
            if scale["higher_prefers"] == "second":
                y = 1 - y
                if np.any((y <= 0) | (y >= 1)):
                    raise ValueError("Continuous scale reversal cannot be represented inside (0,1)")
        else:
            codes = catalog.get("codes")
            if codes is None:
                codes = {label: code for code, label in enumerate(catalog["labels"])}
            lookup = codes.__getitem__
            y = np.fromiter(map(lookup, values), dtype=np.int64, count=len(values))
        if specification.augmented_ranking:
            by_pattern = {
                order: tuple(_known_pairs(order, response_format))
                for order in dict.fromkeys(values)
            }
            edges = tuple(map(by_pattern.__getitem__, values))
    return [(catalog, _EncodedEvents(parents, sources, y, pairs, edges))]


def _joint_comparison_events(unit, row_parents, pairs, values, specification, generate, encoding):
    # Missing comparisons stay -1. Compatible rankings supply support without
    # filling in unobserved comparisons.
    response_format, size = unit["response_format"], unit["size"]
    codes, parents = pd.factorize(row_parents, sort=False)
    all_pairs = tuple(combinations(range(size), 2))
    matrix = np.full((len(parents), len(all_pairs)), -1, dtype=np.int8)
    matrix[codes, _pair_row(*pairs.T, size)] = 0 if generate else values.astype(np.int8)
    patterns, inverse = np.unique(matrix, axis=0, return_inverse=True)
    if not generate:
        native = encoding.native_codes(size, response_format)
    descriptors = []
    for pattern in patterns:
        observed = np.flatnonzero(pattern >= 0)
        subset = tuple(all_pairs[index] for index in observed)
        response, edges = None, ()
        if not generate:
            response = native.get(tuple(pattern))
            if response is None:
                codes = encoding.catalog(size, response_format, subset)["codes"]
                response = codes.get(tuple(pattern[observed]))
                if response is None:
                    raise ValueError("Comparisons have no compatible complete ranking")
            else:
                subset = ()
            if specification.augmented_ranking:
                edges = tuple((*all_pairs[index], int(pattern[index])) for index in observed)
        descriptors.append((subset, response, edges))
    groups = {}
    for index, code in enumerate(inverse):
        groups.setdefault(descriptors[code][0], []).append(index)
    events = []
    for subset, selected in groups.items():
        catalog = encoding.catalog(size, response_format, subset)
        observations = [descriptors[code] for code in inverse[selected]]
        y = None if generate else np.asarray([row[1] for row in observations], dtype=np.int64)
        edges = (
            tuple(row[2] for row in observations)
            if specification.augmented_ranking and not generate
            else None
        )
        events.append(
            (
                catalog,
                _EncodedEvents(
                    parents[selected], np.full(len(selected), -1, np.int64), y, edges=edges
                ),
            )
        )
    return events


def _put_array(dataset, name, value, dims):
    array = np.asarray(value)
    for dim, size in zip(dims, array.shape, strict=True):
        if dim not in dataset.coords:
            dataset.add_coords({dim: np.arange(size, dtype=np.int64)})
    dataset[name] = dims, array
    return name


def _batch_slots(arrays, batch_name, measurement, selections):
    """Apply prepared gather axes to the observed rows."""
    obs_dim = f"{batch_name}_obs"
    slots = []
    for slot in measurement.slots:
        key, axis, values = slot.key, slot.axis, slot.entry_index
        if (indices := selections.get(axis)) is not None:
            values = values[indices]
        dims = (obs_dim,) if axis in (None, "person") else (obs_dim, f"{batch_name}_{axis}")
        if values.ndim < len(dims):
            values = np.broadcast_to(values, (len(selections["person"]), *values.shape))
        prepared = SlotRef(key=key, kind=slot.kind, entry_index=readonly(values))
        _put_array(arrays, f"{batch_name}_{key}_entry_index", prepared.entry_index, dims)
        slots.append(prepared)
    return tuple(slots)


def _encode_batch(
    constant, unit, measurement, catalog, events, admin_people, *, index, offset, encoding
):
    """Build one typed batch and its labelled arrays for the shared observation catalogue."""
    name = f"b{index}"
    obs_dim, category_dim = f"{name}_obs", f"{name}_category"
    unit_index = unit["unit_index"]
    unit_label = constant.variables["unit_id"].values[unit_index]
    channel = unit["channel"]
    if channel == "items":
        item = constant.variables["unit_item"].values[unit_index]
        full_statement = constant.variables["item_statement"].values[item : item + 1]
        item_traits = np.flatnonzero(constant.variables["item_q"].values[item])
    else:
        block = constant.variables["unit_block"].values[unit_index]
        full_statement = constant.variables["fc_statement"].values[block, : unit["size"]]
        item_traits = None
    pairs = events.pairs
    parents = events.parents
    size = len(parents)
    statements = (
        full_statement[pairs]
        if pairs is not None
        else np.broadcast_to(full_statement, (size, len(full_statement)))
    )
    people = admin_people[parents]
    person_labels = constant.variables["person"].values[people].tolist()
    obs_ids = encoding.observation_ids(channel, unit_label, person_labels, pairs)
    labels = catalog["labels"]
    arrays = LayoutBuilder(
        coords={obs_dim: obs_ids, category_dim: np.arange(len(labels), dtype=np.int64)}
    )
    position_dim = f"{name}_position"
    statements = readonly(statements)
    _put_array(arrays, f"{name}_statement", statements, (obs_dim, position_dim))
    traits = (
        constant.variables["statement_trait"].values[statements]
        if item_traits is None
        else np.broadcast_to(item_traits, (size, len(item_traits)))
    )
    traits = readonly(traits)
    _put_array(
        arrays,
        f"{name}_trait",
        traits,
        (obs_dim, f"{name}_trait_position" if channel == "items" else position_dim),
    )
    # Labels/y stay in declared order. This is the sole categorical scale reversal.
    category_order = np.arange(len(labels), dtype=np.int64)
    categorical_scores = "scores" in catalog and "orders" not in catalog
    if (pairs is not None or categorical_scores) and unit["scale"]["higher_prefers"] == "second":
        category_order = category_order[::-1]
    category_order = readonly(category_order)
    _put_array(arrays, f"{name}_category_order", category_order, (category_dim,))
    pair_rows, pair_index = None, np.full(size, -1, np.int64)
    if pairs is not None:
        pair_rows = _pair_row(*pairs.T, unit["size"])
        pair_index = measurement.pair_indices[pair_rows]
    array_dims = {
        "orders": (f"{name}_pattern", position_dim),
        "scores": (f"{name}_pattern" if "orders" in catalog else category_dim, position_dim),
        "membership": (category_dim, f"{name}_pattern"),
        "contrasts": (f"{name}_pattern", f"{name}_difference", position_dim),
    }
    support = {}
    for field, dims in array_dims.items():
        if field in catalog:
            support[field] = readonly(np.asarray(catalog[field]))
            _put_array(arrays, f"{name}_{field}", support[field], dims)
    projected_pairs = None
    if catalog.get("pairs"):
        pair_variable = _put_array(
            arrays,
            f"{name}_pairs",
            readonly(np.asarray(catalog["pairs"], np.int64)),
            (f"{name}_pair", f"{name}_pair_member"),
        )
        projected_pairs = arrays[pair_variable]
    if events.edges is not None:
        basis, masks = encoding.augmentation(
            measurement.specification.distribution, unit["size"], events.edges
        )
        support["basis"] = readonly(basis)
        _put_array(
            arrays,
            f"{name}_basis",
            support["basis"],
            (obs_dim, f"{name}_difference", position_dim),
        )
        if masks is not None:
            support["mask"] = readonly(masks)
            _put_array(
                arrays,
                f"{name}_mask",
                support["mask"],
                (obs_dim, position_dim, f"{name}_position_aux"),
            )
    slots = _batch_slots(
        arrays,
        name,
        measurement,
        dict(position=pairs, trait_position=item_traits, threshold=pair_rows, person=people),
    )
    batch = PreparedBatch(
        name=name,
        response_name=f"{name}_response",
        likelihood_kind=unit["likelihood_kind"],
        obs_slice=slice(offset, offset + size),
        person=readonly(people),
        pair_index=readonly(pair_index),
        administration_index=readonly(parents),
        projected_pairs=projected_pairs,
        unit_index=unit_index,
        specification=measurement.specification,
        statement=statements,
        trait=traits,
        category_order=category_order,
        events=EventLayout(response_format=catalog["response_format"], labels=labels, **support),
        y=None if events.y is None else readonly(events.y),
        slots=slots,
        obs_dim=obs_dim,
        category_dim=category_dim,
        statement_keying=readonly(constant.variables["statement_keying"].values),
    )
    return arrays, batch


def _observation_layout(constant, observed, batches):
    """Extend the existing true-factor catalogue with prepared output provenance."""
    columns = {
        field: []
        for field in (
            "person",
            "unit",
            "pair",
            "native_position",
            "batch",
            "input_event_index",
        )
    }
    obs_ids, origins, arrays, coordinates = [], [], {}, {}
    for batch_index, (batch_arrays, batch, sources) in enumerate(batches):
        ids = batch_arrays.variables[batch.obs_dim].values
        size = len(ids)
        obs_ids.append(ids)
        origins.append(sources)
        columns["person"].append(batch.person)
        columns["pair"].append(batch.pair_index)
        columns["input_event_index"].append(batch.administration_index)
        columns["unit"].append(np.full(size, batch.unit_index, dtype=np.int64))
        columns["native_position"].append(np.arange(size, dtype=np.int64))
        columns["batch"].append(np.full(size, batch_index, dtype=np.int64))
    coordinates["obs"] = np.concatenate(obs_ids, dtype=str) if batches else np.array([], dtype=str)
    for field, values in columns.items():
        arrays[f"obs_{field}"] = (
            "obs",
            (np.concatenate(values, dtype=np.int64) if batches else np.array([], dtype=np.int64)),
        )
    people, units = arrays["obs_person"][1], arrays["obs_unit"][1]
    arrays["obs_person_id"] = "obs", constant.variables["person"].values[people]
    arrays["obs_population_group_index"] = "obs", constant.variables["person_group"].values[people]
    for field in ("channel", "model", "response_format", "block", "item"):
        suffix = "_index" if field in {"block", "item"} else ""
        arrays[f"obs_{field}{suffix}"] = "obs", constant.variables[f"unit_{field}"].values[units]
    origins = np.concatenate(origins) if batches else np.array([], dtype=np.int64)
    direct = origins >= 0
    obs_index, response_index = np.flatnonzero(direct), origins[direct]
    if not direct.all():
        # Joint comparison events refer to the complete recorded administration.
        grouped = pd.DataFrame(
            {
                "obs_index": np.flatnonzero(~direct),
                "administration": arrays["obs_input_event_index"][1][~direct],
            }
        ).merge(
            pd.DataFrame(
                {
                    "administration": observed.response_administration_index.values,
                    "response_index": observed.response_row.values,
                }
            ),
            on="administration",
        )
        obs_index = np.concatenate([obs_index, grouped.obs_index.to_numpy()])
        response_index = np.concatenate([response_index, grouped.response_index.to_numpy()])
        order = np.lexsort((response_index, obs_index))
        obs_index, response_index = obs_index[order], response_index[order]
    coordinates["observation_source"] = np.arange(len(obs_index), dtype=np.int64)
    arrays["observation_source_obs_index"] = "observation_source", obs_index
    arrays["observation_source_response_row_index"] = "observation_source", response_index
    return xr.Dataset(arrays, coords=coordinates)


_PAIR_COLUMNS = ("statement_1", "statement_2", "source_statement_1", "source_statement_2")


def index_response_rows(person_labels, units, channels, *, omitted=()):
    """Resolve administration once and complete omitted channels on the integer axes."""
    if any("person" not in c.tables["administration"] for c in channels):
        people = {label: index for index, label in enumerate(person_labels)}
    administration, responses = [], []
    offset = 0
    for channel in channels:
        admin, rows = (channel.tables[name] for name in ("administration", "responses"))
        channel_units = units[channel.channel]
        if "person" not in admin:
            unit_positions = {label: unit["unit_index"] for label, unit in channel_units.items()}
            admin = admin.assign(
                person=admin.person_id.map(people).to_numpy(dtype=np.int64),
                unit=admin.unit_id.map(unit_positions).to_numpy(dtype=np.int64),
            )
        admin = admin[["person", "unit", "status"]]
        if channel.channel in omitted:
            keys = ["person", "unit"]
            unit_axis = [unit["unit_index"] for unit in channel_units.values()]
            expected = pd.MultiIndex.from_product(
                (range(len(person_labels)), unit_axis), names=keys
            )
            absent = expected.difference(pd.MultiIndex.from_frame(admin[keys]), sort=False)
            if len(absent):
                admin = pd.concat(
                    [admin, absent.to_frame(index=False).assign(status="not_administered")],
                    ignore_index=True,
                )
        administration.append(admin)
        responses.append(
            pd.DataFrame(
                dict(
                    administration_index=rows.administration_index.to_numpy(dtype=np.int64)
                    + offset,
                    status=rows.status.to_numpy(),
                    response=rows.response.to_numpy(dtype=object),
                    pair_reversed=rows.get("pair_reversed", False),
                    **{
                        col: rows[col].to_numpy(dtype=np.int64)
                        if col in rows
                        else np.full(len(rows), -1, dtype=np.int64)
                        for col in _PAIR_POSITIONS
                    },
                )
            )
        )
        offset += len(admin)
    return (
        pd.concat(administration, ignore_index=True),
        pd.concat(responses, ignore_index=True),
    )


def encode_batches(
    constant: xr.Dataset,
    administration: pd.DataFrame,
    responses: pd.DataFrame,
    *,
    purpose: str,
    measurements: tuple[MeasurementLayout, ...],
) -> tuple[xr.Dataset, xr.Dataset, tuple[PreparedBatch, ...]]:
    """Encode indexed rows and publish the true observations and their origins."""
    generate = purpose == "generate"
    encoding = ResponseEncoding()
    people, units = (administration[col].to_numpy(dtype=np.int64) for col in ("person", "unit"))
    parents = responses.administration_index.to_numpy(dtype=np.int64)
    status = responses.status.to_numpy(dtype=str)
    active_status, _ = _RESPONSE_STATES[purpose]
    active = status == active_status
    positions = responses[list(_PAIR_POSITIONS)].to_numpy(dtype=np.int64)
    response_units = units[parents]
    fields = ["response", *_PAIR_POSITIONS]
    if "native_response" in responses:
        fields.append("native_response")
    events = responses.loc[active, fields].assign(
        unit=response_units[active],
        parent_index=parents[active],
        source_row=np.flatnonzero(active),
    )
    batches, batch_coords, values = [], {}, {}
    offset = 0
    for index, selected in events.groupby("unit", sort=True):
        unit = constant.attrs["units"][index]
        measurement = measurements[index]
        for catalog, encoded in _unit_events(
            unit,
            selected,
            specification=measurement.specification,
            generate=generate,
            encoding=encoding,
        ):
            arrays, batch = _encode_batch(
                constant,
                unit,
                measurement,
                catalog,
                encoded,
                people,
                index=len(batches),
                offset=offset,
                encoding=encoding,
            )
            batches.append((arrays, batch, encoded.sources))
            offset = batch.obs_slice.stop
            batch_coords[batch.obs_dim] = arrays.variables[batch.obs_dim]
            if batch.y is not None:
                values[batch.response_name] = batch.obs_dim, batch.y
    # Global indices belong to the published provenance; event construction uses local positions.
    statements = np.full_like(positions, -1)
    compared = positions[:, 0] >= 0
    if compared.any():
        blocks = constant.unit_block.values[response_units[compared]]
        statements[compared] = constant.fc_statement.values[blocks[:, None], positions[compared]]
    source_statements = np.where(
        responses.pair_reversed.to_numpy(dtype=bool)[:, None], statements[:, ::-1], statements
    )
    observed = xr.Dataset(
        dict(
            administration_person=("administration", people),
            administration_unit=("administration", units),
            administration_status=("administration", administration.status.to_numpy(dtype=str)),
            response_person=("response_row", people[parents]),
            response_unit=("response_row", response_units),
            response_status=("response_row", status),
            response_administration_index=("response_row", parents),
            **{
                f"response_{col}": ("response_row", indices)
                for col, indices in zip(
                    _PAIR_COLUMNS, (*statements.T, *source_statements.T), strict=True
                )
            },
            **values,
        ),
        coords={
            "administration": np.arange(len(administration), dtype=np.int64),
            "response_row": np.arange(len(responses), dtype=np.int64),
            **batch_coords,
        },
    )
    pieces = [arrays for arrays, _, _ in batches]
    pieces.append(_observation_layout(constant, observed, batches))
    observation_variables = tuple(
        dict.fromkeys(name for piece in pieces for name in piece.variables)
    )
    result = merge_prepared([constant, *pieces])
    result.attrs["observation_variables"] = observation_variables
    obs_person = result.variables["obs_person"].values
    obs_pair = result.variables["obs_pair"].values
    obs_admin = result.variables["obs_input_event_index"].values
    prepared_batches = tuple(
        replace(
            batch,
            person=readonly(obs_person[batch.obs_slice]),
            pair_index=readonly(obs_pair[batch.obs_slice]),
            administration_index=readonly(obs_admin[batch.obs_slice]),
        )
        for _, batch, _ in batches
    )
    return result, observed, prepared_batches


def warn_unobserved_statements(constant, batches):
    """Report unused FC design entries, without changing the design or its anchors."""
    observed = set()
    unit_channels = constant.variables["unit_channel"].values
    for batch in batches:
        if unit_channels[batch.unit_index] != "fc":
            continue
        statements = batch.statement
        if batch.projected_pairs is not None:
            statements = statements[0][batch.projected_pairs.values]
        observed.update(np.unique(statements).tolist())
    labels = constant.variables["statement_label"].values
    channels = constant.variables["statement_channel"].values
    missing = [
        label
        for index, label in enumerate(labels)
        if channels[index] == "fc" and index not in observed
    ]
    if missing:
        warn(
            f"Statements without observed comparisons: {missing!r}. "
            "Remove unused entries from the design if they are not intentional.",
            UserWarning,
            stacklevel=3,
        )


def observed_response_view(prepared, unit, representation, encoding):
    """Read a display view from the unit's prepared batches and comparison positions."""
    constant = prepared.constant_data
    index = unit["unit_index"]
    statements = (
        constant.fc_statement.values[constant.unit_block.values[index], : unit["size"]]
        if unit["channel"] == "fc"
        else np.array([], dtype=np.int64)
    )
    labels, response_format = constant.statement_label.values[statements], unit["response_format"]
    frames = []
    for batch in prepared.batches_by_unit[index]:
        if batch.y is None:
            continue
        rows = pd.DataFrame({"person": constant.person.values[batch.person], "code": batch.y})
        events, pairs = batch.events, batch.projected_pairs
        support = events.labels
        if events.orders is None or (representation == "categories" and pairs is None):
            rows["category"] = rows.code.map(dict(enumerate(support)))
            rows["pair"] = None
            if (
                unit["channel"] == "fc"
                and events.orders is None
                and not (
                    representation == "categories" and response_format is None and unit["size"] == 2
                )
            ):
                if batch.specification.comparison_based:
                    positions = constant.pair_positions.values[batch.pair_index]
                    rows["pair"] = pd.MultiIndex.from_arrays(positions.T).to_flat_index()
                else:
                    # Whole-block graded events are supported only for dyads.
                    rows["pair"] = [(0, 1)] * len(rows)
        else:
            # Project each observed category once, not once per person.
            projection = []
            positions = None if pairs is None else pairs.values
            for code in rows.code.unique():
                known = _known_pairs(support[int(code)], response_format, pairs=positions)
                projection.extend((code, (first, second), bit) for first, second, bit in known)
            lookup = pd.DataFrame(projection, columns=["code", "pair", "category"])
            rows = rows.merge(lookup, on="code", sort=False)
            rows["code"] = rows["category"]  # Projected comparisons use binary codes.
        frames.append(rows)
    if not frames:
        return pd.DataFrame(columns=["person", "pair", "category"])
    result = pd.concat(frames, ignore_index=True)
    if representation == "categories" and result.pair.notna().any():
        context = f"Block {constant.unit_id.values[unit['unit_index']]!r}: categories"
        if response_format is None:
            raise ValueError(f"{context} requires a recorded original ranking response_format")
        catalog = encoding.catalog(unit["size"], response_format)
        matrix = result.dropna(subset="pair").pivot(
            index="person", columns="pair", values="category"
        )
        patterns, inverse = np.unique(
            matrix.fillna(-1).to_numpy(dtype=np.int8), axis=0, return_inverse=True
        )
        first, second = np.asarray(matrix.columns.tolist()).T
        signatures = (catalog["scores"][:, first] > catalog["scores"][:, second]).astype(np.int8)
        selected = []
        for pattern in patterns:
            compatible = np.all((pattern < 0) | (signatures == pattern), axis=-1)
            possible = (
                catalog["membership"][:, compatible].any(axis=-1)
                if "membership" in catalog
                else compatible
            )
            if possible.sum() != 1:
                raise ValueError(f"{context} cannot be uniquely recovered; use pairwise")
            selected.append(int(np.flatnonzero(possible)[0]))
        recovered = pd.DataFrame({"person": matrix.index, "code": np.asarray(selected)[inverse]})
        recovered["category"] = recovered.code.map(dict(enumerate(catalog["labels"])))
        result = pd.concat(
            [result.loc[result.pair.isna()], recovered.assign(pair=None)], ignore_index=True
        )
    result = result.sort_values(["pair", "code"], kind="stable").drop(columns="code")
    if representation == "categories" and response_format is not None:
        result["category"] = result.category.map(
            lambda outcome: tuple(
                None if position is None else labels[position - 1] for position in outcome
            )
        )
    elif representation == "pairwise":
        result["pair"] = result.pair.map(lambda pair: tuple(labels[list(pair)]))
    return result


def generated_rows(prepared: PreparedInputs, values: xr.Dataset):
    """Keep direct native outcomes and expand ranking events to their recorded comparisons."""
    constant, source = prepared.constant_data, prepared.observed_data
    administration = pd.DataFrame(
        dict(
            person=source.administration_person.values,
            unit=source.administration_unit.values,
            status=np.where(
                source.administration_status.values == "scheduled",
                "answered",
                source.administration_status.values,
            ),
        )
    )
    parents, first, second = (
        source[f"response_{field}"].values
        for field in ("administration_index", "statement_1", "statement_2")
    )
    reversed_rows = source.response_source_statement_1.values != first
    status = source.response_status.values
    inactive = ~np.isin(status, ["answered", "scheduled"])
    reserved = inactive & (first >= 0)
    reserved_pairs = set(zip(parents[reserved], first[reserved], second[reserved], strict=True))
    reversed_pairs = set(
        zip(parents[reversed_rows], first[reversed_rows], second[reversed_rows], strict=True)
    )
    pair_catalog = constant.pair_positions.values
    rows = []
    for batch in prepared.batches:
        name, dimension = batch.response_name, batch.obs_dim
        if name not in values:
            raise ValueError(f"Generated values are missing {name!r}")
        value = values[name]
        if value.dims != (dimension,) or value.sizes[dimension] != constant.sizes[dimension]:
            raise ValueError(f"{name!r} must contain one replicate along {dimension!r}")
        if dimension in value.coords and not value[dimension].variable.equals(
            constant.variables[dimension]
        ):
            raise ValueError(f"{name!r} observation coordinates differ from the prepared batch")
        unit = constant.attrs["units"][batch.unit_index]
        events, scale = batch.events, unit["scale"]
        labels = events.labels
        channel = unit["channel"]
        continuous = scale["kind"] == "unit_interval"
        if channel == "fc":
            block = constant.unit_block.values[batch.unit_index]
            members = constant.fc_statement.values[block, : unit["size"]]
        pairs = batch.projected_pairs
        pair_positions = None if pairs is None else pairs.values
        by_code = {}
        for raw, parent, comparison in zip(
            value.values, batch.administration_index, batch.pair_index, strict=True
        ):
            if continuous:
                native = response = float(raw)
                if not 0 < native < 1:
                    raise ValueError(f"{name!r} contains a response outside (0,1)")
                if scale["higher_prefers"] == "second":
                    response = 1 - response
                    if not 0 < response < 1:
                        raise ValueError("Decoded continuous response is outside (0,1)")
            else:
                native = _integer(raw, f"{name!r} generated category")
                if not 0 <= native < len(labels):
                    raise ValueError(f"{name!r} contains a category outside frozen support")
            if channel == "items":
                rows.append((parent, native, -1, -1, False, "answered", True))
                continue
            direct = events.orders is None and comparison >= 0
            if events.orders is None:
                a, b = pair_catalog[comparison] if comparison >= 0 else (0, 1)
                # Block-level graded MGPPM still needs its category label.
                known = ((a, b, native if direct else labels[native]),)
            else:
                if native not in by_code:
                    by_code[native] = tuple(
                        _known_pairs(labels[native], events.response_format, pairs=pair_positions)
                    )
                known = by_code[native]
            for a, b, outcome in known:
                pair = parent, members[a], members[b]
                if pair in reserved_pairs:
                    continue
                reverse = pair in reversed_pairs
                if reverse and continuous and not 0 < 1 - response < 1:
                    raise ValueError("Decoded reversed response is outside (0,1)")
                rows.append((parent, outcome, a, b, reverse, "answered", direct))

    # Keep recorded nonresponses separate from the newly generated likelihood rows.
    positions = np.full((np.count_nonzero(inactive), 2), -1, dtype=np.int64)
    if reserved_pairs:
        blocks = constant.unit_block.values[source.response_unit.values[reserved]]
        order = frozen_statement_order(constant, indexed=True)
        positions[reserved[inactive]] = (
            _comparison_member_positions(order, blocks, first[reserved], second[reserved]).T - 1
        )
    rows.extend(
        zip(
            parents[inactive],
            repeat(None, len(positions)),
            *positions.T,
            reversed_rows[inactive],
            status[inactive],
            repeat(False, len(positions)),
            strict=True,
        )
    )
    return administration, _records(
        rows, ("administration_index", "response", *_PAIR_FIELDS, "status", "native_response")
    )
