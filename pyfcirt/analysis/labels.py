"""Display projections of prepared measurement, response and entity identities."""

import numpy as np
import pandas as pd

MEASUREMENT_GROUP = ("channel", "model_response_format", "link", "size", "n_categories")


def model_response_format(model, response_format):
    return f"{model} / {response_format}" if response_format else model


def measurement_table(prepared):
    design = prepared.design
    table = pd.DataFrame(
        prepared.measurement_overview,
        columns=["size", "link", "link_multiplier", "n_categories", "n_response_categories"],
    )
    models, formats = design.unit_models, design.response_formats
    return table.rename_axis("unit_index").assign(
        channel=design.unit_channels,
        unit=design.unit_ids,
        model_response_format=list(map(model_response_format, models, formats)),
    )


def response_label(value, *, separator=" > "):
    """Format a display label while keeping ambiguous typed IDs distinguishable."""
    if not isinstance(value, tuple):
        return str(value)
    parts = [part for part in value if part is not None]
    names = list(map(str, parts))
    if len(set(names)) != len(set(parts)) or any(
        operator in name for name in names for operator in (" > ", " < ")
    ):
        names = list(map(repr, parts))
    if None in value:
        best = [f"{names[0]} (best)"] if value[0] is not None else []
        worst = [f"{names[-1]} (worst)"] if value[-1] is not None else []
        return " / ".join(best + worst)
    return separator.join(names)


def response_labels(values, formatter=str):
    """Create display aliases once, preserving different values with identical text."""
    unique = values.dropna().drop_duplicates().astype(object)
    labels = unique.map(formatter)
    if not labels.is_unique:
        labels = unique.map(repr)
    return values.map(dict(zip(unique, labels, strict=True)))


def comparison_labels(values, higher_prefers):
    """Name the declared scale direction, not each respondent's observed winner."""
    separator = " > " if higher_prefers == "first" else " < "
    return response_labels(values, lambda pair: response_label(pair, separator=separator))


def measurement_pair_labels(design, pair_index, unit_index):
    """Use the declared comparison direction for each pair label."""
    result = np.full(len(pair_index), pd.NA, dtype=object)
    positions = np.flatnonzero(pair_index >= 0)
    paired_units = pd.Series(unit_index[positions], index=positions)
    names = design.statement_labels
    units = design.units
    for unit, rows in paired_units.groupby(paired_units, sort=False):
        pairs, inverse = np.unique(pair_index[rows.index], return_inverse=True)
        first = design.pair_statement_1[pairs]
        second = design.pair_statement_2[pairs]
        labels = pd.Series(list(zip(names[first], names[second], strict=True)))
        formatted = comparison_labels(labels, units[unit].scale.higher_prefers)
        result[rows.index] = formatted.to_numpy()[inverse]
    return result


def entity_labels(indices, labels):
    """Resolve typed entity references without coercing integer IDs through floats."""
    indices = np.asarray(indices, dtype=int)
    result = np.full(indices.shape, pd.NA, dtype=object)
    active = indices >= 0
    result[active] = np.asarray(labels, dtype=object)[indices[active]]
    return result


def measurement_entry_labels(design, entries):
    """Project canonical entry references into display labels and one-based positions."""
    return {
        "statement": entity_labels(entries.statement_index, design.statement_labels),
        "pair": measurement_pair_labels(
            design, np.asarray(entries.pair_index), np.asarray(entries.unit_index)
        ),
        "trait": entity_labels(entries.trait_index, design.traits),
        "position": np.asarray(entries.threshold_position) + 1,
    }
