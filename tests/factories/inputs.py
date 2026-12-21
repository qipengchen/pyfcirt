"""Fresh measurement inputs, response tables and replay adapters."""

from dataclasses import replace

import pandas as pd
import pymc as pm

import pyfcirt as fc


def mixed_inputs():
    design = {
        "traits": {"A": ["a", "c", "e", "g", "i"], "B": ["b", "d", "f", "h"]},
        "blocks": {"pair": ["a", "b"], "7": ["c", "d", "e"], "quad": ["f", "g", "h", "i"]},
        "keying": {"b": -1},
    }
    answers = pd.DataFrame(
        {
            "person_id": [1, 1, 1, 2],
            "block_id": ["pair", "7", "quad", "pair"],
            "response": [[1, 2], [2, None, None], [1, None, None, 4], [2, 1]],
        }
    )
    inputs = fc.FCInput(
        design,
        fc.ResponseTable(answers, format="block_long"),
        blocks={"7": {"response_format": "pick"}, "quad": {"response_format": "mole"}},
    )
    items = fc.ItemInput(
        {"traits": {"A": ["pair"], "B": ["ordinal"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": [1, 2, 1],
                    "item_id": ["pair", "pair", "ordinal"],
                    "response": [1, 0, 0],
                }
            ),
            format="item_long",
        ),
        items={"ordinal": {"model": fc.GPCM(), "categories": (0, 1, 2)}},
    )
    return inputs, items


def mixed_model():
    return fc.Model(fc.PreparedData.from_inputs(mixed_inputs()))


def pair_input(**options):
    return fc.FCInput(
        {"traits": {"A": ["a"], "B": ["b"]}, "blocks": {"pair": ["a", "b"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": ["p"], "block_id": ["pair"], "response": [[1, 2]]}),
            format="block_long",
        ),
        **options,
    )


def graded_input(response, *, beta=False):
    design = {"traits": {"A": ["a"], "B": ["b"]}, "blocks": {"graded": ["a", "b"]}}
    scale = (
        fc.UnitIntervalScale(higher_prefers="second")
        if beta
        else fc.CategoryScale(("low", "equal", "high"), higher_prefers="second")
    )
    model = (
        fc.GTUM(link="beta_logit", priors={"response_precision": pm.Gamma.dist(alpha=2, beta=1)})
        if beta
        else fc.MGPPM()
    )
    return fc.FCInput(
        design,
        fc.ResponseTable(
            pd.DataFrame({"person_id": ["p"], "block_id": ["graded"], "response": [response]}),
            format="block_long",
        ),
        model=model,
        response_format=None,
        scale=scale,
    )


def fixed_tirt_design():
    return pd.DataFrame(
        {
            "block_id": ["b", "b"],
            "position": [1, 2],
            "statement_id": ["a", "c"],
            "trait": ["A", "B"],
            "keying": [1, -1],
            "fix_loading": [1.0, 1.2],
            "fix_var": [0.5, 0.8],
        }
    )


def generated_pair_frame(prepared, values):
    """Read decoded values and verify their published comparison provenance."""
    from pyfcirt.data.encoding import generated_rows
    from pyfcirt.data.prepare import with_observations

    design = prepared.design
    admin, responses = generated_rows(prepared, values)
    observed = with_observations(
        design, prepared.cohort, prepared.parameters, (admin, responses), purpose="observed"
    ).observed_data
    for row in responses.index[responses.native_response.to_numpy(dtype=bool)]:
        unit = design.units[observed.response_unit.values[row]]
        scale = unit.scale
        native = responses.at[row, "response"]
        if scale.kind == "unit_interval":
            response = 1 - native if scale.higher_prefers == "second" else native
        else:
            labels = (0, 1) if unit.response_format is not None else scale.categories
            response = labels[native]
        responses.at[row, "response"] = response
    return responses.assign(
        person_id=prepared.cohort.people[observed.response_person.values],
        unit_id=design.unit_ids[observed.response_unit.values],
        **{
            col: design.statement_labels[observed[f"response_{col}"].values]
            for col in ("statement_1", "statement_2", "source_statement_1", "source_statement_2")
        },
    )


def replay_design(training, data, keys):
    from pyfcirt.common.validation import align_rows
    from pyfcirt.covariates.design import apply_design

    return apply_design(
        training, data, *align_rows(data, keys, training.attrs["id_columns"], "covariates")
    )


def item_design(items):
    """Build a fresh single-trait design in the supplied item order."""
    return pd.DataFrame({"item_id": list(items), "trait": "A"})


def expand_responses(source, people):
    """Repeat the source form for each respondent, preserving table options."""
    frame = pd.concat(
        [source.responses.frame.assign(person_id=person) for person in people],
        ignore_index=True,
    )
    return replace(source, responses=replace(source.responses, frame=frame))
