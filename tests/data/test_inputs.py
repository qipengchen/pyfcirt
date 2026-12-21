"""Channel declarations, design syntax, model options and response scales."""

from dataclasses import replace

import pandas as pd
import pytest

import pyfcirt as fc
from tests.assertions import assert_same_preparation
from tests.factories.inputs import graded_input, mixed_inputs, pair_input


@pytest.mark.parametrize(
    "options",
    [
        {"model": "unknown"},
        {"model": fc.GPCM()},
        {"blocks": ("pair",)},
        {"blocks": {"other": {}}},
        {"blocks": []},
        {"response_format": "graded"},
        {"scale": 3},
        {"scale": fc.CategoryScale((0, 1), higher_prefers="neither")},
        {"scale": fc.CategoryScale((0, 1), labels=("only one",))},
        {"scale": fc.CategoryScale((0, 1), labels=("", "high"))},
        {"scale": fc.CategoryScale((0, 1), higher_prefers="second")},
        {"scale": fc.UnitIntervalScale()},
    ],
)
def test_unit_declaration_errors_are_checked_without_model_build(options):
    with pytest.raises((TypeError, ValueError)):
        fc.PreparedData.from_inputs(pair_input(**options))


def test_ranking_binary_scale_and_labelled_graded_scale_are_frozen():
    state = fc.PreparedData.from_inputs(
        pair_input(scale=fc.CategoryScale((0, 1), labels=("no", "yes")))
    )
    assert state.design.units[0].scale.labels == ("no", "yes")
    source = graded_input("equal")
    state = fc.PreparedData.from_inputs(
        replace(source, scale=fc.CategoryScale(("low", "equal", "high"), labels=("L", "E", "H")))
    )
    assert state.design.units[0].scale.labels == ("L", "E", "H")


@pytest.mark.parametrize(
    "text",
    [
        "A:",
        '[traits]\nA~ "a"\nB~ b\n[blocks]\npair ~ a b',
        "A: a",
        "[traits]\nA~ a\nB~ b\n[blocks]\npair ~ a b\npair other ~ [MGPPM]",
        "A B: a\npair = a b",
    ],
)
def test_design_grammar_rejects_empty_quoted_and_unknown_declarations(text):
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(replace(pair_input(), design=text))


def test_item_sides_can_be_declared_for_only_some_items():
    source = mixed_inputs()[1]
    state = fc.PreparedData.from_inputs(
        replace(
            source,
            design="[traits]\nA~ 7 ordinal\nside +~ 7",
            items={},
            responses=replace(
                source.responses,
                frame=pd.DataFrame({"person_id": ["p"], "item_id": ["7"], "response": [1]}),
            ),
        )
    )
    assert state.design.item_location_side[0, 0] == 1


def test_declarations_and_channels_must_be_explicit():
    source = mixed_inputs()[0]
    for data in ([], (), source.responses, (source, source)):
        with pytest.raises((TypeError, ValueError)):
            fc.PreparedData.from_inputs(data)
    with pytest.raises(ValueError, match="response_format"):
        fc.PreparedData.from_inputs(replace(source, response_format="comparison"))
    with pytest.raises(ValueError, match="format"):
        fc.PreparedData.from_inputs(
            replace(source, responses=replace(source.responses, format="guess"))
        )


def test_declared_unobserved_categories_are_preserved():
    state = fc.PreparedData.from_inputs(mixed_inputs()[1])
    units = state.design.units
    assert units[1].scale.categories == (0, 1, 2)
    source = mixed_inputs()[1]
    bad = source.responses.frame.copy()
    bad.loc[2, "response"] = 999
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(replace(source, responses=replace(source.responses, frame=bad)))


@pytest.mark.parametrize(
    "categories",
    [
        (0, 0),
        (0,),
        (False, True),
        ("low", "mid", "high"),
        (0, "neutral", 2),
        (2, 1, 0),
        (0.0, 1.0),
        (1, 3, 9),
        (0, 2),
    ],
)
def test_invalid_declared_item_support(categories):
    source = mixed_inputs()[1]
    with pytest.raises((ValueError, TypeError)):
        fc.PreparedData.from_inputs(replace(source, categories=categories))


def test_measurement_model_names_are_read_only():
    from pyfcirt.models.specification import MEASUREMENT_MODELS

    with pytest.raises(TypeError):
        MEASUREMENT_MODELS["MGPPM"] = fc.MGPPM


def test_documented_fc_design_string_matches_explicit_dataframe():
    design = """
    # The complete example in docs/data.md, including intentionally free sides.
    [traits]
    agency ~ A C E
    communion ~ B D F
    [blocks]
    B1 ~ A B
    B2 ~ C D
    B3 ~ E F
    sign - ~ C F
    side + ~ A C
    side - ~ B D
    side 0 ~ E F
    """
    explicit = pd.DataFrame(
        [
            ("B1", 1, "A", "agency", 1, 1),
            ("B1", 2, "B", "communion", 1, -1),
            ("B2", 1, "C", "agency", -1, 1),
            ("B2", 2, "D", "communion", 1, -1),
            ("B3", 1, "E", "agency", 1, 0),
            ("B3", 2, "F", "communion", -1, 0),
        ],
        columns=["block_id", "position", "statement_id", "trait", "keying", "location_side"],
    )
    responses = fc.ResponseTable(
        pd.DataFrame(
            {
                "person_id": ["p"] * 3,
                "block_id": ["B1", "B2", "B3"],
                "response": [[1, 2], [2, 1], [1, 2]],
            }
        ),
        format="block_long",
    )
    assert_same_preparation(
        fc.PreparedData.from_inputs(fc.FCInput(design, responses)),
        fc.PreparedData.from_inputs(fc.FCInput(explicit, responses)),
    )


def test_fc_range_and_block_model_declarations_match_mapping_overrides():
    design = """
    [traits]
    first ~ S01-S02
    second ~ S03-S04
    [blocks]
    B1 ~ S01 S03
    B2 ~ S02 S04
    * ~ [TwoPLRank]
    """
    mapping = {
        "traits": {"first": ["S01", "S02"], "second": ["S03", "S04"]},
        "blocks": {"B1": ["S01", "S03"], "B2": ["S02", "S04"]},
    }
    responses = fc.ResponseTable(
        pd.DataFrame(
            {"person_id": ["p", "p"], "block_id": ["B1", "B2"], "response": [[1, 2], [2, 1]]}
        ),
        format="block_long",
    )
    expected = fc.PreparedData.from_inputs(fc.FCInput(mapping, responses, model=fc.TwoPLRank()))
    assert_same_preparation(fc.PreparedData.from_inputs(fc.FCInput(design, responses)), expected)


def test_item_design_string_ranges_shared_loadings_and_sides_match_dataframe():
    design = """
    [traits]
    agency ~ I01-I03
    communion ~ I03
    side + ~ I01 I03
    side - ~ I02
    """
    explicit = pd.DataFrame(
        {
            "item_id": ["I01", "I02", "I03", "I03"],
            "trait": ["agency", "agency", "agency", "communion"],
            "location_side": [1, -1, 1, 1],
        }
    )
    responses = fc.ResponseTable(
        pd.DataFrame(
            {"person_id": ["p"] * 3, "item_id": ["I01", "I02", "I03"], "response": [0, 1, 2]}
        ),
        format="item_long",
    )
    options = dict(model=fc.GGUM(), categories=(0, 1, 2))
    assert_same_preparation(
        fc.PreparedData.from_inputs(fc.ItemInput(design, responses, **options)),
        fc.PreparedData.from_inputs(fc.ItemInput(explicit, responses, **options)),
    )


@pytest.mark.parametrize(
    "text",
    [
        "[traits]\nA~ a\nB~ b\n[blocks]\nb ~ a b\nsign +~ a\nsign -~ a",
        "[traits]\nA~ a\nB~ a b\n[blocks]\nb ~ a b",
        "[traits]\nA~ a\nA~ b\n[blocks]\nb ~ a b",
        "[traits]\nA~ a\nB~ b\n[blocks]\nb ~ a b\nb ~ a b",
        "[traits]\nA~ a\nB~ b\n[blocks]\nb ~ a b\nside 2~ a",
        "[traits]\nA~ a\nB~ b\n[blocks]\nb ~ a b\nside +~ unknown",
        "[traits]\nA~ a\nB~ b\n[blocks]\nb ~ a unknown",
        "[traits]\nA~ a\nB~ b\n[blocks]\nb ~ a b\nb ~ [MGPPM]\nb ~ [TwoPLRank]",
        "[traits]\nA~ a\nB~ b\n[blocks]\nb ~ a b\nb ~ [MGPPM TwoPLRank]",
        "[traits]\nA~ a\nB~ b\n[blocks]\nb ~ a b\nmalformed",
        "[traits]\nA~ a\nB~ b\n[blocks]\nb ~ a b\nextra ~ [: a]",
        "[traits]\nA~ S03-S01\nB~ b\n[blocks]\nb ~ S03 b",
        "[traits]\nA~ S01-T02\nB~ b\n[blocks]\nb ~ S01 b",
        "[traits]\nA~ S01-S2\nB~ b\n[blocks]\nb ~ S01 b",
    ],
)
def test_fc_design_string_conflicts_and_malformed_declarations_are_errors(text):
    responses = fc.ResponseTable(
        pd.DataFrame({"person_id": ["p"], "block_id": ["b"], "response": [[1, 2]]}),
        format="block_long",
    )
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(fc.FCInput(text, responses))


@pytest.mark.parametrize(
    "text",
    [
        "A = i",
        "[traits]\nA~ i\nA~ j",
        "[traits]\nA~ i\nside +~ unknown",
        "[traits]\nA~ i\nside +~ i\nside -~ i",
        "[traits]\nA~ i\nside 2~ i",
    ],
)
def test_item_design_string_conflicts_are_errors(text):
    responses = fc.ResponseTable(
        pd.DataFrame({"person_id": ["p"], "item_id": ["i"], "response": [1]}), format="item_long"
    )
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(fc.ItemInput(text, responses))


@pytest.mark.parametrize(
    "override",
    [
        {},
        {"pair": {}},
        {"pair": {"model": "MGPPM"}},
    ],
)
def test_omitted_block_fields_inherit_wildcard_response_format(override):
    source = pair_input(model=fc.TwoPLRank(), response_format="mole")
    design = "[traits]\nA ~ a\nB ~ b\n[blocks]\n* ~ [MGPPM, pick]\npair ~ a b"
    responses = replace(source.responses, frame=source.responses.frame.assign(response=[[1, None]]))
    state = fc.PreparedData.from_inputs(
        replace(source, design=design, responses=responses, blocks=override)
    )
    unit = state.design.units[0]
    assert unit.response_format == "pick"
    assert state.design_dataset.unit_model.item() == "MGPPM"


@pytest.mark.parametrize(
    "override",
    [
        {
            "pair": {
                "response_format": None,
                "scale": fc.CategoryScale(("low", "equal", "high"), higher_prefers="second"),
            }
        },
        {"pair": {"model": "MGPPM", "response_format": None}},
        {"pair": {"response_format": None}},
    ],
)
def test_explicit_none_clears_inherited_response_format_fieldwise(override):
    source = graded_input("equal")
    source = replace(
        source,
        design=("[traits]\nA ~ a\nB ~ b\n[blocks]\n* ~ [MGPPM, mole]\npair ~ a b [MGPPM, pick]"),
        responses=replace(source.responses, frame=source.responses.frame.assign(block_id="pair")),
        response_format="rank",
    )
    state = fc.PreparedData.from_inputs(replace(source, blocks=override))
    unit = state.design.units[0]
    assert unit.response_format is None
    assert unit.scale.categories == ("low", "equal", "high")
    assert state.batches[0].events.response_format is None


@pytest.mark.parametrize(
    "override",
    [{"pair": {"model": "MGPPM"}}, {"pair": {"model": fc.MGPPM()}}],
)
def test_external_model_inline_response_format_and_wildcard_defaults_resolve_fieldwise(override):
    source = pair_input(model=fc.TwoPLRank(), response_format="mole")
    design = "[traits]\nA ~ a\nB ~ b\n[blocks]\n* ~ [MGPPM, rank]\npair ~ a b [TwoPLRank, pick]"
    responses = replace(source.responses, frame=source.responses.frame.assign(response=[[1, None]]))
    actual = fc.PreparedData.from_inputs(
        replace(source, design=design, responses=responses, blocks=override)
    )
    expected = fc.PreparedData.from_inputs(
        replace(pair_input(), responses=responses, response_format="pick")
    )
    assert_same_preparation(actual, expected)


@pytest.mark.parametrize(
    "model_text,model",
    [
        (
            'TIRT(link="logit", loading_anchors={"a": 1.0, "b": 1.2})',
            fc.TIRT(link="logit", loading_anchors={"a": 1.0, "b": 1.2}),
        ),
        (
            'TIRT(link="probit", loading_anchors={"a": 1.0, "b": 1.2})',
            fc.TIRT(link="probit", loading_anchors={"a": 1.0, "b": 1.2}),
        ),
    ],
)
def test_literal_constructor_string_mapping_and_dataframe_have_one_resolution(model_text, model):
    source = pair_input(model=model, response_format=None, scale=fc.CategoryScale((0, 1, 2)))
    responses = replace(source.responses, frame=source.responses.frame.assign(response=[1]))
    text = f"[traits]\nA ~ a\nB ~ b\n[blocks]\n* ~ [{model_text}, None]\npair ~ a b"
    frame = pd.DataFrame(
        {
            "block_id": ["pair"] * 2,
            "position": [1, 2],
            "statement_id": ["a", "b"],
            "trait": ["A", "B"],
            "keying": [1, 1],
        }
    )
    expected = fc.PreparedData.from_inputs(replace(source, responses=responses))
    for design in (text, frame):
        assert_same_preparation(
            fc.PreparedData.from_inputs(replace(source, design=design, responses=responses)),
            expected,
        )


@pytest.mark.parametrize(
    "options",
    [
        "[unknown, rank]",
        "[fc.MGPPM(), rank]",
        "[MGPPM(1), rank]",
        "[MGPPM(priors=make_priors()), rank]",
        "[MGPPM(**{}), rank]",
        "[MGPPM(priors={}, priors={}), rank]",
        "[MGPPM(unknown=True), rank]",
        '[TIRT(loading_anchors={"a": 1, "a": 2}), rank]',
        "[MGPPM, graded]",
        "[MGPPM, item]",
        "[MGPPM, comparison]",
    ],
)
def test_block_options_reject_unknown_calls_nonliteral_and_duplicate_keywords(options):
    text = f"[traits]\nA ~ a\nB ~ b\n[blocks]\npair ~ a b {options}"
    with pytest.raises((TypeError, ValueError), match="[Ll]ine|pair"):
        fc.PreparedData.from_inputs(replace(pair_input(), design=text))


@pytest.mark.parametrize(
    "extra",
    [
        "pair ~ a b",
        "* ~ [MGPPM, rank]\n* ~ [MGPPM, pick]",
        "side + ~ a a",
        "sign - ~ a a",
        "other ~ a a",
    ],
)
def test_duplicate_declaration_tokens_are_not_silently_overwritten(extra):
    text = f"[traits]\nA ~ a\nB ~ b\n[blocks]\npair ~ a b\n{extra}"
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(replace(pair_input(), design=text))


@pytest.mark.parametrize(
    "override",
    [
        {"pair": {"unknown": 1}},
        {"absent": {"model": "MGPPM"}},
        {"pair": {"response_format": ...}},
        {"pair": []},
        {"pair": ["MGPPM"]},
        {"pair": ["MGPPM", "rank"]},
        {"pair": ("MGPPM",)},
        {"pair": ("MGPPM", "rank")},
        {"pair": ["MGPPM", "rank", None]},
    ],
)
def test_external_mapping_override_errors_name_the_block(override):
    with pytest.raises((TypeError, ValueError), match="pair|absent"):
        fc.PreparedData.from_inputs(pair_input(blocks=override))


@pytest.mark.parametrize(
    "overrides", [(), [], {"ordinal": ["GPCM"]}, {"ordinal": {"scale": (0, 1)}}]
)
def test_item_overrides_require_keyed_model_and_category_fields(overrides):
    source = mixed_inputs()[1]
    with pytest.raises((TypeError, ValueError), match="mapping|unknown override fields"):
        fc.PreparedData.from_inputs(replace(source, items=overrides))


def test_input_override_defaults_are_independent():
    first, second = pair_input(), pair_input()
    assert first.blocks == second.blocks == {} and first.blocks is not second.blocks
    responses = fc.ResponseTable(pd.DataFrame({"a": [1]}, index=["p"]), format="item_wide")
    items = fc.ItemInput({"traits": {"A": ["a"]}}, responses)
    other = fc.ItemInput(items.design, items.responses)
    assert items.items == other.items == {} and items.items is not other.items


@pytest.mark.parametrize("response", [0, 1])
def test_absent_response_format_defaults_to_complete_binary_scale(response):
    source = pair_input(response_format=None)
    frame = source.responses.frame.assign(response=[response])
    source = replace(source, responses=replace(source.responses, frame=frame))
    actual = fc.PreparedData.from_inputs(source)
    explicit = fc.PreparedData.from_inputs(replace(source, scale=fc.CategoryScale((0, 1))))
    assert_same_preparation(actual, explicit)


@pytest.mark.parametrize(
    "text",
    [
        "A: a\nB: b\npair = a b",
        "[traits]\nA: a\nB ~ b\n[blocks]\npair ~ a b",
        "[traits]\nA ~ a\nB ~ b\n[blocks]\npair = a b",
    ],
)
def test_replaced_colon_equals_syntax_is_rejected(text):
    with pytest.raises(ValueError, match="Line"):
        fc.PreparedData.from_inputs(replace(pair_input(), design=text))


@pytest.mark.parametrize("inline", ["[MGPPM]", "[MGPPM, pick]"])
def test_inline_model_only_inherits_wildcard_response_format(inline):
    source = pair_input(model=fc.TwoPLRank(), response_format="mole")
    text = f"[traits]\nA ~ a\nB ~ b\n[blocks]\n* ~ [TwoPLRank, pick]\npair ~ a b {inline}"
    responses = replace(source.responses, frame=source.responses.frame.assign(response=[[1, None]]))
    actual = fc.PreparedData.from_inputs(replace(source, design=text, responses=responses))
    expected = fc.PreparedData.from_inputs(
        replace(pair_input(), responses=responses, response_format="pick")
    )
    assert_same_preparation(actual, expected)


def test_item_overrides_also_reject_text_category_declarations():
    source = mixed_inputs()[1]
    with pytest.raises(ValueError, match="consecutive integers in increasing order"):
        fc.PreparedData.from_inputs(
            replace(
                source,
                items={"ordinal": {"model": fc.GPCM(), "categories": ("low", "mid", "high")}},
            )
        )


def test_old_task_keywords_are_rejected_without_a_compatibility_path():
    with pytest.raises(TypeError, match="default_task"):
        fc.FCInput("", None, default_task="pick")
    source = pair_input()
    with pytest.raises(ValueError, match="unknown override fields.*task"):
        fc.PreparedData.from_inputs(replace(source, blocks={"pair": {"task": "pick"}}))
    with pytest.raises(ValueError, match="legacy design columns.*task"):
        fc.PreparedData.from_inputs(
            replace(
                source,
                design=pd.DataFrame(
                    {
                        "block_id": ["pair"] * 2,
                        "position": [1, 2],
                        "statement_id": ["a", "b"],
                        "trait": ["A", "B"],
                        "keying": [1, 1],
                        "task": ["pick"] * 2,
                    }
                ),
            )
        )
