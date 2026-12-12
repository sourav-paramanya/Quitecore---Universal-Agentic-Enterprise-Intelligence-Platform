"""The submit_answer schema must reach every provider intact (Gemini drops $defs, unions and anyOf)."""

import typing

from conftest import SQL_23, ai, tc

from app.agent.models import UIBlock
from app.agent.tools import BlockSpec, SubmitArgs

BLOCK_TYPES = {"metric_card", "table", "chart", "text", "citations"}


def _submit_tool():
    from langchain_core.tools import StructuredTool
    return StructuredTool.from_function(func=lambda answer: "submitted", name="submit_answer", args_schema=SubmitArgs,
                                        description="Finish by submitting the final structured answer.")


def test_gemini_sees_every_block_field():
    import warnings

    from langchain_google_genai._function_utils import convert_to_genai_function_declarations
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decl = convert_to_genai_function_declarations([_submit_tool()])
    decl = decl[0] if isinstance(decl, list) else decl
    params = decl.function_declarations[0].model_dump(exclude_none=True)["parameters"]
    items = params["properties"]["answer"]["properties"]["blocks"]["items"]
    props = items["properties"]
    assert {"type", "label", "value", "unit", "columns", "rows", "chart", "x", "y", "markdown", "items",
            "evidence_ref"} <= set(props)
    assert set(props["type"]["enum"]) == BLOCK_TYPES
    assert "metric_card" in items.get("description", "") and "citations" in items.get("description", "")


def test_openai_schema_has_block_fields_too():
    from langchain_core.utils.function_calling import convert_to_openai_tool
    s = str(convert_to_openai_tool(_submit_tool()))
    assert "'label'" in s and "'columns'" in s and "'markdown'" in s


def test_block_spec_covers_every_block_type_field():
    members = typing.get_args(typing.get_args(UIBlock)[0])
    fields = set().union(*(m.model_fields for m in members))
    assert set(BlockSpec.model_fields) == fields
    assert set(typing.get_args(BlockSpec.model_fields["type"].annotation)) == BLOCK_TYPES


def test_null_fields_of_other_block_types_are_ignored(make_assistant):
    block = {"type": "metric_card", "label": "Padma", "value": 100.0, "unit": "MT", "evidence_ref": "q1",
             "columns": None, "rows": None, "chart": None, "markdown": None, "items": None}
    a, _ = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "Padma total"}, 1)),
                           ai(tc("submit_answer", {"answer": {
                               "route": "sql_analytics", "execution_mode": "single", "status": "supported",
                               "language": "en", "entities": [{"type": "organization", "id": 23}],
                               "answer_text": "Padma sold 100 MT.", "blocks": [block], "evidence_refs": ["q1"]}}, 2))])
    r = a.ask("c1", "How much did Padma sell?")
    assert r.answer.status == "supported" and r.answer.blocks[0].label == "Padma"


def test_a_forced_answer_still_gets_one_repair(make_assistant):
    """When the limits force the final answer, a schema mistake still gets one repair turn (bounded by time)."""
    bad = {"route": "sql_analytics", "execution_mode": "single", "status": "supported", "language": "en",
           "answer_text": "Padma sold 100 MT.", "blocks": [{"type": "metric_card", "value": 100.0}], "evidence_refs": ["q1"]}
    good = {**bad, "blocks": [{"type": "metric_card", "label": "Padma", "value": 100.0, "unit": "MT", "evidence_ref": "q1"}],
            "entities": [{"type": "organization", "id": 23}]}
    a, model = make_assistant([ai(tc("run_sql", {"sql": SQL_23, "purpose": "x"}, 1)),
                               ai(tc("submit_answer", {"answer": bad}, 2)),
                               ai(tc("submit_answer", {"answer": good}, 3))], agent_max_turns=1)
    r = a.ask("c1", "How much did Padma sell?")
    assert r.answer.status == "supported" and len(model.calls) == 3
    assert any("Not accepted" in str(m.content) for m in model.calls[2])


def test_block_spec_offers_every_chart_kind_and_says_how_to_use_it():
    import typing

    from app.agent.models import Chart
    kinds = set(typing.get_args(Chart.model_fields["chart"].annotation))
    spec_kinds = set(typing.get_args(typing.get_args(BlockSpec.model_fields["chart"].annotation)[0]))
    assert kinds == spec_kinds and len(kinds) == 13
    doc = BlockSpec.__doc__ + BlockSpec.model_fields["chart"].description + BlockSpec.model_fields["y"].description
    for kind in kinds:
        assert kind in doc, kind


def test_block_spec_explains_group_and_horizontal():
    for name in ("group", "horizontal"):
        assert name in BlockSpec.model_fields and BlockSpec.model_fields[name].description
    assert "long" in BlockSpec.model_fields["group"].description.lower()


def test_chart_group_field_tells_the_model_to_aggregate_or_group_repeated_labels():
    from app.agent.prompt import _POLICY
    from app.agent.tools import BlockSpec
    group = BlockSpec.model_fields["group"].description
    assert "GROUP BY" in group and "repeat" in group  # the chart rule lives on the chart field
    assert "repeat" not in _POLICY and "not recorded" in _POLICY  # data gaps stay as an honesty rule


def test_pie_guidance_and_the_page_agree_on_eight_slices():
    from pathlib import Path

    from app.agent.tools import CHART_KINDS_DOC
    page = (Path(__file__).resolve().parents[2] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "MAX_SLICES = 8" in page and "about 8 parts" in CHART_KINDS_DOC
