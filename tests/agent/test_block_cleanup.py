"""Fields a block type does not have are dropped before strict validation (the flat schema offers every field)."""

import pytest
from pydantic import ValidationError

from app.agent.graph import _without_null_block_fields
from app.agent.models import FinalAnswer


def _answer(blocks):
    return {"route": "sql_analytics", "execution_mode": "single", "status": "supported", "language": "en",
            "answer_text": "x", "blocks": blocks, "evidence_refs": ["q1"]}


def test_text_block_with_evidence_ref_is_accepted_without_it():
    # demo-user4: "blocks.1.text.evidence_ref Extra inputs are not permitted" cost a repair turn
    a = FinalAnswer.model_validate(_without_null_block_fields(_answer([
        {"type": "metric_card", "label": "avg", "value": 5.06, "unit": "MMCFD", "evidence_ref": "q1"},
        {"type": "text", "markdown": "**Coverage:** 11 days", "evidence_ref": "q1"},
    ])))
    assert a.blocks[1].type == "text" and not hasattr(a.blocks[1], "evidence_ref")


def test_a_block_missing_its_own_fields_is_still_rejected():
    with pytest.raises(ValidationError):
        FinalAnswer.model_validate(_without_null_block_fields(_answer([{"type": "table", "columns": ["a"], "evidence_ref": "q1"}])))


def test_table_columns_description_says_they_are_the_evidence_columns():
    from app.agent.tools import BlockSpec

    d = BlockSpec.model_fields["columns"].description
    assert "exactly" in d and "alias" in d
