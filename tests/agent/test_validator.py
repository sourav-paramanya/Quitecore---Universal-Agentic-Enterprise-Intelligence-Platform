import pytest

from app.agent.models import Evidence, FinalAnswer
from app.agent.validator import block_numbers, extract_numbers, strip_unverified, unverified_numbers, validate_answer
from app.knowledge.structured_kb import load_knowledge_base
from app.sql.executor import QueryResult

KB = load_knowledge_base()
Q = "Padma oil er gotokal er total bikri koto?"


def sql_ev(qid="q1", status="success"):
    return Evidence(source_type="sql", source_id=qid, description="sales", content={}, execution_status=status)


EVIDENCE = {
    "q1": sql_ev(),
    "q2": sql_ev("q2", "empty"),
    "c1": Evidence(source_type="calculation", source_id="c1", description="share", content={"result": 42.7}, execution_status="success"),
    "d1": Evidence(source_type="document", source_id="d1", description="p9", content="Chevron supplies 55% to 60% of gas.", execution_status="success"),
}
RESULTS = {
    "q1": QueryResult(columns=["org", "total"], rows=[("POPLC", 10439.0), ("JOPLC", 8800.5)], row_count=2, truncated=False),
    "q2": QueryResult(columns=["total"], rows=[], row_count=0, truncated=False),
}


def answer(**kw):
    base = dict(route="sql_analytics", execution_mode="single", status="supported", language="bn",
                answer_text="গতকাল পদ্মা অয়েলের মোট বিক্রি 10,439 MT।", evidence_refs=["q1"],
                entities=[{"type": "organization", "id": 23}])
    base.update(kw)
    return FinalAnswer.model_validate(base)


def check(a, question=Q):
    return validate_answer(a, EVIDENCE, RESULTS, KB, question)


def test_extract_numbers_bangla_digits_and_commas():
    assert extract_numbers("গতকাল ২,৫৭০.৯ MMCFD এবং 14,06,627 MT") == [2570.9, 1406627.0]


def test_extract_numbers_ranges_and_fiscal_years():
    assert extract_numbers("FY 2025-26: -6.4% (55% to 60%)") == [2025.0, 26.0, -6.4, 55.0, 60.0]


def test_supported_answer_with_matching_number_is_valid():
    assert check(answer()) == []


def test_number_within_tolerance_is_valid():
    assert check(answer(answer_text="প্রায় 10,440 MT")) == []


def test_invented_number_is_flagged():
    f = check(answer(answer_text="বিক্রি 12,000 MT"))
    assert any("12000" in x for x in f)
    assert unverified_numbers(answer(answer_text="বিক্রি 12,000 MT"), EVIDENCE, RESULTS, Q) == {12000.0}


def test_number_must_come_from_referenced_evidence():
    assert check(answer(answer_text="share 42.7%", evidence_refs=["q1"]))  # c1 not referenced
    assert check(answer(answer_text="share 42.7%", evidence_refs=["q1", "c1"])) == []


def test_document_numbers_count():
    assert check(answer(route="rag", answer_text="Chevron 55%-60%", evidence_refs=["d1"])) == []


def test_question_numbers_and_years_are_exempt():
    a = answer(answer_text="In 2026, on day 11, sales were 10,439 MT; you asked about 777.", evidence_refs=["q1"])
    assert check(a, question="sales 777?") == []


def test_unknown_evidence_ref_flagged():
    assert any("q9" in x for x in check(answer(evidence_refs=["q1", "q9"])))


def test_metric_card_value_must_be_in_evidence():
    ok = answer(blocks=[{"type": "metric_card", "label": "Sales", "value": 10439.0, "unit": "MT", "evidence_ref": "q1"}])
    bad = answer(blocks=[{"type": "metric_card", "label": "Sales", "value": 99999.0, "unit": "MT", "evidence_ref": "q1"}])
    assert check(ok) == [] and check(bad)


def test_block_evidence_must_be_referenced():
    a = answer(blocks=[{"type": "metric_card", "label": "x", "value": 42.7, "evidence_ref": "c1"}])
    assert any("c1" in x for x in check(a))


def test_table_columns_must_exist():
    good = answer(blocks=[{"type": "table", "columns": ["org", "total"], "rows": [["POPLC", 10439.0]], "evidence_ref": "q1"}])
    bad = answer(blocks=[{"type": "chart", "chart": "bar", "x": "org", "y": ["volume"], "evidence_ref": "q1"}])
    assert check(good) == [] and any("volume" in x for x in check(bad))


def test_zero_row_evidence_cannot_support_zero():
    a = answer(answer_text="Sales were 0 MT.", evidence_refs=["q2"])
    assert any("no successful evidence" in x for x in check(a))


def test_unknown_entity_flagged():
    assert check(answer(entities=[{"type": "organization", "id": 999}]))


def test_not_found_with_figures_flagged():
    a = answer(status="not_found", answer_text="No data, but maybe 12,000 MT.", evidence_refs=[])
    assert check(a)


def test_not_found_without_figures_is_valid():
    a = answer(status="not_found", answer_text="তথ্যটি পাওয়া যায়নি।", evidence_refs=[], entities=[])
    assert check(a) == []


def test_block_numbers():
    a = answer(blocks=[{"type": "metric_card", "label": "x", "value": 5.5, "evidence_ref": "q1"},
                       {"type": "table", "columns": ["a", "b"], "rows": [["1,234", 7.0]], "evidence_ref": "q1"}])
    assert block_numbers(a.blocks) == [5.5, 1234.0, 7.0]


def test_strip_unverified_downgrades_to_partial():
    a = answer(answer_text="বিক্রি 10,439 MT। আগের দিন 12,000 MT ছিল।",
               blocks=[{"type": "metric_card", "label": "x", "value": 12000.0, "evidence_ref": "q1"},
                       {"type": "metric_card", "label": "y", "value": 10439.0, "evidence_ref": "q1"}])
    s = strip_unverified(a, {12000.0})
    assert s.status == "partial"
    assert "12,000" not in s.answer_text and "10,439" in s.answer_text
    assert [b.value for b in s.blocks] == [10439.0]
    assert s.limitations[-1] == "Some figures could not be verified and were removed."


def test_dash_between_numbers_is_not_a_sign():
    assert extract_numbers("55%-60%, 500-600 MMscfd, (-3.5)") == [55.0, 60.0, 500.0, 600.0, -3.5]
