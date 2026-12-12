import pytest

from app.agent.models import Citations, Evidence, FinalAnswer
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


def test_numbers_from_a_numeric_sql_column_are_evidence():
    # PostgreSQL ROUND(x::numeric, 2) returns Decimal; the table built from it must verify (demo-user6, 2026-12-12)
    from decimal import Decimal

    results = {"q1": QueryResult(columns=["org", "avg"], rows=[("BAPEX", Decimal("104.14")), ("BGFCL", Decimal("461.88"))],
                                 row_count=2, truncated=False)}
    a = answer(answer_text="BAPEX 104.14 MMCFD", blocks=[{"type": "table", "columns": ["org", "avg"],
                                                          "rows": [["BAPEX", 104.14], ["BGFCL", 461.88]], "evidence_ref": "q1"}])
    assert unverified_numbers(a, EVIDENCE, results, Q, KB) == set()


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
    a = answer(answer_text="In 2026, on 11 October, sales were 10,439 MT; you asked about 777.", evidence_refs=["q1"])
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
    assert any("no successful" in x for x in check(a))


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


# ---- final-review fixes -----------------------------------------------------------------------

def test_unverified_numbers_in_every_visible_field_are_flagged():
    for extra in [
        {"blocks": [{"type": "text", "markdown": "Sales were 99,999 MT"}]},
        {"blocks": [{"type": "chart", "chart": "bar", "x": "org", "y": ["total"], "evidence_ref": "q1", "title": "Up 48.3% vs 7,777"}]},
        {"blocks": [{"type": "metric_card", "label": "vs 8,888 last year", "value": 10439.0, "evidence_ref": "q1"}]},
        {"limitations": ["Expected 55,555 MT"]},
    ]:
        assert check(answer(**extra)), extra


def test_strip_removes_text_blocks_and_limitations_with_unverified_numbers():
    a = answer(blocks=[{"type": "text", "markdown": "Sales were 99,999 MT"}], limitations=["Expected 55,555 MT", "Data ends 2026-10-11."])
    s = strip_unverified(a, {99999.0, 55555.0})
    assert s.blocks == [] and s.limitations == ["Data ends 2026-10-11.", "Some figures could not be verified and were removed."]


def test_only_real_years_and_dates_are_exempt():
    assert check(answer(answer_text="Supply was 2,050 MMCFD."))
    assert check(answer(answer_text="Supply was 2050 MMCFD."))
    assert check(answer(answer_text="25 fields produced gas."))
    assert check(answer(answer_text="On 2026-10-11 (FY 2025-26), sales were 10,439 MT, as of 11 October 2026.")) == []


def test_row_count_backs_counts():
    assert check(answer(answer_text="2 companies reported: 10,439 MT and 8,800.5 MT.")) == []


def test_zero_backed_only_by_entity_and_empty_sql_is_flagged():
    ev = dict(EVIDENCE, e1=Evidence(source_type="entity", source_id="e1", description="x", content=[], execution_status="success"))
    a = answer(answer_text="Sales were 0 MT.", evidence_refs=["e1", "q2"])
    assert validate_answer(a, ev, RESULTS, KB, Q)


def test_scale_words():
    assert extract_numbers("প্রায় ১৪ লাখ MT, 1.5 million tons, 2 crore, ৩ হাজার") == [1400000.0, 1500000.0, 20000000.0, 3000.0]
    assert check(answer(answer_text="প্রায় ২০ লাখ MT")) != []


def test_magnitude_of_a_negative_change_is_accepted():
    ev = dict(EVIDENCE, c9=Evidence(source_type="calculation", source_id="c9", description="x", content={"result": -6.4}, execution_status="success"))
    a = answer(answer_text="Sales fell by 6.4% in September.", evidence_refs=["c9"])
    assert validate_answer(a, ev, RESULTS, KB, Q) == []


# ---- stricter sign rule (owner decision after Phase 4) ----

def _neg_ev(value=-20.0):
    return dict(EVIDENCE, c9=Evidence(source_type="calculation", source_id="c9", description="x", content={"result": value}, execution_status="success"))


def _check_c9(text, value=-20.0):
    return validate_answer(answer(answer_text=text, evidence_refs=["c9"]), _neg_ev(value), RESULTS, KB, Q)


def test_unsigned_magnitude_needs_a_decrease_word():
    assert _check_c9("Sales fell by 20 MT.") == []
    assert _check_c9("বিক্রি ২০ টন কমেছে।") == []
    assert _check_c9("bikri 20 MT komeche") == []


def test_unsigned_magnitude_without_decrease_word_is_flagged():
    assert _check_c9("Sales changed by 20 MT.")
    assert _check_c9("Sales rose by 20 MT.")
    assert _check_c9("Sales increased by 20 MT.")


def test_wrong_sign_is_flagged():
    assert _check_c9("The change was +5 MT.", value=-5.0)
    assert _check_c9("The change was -5 MT.", value=5.0)
    assert _check_c9("The change was -20 MT.") == []


def test_table_cells_need_the_signed_value():
    blocks = [{"type": "table", "columns": ["total"], "rows": [[20.0]], "evidence_ref": "c9"}]
    a = answer(answer_text="See the table.", evidence_refs=["c9"], blocks=blocks)
    assert validate_answer(a, _neg_ev(), RESULTS, KB, Q)


# ---- Phase 5: citations required ----

def _doc_ev():
    return dict(EVIDENCE, g1=Evidence(source_type="knowledge_db", source_id="g1", description="glossary", content={"en": "x"},
                                      execution_status="success", citation={"source": "knowledge_db", "filename": "glossary.json"}))


def test_uncited_document_evidence_flagged():
    a = answer(route="rag", answer_text="Chevron 55%-60%", evidence_refs=["d1"], entities=[])
    ev = dict(EVIDENCE)
    ev["d1"] = EVIDENCE["d1"].model_copy(update={"citation": {"source": "document", "filename": "emrd.pdf", "page": 9}})
    assert any("not cited" in f for f in validate_answer(a, ev, RESULTS, KB, Q))
    cited = a.model_copy(update={"blocks": [Citations(type="citations", items=[{"source": "document", "filename": "emrd.pdf", "page": 9}])]})
    assert validate_answer(cited, ev, RESULTS, KB, Q) == []


def test_glossary_citation_needs_filename_only():
    a = answer(route="rag", answer_text="definition", evidence_refs=["g1"], entities=[],
               blocks=[{"type": "citations", "items": [{"source": "knowledge_db", "filename": "glossary.json"}]}])
    assert validate_answer(a, _doc_ev(), RESULTS, KB, Q) == []


def test_with_required_citations_adds_missing():
    from app.agent.validator import with_required_citations

    ev = dict(EVIDENCE)
    ev["d1"] = EVIDENCE["d1"].model_copy(update={"citation": {"source": "document", "filename": "emrd.pdf", "page": 9}})
    a = with_required_citations(answer(route="rag", answer_text="x", evidence_refs=["d1"], entities=[]), ev)
    items = [i for b in a.blocks if b.type == "citations" for i in b.items]
    assert [(i.filename, i.page) for i in items] == [("emrd.pdf", 9)]


def test_strip_keeps_lines_lists_and_tables():
    from app.agent.validator import strip_sentences
    text = "## Summary\nPadma sold 100 MT. Jamuna sold 999 MT.\n\n- Meghna: 75 MT\n- Other: 999 MT\n\n| a | b |\n|---|---|\n| x | 1 |"
    out = strip_sentences(text, {999.0})
    assert out == "## Summary\nPadma sold 100 MT.\n\n- Meghna: 75 MT\n\n| a | b |\n|---|---|\n| x | 1 |"


def test_chart_without_an_x_column_checks_only_its_value_columns():
    ok = answer(blocks=[{"type": "chart", "chart": "histogram", "x": "", "y": ["total"], "evidence_ref": "q1"}])
    bad = answer(blocks=[{"type": "chart", "chart": "histogram", "x": "", "y": ["volume"], "evidence_ref": "q1"}])
    assert check(ok) == [] and any("volume" in x for x in check(bad))


def test_chart_group_column_must_exist_in_the_evidence():
    ok = answer(blocks=[{"type": "chart", "chart": "stacked_bar", "x": "org", "y": ["total"], "group": "org", "evidence_ref": "q1"}])
    bad = answer(blocks=[{"type": "chart", "chart": "stacked_bar", "x": "org", "y": ["total"], "group": "depot", "evidence_ref": "q1"}])
    assert check(ok) == [] and any("depot" in x for x in check(bad))


TABLE_Q1 = {"type": "table", "columns": ["org", "total"], "rows": [["POPLC", 10439.0]], "evidence_ref": "q1"}


def test_autofix_adds_block_refs_and_drops_unknown_refs_and_entities():
    from app.agent.validator import autofix

    a = answer(blocks=[TABLE_Q1], evidence_refs=["q9"], entities=[{"type": "organization", "id": 999999}])
    fixed = autofix(a, EVIDENCE, KB)
    assert fixed.evidence_refs == ["q1"] and fixed.entities == []
    assert check(fixed) == []  # nothing left for the model to repair


def test_autofix_keeps_order_and_known_entities():
    from app.agent.validator import autofix

    a = answer(blocks=[TABLE_Q1], evidence_refs=["c1"])
    fixed = autofix(a, EVIDENCE, KB)
    assert fixed.evidence_refs == ["c1", "q1"] and [e.id for e in fixed.entities] == [23]


def test_autofix_leaves_content_problems_for_the_model():
    from app.agent.validator import autofix

    bad_block = {"type": "table", "columns": ["total"], "rows": [[1.0]], "evidence_ref": "q7"}
    a = answer(answer_text="গতকাল পদ্মা অয়েলের মোট বিক্রি 12,345 MT।", blocks=[bad_block])
    findings = check(autofix(a, EVIDENCE, KB))
    assert any("q7" in f for f in findings) and any("not in any referenced evidence" in f for f in findings)
