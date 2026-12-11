from datetime import date

from app.agent.models import EntityRef
from app.agent.prompt import Turn, build_system_prompt, build_user_turn
from app.knowledge.entity_resolver import EntityCandidate
from app.knowledge.structured_kb import load_knowledge_base

KB = load_knowledge_base()


def test_system_prompt_contents():
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "2026-10-12" in p
    for t in KB.table_names():
        assert t in p
    for m in ("rate", "quantity", "level"):
        assert m in p
    assert "submit_answer" in p and "ask_clarification" in p
    assert "Bangla script" in p and "ASCII digits" in p
    assert "calculate" in p


def test_system_prompt_has_no_eval_content():
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "ds-001" not in p and "Padma oil er gotokal" not in p


def test_user_turn_with_hints_and_history():
    from app.knowledge.understanding import Understanding

    hints = Understanding(entities=[EntityCandidate(type="organization", id=23, name="POPLC", score=100.0, matched="padma oil")])
    history = [Turn(user=f"q{i}", answer_text=f"a{i}", entities=[EntityRef(type="organization", id=23)], period=None) for i in range(5)]
    u = build_user_turn("ar Jamuna er?", hints, history)
    assert u.startswith("ar Jamuna er?")
    assert "entity: organization 23 POPLC (100)" in u
    assert "q4" in u and "q2" in u and "q1" not in u  # last 3 turns only


def test_user_turn_plain():
    from app.knowledge.understanding import Understanding

    assert build_user_turn("hello", Understanding(), []) == "hello"


def test_prompt_lists_figure_terms():
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "figure" in p and "Natural gas supply" in p and "interpreted_query" in p


def test_prompt_mentions_analyze_and_investigation():
    p = build_system_prompt(KB, date(2026, 10, 12))
    for op in ("trend", "contribution", "outliers", "compare", "summary"):
        assert op in p
    assert "start_investigation" in p and "why" in p


def test_investigation_guide_has_sections_in_both_languages():
    from app.agent.prompt import INVESTIGATION_GUIDE

    for heading in ("Summary", "Key findings", "Supporting data", "Limitations", "সারসংক্ষেপ", "মূল পর্যবেক্ষণ", "সহায়ক তথ্য", "সীমাবদ্ধতা"):
        assert heading in INVESTIGATION_GUIDE


def test_investigation_guide_defines_severity_onset_and_persistence():
    from app.agent.prompt import INVESTIGATION_GUIDE

    g = INVESTIGATION_GUIDE.lower()
    for term in ("severity", "percentage", "onset", "peak", "temporary", "sustained", "latest", "line chart"):
        assert term in g
    assert "never stretch" in g  # later months are read separately, not folded into the window's change


def test_prompt_says_trend_change_runs_over_its_window():
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "first_x" in p and "last_x" in p and "start" in p and "end" in p


def test_analyze_tool_documents_trend_window():
    from app.agent.tools import AnalyzeArgs

    d = AnalyzeArgs.model_fields["params"].description
    assert "start" in d and "end" in d


def test_prompt_warns_against_averaging_rate_rows_across_groups():
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "first SUM" in p and "divides" in p


def test_clarification_options_must_be_complete_answers():
    from app.agent.tools import ClarifyArgs

    d = ClarifyArgs.model_fields["options"].description or ""
    assert "sent back" in d and "placeholder" in d
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "complete answer" in p


def test_user_turn_states_the_answer_language():
    from app.knowledge.understanding import Understanding

    assert "Answer language: English" in build_user_turn("BAPEX well wise production", Understanding(), [], language="en")
    assert "Answer language: Bangla" in build_user_turn("gas koto", Understanding(), [], language="bn")
    assert "Answer language" not in build_user_turn("x", Understanding(), [])


def test_prompt_renders_literal_braces():
    assert "where: {column: value}" in build_system_prompt(KB, date(2026, 10, 12))


def test_prompt_explains_source_comparisons():
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "source_comparisons" in p and "document_quote" in p and "never say which source is right" in p
    assert "same measure" in p


def test_prompt_capacity_is_context_not_comparison():
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "capacity" in p and "not a comparison" in p
