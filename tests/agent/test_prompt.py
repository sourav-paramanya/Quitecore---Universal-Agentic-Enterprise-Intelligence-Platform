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


def test_figure_metric_hint_says_number_not_definition():
    from app.knowledge.understanding import render_understanding, understand

    hint = render_understanding(understand("gas supply koto", KB, date(2026, 10, 12)), figures={"gas_supply"})
    assert "a figure: the user wants the number" in hint
    assert "not the definition" not in build_system_prompt(KB, date(2026, 10, 12))
    assert "interpreted_query" in build_system_prompt(KB, date(2026, 10, 12))


def test_every_figure_term_reaches_a_metric():
    from app.knowledge.understanding import figure_metrics

    linked = {m.get("glossary", m["id"]) for m in KB.metrics if m["id"] in figure_metrics(KB)}
    terms = {t["id"] for t in KB.glossary["terms"] if t.get("figure")}
    assert terms <= linked, terms - linked


def test_figure_note_for_every_figure_question():
    from app.knowledge.understanding import figure_metrics, render_understanding, understand

    for q in ("condensate koto", "gas distribution koto", "gas supply koto", "gas transmission koto"):
        hint = render_understanding(understand(q, KB, date(2026, 10, 12)), figures=figure_metrics(KB))
        assert "a figure: the user wants the number" in hint, q


def _tool_descriptions():
    from app.agent.models import Budget
    from app.agent.tools import ToolContext, build_tools
    from app.core.config import Settings

    ctx = ToolContext(kb=KB, engine=None, store=None, settings=Settings(_env_file=None), as_of=date(2026, 10, 12),
                      budget=Budget(max_turns=8, max_sql=6, deadline=1e12, max_input_tokens=10**6),
                      on_event=lambda kind, data: None)
    return {t.name: t.description for t in build_tools(ctx)}


def test_analyze_and_investigation_are_documented_on_the_tools_not_in_the_prompt():
    from app.agent.tools import AnalyzeArgs

    d = AnalyzeArgs.model_fields["params"].description
    for op in ("trend", "change", "contribution", "outliers", "compare", "summary"):
        assert op in d
    assert "why" in _tool_descriptions()["start_investigation"]
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "outliers (iqr" not in p and "usually need start_investigation" not in p


def test_investigation_guide_has_sections_in_both_languages():
    from app.agent.prompt import INVESTIGATION_GUIDE

    for heading in ("Summary", "Key findings", "Supporting data", "Limitations", "সারসংক্ষেপ", "মূল পর্যবেক্ষণ", "সহায়ক তথ্য", "সীমাবদ্ধতা"):
        assert heading in INVESTIGATION_GUIDE




def test_trend_window_is_documented_once_on_the_tool():
    from app.agent.tools import AnalyzeArgs

    assert "first_x" in AnalyzeArgs.model_fields["params"].description
    assert "first_x" not in build_system_prompt(KB, date(2026, 10, 12))


def test_analyze_tool_documents_trend_window():
    from app.agent.tools import AnalyzeArgs

    d = AnalyzeArgs.model_fields["params"].description
    assert "start" in d and "end" in d


def test_prompt_warns_against_averaging_rate_rows_across_groups():
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "first SUM" in p and "divides" in p


def test_clarification_options_rule_lives_on_the_tool():
    from app.agent.tools import ClarifyArgs

    d = ClarifyArgs.model_fields["options"].description or ""
    assert "sent back" in d and "placeholder" in d
    assert "complete answer" not in build_system_prompt(KB, date(2026, 10, 12))


def test_user_turn_states_the_answer_language():
    from app.knowledge.understanding import Understanding

    assert "Answer language: English" in build_user_turn("BAPEX well wise production", Understanding(), [], language="en")
    assert "Answer language: Bangla" in build_user_turn("gas koto", Understanding(), [], language="bn")
    assert "Answer language" not in build_user_turn("x", Understanding(), [])


def test_where_filter_is_documented_on_the_tool():
    from app.agent.tools import AnalyzeArgs

    assert "where: {column: value}" in AnalyzeArgs.model_fields["params"].description


def test_prompt_explains_source_comparisons():
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "source_comparisons" in p and "document_quote" in p and "never say which source is right" in p
    assert "same measure" in p


def test_prompt_capacity_is_context_not_comparison():
    p = build_system_prompt(KB, date(2026, 10, 12))
    assert "capacity" in p and "not a comparison" in p



def test_guide_is_general():
    from app.agent.prompt import INVESTIGATION_GUIDE

    assert "Answer what was asked" in INVESTIGATION_GUIDE and "which criterion you used" in INVESTIGATION_GUIDE
    for word in ("severity", "onset", "sustained", "line chart"):
        assert word not in INVESTIGATION_GUIDE.lower()


def test_prompt_has_no_question_type_examples():
    p = build_system_prompt(KB, date(2026, 10, 12))
    for phrase in ("MLNG", "what is it now", "gas supply koto"):
        assert phrase not in p


def test_chart_guidance_lives_on_the_chart_fields():
    from app.agent.tools import CHART_KINDS_DOC

    assert "names a chart kind" in CHART_KINDS_DOC
    assert "names a chart kind" not in build_system_prompt(KB, date(2026, 10, 12))


def test_independent_calls_in_one_turn_is_general_policy():
    assert "Request independent tool calls in the same turn" in build_system_prompt(KB, date(2026, 10, 12))


PROMPT_SIZE_2026_12_12 = 16625  # len(system prompt) + len(INVESTIGATION_GUIDE) before the rules moved


def test_prompt_shrinks():
    from app.agent.prompt import INVESTIGATION_GUIDE

    assert len(build_system_prompt(KB, date(2026, 10, 12))) + len(INVESTIGATION_GUIDE) < PROMPT_SIZE_2026_12_12
