import pytest
from pydantic import TypeAdapter, ValidationError

from app.agent.models import Budget, Evidence, FinalAnswer, UIBlock

ui = TypeAdapter(UIBlock)


def test_ui_block_discriminator_parses_each_type():
    assert type(ui.validate_python({"type": "metric_card", "label": "Sales", "value": 1.5, "evidence_ref": "q1"})).__name__ == "MetricCard"
    assert type(ui.validate_python({"type": "table", "columns": ["a"], "rows": [[1.0]], "evidence_ref": "q1"})).__name__ == "Table"
    assert type(ui.validate_python({"type": "chart", "chart": "line", "x": "m", "y": ["v"], "evidence_ref": "q1"})).__name__ == "Chart"
    assert type(ui.validate_python({"type": "text", "markdown": "hi"})).__name__ == "TextBlock"
    c = ui.validate_python({"type": "citations", "items": [{"source": "knowledge_db", "filename": "glossary.json"}]})
    assert c.items[0].page is None


def test_ui_block_rejects_unknown_type():
    with pytest.raises(ValidationError):
        ui.validate_python({"type": "pie", "evidence_ref": "q1"})


def test_final_answer_rejects_unknown_status():
    with pytest.raises(ValidationError):
        FinalAnswer(route="rag", execution_mode=None, status="maybe", language="en", answer_text="x")


def test_final_answer_minimal():
    a = FinalAnswer(route="sql_analytics", execution_mode="single", status="supported", language="bn", answer_text="x")
    assert a.blocks == [] and a.evidence_refs == [] and a.entities == []


def test_evidence_model():
    e = Evidence(source_type="sql", source_id="q1", description="d", content={"rows": []}, execution_status="empty")
    assert e.citation is None


def test_budget_exhausted_reasons():
    b = Budget(max_turns=2, max_sql=1, deadline=100.0, max_input_tokens=1000)
    assert b.exhausted(now=0.0) is None
    assert "turn" in Budget(max_turns=2, max_sql=1, deadline=100.0, max_input_tokens=1000, turns=2).exhausted(0.0)
    assert "time" in b.exhausted(now=101.0)
    assert "token" in Budget(max_turns=2, max_sql=1, deadline=100.0, max_input_tokens=1000, input_tokens=1000).exhausted(0.0)


def test_budget_sql_flag():
    b = Budget(max_turns=2, max_sql=1, deadline=100.0, max_input_tokens=1000, sql_calls=1)
    assert b.sql_exhausted() and b.exhausted(0.0) is None


def test_interpreted_query_default_empty():
    a = FinalAnswer(route="rag", execution_mode=None, status="supported", language="en", answer_text="x")
    assert a.interpreted_query == ""


def test_final_answer_source_comparisons_default_empty():
    from app.agent.models import SourceComparison

    a = FinalAnswer(route="hybrid", execution_mode="multi", status="supported", language="en", answer_text="x")
    assert a.source_comparisons == []
    c = SourceComparison(claim="Chevron share", document_ref="d1", document_quote="55% to 60%", document_values=[55, 60],
                         document_unit="%", data_ref="c1", data_value=53.3, data_unit="%", data_period="2026-09")
    assert c.verdict is None and c.document_period is None


# ---- chart kinds: each has its own column contract (a mistake goes back to the model as a repair message) ----

KINDS = ["bar", "line", "area", "stacked_bar", "stacked_area", "pie", "donut", "scatter", "histogram", "box", "heatmap",
         "funnel", "bullet"]


def chart(kind, x="", y=("v",), **extra):
    return {"type": "chart", "chart": kind, "x": x, "y": list(y), "evidence_ref": "q1", **extra}


@pytest.mark.parametrize("block", [
    chart("bar", "m", ["a", "b"]), chart("line", "m"), chart("area", "m"), chart("stacked_bar", "m", ["a", "b"]),
    chart("stacked_area", "m", ["a", "b"]), chart("pie", "label"), chart("donut", "label"),
    chart("scatter", "cost", ["output"]), chart("histogram", "", ["v"]), chart("box", "", ["a", "b"]),
    chart("box", "group", ["v"]), chart("heatmap", "day", ["org", "v"]), chart("funnel", "stage"),
    chart("bullet", "org", ["actual", "target"]),
])
def test_every_chart_kind_accepts_its_contract(block):
    assert type(ui.validate_python(block)).__name__ == "Chart"


@pytest.mark.parametrize("block,why", [
    (chart("bar", "", ["v"]), "x"),                       # cartesian kinds need an x column
    (chart("scatter", "", ["v"]), "x"),
    (chart("pie", "label", ["a", "b"]), "one value"),     # pie/donut/funnel: exactly one value column
    (chart("funnel", "stage", ["a", "b"]), "one value"),
    (chart("histogram", "", ["a", "b"]), "one value"),
    (chart("heatmap", "day", ["v"]), "two"),              # heatmap/bullet: exactly two y columns
    (chart("bullet", "org", ["actual"]), "two"),
    (chart("bar", "m", []), "y"),
    (chart("box", "group", ["a", "b"]), "one value"),     # a grouped box plot takes one value column
])
def test_chart_contract_violations_are_rejected_with_a_reason(block, why):
    with pytest.raises(ValidationError, match=why):
        ui.validate_python(block)


def test_unknown_chart_kind_is_rejected():
    with pytest.raises(ValidationError):
        ui.validate_python(chart("radar", "m"))


# ---- long-format charts (`group`) and horizontal bars ----------------------------------------------------------

@pytest.mark.parametrize("kind", ["bar", "stacked_bar", "line", "area", "stacked_area"])
def test_group_splits_a_long_table_into_series(kind):
    c = ui.validate_python(chart(kind, "company", ["sale"], group="depot"))
    assert c.group == "depot"


@pytest.mark.parametrize("block,why", [
    (chart("bar", "company", ["a", "b"], group="depot"), "one value"),   # the group column makes the series
    (chart("pie", "label", ["v"], group="depot"), "group"),
    (chart("heatmap", "day", ["org", "v"], group="depot"), "group"),
    (chart("scatter", "cost", ["out"], group="depot"), "group"),
])
def test_group_is_only_for_cartesian_charts_with_one_value_column(block, why):
    with pytest.raises(ValidationError, match=why):
        ui.validate_python(block)


@pytest.mark.parametrize("kind", ["bar", "stacked_bar"])
def test_horizontal_bars(kind):
    assert ui.validate_python(chart(kind, "company", ["sale"], horizontal=True)).horizontal is True


@pytest.mark.parametrize("kind", ["line", "pie", "scatter", "area"])
def test_horizontal_is_only_for_bars(kind):
    x, y = ("cost", ["out"]) if kind == "scatter" else ("m", ["v"])
    with pytest.raises(ValidationError, match="horizontal"):
        ui.validate_python(chart(kind, x, y, horizontal=True))
