from datetime import datetime

from evals.report import render_markdown, summarize
from evals.runner import EvalReport
from evals.schema import PipelineResult
from evals.scoring import CaseScore, CheckResult


def score(case_id, *, passed=True, status="supported", got="supported", mode="single",
          latency=1.0, category="direct_sql", language="en", question="q", error=None, calls=1):
    return CaseScore(
        case_id=case_id,
        question=question,
        category=category,
        language=language,
        expected_status=status,
        execution_mode=mode,
        passed=passed,
        within_budget=latency <= 4.0,
        latency_s=latency,
        checks=[] if error else [CheckResult(name="route", passed=passed)],
        error=error,
        result=None if error else PipelineResult(route="sql_analytics", status=got, llm_calls=calls,
                                                 input_tokens=100, output_tokens=10),
    )


def report_of(*scores) -> EvalReport:
    return EvalReport(pipeline="test", dataset_dir="d", started_at=datetime(2026, 12, 9), scores=list(scores))


def test_counts_and_rates():
    s = summarize(report_of(score("a"), score("b", passed=False), score("c", error="ValueError: x", passed=False)))
    assert (s.total, s.passed, s.errors) == (3, 1, 1)
    assert round(s.pass_rate, 4) == round(1 / 3, 4)
    assert s.by_category["direct_sql"].total == 3
    assert s.check_accuracy["route"] == 0.5
    assert s.avg_llm_calls == 1.0 and s.avg_input_tokens == 100.0


def test_false_supported_rate():
    s = summarize(report_of(
        score("a", status="not_found", got="supported", passed=False),
        score("b", status="not_found", got="not_found"),
        score("c"),
    ))
    assert s.false_supported_rate == 0.5


def test_false_supported_rate_none_without_such_cases():
    assert summarize(report_of(score("a"))).false_supported_rate is None


def test_nearest_rank_p95():
    s = summarize(report_of(*[score(f"c{i}", latency=float(i)) for i in range(1, 21)]))
    assert s.latency_p95["single"] == 19.0
    assert s.latency_p50["single"] == 10.0


def test_latency_keyed_by_mode_with_none_as_single():
    s = summarize(report_of(score("a", mode=None, latency=2.0), score("b", mode="multi", latency=7.0)))
    assert s.latency_p50 == {"single": 2.0, "multi": 7.0}


def test_markdown_contains_category_table_and_bangla():
    rep = report_of(score("a", question="পদ্মা অয়েলের বিক্রি কত?", language="bn"))
    md = render_markdown(rep, summarize(rep))
    assert "direct_sql" in md
    assert "পদ্মা অয়েলের বিক্রি কত?" in md


def test_false_supported_counts_errors_in_denominator():
    s = summarize(report_of(
        score("a", status="not_found", got="supported", passed=False),
        score("b", status="not_found", error="ValueError: x", passed=False),
    ))
    assert s.false_supported_rate == 0.5


def test_report_shows_interpreted_query():
    s = score("a")
    s.result.interpreted_query = "Padma Oil sales on 2026-10-11"
    md = render_markdown(report_of(s), summarize(report_of(s)))
    assert "Interpreted as" in md and "Padma Oil sales on 2026-10-11" in md
