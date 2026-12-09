"""Aggregate case scores into a summary and render it as Markdown."""

import math
from collections import defaultdict

from pydantic import BaseModel

from evals.runner import EvalReport
from evals.scoring import CaseScore


class GroupStats(BaseModel):
    total: int
    passed: int
    pass_rate: float


class ReportSummary(BaseModel):
    total: int
    passed: int
    pass_rate: float
    errors: int
    by_category: dict[str, GroupStats]
    by_language: dict[str, GroupStats]
    check_accuracy: dict[str, float]
    false_supported_rate: float | None
    latency_p50: dict[str, float]
    latency_p95: dict[str, float]
    within_budget_rate: float
    avg_llm_calls: float
    avg_input_tokens: float
    avg_output_tokens: float


def _rate(num: int, den: int) -> float:
    return num / den if den else 0.0


def _nearest_rank(xs: list[float], p: float) -> float:
    ordered = sorted(xs)
    return ordered[math.ceil(p * len(ordered)) - 1]


def _group(scores: list[CaseScore], key) -> dict[str, GroupStats]:
    groups: dict[str, list[CaseScore]] = defaultdict(list)
    for s in scores:
        groups[key(s)].append(s)
    return {
        k: GroupStats(total=len(v), passed=sum(s.passed for s in v), pass_rate=_rate(sum(s.passed for s in v), len(v)))
        for k, v in groups.items()
    }


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def summarize(report: EvalReport) -> ReportSummary:
    scores = report.scores
    ok = [s for s in scores if s.error is None]

    applied: dict[str, list[bool]] = defaultdict(list)
    for s in scores:
        for c in s.checks:
            applied[c.name].append(c.passed)

    should_abstain = [s for s in scores if s.expected_status in ("not_found", "ambiguous")]
    false_supported = (
        _rate(sum(s.result is not None and s.result.status == "supported" for s in should_abstain), len(should_abstain))
        if should_abstain
        else None
    )

    latencies: dict[str, list[float]] = defaultdict(list)
    for s in scores:
        latencies[s.execution_mode or "single"].append(s.latency_s)

    return ReportSummary(
        total=len(scores),
        passed=sum(s.passed for s in scores),
        pass_rate=_rate(sum(s.passed for s in scores), len(scores)),
        errors=len(scores) - len(ok),
        by_category=_group(scores, lambda s: s.category),
        by_language=_group(scores, lambda s: s.language),
        check_accuracy={k: _rate(sum(v), len(v)) for k, v in applied.items()},
        false_supported_rate=false_supported,
        latency_p50={k: _nearest_rank(v, 0.5) for k, v in latencies.items()},
        latency_p95={k: _nearest_rank(v, 0.95) for k, v in latencies.items()},
        within_budget_rate=_rate(sum(s.within_budget for s in scores), len(scores)),
        avg_llm_calls=_mean([s.result.llm_calls for s in ok]),
        avg_input_tokens=_mean([s.result.input_tokens for s in ok]),
        avg_output_tokens=_mean([s.result.output_tokens for s in ok]),
    )


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _group_table(title: str, groups: dict[str, GroupStats]) -> list[str]:
    lines = [f"## {title}", "", "| | Total | Passed | Pass rate |", "|---|---|---|---|"]
    lines += [f"| {k} | {g.total} | {g.passed} | {g.pass_rate:.1%} |" for k, g in sorted(groups.items())]
    return lines + [""]


def render_markdown(report: EvalReport, summary: ReportSummary) -> str:
    fsr = "n/a" if summary.false_supported_rate is None else f"{summary.false_supported_rate:.1%}"
    lines = [
        f"# Evaluation report: {report.pipeline}",
        "",
        f"- Dataset: `{report.dataset_dir}`",
        f"- Started: {report.started_at.isoformat(timespec='seconds')}",
        f"- Passed: **{summary.passed}/{summary.total}** ({summary.pass_rate:.1%}), errors: {summary.errors}",
        f"- False 'supported' rate (should have said not found / ambiguous): **{fsr}**",
        f"- Within latency budget: {summary.within_budget_rate:.1%}",
        f"- Avg LLM calls: {summary.avg_llm_calls:.2f}, avg tokens in/out: "
        f"{summary.avg_input_tokens:.0f}/{summary.avg_output_tokens:.0f}",
        "",
    ]
    lines += _group_table("By category", summary.by_category)
    lines += _group_table("By language", summary.by_language)
    lines += ["## Check accuracy", "", "| Check | Accuracy |", "|---|---|"]
    lines += [f"| {k} | {v:.1%} |" for k, v in sorted(summary.check_accuracy.items())]
    lines += ["", "## Latency (s)", "", "| Mode | p50 | p95 |", "|---|---|---|"]
    lines += [f"| {k} | {summary.latency_p50[k]:.2f} | {summary.latency_p95[k]:.2f} |" for k in sorted(summary.latency_p50)]
    lines += ["", "## Cases", "", "| Id | Lang | Question | Interpreted as | Passed | Latency | Failed |",
              "|---|---|---|---|---|---|---|"]
    for s in report.scores:
        failed = s.error or ", ".join(c.name for c in s.checks if not c.passed)
        interpreted = s.result.interpreted_query if s.result else ""
        lines.append(
            f"| {s.case_id} | {s.language} | {_cell(s.question)} | {_cell(interpreted)} | {'yes' if s.passed else 'no'} "
            f"| {s.latency_s:.2f} | {_cell(failed)} |"
        )
    return "\n".join(lines) + "\n"
