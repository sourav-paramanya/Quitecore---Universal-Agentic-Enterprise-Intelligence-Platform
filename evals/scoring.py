"""Score one pipeline answer against one evaluation case."""

import unicodedata

from pydantic import BaseModel

from evals.schema import (
    AnswerStatus,
    Category,
    Citation,
    EvalCase,
    ExecutionMode,
    Language,
    PipelineResult,
)


class LatencyBudgets(BaseModel):
    single: float = 6.0
    multi: float = 15.0
    investigation: float = 90.0

    def for_mode(self, mode: ExecutionMode | None) -> float:
        return getattr(self, mode or "single")


class CheckResult(BaseModel):
    name: str
    passed: bool
    detail: str = ""


class CaseScore(BaseModel):
    case_id: str
    question: str
    category: Category
    language: Language
    expected_status: AnswerStatus
    execution_mode: ExecutionMode | None
    passed: bool
    within_budget: bool
    latency_s: float
    checks: list[CheckResult]
    error: str | None = None
    result: PipelineResult | None = None


_ZW = str.maketrans("", "", "‌‍")


def normalize_text(s: str) -> str:
    return unicodedata.normalize("NFC", s.translate(_ZW)).casefold()


def numbers_match(expected: float, actual: float, tolerance_pct: float, tolerance_abs: float = 0.0) -> bool:
    return abs(actual - expected) <= max(abs(expected) * tolerance_pct / 100, tolerance_abs, 1e-9)


def _citation_found(want: Citation, got: list[Citation]) -> bool:
    return any(
        c.filename.casefold() == want.filename.casefold() and (want.page is None or c.page == want.page)
        for c in got
    )


def _checks(case: EvalCase, expected_numbers: list[float], r: PipelineResult) -> list[CheckResult]:
    e = case.expected
    checks = [
        CheckResult(name="route", passed=r.route == e.route, detail=f"expected {e.route}, got {r.route}"),
    ]
    if e.execution_mode is not None:
        checks.append(
            CheckResult(
                name="execution_mode",
                passed=r.execution_mode == e.execution_mode,
                detail=f"expected {e.execution_mode}, got {r.execution_mode}",
            )
        )
    checks.append(CheckResult(name="status", passed=r.status == e.status, detail=f"expected {e.status}, got {r.status}"))
    if e.source_agreement is not None:
        if e.source_agreement == "none":
            ok = not r.source_agreements
            detail = "" if ok else f"no comparison expected, got {r.source_agreements}"
        else:
            ok = e.source_agreement in r.source_agreements
            detail = "" if ok else f"expected {e.source_agreement}, got {r.source_agreements}"
        checks.append(CheckResult(name="source_agreement", passed=ok, detail=detail))
    if e.limitation_mentions:
        lim = normalize_text(" ".join(r.limitations))
        absent = [m for m in e.limitation_mentions if normalize_text(m) not in lim]
        checks.append(CheckResult(name="limitation_mentions", passed=not absent, detail=f"absent {absent}" if absent else ""))
    if e.execution_mode == "investigation":
        checks.append(CheckResult(name="investigation_tool", passed=r.investigation_started,
                                  detail="" if r.investigation_started else "start_investigation was not invoked"))
    if e.entities:
        missing = [f"{x.type}:{x.id}" for x in e.entities if x not in set(r.entities)]
        checks.append(CheckResult(name="entities", passed=not missing, detail=f"missing {missing}" if missing else ""))
    if expected_numbers:
        missing_n = [
            n for n in expected_numbers if not any(numbers_match(n, a, e.tolerance_pct, e.tolerance_abs) for a in r.numbers)
        ]
        checks.append(
            CheckResult(name="numbers", passed=not missing_n, detail=f"missing {missing_n}" if missing_n else "")
        )
    if e.citations:
        missing_c = [f"{c.filename}#{c.page}" for c in e.citations if not _citation_found(c, r.citations)]
        checks.append(
            CheckResult(name="citations", passed=not missing_c, detail=f"missing {missing_c}" if missing_c else "")
        )
    text = normalize_text(r.answer_text)
    if e.must_mention:
        absent = [m for m in e.must_mention if normalize_text(m) not in text]
        checks.append(
            CheckResult(name="must_mention", passed=not absent, detail=f"absent {absent}" if absent else "")
        )
    if e.must_not_mention:
        present = [m for m in e.must_not_mention if normalize_text(m) in text]
        checks.append(
            CheckResult(name="must_not_mention", passed=not present, detail=f"present {present}" if present else "")
        )
    return checks


def score_case(
    case: EvalCase,
    expected_numbers: list[float],
    result: PipelineResult,
    latency_s: float,
    budgets: LatencyBudgets,
) -> CaseScore:
    checks = _checks(case, expected_numbers, result)
    return CaseScore(
        case_id=case.id,
        question=case.question,
        category=case.category,
        language=case.language,
        expected_status=case.expected.status,
        execution_mode=case.expected.execution_mode,
        passed=all(c.passed for c in checks),
        within_budget=latency_s <= budgets.for_mode(case.expected.execution_mode),
        latency_s=latency_s,
        checks=checks,
        result=result,
    )


def error_score(case: EvalCase, error: str, latency_s: float) -> CaseScore:
    return CaseScore(
        case_id=case.id,
        question=case.question,
        category=case.category,
        language=case.language,
        expected_status=case.expected.status,
        execution_mode=case.expected.execution_mode,
        passed=False,
        within_budget=False,
        latency_s=latency_s,
        checks=[],
        error=error,
    )
