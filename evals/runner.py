"""Run a pipeline over a dataset and collect per-case scores."""

import threading
import time
from collections.abc import Callable
from datetime import date, datetime
from typing import Protocol

from pydantic import BaseModel

from evals.schema import Dataset, EvalCase, PipelineResult
from evals.scoring import CaseScore, CheckResult, LatencyBudgets, error_score, score_case


class Pipeline(Protocol):
    name: str

    def answer(self, question: str, *, as_of: date, history: list[str] = []) -> PipelineResult: ...


class OraclePipeline:
    """Answers every case exactly as expected; must score 100% on a consistent dataset."""

    name = "oracle"

    def __init__(self, ds: Dataset) -> None:
        self._ds = ds
        self._cases: dict[tuple[str, date], EvalCase] = {(c.question, c.as_of): c for c in ds.cases}

    def answer(self, question: str, *, as_of: date, history: list[str] = []) -> PipelineResult:
        case = self._cases[(question, as_of)]
        e = case.expected
        return PipelineResult(
            route=e.route,
            execution_mode=e.execution_mode,
            status=e.status,
            entities=e.entities,
            citations=e.citations,
            investigation_started=e.execution_mode == "investigation",
            source_agreements=[e.source_agreement] if e.source_agreement not in (None, "none") else [],
            limitations=list(e.limitation_mentions),
            numbers=self._ds.expected_numbers(case),
            answer_text=" ".join(e.must_mention),
        )


def _assistant(ds: Dataset) -> Pipeline:
    """The real assistant, built from settings (imported lazily: evals must not need app at import time)."""
    from app.agent.eval_pipeline import AssistantPipeline
    from app.agent.graph import Assistant
    from app.core.config import get_settings

    return AssistantPipeline(Assistant.from_settings(get_settings()))


PIPELINES: dict[str, Callable[[Dataset], Pipeline]] = {"oracle": OraclePipeline, "assistant": _assistant}


INVESTIGATION_TIMEOUT_S = 180.0  # 2 x the 90 s investigation budget, so an in-flight call cannot become an error


def case_timeout(case: EvalCase, timeout_s: float) -> float:
    base = max(timeout_s, INVESTIGATION_TIMEOUT_S) if case.expected.execution_mode == "investigation" else timeout_s
    return base * (len(case.history) + 1)


class EvalReport(BaseModel):
    pipeline: str
    dataset_dir: str
    started_at: datetime
    scores: list[CaseScore]


def _run_case(case: EvalCase, pipeline: Pipeline, expected_numbers: list[float],
              budgets: LatencyBudgets, timeout_s: float) -> CaseScore:
    # A daemon thread, so a pipeline that never returns cannot keep the process alive.
    outcome: dict[str, object] = {}

    def call() -> None:
        try:
            kwargs = {"history": list(case.history)} if case.history else {}
            outcome["result"] = pipeline.answer(case.question, as_of=case.as_of, **kwargs)
        except BaseException as e:  # a failing pipeline (even SystemExit) must not stop the run
            outcome["error"] = e

    timeout_s = case_timeout(case, timeout_s)
    started = time.perf_counter()
    worker = threading.Thread(target=call, daemon=True, name=f"eval-{case.id}")
    worker.start()
    worker.join(timeout_s)
    latency = time.perf_counter() - started
    if worker.is_alive():
        return error_score(case, f"timeout after {timeout_s}s", timeout_s)
    if "error" in outcome:
        e = outcome["error"]
        return error_score(case, f"{type(e).__name__}: {e}", latency)
    result = outcome["result"]
    if result.latency_s is not None:
        latency = result.latency_s
    return score_case(case, expected_numbers, result, latency, budgets)


def _with_golden_check(ds: Dataset, case: EvalCase, score: CaseScore) -> CaseScore:
    """A stale or missing golden must fail visibly, not silently drop the numbers check."""
    status = ds.golden_status(case)
    if status not in ("stale", "missing") or score.error is not None:
        return score
    check = CheckResult(name="golden", passed=False, detail=f"golden {status}; run materialize")
    return score.model_copy(update={"checks": [*score.checks, check], "passed": False})


def run_eval(
    ds: Dataset,
    pipeline: Pipeline,
    *,
    budgets: LatencyBudgets = LatencyBudgets(),
    timeout_s: float = 120.0,
    case_ids: set[str] | None = None,
) -> EvalReport:
    started_at = datetime.now()
    scores = [
        _with_golden_check(ds, case, _run_case(case, pipeline, ds.expected_numbers(case), budgets, timeout_s))
        for case in ds.cases
        if case_ids is None or case.id in case_ids
    ]
    return EvalReport(pipeline=pipeline.name, dataset_dir=str(ds.directory), started_at=started_at, scores=scores)
