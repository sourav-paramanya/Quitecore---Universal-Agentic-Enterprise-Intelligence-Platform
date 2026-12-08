"""Run a pipeline over a dataset and collect per-case scores."""

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import date, datetime
from typing import Protocol

from pydantic import BaseModel

from evals.schema import Dataset, EvalCase, PipelineResult
from evals.scoring import CaseScore, LatencyBudgets, error_score, score_case


class Pipeline(Protocol):
    name: str

    def answer(self, question: str, *, as_of: date) -> PipelineResult: ...


class OraclePipeline:
    """Answers every case exactly as expected; must score 100% on a consistent dataset."""

    name = "oracle"

    def __init__(self, ds: Dataset) -> None:
        self._ds = ds
        self._cases: dict[tuple[str, date], EvalCase] = {(c.question, c.as_of): c for c in ds.cases}

    def answer(self, question: str, *, as_of: date) -> PipelineResult:
        case = self._cases[(question, as_of)]
        e = case.expected
        return PipelineResult(
            route=e.route,
            execution_mode=e.execution_mode,
            status=e.status,
            entities=e.entities,
            citations=e.citations,
            numbers=self._ds.expected_numbers(case),
            answer_text=" ".join(e.must_mention),
        )


PIPELINES: dict[str, Callable[[Dataset], Pipeline]] = {"oracle": OraclePipeline}


class EvalReport(BaseModel):
    pipeline: str
    dataset_dir: str
    started_at: datetime
    scores: list[CaseScore]


def _run_case(case: EvalCase, pipeline: Pipeline, expected_numbers: list[float],
              budgets: LatencyBudgets, timeout_s: float) -> CaseScore:
    executor = ThreadPoolExecutor(max_workers=1)
    started = time.perf_counter()
    try:
        future = executor.submit(pipeline.answer, case.question, as_of=case.as_of)
        result = future.result(timeout=timeout_s)
    except FutureTimeout:
        return error_score(case, f"timeout after {timeout_s}s", timeout_s)
    except Exception as e:  # a failing pipeline must not stop the run
        return error_score(case, f"{type(e).__name__}: {e}", time.perf_counter() - started)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    latency = time.perf_counter() - started
    return score_case(case, expected_numbers, result, latency, budgets)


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
        _run_case(case, pipeline, ds.expected_numbers(case), budgets, timeout_s)
        for case in ds.cases
        if case_ids is None or case.id in case_ids
    ]
    return EvalReport(pipeline=pipeline.name, dataset_dir=str(ds.directory), started_at=started_at, scores=scores)
