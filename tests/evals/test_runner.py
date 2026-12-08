import time
from datetime import date
from pathlib import Path

from evals.dataset import load_dataset
from evals.runner import PIPELINES, OraclePipeline, run_eval
from evals.schema import PipelineResult

MINI_VALID = Path(__file__).parent / "fixtures" / "mini_valid"


class RaisingPipeline:
    name = "raising"

    def answer(self, question: str, *, as_of: date) -> PipelineResult:
        raise ValueError("boom")


class SleepingPipeline:
    name = "sleeping"

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def answer(self, question: str, *, as_of: date) -> PipelineResult:
        time.sleep(self.seconds)
        return PipelineResult(route="rag", status="supported")


def test_oracle_scores_100_percent_on_fixture():
    ds = load_dataset(MINI_VALID)
    rep = run_eval(ds, OraclePipeline(ds))
    assert rep.pipeline == "oracle"
    assert len(rep.scores) == 2
    assert all(s.passed for s in rep.scores), [c for s in rep.scores for c in s.checks if not c.passed]


def test_oracle_is_registered():
    assert PIPELINES["oracle"] is OraclePipeline


def test_pipeline_exception_is_recorded():
    ds = load_dataset(MINI_VALID)
    rep = run_eval(ds, RaisingPipeline())
    assert len(rep.scores) == len(ds.cases)
    assert all(s.error == "ValueError: boom" and not s.passed for s in rep.scores)


def test_pipeline_timeout_is_recorded():
    ds = load_dataset(MINI_VALID)
    started = time.perf_counter()
    rep = run_eval(ds, SleepingPipeline(seconds=2), timeout_s=0.2, case_ids={"doc-001"})
    assert time.perf_counter() - started < 1.5
    assert rep.scores[0].error == "timeout after 0.2s"
    assert rep.scores[0].latency_s == 0.2


def test_case_ids_filter():
    ds = load_dataset(MINI_VALID)
    rep = run_eval(ds, OraclePipeline(ds), case_ids={"doc-001"})
    assert [s.case_id for s in rep.scores] == ["doc-001"]
