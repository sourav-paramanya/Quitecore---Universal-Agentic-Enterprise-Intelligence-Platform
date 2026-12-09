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


HANG_SCRIPT = """
import threading
from pathlib import Path
from evals.dataset import load_dataset
from evals.runner import run_eval

class Hang:
    name = "hang"
    def answer(self, question, *, as_of):
        threading.Event().wait()  # blocks forever

ds = load_dataset(Path(r"{fixture}"))
rep = run_eval(ds, Hang(), timeout_s=0.3, case_ids={{"doc-001"}})
print(rep.scores[0].error)
"""


def test_hung_pipeline_does_not_block_process_exit(tmp_path):
    import subprocess
    import sys

    from app.knowledge.structured_kb import REPO_ROOT

    script = tmp_path / "hang.py"
    script.write_text(HANG_SCRIPT.format(fixture=MINI_VALID), encoding="utf-8")
    p = subprocess.run([sys.executable, str(script)], capture_output=True, cwd=REPO_ROOT, timeout=20)
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    assert b"timeout after 0.3s" in p.stdout


def test_stale_or_missing_golden_fails_the_case_visibly():
    ds = load_dataset(Path(__file__).parent / "fixtures" / "mini")  # stale-001 has a stale golden
    rep = run_eval(ds, OraclePipeline(ds))
    stale = next(s for s in rep.scores if s.case_id == "stale-001")
    golden = next(c for c in stale.checks if c.name == "golden")
    assert not golden.passed and "stale" in golden.detail
    assert not stale.passed
    fresh = next(s for s in rep.scores if s.case_id == "oil-001")
    assert fresh.passed and all(c.name != "golden" for c in fresh.checks)


class HistoryPipeline:
    name = "history"

    def __init__(self):
        self.seen = []

    def answer(self, question, *, as_of, history=()):
        self.seen.append(list(history))
        time.sleep(0.3)
        return PipelineResult(route="rag", status="supported")


def test_history_is_passed_and_extends_timeout(tmp_path):
    from evals.schema import Dataset, EvalCase

    case = EvalCase.model_validate({
        "id": "f-001", "question": "ar Jamuna er?", "language": "banglish", "category": "direct_sql",
        "as_of": "2026-10-12", "history": ["Padma er bikri?"],
        "expected": {"route": "rag", "status": "supported"},
    })
    ds = Dataset(directory=tmp_path, cases=[case], golden={})
    p = HistoryPipeline()
    rep = run_eval(ds, p, timeout_s=0.2)  # 0.2 * (1 + 1) = 0.4s > 0.3s sleep
    assert rep.scores[0].error is None and p.seen == [["Padma er bikri?"]]


class ExitPipeline:
    name = "exit"

    def answer(self, question, *, as_of, history=()):
        raise SystemExit(3)


def test_system_exit_in_pipeline_is_recorded():
    ds = load_dataset(MINI_VALID)
    rep = run_eval(ds, ExitPipeline())
    assert all(s.error == "SystemExit: 3" for s in rep.scores)


class SelfTimedPipeline:
    name = "selftimed"

    def answer(self, question, *, as_of, history=()):
        time.sleep(0.2)
        return PipelineResult(route="rag", status="supported", latency_s=0.01)


def test_runner_prefers_pipeline_reported_latency():
    ds = load_dataset(MINI_VALID)
    rep = run_eval(ds, SelfTimedPipeline(), case_ids={"doc-001"})
    assert rep.scores[0].latency_s == 0.01


def test_runner_gives_investigation_cases_180s():
    from evals.runner import case_timeout
    from evals.schema import EvalCase

    base = {"id": "x", "question": "q", "language": "en", "category": "investigation", "as_of": "2026-10-12"}
    inv = EvalCase.model_validate({**base, "expected": {"route": "sql_analytics", "execution_mode": "investigation", "status": "partial"}})
    single = EvalCase.model_validate({**base, "category": "direct_sql", "expected": {"route": "sql_analytics", "execution_mode": "single", "status": "supported"}})
    assert case_timeout(inv, 120.0) == 180.0 and case_timeout(single, 120.0) == 120.0
    assert case_timeout(inv.model_copy(update={"history": ["a"]}), 120.0) == 360.0


def test_oracle_sets_investigation_started():
    from evals.schema import Dataset, EvalCase

    c = EvalCase.model_validate({"id": "i", "question": "why?", "language": "en", "category": "investigation", "as_of": "2026-10-12",
                                 "expected": {"route": "sql_analytics", "execution_mode": "investigation", "status": "partial", "values": [1.0]}})
    ds = Dataset(directory=Path("."), cases=[c], golden={})
    assert OraclePipeline(ds).answer("why?", as_of=c.as_of).investigation_started is True


def test_oracle_supplies_verdicts_and_limitations():
    from evals.schema import Dataset, EvalCase

    c = EvalCase.model_validate({"id": "h", "question": "doc vs data?", "language": "en", "category": "hybrid", "as_of": "2026-10-12",
                                 "expected": {"route": "hybrid", "status": "supported", "values": [1.0], "source_agreement": "differ",
                                              "limitation_mentions": ["Sources differ"]}})
    r = OraclePipeline(Dataset(directory=Path("."), cases=[c], golden={})).answer("doc vs data?", as_of=c.as_of)
    assert r.source_agreements == ["differ"] and r.limitations == ["Sources differ"]
