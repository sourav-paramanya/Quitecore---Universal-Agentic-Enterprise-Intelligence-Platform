import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from app.core.config import get_settings
from app.knowledge.structured_kb import REPO_ROOT
from evals.__main__ import main

MINI_VALID = Path(__file__).parent / "fixtures" / "mini_valid"
PDF = "Energy and Mineral Resources Division.pdf"


@pytest.fixture
def rag_dir(tmp_path):
    d = tmp_path / "rag"
    d.mkdir()
    (d / PDF).write_bytes(b"%PDF-1.4")
    return d


def test_validate_valid_dataset_returns_0(rag_dir, capsys):
    assert main(["validate", "--dataset", str(MINI_VALID), "--rag-dir", str(rag_dir)]) == 0
    assert "W03" in capsys.readouterr().out


def test_validate_with_errors_returns_1(tmp_path, rag_dir, capsys):
    ds = tmp_path / "ds"
    ds.mkdir()
    cases = (MINI_VALID / "cases.yaml").read_text(encoding="utf-8")
    (ds / "a.yaml").write_text(cases, encoding="utf-8")
    (ds / "b.yaml").write_text(cases, encoding="utf-8")  # duplicate ids
    assert main(["validate", "--dataset", str(ds), "--rag-dir", str(rag_dir)]) == 1
    assert "error E01" in capsys.readouterr().out


def test_run_oracle_writes_json_and_md(tmp_path, capsys):
    out = tmp_path / "reports"
    assert main(["run", "--pipeline", "oracle", "--dataset", str(MINI_VALID), "--out", str(out)]) == 0
    md = list(out.glob("*-oracle.md"))
    js = list(out.glob("*-oracle.json"))
    assert len(md) == 1 and len(js) == 1
    data = json.loads(js[0].read_text(encoding="utf-8"))
    assert data["summary"]["passed"] == 2 and len(data["report"]["scores"]) == 2
    assert "2/2" in capsys.readouterr().out


def test_run_case_filter(tmp_path):
    out = tmp_path / "reports"
    main(["run", "--pipeline", "oracle", "--dataset", str(MINI_VALID), "--out", str(out), "--case", "doc-001"])
    data = json.loads(next(out.glob("*.json")).read_text(encoding="utf-8"))
    assert [s["case_id"] for s in data["report"]["scores"]] == ["doc-001"]


def test_unknown_pipeline_returns_2(capsys):
    assert main(["run", "--pipeline", "nope", "--dataset", str(MINI_VALID)]) == 2
    assert "oracle" in capsys.readouterr().out


def test_materialize_without_uri_returns_2(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("SQL_DATABASE_URI", raising=False)
    get_settings.cache_clear()
    try:
        ds = tmp_path / "ds"
        shutil.copytree(MINI_VALID, ds)
        assert main(["materialize", "--dataset", str(ds)]) == 2
        assert "SQL_DATABASE_URI is not set" in capsys.readouterr().out
    finally:
        get_settings.cache_clear()


def test_cli_prints_bangla_on_cp1252_console(tmp_path):
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    p = subprocess.run(
        [sys.executable, "-m", "evals", "run", "--pipeline", "oracle",
         "--dataset", str(MINI_VALID), "--out", str(tmp_path)],
        capture_output=True, env=env, cwd=REPO_ROOT,
    )
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    assert "পেট্রোবাংলা".encode("utf-8") in p.stdout


def test_cli_understand_runs(tmp_path, capsys):
    assert main(["understand", "--dataset", str(MINI_VALID), "--out", str(tmp_path)]) == 0
    assert list(tmp_path.glob("*-understanding.md")) and "Entity recall" in capsys.readouterr().out
