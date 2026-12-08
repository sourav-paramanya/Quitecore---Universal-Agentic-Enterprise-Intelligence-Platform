from pathlib import Path

import pytest

from evals.dataset import DatasetError, load_dataset, sql_fingerprint

FIX = Path(__file__).parent / "fixtures" / "mini"


def test_loads_cases_and_golden():
    ds = load_dataset(FIX)
    assert [c.id for c in ds.cases] == ["oil-001", "doc-001", "stale-001"]
    assert ds.cases[1].language == "bn"
    assert ds.cases[1].expected.must_mention == ["পেট্রোবাংলা"]


def test_expected_numbers_merge_fresh_golden():
    ds = load_dataset(FIX)
    assert ds.expected_numbers(ds.cases[0]) == [1234.5]
    assert ds.golden_status(ds.cases[0]) == "fresh"
    assert ds.golden_status(ds.cases[1]) == "none"


def test_stale_golden_is_ignored():
    ds = load_dataset(FIX)
    case = ds.cases[2]
    assert ds.golden_status(case) == "stale"
    assert ds.expected_numbers(case) == []


def test_missing_golden_status(tmp_path):
    (tmp_path / "c.yaml").write_text((FIX / "cases.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    ds = load_dataset(tmp_path)
    assert ds.golden == {}
    assert ds.golden_status(ds.cases[0]) == "missing"


def test_fingerprint_ignores_whitespace_and_trailing_semicolon():
    assert sql_fingerprint("SELECT 1\n FROM t;") == sql_fingerprint("SELECT 1 FROM t")


def test_unknown_field_raises_dataset_error_naming_file(tmp_path):
    (tmp_path / "bad.yaml").write_text("- id: x\n  bogus: 1\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="bad.yaml"):
        load_dataset(tmp_path)


def test_invalid_yaml_raises_dataset_error_naming_file(tmp_path):
    (tmp_path / "broken.yaml").write_text("- id: [unclosed\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="broken.yaml"):
        load_dataset(tmp_path)
