"""Load a versioned evaluation dataset directory (`*.yaml` cases + optional `golden.json`)."""

import json
from pathlib import Path

import yaml
from pydantic import TypeAdapter, ValidationError

from evals.schema import Dataset, EvalCase, GoldenEntry, sql_fingerprint

__all__ = ["DatasetError", "load_dataset", "sql_fingerprint"]

GOLDEN_FILE = "golden.json"

_cases_adapter = TypeAdapter(list[EvalCase])
_golden_adapter = TypeAdapter(dict[str, GoldenEntry])


class DatasetError(Exception):
    """A dataset file could not be parsed or validated; the message names the file."""


def _load_cases(path: Path) -> list[EvalCase]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return _cases_adapter.validate_python(raw or [])
    except (yaml.YAMLError, ValidationError) as err:
        raise DatasetError(f"{path.name}: {err}") from err


def _load_golden(path: Path) -> dict[str, GoldenEntry]:
    if not path.exists():
        return {}
    try:
        return _golden_adapter.validate_python(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, ValidationError) as err:
        raise DatasetError(f"{path.name}: {err}") from err


def load_dataset(directory: Path) -> Dataset:
    cases: list[EvalCase] = []
    for path in sorted(directory.glob("*.yaml")):
        cases.extend(_load_cases(path))
    return Dataset(directory=directory, cases=cases, golden=_load_golden(directory / GOLDEN_FILE))
