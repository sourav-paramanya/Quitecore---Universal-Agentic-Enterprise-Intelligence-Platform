from datetime import datetime

import pytest

from app.knowledge.structured_kb import load_knowledge_base
from evals.schema import Dataset, EvalCase, GoldenEntry, sql_fingerprint
from evals.validate import coverage, select_sql_problem, validate_dataset

SQL = "SELECT SUM(sale) FROM oil_sale WHERE org_id = 25"
PDF = "Energy and Mineral Resources Division.pdf"


@pytest.fixture(scope="module")
def kb():
    return load_knowledge_base()


@pytest.fixture
def rag_dir(tmp_path):
    d = tmp_path / "rag"
    d.mkdir()
    (d / PDF).write_bytes(b"%PDF-1.4")
    return d


def make_case(**overrides) -> EvalCase:
    expected = {
        "route": "sql_analytics",
        "execution_mode": "single",
        "status": "supported",
        "entities": [{"type": "organization", "id": 25}],
        "tables": ["oil_sale"],
        "reference_sql": SQL,
    }
    expected.update(overrides.pop("expected", {}))
    data = {
        "id": "c-001",
        "question": "How much oil did MPPLC sell?",
        "language": "en",
        "category": "direct_sql",
        "as_of": "2026-12-01",
        "expected": expected,
    }
    data.update(overrides)
    return EvalCase.model_validate(data)


def fresh(case: EvalCase, values: list[float]) -> dict[str, GoldenEntry]:
    return {
        case.id: GoldenEntry(
            sql_sha256=sql_fingerprint(case.expected.reference_sql),
            values=values,
            row_count=1,
            materialized_at=datetime(2026, 12, 8),
        )
    }


def dataset_of(*cases: EvalCase, golden=None) -> Dataset:
    return Dataset(directory=".", cases=list(cases), golden=golden or {})


def codes(issues, severity=None) -> set[str]:
    return {i.code for i in issues if severity is None or i.severity == severity}


def rag_case(**expected) -> EvalCase:
    base = {
        "route": "rag",
        "execution_mode": None,
        "status": "supported",
        "entities": [],
        "tables": [],
        "reference_sql": None,
        "citations": [{"filename": PDF, "page": 2}],
    }
    base.update(expected)
    return make_case(id="doc-001", category="company_knowledge", expected=base)


def test_valid_case_has_no_errors(kb, rag_dir):
    case = make_case()
    issues = validate_dataset(dataset_of(case, golden=fresh(case, [1.0])), kb, rag_dir)
    assert codes(issues, "error") == set()
    assert codes(issues, "warning") <= {"W02", "W03"}


def test_valid_rag_case_has_no_errors(kb, rag_dir):
    assert codes(validate_dataset(dataset_of(rag_case()), kb, rag_dir), "error") == set()


def test_duplicate_id_is_error(kb, rag_dir):
    assert "E01" in codes(validate_dataset(dataset_of(make_case(), make_case()), kb, rag_dir))


def test_unknown_entity_is_error(kb, rag_dir):
    ds = dataset_of(make_case(expected={"entities": [{"type": "organization", "id": 99999}]}))
    assert "E02" in codes(validate_dataset(ds, kb, rag_dir))


def test_unknown_table_is_error(kb, rag_dir):
    ds = dataset_of(make_case(expected={"tables": ["no_such_table"]}))
    assert "E03" in codes(validate_dataset(ds, kb, rag_dir))


def test_non_select_sql_is_error(kb, rag_dir):
    ds = dataset_of(make_case(expected={"reference_sql": "DELETE FROM oil_sale"}))
    assert "E04" in codes(validate_dataset(ds, kb, rag_dir))


def test_unparseable_sql_is_error(kb, rag_dir):
    ds = dataset_of(make_case(expected={"reference_sql": "SELECT FROM WHERE ((("}))
    assert "E04" in codes(validate_dataset(ds, kb, rag_dir))


def test_multiple_statements_is_error(kb, rag_dir):
    ds = dataset_of(make_case(expected={"reference_sql": "SELECT 1; SELECT 2"}))
    assert "E04" in codes(validate_dataset(ds, kb, rag_dir))


def test_sql_unknown_table_is_error(kb, rag_dir):
    ds = dataset_of(make_case(expected={"reference_sql": "SELECT SUM(x) FROM secret_table"}))
    assert "E04" in codes(validate_dataset(ds, kb, rag_dir))


def test_cte_names_are_not_unknown_tables(kb, rag_dir):
    sql = "WITH m AS (SELECT sale FROM oil_sale) SELECT SUM(sale) FROM m"
    ds = dataset_of(make_case(expected={"reference_sql": sql}))
    assert "E04" not in codes(validate_dataset(ds, kb, rag_dir))


def test_select_sql_problem_without_known_tables():
    assert select_sql_problem("SELECT * FROM anything") is None
    assert select_sql_problem("DROP TABLE oil_sale") is not None


def test_missing_citation_file_is_error(kb, rag_dir):
    ds = dataset_of(rag_case(citations=[{"filename": "missing.pdf", "page": 1}]))
    assert "E05" in codes(validate_dataset(ds, kb, rag_dir))


def test_category_route_mismatch_is_error(kb, rag_dir):
    ds = dataset_of(make_case(category="comparison"))  # comparison needs mode multi
    assert "E06" in codes(validate_dataset(ds, kb, rag_dir))


def test_ambiguous_needs_clarification_route_is_error(kb, rag_dir):
    ds = dataset_of(make_case(category="ambiguous", expected={"status": "ambiguous"}))
    assert "E06" in codes(validate_dataset(ds, kb, rag_dir))


def test_unanswerable_must_be_not_found(kb, rag_dir):
    ds = dataset_of(make_case(category="unanswerable"))  # status supported
    assert "E06" in codes(validate_dataset(ds, kb, rag_dir))


def test_supported_without_any_criterion_is_error(kb, rag_dir):
    case = make_case(expected={"reference_sql": None, "tables": []})
    assert "E07" in codes(validate_dataset(dataset_of(case), kb, rag_dir))


def test_supported_rag_without_citation_is_error(kb, rag_dir):
    ds = dataset_of(rag_case(citations=[], must_mention=["Petrobangla"]))
    assert "E08" in codes(validate_dataset(ds, kb, rag_dir))


def test_mention_in_both_lists_is_error(kb, rag_dir):
    ds = dataset_of(rag_case(must_mention=["Petrobangla"], must_not_mention=["PETROBANGLA"]))
    assert "E09" in codes(validate_dataset(ds, kb, rag_dir))


def test_supported_sql_without_numbers_source_is_error(kb, rag_dir):
    case = make_case(expected={"reference_sql": None, "must_mention": ["MPPLC"]})
    assert "E10" in codes(validate_dataset(dataset_of(case), kb, rag_dir))


def test_supported_case_with_empty_golden_is_error(kb, rag_dir):
    case = make_case()
    issues = validate_dataset(dataset_of(case, golden=fresh(case, [])), kb, rag_dir)
    assert "E11" in codes(issues)


def test_missing_golden_warns(kb, rag_dir):
    assert "W01" in codes(validate_dataset(dataset_of(make_case()), kb, rag_dir), "warning")


def test_stale_golden_warns(kb, rag_dir):
    case = make_case()
    golden = fresh(case, [1.0])
    golden[case.id] = golden[case.id].model_copy(update={"sql_sha256": "0" * 64})
    assert "W01" in codes(validate_dataset(dataset_of(case, golden=golden), kb, rag_dir), "warning")


def test_coverage_below_target_warns(kb, rag_dir):
    issues = validate_dataset(dataset_of(make_case()), kb, rag_dir)
    w02 = [i for i in issues if i.code == "W02"]
    assert w02 and all(i.case_id is None for i in w02)


def test_unreviewed_cases_warn_with_count(kb, rag_dir):
    ds = dataset_of(make_case(), make_case(id="c-002", reviewed=True), make_case(id="c-003"))
    w03 = [i for i in validate_dataset(ds, kb, rag_dir) if i.code == "W03"]
    assert len(w03) == 1 and "2" in w03[0].message


def test_coverage_counts():
    ds = dataset_of(
        make_case(),
        make_case(id="c-002", language="banglish", has_typo=True),
        make_case(id="c-003", category="comparison", reviewed=True),
    )
    cov = coverage(ds)
    assert cov["category"]["direct_sql"] == 2
    assert cov["category"]["comparison"] == 1
    assert cov["language"] == {"en": 2, "banglish": 1}
    assert cov["flags"] == {"has_typo": 1, "reviewed": 1, "total": 3}


def test_partial_case_with_empty_golden_is_error(kb, rag_dir):
    case = make_case(category="investigation", expected={"execution_mode": "investigation", "status": "partial"})
    issues = validate_dataset(dataset_of(case, golden=fresh(case, [])), kb, rag_dir)
    assert "E11" in codes(issues)


def test_knowledge_db_citation_validated(kb, rag_dir):
    ok = rag_case(citations=[{"source": "knowledge_db", "filename": "glossary.json"}])
    bad = rag_case(citations=[{"source": "knowledge_db", "filename": "nope.json"}])
    assert "E05" not in codes(validate_dataset(dataset_of(ok), kb, rag_dir))
    assert "E05" in codes(validate_dataset(dataset_of(bad), kb, rag_dir))


def test_understanding_field_codes(kb, rag_dir):
    bad_mention = make_case(expected={"mentions": [{"type": "organization", "id": 999}]})
    bad_metric = make_case(id="c-002", expected={"metrics": ["no_such_metric"]})
    bad_period = make_case(id="c-003", expected={"periods": [{"start": "2026-10-12", "end": "2026-10-12"}]})
    found = codes(validate_dataset(dataset_of(bad_mention, bad_metric, bad_period), kb, rag_dir))
    assert {"E12", "E13", "E14"} <= found
