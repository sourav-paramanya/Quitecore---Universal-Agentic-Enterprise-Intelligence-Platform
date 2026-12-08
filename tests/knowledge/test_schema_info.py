import pytest

from app.knowledge.schema_info import describe_tables, table_catalogue
from app.knowledge.structured_kb import load_knowledge_base


@pytest.fixture(scope="module")
def kb():
    return load_knowledge_base()


def test_catalogue_lists_every_table(kb):
    cat = table_catalogue(kb)
    for t in kb.table_names():
        assert t in cat
    assert "gas_production [gas, daily]" in cat


def test_describe_table_has_measure_and_dq_rules(kb):
    d = describe_tables(kb, tables=["gas_production"])
    t = d["tables"]["gas_production"]
    assert t["columns"]["production"]["measure"] == {"gas": "rate", "condensate": "quantity"}
    assert any("DQ03" in r for r in t["dq_rules"])
    assert "rate" in d["measures"]
    assert any(r["from"].startswith("gas_production.") for r in d["relationships"])


def test_describe_domain(kb):
    assert "coal_daily_production" in describe_tables(kb, domain="coal")["tables"]


def test_unknown_table(kb):
    assert describe_tables(kb, tables=["nope"]) == {"error": "unknown table nope"}
