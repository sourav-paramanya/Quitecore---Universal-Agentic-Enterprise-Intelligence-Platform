import pytest

from app.knowledge.metrics import find_metrics
from app.knowledge.structured_kb import load_knowledge_base


@pytest.fixture(scope="module")
def kb():
    return load_knowledge_base()


def top(text, kb):
    found = find_metrics(text, kb)
    return found[0].id if found else None


def test_every_metric_column_and_filter_exists_in_schema(kb):
    for m in kb.metrics:
        cols = kb.schema["tables"][m["table"]]["columns"]
        assert m["column"] in cols, m["id"]
        for f in m["filters"]:
            assert f.split()[0] in cols, (m["id"], f)
        for d in m["dimensions"]:
            assert d in cols, (m["id"], d)
        assert m["measure"] in ("rate", "quantity", "level") and m["status"] == "draft"


def test_sales_synonyms(kb):
    for q in ["padma oil er bikri koto", "পদ্মা অয়েলের বিক্রি কত?", "Padma Oil sales yesterday"]:
        assert top(q, kb) == "oil_sales", q


def test_gas_supply_word_is_one_metric(kb):
    for q in ["gotokal gas supply koto chilo?", "What was the national gas production yesterday?", "গতকাল গ্যাস সরবরাহ কত?"]:
        assert top(q, kb) == "gas_supply", q


def test_distribution_needs_its_own_word(kb):
    assert top("gotokal power khat e bitoron koto?", kb) == "gas_distribution_daily"
    assert top("supply koto?", kb) == "gas_supply"


def test_stock_level(kb):
    assert top("meghna petroleum er octane er mojud koto?", kb) == "oil_closing_stock"


def test_coal_beats_generic_production(kb):
    assert top("gotokal koyla utpadon koto?", kb) == "coal_production"


def test_no_metric_in_definition_question(kb):
    assert find_metrics("What does MMCFD mean?", kb) == []


def test_candidate_carries_definition(kb):
    c = find_metrics("gas supply", kb)[0]
    assert (c.table, c.column, c.measure, c.unit, c.filters, c.draft) == (
        "gas_production", "production", "rate", "MMCFD", ["production_type = 'gas'"], True)
