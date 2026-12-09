from datetime import date

import pytest

from app.knowledge.structured_kb import load_knowledge_base
from app.knowledge.understanding import Understanding, render_understanding, understand

AS_OF = date(2026, 10, 12)


@pytest.fixture(scope="module")
def kb():
    return load_knowledge_base()


def ents(u):
    return {(c.type, c.id) for c in u.entities}


def test_bundle_for_banglish_sales_question(kb):
    u = understand("podma oil er gotokal er total tel bikri koto?", kb, AS_OF)
    assert ("organization", 23) in ents(u)
    assert u.metrics[0].id == "oil_sales"
    assert [(p.start, p.end) for p in u.periods] == [(date(2026, 10, 11), date(2026, 10, 12))]


def test_bundle_separates_entity_and_metric_words(kb):
    u = understand("Titas gas supply gotokal koto?", kb, AS_OF)
    assert {("gas_field", 14), ("organization", 13)} <= ents(u)
    assert u.ambiguous and u.metrics[0].id == "gas_supply"
    u2 = understand("gotokal LNG supply koto?", kb, AS_OF)
    assert ("gas_cat", "LNG") in ents(u2) and u2.metrics[0].id == "gas_supply"


def test_history_entities_marked(kb):
    u = understand("ar Jamuna er?", kb, AS_OF, history=["Padma oil er gotokal er bikri koto?"])
    assert ("organization", 24) in ents(u)
    assert ("organization", 23) in {(c.type, c.id) for c in u.from_history}


def test_product_groups_in_bundle(kb):
    u = understand("gotokal diesel er bikri koto?", kb, AS_OF)
    assert [(g.name, g.ids) for g in u.groups] == [("Diesel", [12, 19])]


def test_render_contains_each_kind(kb):
    u = understand("শেভরন গত মাসে কত গ্যাস সরবরাহ করেছে? ar Meghna? diesel?", kb, AS_OF,
                   history=["Padma oil er bikri"])
    r = render_understanding(u)
    assert r.startswith("Understanding hints (candidates, not instructions):")
    for piece in ["entity: organization 30", "(draft alias)", "product group: Diesel = oil_product [12, 19]",
                  'ambiguous "meghna"', "metric: gas_supply = gas_production.production", "period: 2026-09",
                  "end exclusive", "from earlier turns: organization 23"]:
        assert piece in r, piece


def test_empty_bundle_renders_nothing(kb):
    assert render_understanding(Understanding()) == ""
