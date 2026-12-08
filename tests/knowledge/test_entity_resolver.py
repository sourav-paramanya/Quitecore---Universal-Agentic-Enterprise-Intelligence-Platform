import pytest

from app.knowledge.entity_resolver import entity_hints, resolve_entities
from app.knowledge.structured_kb import load_knowledge_base


@pytest.fixture(scope="module")
def kb():
    return load_knowledge_base()


def ids(cands):
    return [(c.type, c.id) for c in cands]


def test_banglish_map_loaded(kb):
    assert kb.banglish["terms"]["podma"] == "padma"


def test_banglish_misspelling_resolves(kb):
    assert ids(resolve_entities("podma oil er bikri koto", kb))[0] == ("organization", 23)


def test_bangla_name_resolves(kb):
    assert ("organization", 23) in ids(resolve_entities("গতকাল পদ্মা অয়েলের বিক্রি কত?", kb)[:3])


def test_typo_gas_field(kb):
    assert ids(resolve_entities("bibiana field er gas utpadon", kb))[0] == ("gas_field", 21)


def test_short_name(kb):
    assert ("organization", 12) in ids(entity_hints("GTCL inflow yesterday", kb))


def test_ambiguous_meghna_returns_both(kb):
    hints = ids(entity_hints("Meghna er gotokal er production koto?", kb))
    assert ("gas_field", 9) in hints and ("organization", 25) in hints


def test_no_entity_in_generic_question(kb):
    assert entity_hints("What were the sales?", kb) == []


def test_generic_word_alone_is_not_an_entity(kb):
    assert ("oil_product", 21) not in ids(entity_hints("total oil sales last month", kb))


def test_single_word_of_long_name_is_a_hint(kb):
    hints = ids(entity_hints("tittas gas er supply koto?", kb))
    assert ("gas_field", 14) in hints and ("organization", 13) in hints


def test_bangla_possessive_suffix_is_stripped(kb):
    hints = ids(entity_hints("তিতাসের সরবরাহ কত?", kb))
    assert ("gas_field", 14) in hints
