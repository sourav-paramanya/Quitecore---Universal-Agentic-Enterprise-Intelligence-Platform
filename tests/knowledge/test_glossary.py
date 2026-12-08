from app.knowledge.glossary import lookup_glossary
from app.knowledge.structured_kb import load_knowledge_base

kb = load_knowledge_base()


def test_lookup_by_alias_case_insensitive():
    e = lookup_glossary(kb, "MMCFD")
    assert e is not None and e.id == "mmcfd" and "rate" in e.en


def test_lookup_by_bangla_alias():
    bn_alias = next(a for t in kb.glossary["terms"] if t["id"] == "emrd" for a in t["aliases"] if not a.isascii())
    assert lookup_glossary(kb, bn_alias).id == "emrd"


def test_figure_flag():
    assert lookup_glossary(kb, "gas supply").figure is True


def test_unknown_term():
    assert lookup_glossary(kb, "blockchain") is None
