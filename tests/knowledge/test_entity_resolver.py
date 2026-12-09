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


# ---- Phase 3: draft aliases, product groups, ambiguity groups --------------------------------

from app.knowledge.entity_resolver import ambiguity_groups, resolve_product_groups  # noqa: E402


def test_draft_alias_resolves_and_is_flagged(kb):
    top = resolve_entities("শেভরন কত গ্যাস দিয়েছে?", kb)[0]
    assert (top.type, top.id, top.draft) == ("organization", 30, True)


def test_confirmed_alias_is_not_draft(kb):
    top = resolve_entities("bibiyana field", kb)[0]
    assert top.id == 21 and top.draft is False


def test_draft_alias_never_beats_confirmed_name(tmp_path):
    import json
    import shutil

    from app.knowledge.structured_kb import DEFAULT_KB_DIR, load_knowledge_base as load

    d = tmp_path / "kb"
    shutil.copytree(DEFAULT_KB_DIR, d)
    (d / "aliases.json").write_text(json.dumps({"entities": {"organization": [{"id": 24, "aliases": ["Bibiyana"], "status": "draft"}]}}), encoding="utf-8")
    kb2 = load(d)
    cands = resolve_entities("Bibiyana", kb2)
    assert (cands[0].type, cands[0].id) == ("gas_field", 21)
    assert any((c.type, c.id, c.draft) == ("organization", 24, True) for c in cands)


def test_diesel_group(kb):
    groups = resolve_product_groups(entity_hints("diesel er bikri koto", kb), kb)
    assert [(g.name, g.ids) for g in groups] == [("Diesel", [12, 19])]


def test_kerosene_and_furnace_groups(kb):
    names = {g.name for g in resolve_product_groups(entity_hints("kerosene and furnace oil sales", kb), kb)}
    assert names == {"Kerosene", "Furnace Oil"}


def test_meghna_ambiguity_group(kb):
    groups = ambiguity_groups(entity_hints("Meghna er gotokal er production koto?", kb))
    assert len(groups) == 1 and groups[0].span == "meghna"
    assert {(c.type, c.id) for c in groups[0].candidates} >= {("gas_field", 9), ("organization", 25)}


def test_titas_ambiguity_group(kb):
    groups = ambiguity_groups(entity_hints("Titas er supply koto?", kb))
    assert {(c.type, c.id) for g in groups for c in g.candidates} >= {("gas_field", 14), ("organization", 13)}


def test_every_alias_entry_is_draft_and_targets_existing_entity(kb):
    import json

    from app.knowledge.structured_kb import DEFAULT_KB_DIR

    data = json.loads((DEFAULT_KB_DIR / "aliases.json").read_text(encoding="utf-8"))
    for etype, entries in data["entities"].items():
        for entry in entries:
            assert entry["status"] == "draft" and kb.has_entity(etype, entry["id"])


def test_full_name_of_generic_words_still_matches(kb):
    assert ("organization", 12) in ids(entity_hints("গ্যাস ট্রান্সমিশন কোম্পানি লিমিটেড কবে প্রতিষ্ঠিত হয়?", kb))


def test_generic_word_alone_still_ignored_in_bangla(kb):
    assert entity_hints("গ্যাস কত?", kb) == []


def test_short_bangla_words_keep_their_last_letter_and_danda_splits(kb):
    from app.knowledge.entity_resolver import question_words

    assert question_words("সার খাতের সাথে তুলনা করো।", kb) == ["সার", "খাত", "সাথে", "তুলনা", "করো"]
