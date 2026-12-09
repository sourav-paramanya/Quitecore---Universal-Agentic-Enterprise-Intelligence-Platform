from app.knowledge.structured_kb import load_knowledge_base


def test_loads_36_tables():
    kb = load_knowledge_base()
    assert len(kb.table_names()) == 36
    assert "oil_sale" in kb.table_names()


def test_entity_types_are_list_valued_keys_only():
    kb = load_knowledge_base()
    assert {"organization", "gas_field", "depot", "sector", "gas_cat"} <= kb.entity_types()
    assert "product_groups" not in kb.entity_types()  # dict, not a list of entities


def test_has_entity_int_str_and_depot_ids():
    kb = load_knowledge_base()
    assert kb.has_entity("organization", 1)  # Petrobangla
    assert kb.has_entity("gas_cat", "NOC")
    assert kb.has_entity("depot", 22)  # listed in depot 1's "ids"
    assert not kb.has_entity("organization", 99999)
    assert not kb.has_entity("no_such_type", 1)


def test_aliases_merged_additively():
    kb = load_knowledge_base()
    chevron = next(o for o in kb.entities["organization"] if o["id"] == 30)
    assert "শেভরন" in chevron["aliases"] and chevron["name"] == "CHEVRON"
    assert ("organization", 30, "শেভরন") in kb.draft_aliases


def test_name_bn_only_filled_when_missing():
    kb = load_knowledge_base()
    chevron = next(o for o in kb.entities["organization"] if o["id"] == 30)
    padma = next(o for o in kb.entities["organization"] if o["id"] == 23)
    assert chevron["name_bn"] == "শেভরন" and padma["name_bn"] == "পদ্মা অয়েল পিএলসি"


def _copy_kb(tmp_path):
    import shutil

    from app.knowledge.structured_kb import DEFAULT_KB_DIR

    d = tmp_path / "kb"
    shutil.copytree(DEFAULT_KB_DIR, d)
    return d


def test_unknown_alias_target_raises(tmp_path):
    import json

    import pytest

    d = _copy_kb(tmp_path)
    (d / "aliases.json").write_text(json.dumps({"entities": {"organization": [{"id": 999, "aliases": ["x"], "status": "draft"}]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="organization 999"):
        load_knowledge_base(d)


def test_metrics_and_time_expressions_loaded():
    kb = load_knowledge_base()
    assert kb.metrics[0]["id"] == "oil_sales"
    assert "gotokal" in kb.time_expressions["relative"]["yesterday"]


def test_missing_files_are_optional(tmp_path):
    d = _copy_kb(tmp_path)
    for f in ("aliases.json", "metrics.json", "time_expressions.json"):
        (d / f).unlink()
    kb = load_knowledge_base(d)
    assert kb.metrics == [] and kb.time_expressions == {} and kb.draft_aliases == set()
