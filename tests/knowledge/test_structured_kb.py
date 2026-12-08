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
