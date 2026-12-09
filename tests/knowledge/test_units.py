from app.knowledge.structured_kb import load_knowledge_base
from app.knowledge.units import canonical_unit

KB = load_knowledge_base()


def test_unit_aliases():
    assert canonical_unit("MMscfd", KB) == "MMCFD"
    assert canonical_unit(" টন ", KB) == "MT"
    assert canonical_unit("Percent", KB) == "%"
    assert canonical_unit("MMCFD", KB) == "MMCFD"  # the canonical name itself
    assert canonical_unit("furlongs", KB) is None
