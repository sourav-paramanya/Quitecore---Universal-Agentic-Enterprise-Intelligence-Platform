"""Read-only access to the structured knowledge DB (`knowledge_db/*.json`)."""

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KB_DIR = REPO_ROOT / "knowledge_db"


class KnowledgeBase:
    def __init__(
        self,
        schema: dict[str, Any],
        entities: dict[str, Any],
        glossary: dict[str, Any],
        reports: dict[str, Any],
        banglish: dict[str, Any] | None = None,
    ) -> None:
        self.schema = schema
        self.entities = entities
        self.glossary = glossary
        self.reports = reports
        self.banglish = banglish or {"terms": {}, "generic_terms": [], "name_suffixes": []}

    def table_names(self) -> frozenset[str]:
        return frozenset(self.schema["tables"])

    def entity_types(self) -> frozenset[str]:
        return frozenset(k for k, v in self.entities.items() if isinstance(v, list))

    def has_entity(self, type: str, id: int | str) -> bool:
        items = self.entities.get(type)
        if not isinstance(items, list):
            return False
        return any(item.get("id") == id or id in item.get("ids", []) for item in items)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_knowledge_base(directory: Path = DEFAULT_KB_DIR) -> KnowledgeBase:
    return KnowledgeBase(
        schema=_read_json(directory / "schema.json"),
        entities=_read_json(directory / "entities.json"),
        glossary=_read_json(directory / "glossary.json"),
        reports=_read_json(directory / "reports.json"),
        banglish=_read_json(directory / "banglish.json") if (directory / "banglish.json").exists() else None,
    )
