"""Read-only access to the structured knowledge DB (`knowledge_db/*.json`)."""

import json
import unicodedata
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
        metrics: list[dict[str, Any]] | None = None,
        time_expressions: dict[str, Any] | None = None,
        draft_aliases: set[tuple[str, int | str, str]] | None = None,
        units: dict[str, Any] | None = None,
    ) -> None:
        self.schema = schema
        self.entities = entities
        self.glossary = glossary
        self.reports = reports
        self.banglish = banglish or {"terms": {}, "generic_terms": [], "name_suffixes": []}
        self.metrics = metrics or []
        self.time_expressions = time_expressions or {}
        self.draft_aliases = draft_aliases or set()
        self.units = units or {}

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


def _read_optional(path: Path) -> dict[str, Any] | None:
    return _read_json(path) if path.exists() else None


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).casefold().strip()


def _merge_aliases(entities: dict[str, Any], aliases: dict[str, Any]) -> set[tuple[str, int | str, str]]:
    """Add draft aliases / missing Bangla names to entities. Never changes ids, names or existing aliases."""
    added: set[tuple[str, int | str, str]] = set()
    for etype, entries in aliases.get("entities", {}).items():
        items = entities.get(etype)
        for entry in entries:
            target = next((i for i in items or [] if i.get("id") == entry["id"]), None)
            if target is None:
                raise ValueError(f"aliases.json: unknown entity {etype} {entry['id']}")
            existing = {_norm(a) for a in target.get("aliases", [])} | {
                _norm(str(target.get(k))) for k in ("name", "name_bn") if target.get(k)}
            if entry.get("name_bn") and not target.get("name_bn"):
                target["name_bn"] = entry["name_bn"]
            for alias in entry.get("aliases", []):
                if _norm(alias) not in existing:
                    target.setdefault("aliases", []).append(alias)
                    existing.add(_norm(alias))
                    added.add((etype, entry["id"], alias))
                elif _norm(alias) == _norm(target.get("name_bn") or "") and entry.get("name_bn") == target.get("name_bn"):
                    added.add((etype, entry["id"], alias))  # draft Bangla name we just filled in
    return added


def load_knowledge_base(directory: Path = DEFAULT_KB_DIR) -> KnowledgeBase:
    entities = _read_json(directory / "entities.json")
    aliases = _read_optional(directory / "aliases.json")
    draft = _merge_aliases(entities, aliases) if aliases else set()
    metrics_doc = _read_optional(directory / "metrics.json")
    return KnowledgeBase(
        schema=_read_json(directory / "schema.json"),
        entities=entities,
        glossary=_read_json(directory / "glossary.json"),
        reports=_read_json(directory / "reports.json"),
        banglish=_read_optional(directory / "banglish.json"),
        metrics=(metrics_doc or {}).get("metrics", []),
        time_expressions=_read_optional(directory / "time_expressions.json") or {},
        draft_aliases=draft,
        units=_read_optional(directory / "units.json") or {},
    )
