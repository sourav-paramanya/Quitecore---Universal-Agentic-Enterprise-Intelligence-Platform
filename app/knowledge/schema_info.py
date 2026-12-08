"""Describe the operational database to the agent from knowledge_db/schema.json."""

from typing import Any

from app.knowledge.structured_kb import KnowledgeBase


def table_catalogue(kb: KnowledgeBase) -> str:
    """One line per table, grouped by domain: '<table> [<domain>, <grain>]: <description>'."""
    lines: list[str] = []
    seen: set[str] = set()
    for domain, tables in kb.schema["domains"].items():
        lines.append(f"## {domain}")
        for name in tables:
            info = kb.schema["tables"].get(name)
            if info is None:
                continue
            seen.add(name)
            lines.append(f"{name} [{info.get('domain', domain)}, {info.get('grain', '?')}]: {info.get('description', '')}")
    rest = sorted(set(kb.schema["tables"]) - seen)
    if rest:
        lines.append("## other")
        for name in rest:
            info = kb.schema["tables"][name]
            lines.append(f"{name} [{info.get('domain', 'other')}, {info.get('grain', '?')}]: {info.get('description', '')}")
    return "\n".join(lines)


def describe_tables(kb: KnowledgeBase, *, tables: list[str] | None = None, domain: str | None = None) -> dict[str, Any]:
    names: list[str] = list(tables or [])
    if domain is not None:
        if domain not in kb.schema["domains"]:
            return {"error": f"unknown domain {domain}"}
        names += [t for t in kb.schema["domains"][domain] if t not in names]
    for name in names:
        if name not in kb.schema["tables"]:
            return {"error": f"unknown table {name}"}
    chosen = {n: kb.schema["tables"][n] for n in names}
    relationships = [
        r for r in kb.schema.get("relationships", [])
        if r["from"].split(".")[0] in chosen or r["to"].split(".")[0] in chosen
    ]
    return {"tables": chosen, "relationships": relationships, "measures": kb.schema.get("measures", {})}
