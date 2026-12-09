"""Data models for evaluation cases, pipeline results and golden values."""

import hashlib
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Language = Literal["bn", "en", "banglish", "mixed"]
Category = Literal[
    "company_knowledge",
    "direct_sql",
    "comparison",
    "investigation",
    "hybrid",
    "unanswerable",
    "ambiguous",
    "out_of_scope",
]
Route = Literal["rag", "sql_analytics", "hybrid", "clarification", "out_of_scope"]
ExecutionMode = Literal["single", "multi", "investigation"]
AnswerStatus = Literal["supported", "partial", "not_found", "ambiguous"]
GoldenStatus = Literal["none", "fresh", "stale", "missing"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EntityRef(_Model):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    id: int | str


class Citation(_Model):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["document", "knowledge_db"] = "document"
    filename: str
    page: int | None = None


class ExpectedPeriod(_Model):
    start: date
    end: date  # exclusive


class Expected(_Model):
    route: Route
    execution_mode: ExecutionMode | None = None
    status: AnswerStatus
    entities: list[EntityRef] = []
    tables: list[str] = []
    reference_sql: str | None = None
    values: list[float] = []
    tolerance_pct: float = 0.5
    tolerance_abs: float = 0.0
    citations: list[Citation] = []
    must_mention: list[str] = []
    must_not_mention: list[str] = []
    mentions: list[EntityRef] = []  # entities literally named in the question or its history (understanding eval)
    periods: list[ExpectedPeriod] = []
    metrics: list[str] = []
    # Phase 5: the code verdict expected among the answer's source comparisons; "none" = no comparison may be declared
    source_agreement: Literal["agree", "differ", "not_comparable", "none"] | None = None
    limitation_mentions: list[str] = []  # phrases that must appear in the answer's limitations


class EvalCase(_Model):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    question: str
    language: Language
    category: Category
    has_typo: bool = False
    as_of: date
    history: list[str] = []
    expected: Expected
    reviewed: bool = False
    notes: str = ""


class PipelineResult(_Model):
    route: Route
    execution_mode: ExecutionMode | None = None
    status: AnswerStatus
    entities: list[EntityRef] = []
    answer_text: str = ""
    numbers: list[float] = []
    citations: list[Citation] = []
    sql: list[str] = []
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float | None = None
    interpreted_query: str = ""
    investigation_started: bool = False  # the investigation tool was actually invoked (not just claimed)
    source_agreements: list[str] = []  # code verdicts of the answer's source comparisons
    limitations: list[str] = []


class GoldenEntry(_Model):
    sql_sha256: str
    values: list[float]
    row_count: int
    materialized_at: datetime


def sql_fingerprint(sql: str) -> str:
    """sha256 of the SQL with whitespace collapsed and a trailing semicolon removed."""
    normalized = " ".join(sql.split()).rstrip(";")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class Dataset(_Model):
    directory: Path
    cases: list[EvalCase]
    golden: dict[str, GoldenEntry]

    def golden_status(self, case: EvalCase) -> GoldenStatus:
        sql = case.expected.reference_sql
        if sql is None:
            return "none"
        entry = self.golden.get(case.id)
        if entry is None:
            return "missing"
        return "fresh" if entry.sql_sha256 == sql_fingerprint(sql) else "stale"

    def expected_numbers(self, case: EvalCase) -> list[float]:
        numbers = list(case.expected.values)
        if self.golden_status(case) == "fresh":
            numbers += self.golden[case.id].values
        return numbers
