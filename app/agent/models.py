"""Data models shared by the agent: evidence, the final answer with its UI specification, budgets."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Route = Literal["rag", "sql_analytics", "hybrid", "clarification", "out_of_scope"]
ExecutionMode = Literal["single", "multi", "investigation"]
AnswerStatus = Literal["supported", "partial", "not_found", "ambiguous"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Evidence(_Model):
    source_type: Literal["sql", "calculation", "document", "knowledge_db", "entity"]
    source_id: str
    description: str
    content: Any
    execution_status: Literal["success", "error", "empty"]
    citation: dict | None = None


class MetricCard(_Model):
    type: Literal["metric_card"]
    label: str
    value: float
    unit: str = ""
    evidence_ref: str
    period: str | None = None


class Table(_Model):
    type: Literal["table"]
    columns: list[str]
    rows: list[list[str | float | None]]
    evidence_ref: str


class Chart(_Model):
    type: Literal["chart"]
    chart: Literal["bar", "line"]
    x: str
    y: list[str]
    evidence_ref: str
    title: str = ""


class TextBlock(_Model):
    type: Literal["text"]
    markdown: str


class CitationItem(_Model):
    source: Literal["document", "knowledge_db"]
    filename: str
    page: int | None = None
    chunk_id: str | None = None


class Citations(_Model):
    type: Literal["citations"]
    items: list[CitationItem]


UIBlock = Annotated[MetricCard | Table | Chart | TextBlock | Citations, Field(discriminator="type")]


class EntityRef(_Model):
    type: str
    id: int | str


class SourceComparison(_Model):
    """A document figure set against a data figure for the same measure; the verdict is always set by code."""

    claim: str
    document_ref: str
    document_quote: str
    document_values: list[float]
    document_unit: str
    document_period: str | None = None
    data_ref: str
    data_value: float
    data_unit: str
    data_period: str
    verdict: Literal["agree", "differ", "not_comparable"] | None = None


class FinalAnswer(_Model):
    route: Route
    execution_mode: ExecutionMode | None
    status: AnswerStatus
    language: Literal["bn", "en"]
    entities: list[EntityRef] = []
    answer_text: str
    blocks: list[UIBlock] = []
    evidence_refs: list[str] = []
    limitations: list[str] = []
    interpreted_query: str = ""  # the question as understood (English, resolved entities/metric/period)
    source_comparisons: list[SourceComparison] = []


class CalculationEntry(_Model):
    """One line of the code-built calculation log (never produced by the LLM)."""

    evidence_ref: str
    operation: str
    inputs: list[str]
    formula: str
    result: Any


class Budget(_Model):
    max_turns: int
    max_sql: int
    deadline: float  # time.monotonic() value
    max_input_tokens: int
    turns: int = 0
    sql_calls: int = 0
    input_tokens: int = 0

    def exhausted(self, now: float) -> str | None:
        """Why the agent loop must stop, or None. SQL exhaustion only blocks run_sql (see sql_exhausted)."""
        if self.turns >= self.max_turns:
            return f"turn limit of {self.max_turns} reached"
        if now >= self.deadline:
            return "time limit reached"
        if self.input_tokens >= self.max_input_tokens:
            return f"token limit of {self.max_input_tokens} reached"
        return None

    def sql_exhausted(self) -> bool:
        return self.sql_calls >= self.max_sql
