"""Data models shared by the agent: evidence, the final answer with its UI specification, budgets."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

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


ChartKind = Literal["bar", "line", "area", "stacked_bar", "stacked_area", "pie", "donut", "scatter", "histogram", "box",
                    "heatmap", "funnel", "bullet"]
CARTESIAN = {"bar", "line", "area", "stacked_bar", "stacked_area"}


class Chart(_Model):
    """A chart of one result table; `x` and `y` name its columns. What they mean depends on `chart` (see BlockSpec)."""

    type: Literal["chart"]
    chart: ChartKind
    x: str = ""
    y: list[str]
    group: str = ""  # a long table's category column: one series per distinct value (bar/line/area kinds, one y)
    horizontal: bool = False  # bars drawn sideways (bar, stacked_bar): long category names stay readable
    evidence_ref: str
    title: str = ""

    @model_validator(mode="after")
    def _columns_fit_the_kind(self) -> "Chart":
        n, k = len(self.y), self.chart
        if self.group and (k not in CARTESIAN or n != 1):
            raise ValueError("group is only for bar, line, area, stacked_bar and stacked_area charts with one value column in y")
        if self.horizontal and k not in {"bar", "stacked_bar"}:
            raise ValueError("horizontal is only for bar and stacked_bar charts")
        if k in CARTESIAN | {"scatter"} and (not self.x or n < 1):
            raise ValueError(f"a {k} chart needs an x column and at least one y column")
        if k in {"pie", "donut", "funnel", "histogram"} and n != 1:
            raise ValueError(f"a {k} chart takes one value column in y")
        if k in {"heatmap", "bullet"} and n != 2:
            raise ValueError(f"a {k} chart takes two columns in y ({'row label, value' if k == 'heatmap' else 'actual, target'})")
        if k in {"pie", "donut", "funnel", "bullet", "heatmap"} and not self.x:
            raise ValueError(f"a {k} chart needs an x column")
        if k == "box" and (n < 1 or (self.x and n != 1)):
            raise ValueError("a box plot takes one value column in y when x groups it, else one or more value columns")
        return self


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
