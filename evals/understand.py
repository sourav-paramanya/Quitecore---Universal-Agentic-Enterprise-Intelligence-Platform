"""Offline understanding eval: run the deterministic understanding bundle on every question (no LLM)."""

from pydantic import BaseModel

from app.knowledge.structured_kb import KnowledgeBase
from app.knowledge.understanding import understand
from evals.schema import Dataset


class GroupScore(BaseModel):
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0


class CaseUnderstanding(BaseModel):
    case_id: str
    language: str
    has_typo: bool
    missed: list[str] = []
    extra: list[str] = []
    periods_ok: bool | None = None
    metrics_ok: bool | None = None
    resolved_periods: list[str] = []
    resolved_metrics: list[str] = []


class UnderstandingReport(BaseModel):
    cases: list[CaseUnderstanding]
    entity_tp: int
    entity_fp: int
    entity_fn: int
    by_language: dict[str, GroupScore]
    by_typo: dict[str, GroupScore]
    period_cases: int
    period_ok: int
    metric_cases: int
    metric_ok: int

    @property
    def entity_recall(self) -> float:
        return self.entity_tp / (self.entity_tp + self.entity_fn) if self.entity_tp + self.entity_fn else 1.0

    @property
    def entity_precision(self) -> float:
        return self.entity_tp / (self.entity_tp + self.entity_fp) if self.entity_tp + self.entity_fp else 1.0


def _key(t: str, i) -> str:
    return f"{t}:{i}"


def evaluate_understanding(ds: Dataset, kb: KnowledgeBase) -> UnderstandingReport:
    cases: list[CaseUnderstanding] = []
    tp = fp = fn = 0
    by_lang: dict[str, GroupScore] = {}
    by_typo: dict[str, GroupScore] = {}
    pc = pok = mc = mok = 0
    for case in ds.cases:
        u = understand(case.question, kb, case.as_of, history=list(case.history))
        predicted = {_key(c.type, c.id) for c in [*u.entities, *u.from_history]}
        predicted |= {_key("oil_product", i) for g in u.groups for i in g.ids}
        cu = CaseUnderstanding(case_id=case.id, language=case.language, has_typo=case.has_typo,
                               resolved_periods=[f"{p.start}..{p.end}" for p in u.periods],
                               resolved_metrics=[m.id for m in u.metrics])
        e = case.expected
        if e.mentions:
            expected = {_key(m.type, m.id) for m in e.mentions}
            ctp, cfp, cfn = len(expected & predicted), len(predicted - expected), len(expected - predicted)
            tp, fp, fn = tp + ctp, fp + cfp, fn + cfn
            for bucket, key in ((by_lang, case.language), (by_typo, "typo" if case.has_typo else "no_typo")):
                g = bucket.setdefault(key, GroupScore())
                g.tp, g.fp, g.fn = g.tp + ctp, g.fp + cfp, g.fn + cfn
            cu.missed, cu.extra = sorted(expected - predicted), sorted(predicted - expected)
        if e.periods:
            pc += 1
            resolved = {(p.start, p.end) for p in u.periods}
            cu.periods_ok = resolved == {(p.start, p.end) for p in e.periods}  # missing or extra periods both fail
            pok += cu.periods_ok
        if e.metrics:
            mc += 1
            cu.metrics_ok = set(e.metrics) <= {m.id for m in u.metrics}
            mok += cu.metrics_ok
        cases.append(cu)
    return UnderstandingReport(cases=cases, entity_tp=tp, entity_fp=fp, entity_fn=fn, by_language=by_lang,
                               by_typo=by_typo, period_cases=pc, period_ok=pok, metric_cases=mc, metric_ok=mok)


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({a / b:.1%})" if b else "n/a"


def render_understanding_report(r: UnderstandingReport) -> str:
    lines = [
        "# Understanding eval (offline, no LLM)", "",
        f"- Entity recall: **{r.entity_recall:.1%}**, precision {r.entity_precision:.1%} "
        f"(tp {r.entity_tp}, fp {r.entity_fp}, fn {r.entity_fn})",
        f"- Periods correct: **{_pct(r.period_ok, r.period_cases)}**",
        f"- Metrics found: **{_pct(r.metric_ok, r.metric_cases)}**", "",
        "| Group | Recall | Precision |", "|---|---|---|",
    ]
    for name, g in [*sorted(r.by_language.items()), *sorted(r.by_typo.items())]:
        lines.append(f"| {name} | {g.recall:.1%} | {g.precision:.1%} |")
    lines += ["", "## Misses", "", "| Case | Missed entities | Extra entities | Periods | Metrics |", "|---|---|---|---|---|"]
    for c in r.cases:
        if c.missed or c.periods_ok is False or c.metrics_ok is False:
            lines.append(f"| {c.case_id} | {', '.join(c.missed)} | {', '.join(c.extra)} | "
                         f"{'' if c.periods_ok is not False else 'got ' + ', '.join(c.resolved_periods)} | "
                         f"{'' if c.metrics_ok is not False else 'got ' + ', '.join(c.resolved_metrics)} |")
    return "\n".join(lines) + "\n"
