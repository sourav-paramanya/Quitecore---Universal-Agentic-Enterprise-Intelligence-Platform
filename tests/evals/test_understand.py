from pathlib import Path

from app.knowledge.structured_kb import load_knowledge_base
from evals.schema import Dataset, EvalCase
from evals.understand import evaluate_understanding, render_understanding_report

KB = load_knowledge_base()


def case(cid, q, lang="banglish", typo=False, **expected):
    base = {"route": "sql_analytics", "execution_mode": "single", "status": "supported"}
    base.update(expected)
    return EvalCase.model_validate({"id": cid, "question": q, "language": lang, "category": "direct_sql",
                                    "has_typo": typo, "as_of": "2026-10-12", "expected": base})


DS = Dataset(directory=Path("."), golden={}, cases=[
    case("a", "Padma oil er gotokal er bikri koto?", mentions=[{"type": "organization", "id": 23}],
         periods=[{"start": "2026-10-11", "end": "2026-10-12"}], metrics=["oil_sales"]),
    case("b", "jomuna oil er ager maser bikri", typo=True, mentions=[{"type": "organization", "id": 24}, {"type": "organization", "id": 99}],
         periods=[{"start": "2026-08-01", "end": "2026-09-01"}]),
    case("c", "What were the sales?", lang="en"),
])


def test_recall_precision_math():
    r = evaluate_understanding(DS, KB)
    # a: 23 found; b: 24 found, 99 missed → tp 2, fn 1
    assert r.entity_tp == 2 and r.entity_fn == 1
    assert round(r.entity_recall, 3) == round(2 / 3, 3)
    assert r.by_typo["typo"].recall == 0.5 and r.by_typo["no_typo"].recall == 1.0


def test_period_and_metric_scoring():
    r = evaluate_understanding(DS, KB)
    assert r.period_cases == 2 and r.period_ok == 1  # b's expected August is wrong on purpose
    assert r.metric_cases == 1 and r.metric_ok == 1


def test_report_lists_misses():
    md = render_understanding_report(evaluate_understanding(DS, KB))
    assert "Entity recall" in md and "organization:99" in md and "| b |" in md


def test_extra_periods_count_as_wrong():
    from evals.schema import Dataset as D

    ds = D(directory=Path("."), golden={}, cases=[case("x", "মেঘনা গত মাসে কত মেট্রিক টন?", lang="bn",
                                                       periods=[{"start": "2026-09-01", "end": "2026-10-01"}])])
    r = evaluate_understanding(ds, KB)
    assert r.period_ok == 1  # after the month-prefix fix there is no stray 2026-05 period
