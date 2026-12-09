from evals.schema import EvalCase, PipelineResult
from evals.scoring import LatencyBudgets, error_score, numbers_match, score_case

PDF = "Energy and Mineral Resources Division.pdf"


def make_case(**expected) -> EvalCase:
    exp = {
        "route": "sql_analytics",
        "execution_mode": "single",
        "status": "supported",
        "entities": [{"type": "organization", "id": 25}],
        "reference_sql": "SELECT 1",
    }
    exp.update(expected)
    return EvalCase.model_validate(
        {
            "id": "c-001",
            "question": "MPPLC er tel bikri koto?",
            "language": "banglish",
            "category": "direct_sql",
            "as_of": "2026-12-01",
            "expected": exp,
        }
    )


def result_for(case: EvalCase, **overrides) -> PipelineResult:
    e = case.expected
    data = {
        "route": e.route,
        "execution_mode": e.execution_mode,
        "status": e.status,
        "entities": [x.model_dump() for x in e.entities],
        "citations": [x.model_dump() for x in e.citations],
        "answer_text": " ".join(e.must_mention),
    }
    data.update(overrides)
    return PipelineResult.model_validate(data)


def check(score, name):
    return next(c for c in score.checks if c.name == name)


def names(score) -> set[str]:
    return {c.name for c in score.checks}


B = LatencyBudgets()


def test_exact_answer_passes():
    case = make_case()
    s = score_case(case, [1234.5], result_for(case, numbers=[1234.5]), 1.0, B)
    assert s.passed and s.within_budget
    assert s.question == case.question and s.execution_mode == "single"
    assert all(c.passed for c in s.checks)


def test_wrong_route_fails_only_route_check():
    case = make_case()
    s = score_case(case, [], result_for(case, route="rag"), 1.0, B)
    assert not s.passed
    assert [c.name for c in s.checks if not c.passed] == ["route"]


def test_numbers_within_half_percent_pass():
    assert numbers_match(1000.0, 1004.9, 0.5)
    assert not numbers_match(1000.0, 1005.1, 0.5)


def test_expected_zero_requires_zero():
    assert numbers_match(0.0, 0.0, 0.5)
    assert not numbers_match(0.0, 0.01, 0.5)


def test_missing_expected_number_fails():
    case = make_case()
    s = score_case(case, [10.0, 20.0], result_for(case, numbers=[10.0]), 1.0, B)
    assert not check(s, "numbers").passed


def test_extra_entities_allowed_missing_entity_fails():
    case = make_case()
    extra = result_for(case, entities=[{"type": "organization", "id": 25}, {"type": "organization", "id": 1}])
    assert check(score_case(case, [], extra, 1.0, B), "entities").passed
    missing = result_for(case, entities=[{"type": "organization", "id": 1}])
    assert not check(score_case(case, [], missing, 1.0, B), "entities").passed


def test_citation_page_must_match_when_given():
    case = make_case(citations=[{"filename": PDF, "page": 2}])
    wrong_page = result_for(case, citations=[{"filename": PDF, "page": 3}])
    assert not check(score_case(case, [], wrong_page, 1.0, B), "citations").passed
    other_case = result_for(case, citations=[{"filename": PDF.upper(), "page": 2}])
    assert check(score_case(case, [], other_case, 1.0, B), "citations").passed


def test_citation_without_page_matches_any_page():
    case = make_case(citations=[{"filename": PDF}])
    r = result_for(case, citations=[{"filename": PDF, "page": 7}])
    assert check(score_case(case, [], r, 1.0, B), "citations").passed


def test_mention_matches_across_bangla_normalization():
    case = make_case(must_mention=["য়"])  # য় composed
    r = result_for(case, answer_text="... য় ...")  # য + ় decomposed
    assert check(score_case(case, [], r, 1.0, B), "must_mention").passed


def test_must_not_mention_fails_when_present():
    case = make_case(must_not_mention=["pipeline leak"])
    r = result_for(case, answer_text="The drop was caused by a Pipeline Leak.")
    assert not check(score_case(case, [], r, 1.0, B), "must_not_mention").passed


def test_latency_does_not_affect_passed():
    case = make_case()
    s = score_case(case, [], result_for(case), latency_s=99.0, budgets=B)
    assert s.passed and not s.within_budget


def test_budget_follows_execution_mode():
    assert B.for_mode(None) == 6.0
    assert B.for_mode("multi") == 15.0
    assert B.for_mode("investigation") == 90.0


def test_not_applicable_checks_are_omitted():
    case = make_case(execution_mode=None, entities=[])
    s = score_case(case, [], result_for(case), 1.0, B)
    assert names(s) == {"route", "status"}


def test_error_score():
    case = make_case()
    s = error_score(case, "ValueError: boom", 2.0)
    assert not s.passed and not s.within_budget and s.error == "ValueError: boom" and s.checks == []


def test_absolute_tolerance_for_small_percentages():
    assert not numbers_match(1.3, 1.32, 1.0)
    assert numbers_match(1.3, 1.32, 1.0, tolerance_abs=0.1)
    assert not numbers_match(1.3, 1.45, 1.0, tolerance_abs=0.1)


def test_case_tolerance_abs_is_used():
    case = make_case(tolerance_pct=1.0, tolerance_abs=0.1)
    s = score_case(case, [1.3], result_for(case, numbers=[1.32]), 1.0, B)
    assert check(s, "numbers").passed


def test_latency_defaults_phase2():
    assert (LatencyBudgets().single, LatencyBudgets().multi, LatencyBudgets().investigation) == (6.0, 15.0, 90.0)


def test_zwj_is_ignored_in_mentions():
    case = make_case(must_mention=["র‍্যাব"])  # contains U+200D
    r = result_for(case, answer_text="র্যাব")
    assert check(score_case(case, [], r, 1.0, B), "must_mention").passed


def test_investigation_tool_check_requires_actual_invocation():
    case = make_case(execution_mode="investigation", status="partial")
    claimed = result_for(case)  # mode claimed, tool never invoked
    s = score_case(case, [], claimed, 1.0, B)
    assert not check(s, "investigation_tool").passed and check(s, "execution_mode").passed and not s.passed
    real = result_for(case, investigation_started=True)
    assert check(score_case(case, [], real, 1.0, B), "investigation_tool").passed


def test_no_investigation_check_for_other_modes():
    case = make_case()
    assert "investigation_tool" not in names(score_case(case, [], result_for(case), 1.0, B))


# ---- Phase 5 ----

def test_source_agreement_check():
    case = make_case(source_agreement="differ")
    assert check(score_case(case, [], result_for(case, source_agreements=["differ"]), 1.0, B), "source_agreement").passed
    assert not check(score_case(case, [], result_for(case, source_agreements=["agree"]), 1.0, B), "source_agreement").passed
    none_case = make_case(source_agreement="none")
    assert check(score_case(none_case, [], result_for(none_case), 1.0, B), "source_agreement").passed
    assert not check(score_case(none_case, [], result_for(none_case, source_agreements=["differ"]), 1.0, B), "source_agreement").passed
    assert "source_agreement" not in names(score_case(make_case(), [], result_for(make_case()), 1.0, B))


def test_limitation_mentions_checks_limitations_only():
    case = make_case(limitation_mentions=["Sources differ"])
    hit = result_for(case, limitations=["Sources differ: emrd.pdf p.9 gives 55-60 %"])
    assert check(score_case(case, [], hit, 1.0, B), "limitation_mentions").passed
    in_text_only = result_for(case, answer_text="Sources differ here")
    assert not check(score_case(case, [], in_text_only, 1.0, B), "limitation_mentions").passed
