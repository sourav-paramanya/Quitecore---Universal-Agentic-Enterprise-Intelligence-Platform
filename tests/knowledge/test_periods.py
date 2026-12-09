from datetime import date

import pytest

from app.knowledge.periods import resolve_periods
from app.knowledge.structured_kb import load_knowledge_base

AS_OF = date(2026, 10, 12)


@pytest.fixture(scope="module")
def kb():
    return load_knowledge_base()


def spans(text, kb, as_of=AS_OF):
    return [(p.start, p.end) for p in resolve_periods(text, kb, as_of)]


def test_yesterday_all_languages(kb):
    for q in ["Sales yesterday?", "Padma oil er gotokal er bikri", "গতকাল বিক্রি কত?"]:
        assert spans(q, kb) == [(date(2026, 10, 11), date(2026, 10, 12))], q


def test_last_month_all_languages(kb):
    for q in ["What about last month?", "ager maser total bikri", "গত মাসে কত ছিল?"]:
        assert spans(q, kb) == [(date(2026, 9, 1), date(2026, 10, 1))], q


def test_last_six_months(kb):
    for q in ["over the last 6 months", "gato 6 mash er tulona", "গত ছয় মাসে মাসভিত্তিক", "last six months"]:
        assert spans(q, kb) == [(date(2026, 4, 1), date(2026, 10, 1))], q


def test_fiscal_years(kb):
    assert spans("this fiscal year", kb) == [(date(2026, 7, 1), date(2027, 7, 1))]
    assert spans("ager orthobochorer tulonay", kb) == [(date(2025, 7, 1), date(2026, 7, 1))]
    assert spans("in FY 2025-26", kb) == [(date(2025, 7, 1), date(2026, 7, 1))]
    p = resolve_periods("in FY 2025-26", kb, AS_OF)[0]
    assert (p.kind, p.label) == ("fiscal_year", "FY 2025-26")


def test_bangla_dates_and_fiscal_year(kb):
    assert spans("১১ অক্টোবর ২০২৬ তারিখে", kb) == [(date(2026, 10, 11), date(2026, 10, 12))]
    assert spans("২০২৫-২৬ অর্থবছরে পদ্মা অয়েলের বিক্রি", kb) == [(date(2025, 7, 1), date(2026, 7, 1))]
    assert spans("৩০ সেপ্টেম্বর ২০২৬ তারিখে মজুদ", kb) == [(date(2026, 9, 30), date(2026, 10, 1))]


def test_explicit_dates(kb):
    assert spans("on 2026-10-11", kb) == [(date(2026, 10, 11), date(2026, 10, 12))]
    assert spans("on 11/10/2026", kb) == [(date(2026, 10, 11), date(2026, 10, 12))]
    assert spans("in September 2026", kb) == [(date(2026, 9, 1), date(2026, 10, 1))]
    assert spans("সেপ্টেম্বর ২০২৬-এ", kb) == [(date(2026, 9, 1), date(2026, 10, 1))]


def test_month_without_year_is_most_recent_past(kb):
    assert spans("What about September?", kb) == [(date(2026, 9, 1), date(2026, 10, 1))]
    assert spans("What about September?", kb, as_of=date(2026, 3, 5)) == [(date(2025, 9, 1), date(2025, 10, 1))]
    assert spans("this October", kb) == [(date(2026, 10, 1), date(2026, 11, 1))]


def test_last_year_is_ambiguous_two_candidates(kb):
    ps = resolve_periods("গত বছরের উৎপাদন কত?", kb, AS_OF)
    assert [(p.start, p.end, p.ambiguous) for p in ps] == [
        (date(2025, 1, 1), date(2026, 1, 1), True), (date(2025, 7, 1), date(2026, 7, 1), True)]


def test_now_is_latest(kb):
    p = resolve_periods("meghna petroleum er octane er stock ekhon koto ache?", kb, AS_OF)
    assert [(x.kind, x.start, x.end) for x in p] == [("latest", AS_OF, date(2026, 10, 13))]


def test_current_month_is_not_now(kb):
    assert [p.kind for p in resolve_periods("current month sales", kb, AS_OF)] == ["month"]


def test_two_periods_in_one_question(kb):
    assert spans("Compare August vs September 2026", kb) == [
        (date(2026, 8, 1), date(2026, 9, 1)), (date(2026, 9, 1), date(2026, 10, 1))]


def test_no_period(kb):
    assert resolve_periods("Padma oil sales", kb, AS_OF) == []
    assert resolve_periods("May I ask about Titas?", kb, AS_OF) == []


# ---- final-review fixes ----

def test_invalid_dates_are_skipped_not_crashing(kb):
    for q in ["31/02/2026 er bikri", "৩০ ফেব্রুয়ারি ২০২৬ তারিখে", "on 2026-13-45", "in 2026-00"]:
        assert resolve_periods(q, kb, AS_OF) == [], q


def test_month_names_are_not_prefixes(kb):
    assert spans("মেঘনা পেট্রোলিয়ামের গত মাসের বিক্রি কত মেট্রিক টন?", kb) == [(date(2026, 9, 1), date(2026, 10, 1))]
    assert resolve_periods("the marching band, septic tank, junior staff জুনিয়র", kb, AS_OF) == []
    assert spans("সেপ্টেম্বরে কত ছিল?", kb) == [(date(2026, 9, 1), date(2026, 10, 1))]


def test_bangla_relative_phrases_are_not_prefixes(kb):
    assert resolve_periods("আজীবন সদস্য, এখনো জানি না", kb, AS_OF) == []


def test_fiscal_word_needs_word_boundary(kb):
    assert spans("please verify 2026-10", kb) == [(date(2026, 10, 1), date(2026, 11, 1))]
