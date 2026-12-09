import threading
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from app.core.config import Settings
from app.store.exchanges import Exchange, ExchangeStore, price

ZERO = {"fast": {"input_tokens": 0, "output_tokens": 0}, "reasoning": {"input_tokens": 0, "output_tokens": 0}}


def tokens(fi=0, fo=0, ri=0, ro=0):
    return {"fast": {"input_tokens": fi, "output_tokens": fo}, "reasoning": {"input_tokens": ri, "output_tokens": ro}}


def ex(i, conv="c1", at=datetime(2026, 12, 1, 10, tzinfo=timezone.utc), outcome="answered", reply=None, usage=None):
    return Exchange(id=f"ex-{i}", conversation_id=conv, created_at=at, question=f"q{i}", outcome=outcome,
                    status="supported" if outcome == "answered" else None, route="sql_analytics" if outcome == "answered" else None,
                    reply=reply if outcome == "answered" else None, usage_by_tier=usage or tokens(10, 1), llm_calls=2, latency_ms=50)


def test_record_and_read_back_in_order(tmp_path):
    store = ExchangeStore(tmp_path / "sub" / "state.sqlite")
    t0 = datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
    store.record(ex(2, at=t0 + timedelta(seconds=5), reply={"answer": {"answer_text": "দ্বিতীয়"}}))
    store.record(ex(1, at=t0, reply={"answer": {"answer_text": "গতকাল 100 MT"}, "value": Decimal("1.5"), "day": date(2026, 12, 1)}))
    store.record(ex(3, conv="other"))
    got = store.conversation("c1")
    assert [e.id for e in got] == ["ex-1", "ex-2"]
    assert got[0].reply == {"answer": {"answer_text": "গতকাল 100 MT"}, "value": "1.5", "day": "2026-12-01"}
    assert got[0].usage_by_tier == tokens(10, 1) and got[0].created_at == t0 and got[0].status == "supported"


def test_conversation_unknown_is_empty(tmp_path):
    assert ExchangeStore(tmp_path / "s.sqlite").conversation("nope") == []


def test_error_and_cancelled_have_no_reply(tmp_path):
    store = ExchangeStore(tmp_path / "s.sqlite")
    store.record(ex(1, outcome="error"))
    store.record(ex(2, outcome="cancelled", at=datetime(2026, 12, 1, 11, tzinfo=timezone.utc)))
    assert [(e.outcome, e.reply) for e in store.conversation("c1")] == [("error", None), ("cancelled", None)]


def test_usage_sums_by_utc_day_inclusive_and_omits_empty_days(tmp_path):
    store = ExchangeStore(tmp_path / "s.sqlite")
    d1 = datetime(2026, 12, 1, 0, 0, 1, tzinfo=timezone.utc)
    store.record(ex(1, at=d1))
    store.record(ex(2, at=d1.replace(hour=23, minute=59)))
    store.record(ex(3, at=datetime(2026, 12, 3, 12, tzinfo=timezone.utc), outcome="cancelled", usage=tokens(ri=5)))
    store.record(ex(4, at=datetime(2026, 12, 4, 0, 0, 1, tzinfo=timezone.utc)))  # outside the range
    days = store.usage(date(2026, 12, 1), date(2026, 12, 3))
    assert [d.day for d in days] == [date(2026, 12, 1), date(2026, 12, 3)]
    assert (days[0].questions, days[0].answered, days[0].error, days[0].cancelled) == (2, 2, 0, 0)
    assert days[0].tokens == tokens(20, 2)
    assert days[1].cancelled == 1 and days[1].tokens == tokens(ri=5)


def test_concurrent_records_all_land(tmp_path):
    store = ExchangeStore(tmp_path / "s.sqlite")
    barrier, errors = threading.Barrier(2), []

    def work(t):
        barrier.wait()
        for i in range(20):
            try:
                store.record(ex(f"{t}-{i}", conv=f"conv-{t}"))
            except Exception as err:  # pragma: no cover - the assertion reports it
                errors.append(err)

    threads = [threading.Thread(target=work, args=(t,)) for t in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [] and len(store.conversation("conv-0")) == 20 and len(store.conversation("conv-1")) == 20


def test_ping(tmp_path):
    ExchangeStore(tmp_path / "s.sqlite").ping()


def test_price_needs_every_used_tier():
    s = Settings(_env_file=None, fast_price_in_per_1m=1.0, fast_price_out_per_1m=2.0)
    assert price(tokens(1_000_000, 500_000), s) == (2.0, None)
    cost, note = price(tokens(1_000_000, 0, ri=10), s)
    assert cost is None and "REASONING_PRICE_IN_PER_1M" in note and "REASONING_PRICE_OUT_PER_1M" in note
    assert price(ZERO, Settings(_env_file=None)) == (0.0, None)  # nothing used: nothing to price


def test_price_missing_one_price_of_a_used_tier():
    s = Settings(_env_file=None, fast_price_in_per_1m=1.0)
    cost, note = price(tokens(10, 0), s)
    assert cost is None and note == "price not set: FAST_PRICE_OUT_PER_1M"


@pytest.mark.parametrize("bad", ["", "   "])
def test_exchange_requires_ids(bad):
    with pytest.raises(ValueError):
        Exchange(id=bad, conversation_id="c", created_at=datetime.now(timezone.utc), question="q", outcome="error",
                 usage_by_tier=ZERO)
