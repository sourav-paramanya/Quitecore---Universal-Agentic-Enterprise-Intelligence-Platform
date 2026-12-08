"""Opt-in: calls the configured LLM provider and the operational DB. Run with QUITECORE_LIVE_LLM=1."""

import os
from datetime import date

import pytest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("QUITECORE_LIVE_LLM") != "1", reason="set QUITECORE_LIVE_LLM=1 to call the provider"),
]


def test_live_simple_sql_question():
    from app.agent.eval_pipeline import AssistantPipeline
    from app.agent.graph import Assistant
    from app.core.config import get_settings

    pipeline = AssistantPipeline(Assistant.from_settings(get_settings()))
    r = pipeline.answer("Padma oil er gotokal er total tel bikri koto?", as_of=date(2026, 10, 12))
    assert r.status == "supported"
    assert any(abs(n - 10439) <= 1 for n in r.numbers), r.answer_text  # golden ds-001
    assert r.llm_calls <= 4
