"""The answer language follows the question: English words that the Banglish list also holds are not Banglish."""

import pytest

from app.agent.graph import _answer_language
from app.knowledge.structured_kb import load_knowledge_base

KB = load_knowledge_base()


@pytest.mark.parametrize("question", [
    "i want to know the production of Sylhet gas field production in last month",  # demo-user4, answered in Bangla
    "all gas field list in SGFL",
    "Give me the well wise production for the BAPEX gas production",
    "what is the petrol stock and gas supply",
])
def test_english_question_with_shared_words_is_english(question):
    assert _answer_language(question, KB) == "en"


@pytest.mark.parametrize("question", [
    "Padma oil er gotokal bikri koto",
    "gas sorboraho koto",
    "titas er gas supply koto",  # "koto" is Banglish even beside English words
    "গতকাল গ্যাস সরবরাহ কত",
])
def test_bangla_and_banglish_questions_are_bangla(question):
    assert _answer_language(question, KB) == "bn"
