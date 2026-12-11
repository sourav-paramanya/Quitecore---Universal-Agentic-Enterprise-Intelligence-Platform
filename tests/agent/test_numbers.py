from app.agent.models import Evidence, FinalAnswer
from app.agent.numbers import extract_numbers
from app.agent.validator import validate_answer
from app.knowledge.structured_kb import load_knowledge_base
from app.sql.executor import QueryResult


def test_english_number_words():
    assert extract_numbers("twelve thousand five hundred MT") == [12500.0]
    assert extract_numbers("two lakh tons and forty-five fields") == [200000.0, 45.0]
    assert extract_numbers("one hundred and five") == [105.0]
    assert extract_numbers("1.5 million tons") == [1500000.0]


def test_bangla_number_words():
    assert extract_numbers("বারো হাজার টন") == [12000.0]
    assert extract_numbers("দুই লাখ টন") == [200000.0]
    assert extract_numbers("পঁয়তাল্লিশটি ক্ষেত্র") == [45.0]
    assert extract_numbers("একশো পাঁচ") == [105.0]


def test_ordinary_words_are_not_numbers():
    for text in ["one of the companies", "the first month", "প্রথম মাসে", "এক কথায়", "no one knows", "someone"]:
        assert extract_numbers(text) == [], text


def test_mixed_digits_and_words():
    assert extract_numbers("2 lakh 50 thousand") == [200000.0, 50000.0]


def test_validator_flags_number_words_not_in_evidence():
    kb = load_knowledge_base()
    ev = {"q1": Evidence(source_type="sql", source_id="q1", description="x", content={}, execution_status="success")}
    res = {"q1": QueryResult(columns=["total"], rows=[(10439.0,)], row_count=1, truncated=False)}
    a = FinalAnswer(route="sql_analytics", execution_mode="single", status="supported", language="bn",
                    answer_text="বিক্রি প্রায় বারো হাজার MT।", evidence_refs=["q1"])
    assert validate_answer(a, ev, res, kb, "bikri koto?")


# ---- final-review fixes ----

def test_bangla_negation_and_indefinite_one_are_not_numbers():
    for text in ["এটা ঠিক নয়", "এটি উৎপাদন নয়, সরবরাহ", "পদ্মা অয়েলের নয়, যমুনার", "একটি কোম্পানি বেছে নিন", "একজন কর্মকর্তা", "একটা প্রশ্ন"]:
        assert extract_numbers(text) == [], text


def test_bangla_nine_with_unit_or_classifier_is_a_number():
    assert extract_numbers("নয়টি কোম্পানি") == [9.0]
    assert extract_numbers("নয় মাস") == [9.0]
    assert extract_numbers("নয় হাজার টন") == [9000.0]


def test_list_item_numbers_are_not_figures():
    from app.agent.numbers import extract_numbers
    text = "Companies:\n1. BAPEX\n2) BGFCL\n  3. SGFL\n১. পেট্রোবাংলা\nTotal 13 companies; 2.5 MT moved."
    assert extract_numbers(text) == [13.0, 2.5]


import pytest  # noqa: E402

from app.agent.numbers import for_model, trim_float  # noqa: E402


@pytest.mark.parametrize("x, want", [
    (2600.111716666667, 2600.11), (1234567.89, 1234568.0), (5.534906666666666, 5.53491),
    (0.0467123456, 0.0467123), (-79.2246666, -79.2247), (0.0, 0.0), (13.0, 13.0)])
def test_trim_float_keeps_integer_part_and_six_significant_digits(x, want):
    assert trim_float(x) == want


def test_for_model_trims_only_floats():
    from decimal import Decimal
    got = for_model({"a": [1, True, "x", None, 2.123456789, Decimal("3.14159265")], "b": (7.0,)})
    assert got == {"a": [1, True, "x", None, 2.12346, 3.14159], "b": [7.0]}
