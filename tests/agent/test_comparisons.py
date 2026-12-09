from app.agent.comparisons import comparison_findings, comparison_limitation, is_printed, judge
from app.agent.models import Evidence, SourceComparison
from app.knowledge.structured_kb import load_knowledge_base
from app.sql.executor import QueryResult

KB = load_knowledge_base()
DOC_EN = "Chevron is the single largest producer, consistently accounting for over 55% to 60% of the nation's total domestic gas supply."
DOC_TITAS = "TGTDCL is the largest utility, accounting for more than half of the country's total gas consumption."
DOC_BN = "শেভরন দেশের মোট গ্যাস সরবরাহের ৫৫% থেকে ৬০% দেয়।"


def ev(doc_text=DOC_EN, data=53.3):
    return {
        "d1": Evidence(source_type="document", source_id="d1", description="p9", content=doc_text, execution_status="success",
                       citation={"source": "document", "filename": "emrd.pdf", "page": 9, "chunk_id": "p009_c01"}),
        "c1": Evidence(source_type="calculation", source_id="c1", description="share", content={"result": data}, execution_status="success"),
        "q0": Evidence(source_type="sql", source_id="q0", description="september",
                       content={"sql": "SELECT ... WHERE report_date >= '2026-09-01' AND report_date < '2026-10-01'"},
                       execution_status="success"),
    }


def comp(**kw):
    base = dict(claim="Chevron share of domestic gas", document_ref="d1", document_quote="55% to 60%", document_values=[55, 60],
                document_unit="%", data_ref="c1", data_value=53.3, data_unit="%", data_period="2026-09")
    base.update(kw)
    return SourceComparison(**base)


def test_verdict_agree_range():
    assert judge(comp(data_value=57.0), KB).verdict == "agree"


def test_verdict_differ():
    assert judge(comp(), KB).verdict == "differ"


def test_verdict_single_value_tolerance():
    assert judge(comp(document_values=[500], document_unit="MMscfd", data_unit="MMCFD", data_value=502), KB).verdict == "agree"
    assert judge(comp(document_values=[500], document_unit="MMscfd", data_unit="MMCFD", data_value=504), KB).verdict == "differ"


def test_units_not_comparable():
    assert judge(comp(document_unit="MW", data_unit="MT"), KB).verdict == "not_comparable"
    assert judge(comp(document_unit="furlongs", data_unit="%"), KB).verdict == "not_comparable"


def test_llm_label_is_overwritten():
    assert judge(comp(verdict="agree"), KB).verdict == "differ"


def test_quote_must_be_verbatim():
    assert any("quote" in f for f in comparison_findings(comp(document_quote="about 70%"), ev(), {}))
    assert comparison_findings(comp(), ev(), {}) == []


def test_data_value_must_be_in_data_evidence():
    assert any("53.9" in f for f in comparison_findings(comp(data_value=53.9), ev(), {}))


def test_refs_must_be_the_right_kinds():
    assert comparison_findings(comp(document_ref="c1", data_ref="d1"), ev(), {})


def test_data_value_from_sql_result():
    e = ev()
    e["q1"] = Evidence(source_type="sql", source_id="q1", description="x", content={}, execution_status="success")
    res = {"q1": QueryResult(columns=["v"], rows=[(53.3,)], row_count=1, truncated=False)}
    assert comparison_findings(comp(data_ref="q1"), e, res) == []


def test_worded_bound_agree_without_printing_reading():
    c = comp(document_quote="more than half", document_values=[50, 100], data_value=53.0)
    e = ev(DOC_TITAS, 53.0)
    assert comparison_findings(c, e, {}) == [] and not is_printed(c, e)
    j = judge(c, KB)
    assert j.verdict == "agree" and comparison_limitation(j, e, "en") is None


def test_worded_bound_differ_shows_quote_not_numbers():
    c = judge(comp(document_quote="more than half", document_values=[50, 100], data_value=45.0), KB)
    text = comparison_limitation(c, ev(DOC_TITAS, 45.0), "en")
    assert '"more than half"' in text and "50" not in text and "45" in text


def test_differ_limitation_prints_values_and_undated_note():
    text = comparison_limitation(judge(comp(), KB), ev(), "en")
    assert text == ("Sources differ: emrd.pdf p.9 gives 55–60 % (the document does not state the date of its figure); "
                    "the data gives 53.3 % for 2026-09.")


def test_dated_document_has_no_undated_note():
    text = comparison_limitation(judge(comp(document_period="2025"), KB), ev(), "en")
    assert "does not state the date" not in text and "(2025)" in text


def test_bangla_limitation_and_quote():
    c = comp(document_quote="৫৫% থেকে ৬০%")
    e = ev(DOC_BN)
    assert comparison_findings(c, e, {}) == [] and is_printed(c, e)
    text = comparison_limitation(judge(c, KB), e, "bn")
    assert text.startswith("উৎস দুটি ভিন্ন") and "ডকুমেন্টে সংখ্যাটির তারিখ উল্লেখ নেই" in text


def test_not_comparable_limitation():
    text = comparison_limitation(judge(comp(document_unit="MW", data_unit="MT"), KB), ev(), "en")
    assert text.startswith("Not comparable:")


# ---- final-review fixes ----

def test_numeric_quote_requires_exactly_its_numbers():
    assert any("55" in f or "quote" in f for f in comparison_findings(comp(document_values=[50, 60]), ev(), {}))
    assert comparison_findings(comp(document_values=[60, 55]), ev(), {}) == []


def test_quote_normalization_folds_dashes_and_quotes():
    e = ev("Chevron supplies 55–60 % of the gas.")
    assert comparison_findings(comp(document_quote="55-60 %"), e, {}) == []


def test_period_digits_must_come_from_question_or_evidence():
    e = ev()
    bad = comp(data_period="2031", document_period="FY2019-20")
    found = comparison_findings(bad, e, {}, question="What does the data say about Chevron in September 2026?")
    assert any("period" in f for f in found)
    ok = comp(data_period="September 2026")
    assert comparison_findings(ok, e, {}, question="What does the data say about Chevron in September 2026?") == []
