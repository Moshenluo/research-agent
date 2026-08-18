from eval.metrics import citation_coverage, hedge_rate


def test_citation_coverage():
    answer = "RAG combines retrieval and generation [a.md]."
    sources = [{"source_file": "a.md"}]
    assert citation_coverage(answer, sources) == 1.0


def test_hedge_rate_detects_insufficient_evidence():
    assert hedge_rate("证据不足，无法确定") == 1.0
    assert hedge_rate("明确结论") == 0.0
