from agent.critique import critique_run
from agent.types import TraceStep


def test_critique_retrieve_more_when_no_sources():
    trace = [
        TraceStep(
            step_id=1,
            phase="execute",
            tool="finalize",
            args={},
            ok=True,
            latency_ms=1,
            observation_preview="",
            sources=[],
            support_score=0.0,
            decision="continue",
        )
    ]
    decision = critique_run(goal="解释 RAG", trace=trace, answer_draft="RAG is ...")
    assert decision == "retrieve_more"


def test_critique_continue_when_sources_present():
    trace = [
        TraceStep(
            step_id=1,
            phase="execute",
            tool="kb.search",
            args={"query": "rag"},
            ok=True,
            latency_ms=1,
            observation_preview="hit",
            sources=[{"source_file": "a.md", "chunk_index": 0}],
            support_score=0.9,
            decision="continue",
        )
    ]
    decision = critique_run(goal="解释 RAG", trace=trace, answer_draft="based on notes")
    assert decision == "continue"
