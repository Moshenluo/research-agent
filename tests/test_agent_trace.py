from agent.trace import TraceStore
from agent.types import TraceStep


def test_trace_store_appends_and_exports():
    store = TraceStore()
    store.append(
        TraceStep(
            step_id=1,
            phase="execute",
            tool="kb.search",
            args={"query": "rag"},
            ok=True,
            latency_ms=10,
            observation_preview="hit",
            sources=[{"source_file": "a.md", "chunk_index": 0}],
            support_score=0.8,
            decision="continue",
        )
    )
    exported = store.export()
    assert len(exported) == 1
    assert exported[0]["tool"] == "kb.search"
    assert exported[0]["decision"] == "continue"
    assert store.collect_sources() == [{"source_file": "a.md", "chunk_index": 0}]
