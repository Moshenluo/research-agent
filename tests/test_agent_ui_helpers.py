from agent.types import Plan, PlanStep, TraceStep
from agent.ui_helpers import format_plan_markdown, format_trace_markdown


def test_format_plan_and_trace():
    plan = Plan(
        steps=[PlanStep(tool="kb.search", args={"query": "rag"}, needs_evidence=True)],
        intent="learn",
        grounding_preview=["[a.md] snippet"],
    )
    md = format_plan_markdown(plan)
    assert "kb.search" in md
    assert "learn" in md

    trace_md = format_trace_markdown(
        [
            TraceStep(
                step_id=1,
                phase="execute",
                tool="kb.search",
                args={},
                ok=True,
                latency_ms=5,
                observation_preview="hit",
                sources=[{"source_file": "a.md", "chunk_index": 0}],
                support_score=1.0,
                decision="continue",
            )
        ]
    )
    assert "kb.search" in trace_md
