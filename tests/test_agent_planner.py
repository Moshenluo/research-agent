from __future__ import annotations

from agent.planner import KnowledgeGroundedPlanner
from agent.registry import ToolRegistry
from agent.types import PlanStep, ToolSpec


def test_kgp_grounds_then_plans_and_rejects_conclude_first():
    registry = ToolRegistry()

    def kb_search(query: str, top_k: int = 3, note_type: str | None = None):
        return {
            "ok": True,
            "results": [{"content": "RAG uses retrieval", "source_file": "a.md", "chunk_index": 0}],
            "sources": [{"source_file": "a.md", "chunk_index": 0}],
        }

    registry.register(
        ToolSpec(
            name="kb.search",
            description="search",
            schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            side_effect="read",
            cost=1,
        ),
        kb_search,
    )

    def fake_llm(prompt: str) -> str:
        # Illegal first draft: conclude before retrieve — planner must repair
        return '''{
          "intent": "learn",
          "steps": [
            {"tool": "finalize", "args": {"draft": "done"}, "success_criteria": "answer", "needs_evidence": true}
          ]
        }'''

    planner = KnowledgeGroundedPlanner(registry=registry, llm_complete=fake_llm)
    plan = planner.plan("什么是 RAG？")

    assert plan.grounding_preview
    assert plan.steps[0].tool in {"kb.search", "kb.list_by_type", "kb.read_note", "kb.expand_links"}
    assert any(s.needs_evidence for s in plan.steps) or plan.steps[-1].tool == "finalize"


def test_validate_plan_requires_evidence_tools_before_finalize():
    from agent.planner import validate_plan

    bad = [
        PlanStep(tool="finalize", args={}, needs_evidence=True),
    ]
    fixed = validate_plan(bad, available_tools=["kb.search", "finalize"])
    assert fixed[0].tool == "kb.search"
