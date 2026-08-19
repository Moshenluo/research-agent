from __future__ import annotations

from agent.registry import ToolRegistry
from agent.runtime import AgentRuntime
from agent.types import ToolSpec


def build_registry():
    registry = ToolRegistry()
    calls = {"search": 0}

    def kb_search(query: str, top_k: int = 3, note_type: str | None = None):
        calls["search"] += 1
        return {
            "ok": True,
            "results": [{"content": f"ans for {query}", "source_file": "a.md", "chunk_index": 0}],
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
    return registry, calls


def test_runtime_executes_plan_and_returns_trace():
    registry, _ = build_registry()

    def planner_llm(prompt: str) -> str:
        return '''{"intent":"learn","steps":[
          {"tool":"kb.search","args":{"query":"RAG"},"needs_evidence":true},
          {"tool":"finalize","args":{},"needs_evidence":true}
        ]}'''

    def answer_llm(prompt: str) -> str:
        return "RAG 是检索增强生成。[a.md]"

    runtime = AgentRuntime(
        registry=registry,
        planner_llm=planner_llm,
        answer_llm=answer_llm,
        max_steps=8,
        max_replans=1,
    )
    result = runtime.run("什么是 RAG？")
    assert result.answer
    assert result.trace
    assert any(t.tool == "kb.search" for t in result.trace)
    assert result.sources


def test_runtime_retries_failed_tool_once():
    registry = ToolRegistry()
    state = {"n": 0}

    def flaky(query: str = ""):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("boom")
        return {"ok": True, "results": [], "sources": [{"source_file": "a.md", "chunk_index": 0}]}

    registry.register(
        ToolSpec(
            name="kb.search",
            description="search",
            schema={"type": "object", "properties": {"query": {"type": "string"}}},
            side_effect="read",
            cost=1,
        ),
        flaky,
    )

    def planner_llm(prompt: str) -> str:
        return '''{"intent":"general","steps":[
          {"tool":"kb.search","args":{"query":"x"},"needs_evidence":true},
          {"tool":"finalize","args":{},"needs_evidence":true}
        ]}'''

    runtime = AgentRuntime(
        registry=registry,
        planner_llm=planner_llm,
        answer_llm=lambda p: "ok",
        max_steps=6,
        max_replans=0,
    )
    result = runtime.run("x")
    assert state["n"] == 2
    assert any(t.ok for t in result.trace if t.tool == "kb.search")


def test_runtime_respects_replan_budget():
    registry = ToolRegistry()

    def kb_search(query: str = "", top_k: int = 3, note_type: str | None = None):
        return {"ok": True, "results": [], "sources": []}

    registry.register(
        ToolSpec(
            name="kb.search",
            description="search",
            schema={"type": "object", "properties": {"query": {"type": "string"}}},
            side_effect="read",
            cost=1,
        ),
        kb_search,
    )

    def planner_llm(prompt: str) -> str:
        return '''{"intent":"general","steps":[
          {"tool":"kb.search","args":{"query":"x"},"needs_evidence":true},
          {"tool":"finalize","args":{},"needs_evidence":true}
        ]}'''

    runtime = AgentRuntime(
        registry=registry,
        planner_llm=planner_llm,
        answer_llm=lambda p: "ok",
        max_steps=6,
        max_replans=0,
    )
    result = runtime.run("x")
    assert "预算不足" in result.answer
