# Research Agent Kernel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the existing Research KB RAG app into a pluggable Planner–Executor agent kernel with Knowledge-Grounded Planning, Evidence Trace, `research_kb` + `demo_fs` plugins, and a Streamlit Agent demo mode.

**Architecture:** Add an additive `agent/` package (types, registry, planner, critique, runtime, plugins). Existing `knowledge/*` and `retrieval_policy.py` become tool backends. Classic RAG via `rag_engine.py` stays as a compatibility mode. Streamlit gains Classic RAG | Agent switching with plan/trace UI.

**Tech Stack:** Python 3.10+, pytest, existing LangChain/Chroma stack, Streamlit, stdlib `dataclasses`/`json` (no new heavy agent framework dependency).

**Spec:** `docs/superpowers/specs/2026-08-17-research-agent-kernel-design.md`

---

## File structure

| Path | Responsibility |
|---|---|
| `agent/__init__.py` | Public exports: `AgentRuntime`, `ToolRegistry`, plugin loaders |
| `agent/types.py` | `ToolSpec`, `PlanStep`, `Plan`, `TraceStep`, `AgentRunResult` |
| `agent/registry.py` | Register/dispatch tools; block `requires_confirm` unless allowed |
| `agent/trace.py` | `TraceStore` append/list/export |
| `agent/planner.py` | Knowledge-Grounded Planning |
| `agent/critique.py` | Evidence gate → continue/retrieve_more/replan/stop |
| `agent/runtime.py` | Ground→Plan→Execute→Critique loop with budgets |
| `agent/plugins/research_kb.py` | KB tools wrapping retriever/graph |
| `agent/plugins/demo_fs.py` | Sandboxed `fs.list` / `fs.read` |
| `agent/plugins/__init__.py` | `load_default_plugins(...)` |
| `tests/test_agent_registry.py` | Registry + confirm gating |
| `tests/test_agent_trace.py` | Trace schema |
| `tests/test_agent_planner.py` | KGP constraints |
| `tests/test_agent_critique.py` | Critique decisions |
| `tests/test_agent_runtime.py` | Budgets, retry, replan |
| `tests/test_agent_plugins.py` | research_kb + demo_fs |
| `eval/gold_set.json` | 10–20 Q/A items (seeded stubs OK if KB unavailable in CI) |
| `eval/run_compare.py` | Classic RAG vs Agent comparison runner |
| `app.py` | Mode switch + Agent Trace panel |
| `README.md` | Agent mode + resume bullets |
| `config.py` | Agent budget defaults |

---

### Task 1: Agent types + ToolRegistry

**Files:**
- Create: `agent/__init__.py`
- Create: `agent/types.py`
- Create: `agent/registry.py`
- Test: `tests/test_agent_registry.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_agent_registry.py
import pytest

from agent.registry import ToolRegistry
from agent.types import ToolSpec


def test_register_and_call_tool():
    registry = ToolRegistry()

    def echo(text: str) -> dict:
        return {"ok": True, "text": text, "sources": []}

    registry.register(
        ToolSpec(
            name="echo",
            description="echo text",
            schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            side_effect="read",
            cost=1,
            requires_confirm=False,
        ),
        echo,
    )

    result = registry.call("echo", {"text": "hi"})
    assert result["text"] == "hi"


def test_requires_confirm_blocked_by_default():
    registry = ToolRegistry()

    def danger() -> dict:
        return {"ok": True, "sources": []}

    registry.register(
        ToolSpec(
            name="danger.write",
            description="write",
            schema={"type": "object", "properties": {}},
            side_effect="write",
            cost=5,
            requires_confirm=True,
        ),
        danger,
    )

    with pytest.raises(PermissionError):
        registry.call("danger.write", {})


def test_requires_confirm_allowed_when_enabled():
    registry = ToolRegistry(allow_confirm_tools=True)

    def danger() -> dict:
        return {"ok": True, "sources": []}

    registry.register(
        ToolSpec(
            name="danger.write",
            description="write",
            schema={"type": "object", "properties": {}},
            side_effect="write",
            cost=5,
            requires_confirm=True,
        ),
        danger,
    )

    assert registry.call("danger.write", {})["ok"] is True


def test_unknown_tool_raises():
    registry = ToolRegistry()
    with pytest.raises(KeyError):
        registry.call("missing", {})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_agent_registry.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent'`

- [ ] **Step 3: Write minimal implementation**

```python
# agent/types.py
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional


SideEffect = Literal["read", "write", "external"]
Decision = Literal["continue", "retrieve_more", "replan", "stop"]


@dataclass
class ToolSpec:
    name: str
    description: str
    schema: Dict[str, Any]
    side_effect: SideEffect
    cost: int = 1
    requires_confirm: bool = False


@dataclass
class PlanStep:
    tool: str
    args: Dict[str, Any]
    success_criteria: str = ""
    needs_evidence: bool = False


@dataclass
class Plan:
    steps: List[PlanStep]
    intent: str = "general"
    grounding_preview: List[str] = field(default_factory=list)


@dataclass
class TraceStep:
    step_id: int
    phase: str
    tool: Optional[str]
    args: Dict[str, Any]
    ok: bool
    latency_ms: int
    observation_preview: str
    sources: List[Dict[str, Any]]
    support_score: float
    decision: Decision

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentRunResult:
    answer: str
    intent: str
    plan: Plan
    trace: List[TraceStep]
    sources: List[Dict[str, Any]]
    run_id: str

    def trace_dict(self) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in self.trace]
```

```python
# agent/registry.py
from __future__ import annotations

from typing import Any, Callable, Dict, List

from agent.types import ToolSpec

ToolHandler = Callable[..., Dict[str, Any]]


class ToolRegistry:
    def __init__(self, allow_confirm_tools: bool = False):
        self.allow_confirm_tools = allow_confirm_tools
        self._specs: Dict[str, ToolSpec] = {}
        self._handlers: Dict[str, ToolHandler] = {}

    def register(self, spec: ToolSpec, handler: ToolHandler) -> None:
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def list_specs(self) -> List[ToolSpec]:
        return list(self._specs.values())

    def get_spec(self, name: str) -> ToolSpec:
        if name not in self._specs:
            raise KeyError(name)
        return self._specs[name]

    def call(self, name: str, args: Dict[str, Any] | None = None) -> Dict[str, Any]:
        if name not in self._handlers:
            raise KeyError(name)
        spec = self._specs[name]
        if spec.requires_confirm and not self.allow_confirm_tools:
            raise PermissionError(f"Tool {name} requires confirmation")
        args = args or {}
        result = self._handlers[name](**args)
        if not isinstance(result, dict):
            raise TypeError(f"Tool {name} must return dict")
        result.setdefault("ok", True)
        result.setdefault("sources", [])
        return result
```

```python
# agent/__init__.py
"""Pluggable Planner-Executor agent kernel."""

from agent.registry import ToolRegistry
from agent.types import AgentRunResult, Plan, PlanStep, ToolSpec, TraceStep

__all__ = [
    "AgentRunResult",
    "Plan",
    "PlanStep",
    "ToolRegistry",
    "ToolSpec",
    "TraceStep",
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_agent_registry.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agent/__init__.py agent/types.py agent/registry.py tests/test_agent_registry.py
git commit -m "feat(agent): add ToolSpec types and ToolRegistry with confirm gating"
```

---

### Task 2: TraceStore

**Files:**
- Create: `agent/trace.py`
- Test: `tests/test_agent_trace.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_agent_trace.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_agent_trace.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent.trace'`

- [ ] **Step 3: Write minimal implementation**

```python
# agent/trace.py
from __future__ import annotations

from typing import Any, Dict, List

from agent.types import TraceStep


class TraceStore:
    def __init__(self):
        self._steps: List[TraceStep] = []

    def append(self, step: TraceStep) -> None:
        self._steps.append(step)

    def list(self) -> List[TraceStep]:
        return list(self._steps)

    def export(self) -> List[Dict[str, Any]]:
        return [s.to_dict() for s in self._steps]

    def collect_sources(self) -> List[Dict[str, Any]]:
        seen = set()
        out: List[Dict[str, Any]] = []
        for step in self._steps:
            for src in step.sources:
                key = (src.get("source_file"), src.get("chunk_index"))
                if key in seen:
                    continue
                seen.add(key)
                out.append(src)
        return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_agent_trace.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agent/trace.py tests/test_agent_trace.py
git commit -m "feat(agent): add Evidence TraceStore export and source collection"
```

---

### Task 3: `demo_fs` plugin (sandbox)

**Files:**
- Create: `agent/plugins/__init__.py`
- Create: `agent/plugins/demo_fs.py`
- Test: `tests/test_agent_plugins.py` (fs portion first; KB tests added in Task 4)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_agent_plugins.py
from pathlib import Path

from agent.plugins.demo_fs import register_demo_fs
from agent.registry import ToolRegistry


def test_demo_fs_list_and_read(tmp_path: Path):
    (tmp_path / "note.txt").write_text("hello agent", encoding="utf-8")
    registry = ToolRegistry()
    register_demo_fs(registry, root=tmp_path)

    listed = registry.call("fs.list", {"relative_path": "."})
    assert "note.txt" in listed["entries"]

    read = registry.call("fs.read", {"relative_path": "note.txt"})
    assert read["content"] == "hello agent"


def test_demo_fs_blocks_path_escape(tmp_path: Path):
    registry = ToolRegistry()
    register_demo_fs(registry, root=tmp_path)
    result = registry.call("fs.read", {"relative_path": "../secret.txt"})
    assert result["ok"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_agent_plugins.py::test_demo_fs_list_and_read tests/test_agent_plugins.py::test_demo_fs_blocks_path_escape -q`
Expected: FAIL with import error for `agent.plugins.demo_fs`

- [ ] **Step 3: Write minimal implementation**

```python
# agent/plugins/demo_fs.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from agent.registry import ToolRegistry
from agent.types import ToolSpec


def _resolve(root: Path, relative_path: str) -> Path | None:
    candidate = (root / relative_path).resolve()
    root_resolved = root.resolve()
    if root_resolved not in candidate.parents and candidate != root_resolved:
        return None
    return candidate


def register_demo_fs(registry: ToolRegistry, root: Path) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    def fs_list(relative_path: str = ".") -> Dict[str, Any]:
        target = _resolve(root, relative_path)
        if target is None or not target.exists() or not target.is_dir():
            return {"ok": False, "error": "invalid path", "entries": [], "sources": []}
        entries = sorted(p.name for p in target.iterdir())
        return {"ok": True, "entries": entries, "sources": [{"source_file": str(target)}]}

    def fs_read(relative_path: str) -> Dict[str, Any]:
        target = _resolve(root, relative_path)
        if target is None or not target.exists() or not target.is_file():
            return {"ok": False, "error": "invalid path", "content": "", "sources": []}
        content = target.read_text(encoding="utf-8", errors="replace")
        return {
            "ok": True,
            "content": content,
            "sources": [{"source_file": str(target.relative_to(root)), "chunk_index": 0}],
        }

    registry.register(
        ToolSpec(
            name="fs.list",
            description="List files in the demo sandbox",
            schema={
                "type": "object",
                "properties": {"relative_path": {"type": "string"}},
            },
            side_effect="read",
            cost=1,
        ),
        fs_list,
    )
    registry.register(
        ToolSpec(
            name="fs.read",
            description="Read a text file from the demo sandbox",
            schema={
                "type": "object",
                "properties": {"relative_path": {"type": "string"}},
                "required": ["relative_path"],
            },
            side_effect="read",
            cost=1,
        ),
        fs_read,
    )
```

```python
# agent/plugins/__init__.py
"""Agent plugins."""
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_agent_plugins.py::test_demo_fs_list_and_read tests/test_agent_plugins.py::test_demo_fs_blocks_path_escape -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agent/plugins/__init__.py agent/plugins/demo_fs.py tests/test_agent_plugins.py
git commit -m "feat(agent): add sandboxed demo_fs plugin"
```

---

### Task 4: `research_kb` plugin

**Files:**
- Create: `agent/plugins/research_kb.py`
- Modify: `tests/test_agent_plugins.py`
- Modify: `agent/plugins/__init__.py`

- [ ] **Step 1: Write the failing tests (append to plugins test file)**

```python
# append to tests/test_agent_plugins.py
from langchain.schema import Document

from agent.plugins.research_kb import register_research_kb


class FakeRetriever:
    def search(self, query, top_k=5, note_type=None, tags=None, search_type=None):
        return [
            Document(
                page_content=f"about {query}",
                metadata={"source_file": "Knowledge/rag.md", "chunk_index": 0, "type": note_type or "knowledge"},
            )
        ]

    def search_by_type(self, query, note_type, top_k=3):
        return self.search(query, top_k=top_k, note_type=note_type)


class FakeGraph:
    def retrieve_context(self, entities, max_depth=1):
        return f"graph:{','.join(entities)}"


def test_research_kb_search_and_list_by_type():
    registry = ToolRegistry()
    register_research_kb(registry, retriever=FakeRetriever(), graph=FakeGraph())

    hit = registry.call("kb.search", {"query": "transformer", "top_k": 1})
    assert hit["ok"] is True
    assert hit["results"][0]["source_file"] == "Knowledge/rag.md"

    typed = registry.call("kb.list_by_type", {"query": "x", "note_type": "knowledge", "top_k": 1})
    assert typed["results"][0]["type"] == "knowledge"


def test_research_kb_graph_query():
    registry = ToolRegistry()
    register_research_kb(registry, retriever=FakeRetriever(), graph=FakeGraph())
    out = registry.call("kb.graph_query", {"entities": ["RAG"]})
    assert "graph:RAG" in out["context"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_agent_plugins.py::test_research_kb_search_and_list_by_type -q`
Expected: FAIL with import error for `register_research_kb`

- [ ] **Step 3: Write minimal implementation**

```python
# agent/plugins/research_kb.py
from __future__ import annotations

from typing import Any, Dict, List, Optional

from agent.registry import ToolRegistry
from agent.types import ToolSpec


def _doc_to_result(doc) -> Dict[str, Any]:
    meta = doc.metadata or {}
    return {
        "content": doc.page_content,
        "source_file": meta.get("source_file", ""),
        "chunk_index": meta.get("chunk_index", 0),
        "type": meta.get("type", "unknown"),
    }


def register_research_kb(registry: ToolRegistry, retriever, graph=None) -> None:
    def kb_search(query: str, top_k: int = 5, note_type: Optional[str] = None) -> Dict[str, Any]:
        docs = retriever.search(query, top_k=top_k, note_type=note_type)
        results = [_doc_to_result(d) for d in docs]
        sources = [
            {"source_file": r["source_file"], "chunk_index": r["chunk_index"]}
            for r in results
        ]
        return {"ok": True, "results": results, "sources": sources}

    def kb_read_note(source_file: str, query: str = "", top_k: int = 3) -> Dict[str, Any]:
        docs = retriever.search(query or source_file, top_k=max(top_k * 4, top_k))
        matched = [d for d in docs if (d.metadata or {}).get("source_file") == source_file]
        if not matched:
            matched = docs[:top_k]
        results = [_doc_to_result(d) for d in matched[:top_k]]
        sources = [
            {"source_file": r["source_file"], "chunk_index": r["chunk_index"]}
            for r in results
        ]
        return {"ok": True, "results": results, "sources": sources}

    def kb_list_by_type(query: str, note_type: str, top_k: int = 3) -> Dict[str, Any]:
        docs = retriever.search_by_type(query, note_type, top_k=top_k)
        results = [_doc_to_result(d) for d in docs]
        sources = [
            {"source_file": r["source_file"], "chunk_index": r["chunk_index"]}
            for r in results
        ]
        return {"ok": True, "results": results, "sources": sources}

    def kb_expand_links(query: str, top_k: int = 5) -> Dict[str, Any]:
        # Minimal stub: reuse search; link expansion can later call parser helpers.
        return kb_search(query=query, top_k=top_k)

    def kb_graph_query(entities: List[str], max_depth: int = 1) -> Dict[str, Any]:
        if graph is None:
            return {"ok": False, "error": "graph unavailable", "context": "", "sources": []}
        context = graph.retrieve_context(entities, max_depth=max_depth) or ""
        return {
            "ok": bool(context),
            "context": context,
            "sources": [{"source_file": "知识图谱", "chunk_index": 0}] if context else [],
        }

    registry.register(
        ToolSpec(
            name="kb.search",
            description="Semantic search over the research knowledge base",
            schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                    "note_type": {"type": "string"},
                },
                "required": ["query"],
            },
            side_effect="read",
            cost=2,
        ),
        kb_search,
    )
    registry.register(
        ToolSpec(
            name="kb.read_note",
            description="Read chunks for a specific note source_file",
            schema={
                "type": "object",
                "properties": {
                    "source_file": {"type": "string"},
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["source_file"],
            },
            side_effect="read",
            cost=2,
        ),
        kb_read_note,
    )
    registry.register(
        ToolSpec(
            name="kb.list_by_type",
            description="Search notes filtered by note type",
            schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "note_type": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["query", "note_type"],
            },
            side_effect="read",
            cost=2,
        ),
        kb_list_by_type,
    )
    registry.register(
        ToolSpec(
            name="kb.expand_links",
            description="Expand retrieval via related notes/links",
            schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["query"],
            },
            side_effect="read",
            cost=3,
        ),
        kb_expand_links,
    )
    registry.register(
        ToolSpec(
            name="kb.graph_query",
            description="Query knowledge graph context for entities",
            schema={
                "type": "object",
                "properties": {
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "max_depth": {"type": "integer"},
                },
                "required": ["entities"],
            },
            side_effect="read",
            cost=3,
        ),
        kb_graph_query,
    )
```

Update `agent/plugins/__init__.py`:

```python
from pathlib import Path

from agent.plugins.demo_fs import register_demo_fs
from agent.plugins.research_kb import register_research_kb
from agent.registry import ToolRegistry


def load_default_plugins(
    registry: ToolRegistry,
    *,
    retriever=None,
    graph=None,
    demo_fs_root: Path | None = None,
) -> ToolRegistry:
    if retriever is not None:
        register_research_kb(registry, retriever=retriever, graph=graph)
    if demo_fs_root is not None:
        register_demo_fs(registry, root=demo_fs_root)
    return registry
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_agent_plugins.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agent/plugins/research_kb.py agent/plugins/__init__.py tests/test_agent_plugins.py
git commit -m "feat(agent): add research_kb plugin wrapping retriever and graph"
```

---

### Task 5: Knowledge-Grounded Planner

**Files:**
- Create: `agent/planner.py`
- Test: `tests/test_agent_planner.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_agent_planner.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_agent_planner.py -q`
Expected: FAIL with import error

- [ ] **Step 3: Write minimal implementation**

```python
# agent/planner.py
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional

from retrieval_policy import classify_intent, retrieval_strategy
from agent.registry import ToolRegistry
from agent.types import Plan, PlanStep

LLMComplete = Callable[[str], str]

EVIDENCE_TOOLS = {"kb.search", "kb.read_note", "kb.list_by_type", "kb.expand_links", "kb.graph_query", "fs.read"}


def validate_plan(steps: List[PlanStep], available_tools: List[str]) -> List[PlanStep]:
    """Ensure needs_evidence plans retrieve before finalize."""
    cleaned = [s for s in steps if s.tool in available_tools or s.tool == "finalize"]
    if not cleaned:
        cleaned = [PlanStep(tool="kb.search", args={"query": ""}, needs_evidence=True)]

    needs = any(s.needs_evidence for s in cleaned) or any(s.tool == "finalize" for s in cleaned)
    first_evidence_idx = next((i for i, s in enumerate(cleaned) if s.tool in EVIDENCE_TOOLS), None)
    finalize_idx = next((i for i, s in enumerate(cleaned) if s.tool == "finalize"), None)

    if needs and (first_evidence_idx is None or (finalize_idx is not None and first_evidence_idx > finalize_idx)):
        query = ""
        for s in cleaned:
            if "query" in s.args:
                query = str(s.args["query"])
                break
        prefix = PlanStep(
            tool="kb.search" if "kb.search" in available_tools else available_tools[0],
            args={"query": query or "context"},
            success_criteria="retrieve supporting snippets",
            needs_evidence=True,
        )
        cleaned = [prefix] + [s for s in cleaned if s.tool != "finalize"]
        cleaned.append(PlanStep(tool="finalize", args={}, success_criteria="answer with citations", needs_evidence=True))
    return cleaned


class KnowledgeGroundedPlanner:
    def __init__(self, registry: ToolRegistry, llm_complete: LLMComplete, ground_top_k: int = 3):
        self.registry = registry
        self.llm_complete = llm_complete
        self.ground_top_k = ground_top_k

    def _ground(self, goal: str) -> List[str]:
        if "kb.search" not in {s.name for s in self.registry.list_specs()}:
            return []
        result = self.registry.call("kb.search", {"query": goal, "top_k": self.ground_top_k})
        previews = []
        for item in result.get("results", [])[: self.ground_top_k]:
            previews.append(f"[{item.get('source_file','')}] {item.get('content','')[:180]}")
        return previews

    def plan(self, goal: str) -> Plan:
        intent = classify_intent(goal)
        strategy = retrieval_strategy(intent)
        grounding = self._ground(goal)
        tool_lines = [
            f"- {s.name}: {s.description} (cost={s.cost}, side_effect={s.side_effect})"
            for s in self.registry.list_specs()
        ]
        strategy_text = json.dumps(strategy, ensure_ascii=False) if strategy else "null"
        prompt = (
            "You are a planner for a research agent.\n"
            f"Goal: {goal}\n"
            f"Intent: {intent}\n"
            f"Intent retrieval prior: {strategy_text}\n"
            f"Grounding snippets:\n" + "\n".join(grounding) + "\n\n"
            "Available tools:\n" + "\n".join(tool_lines) + "\n\n"
            "Return ONLY JSON: {\"intent\": str, \"steps\":[{\"tool\":str,\"args\":dict,"
            "\"success_criteria\":str,\"needs_evidence\":bool}]}\n"
            "Rules: if the answer needs KB evidence, retrieve/read BEFORE finalize.\n"
            "You may use tool name \"finalize\" as the last step."
        )
        raw = self.llm_complete(prompt)
        steps = self._parse_steps(raw, goal)
        available = [s.name for s in self.registry.list_specs()] + ["finalize"]
        steps = validate_plan(steps, available)
        return Plan(steps=steps, intent=intent, grounding_preview=grounding)

    def _parse_steps(self, raw: str, goal: str) -> List[PlanStep]:
        try:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            data = json.loads(match.group(0) if match else raw)
            steps = []
            for item in data.get("steps", []):
                steps.append(
                    PlanStep(
                        tool=str(item.get("tool", "kb.search")),
                        args=dict(item.get("args") or {}),
                        success_criteria=str(item.get("success_criteria") or ""),
                        needs_evidence=bool(item.get("needs_evidence", True)),
                    )
                )
            if steps:
                return steps
        except Exception:
            pass
        return [
            PlanStep(tool="kb.search", args={"query": goal, "top_k": 5}, needs_evidence=True),
            PlanStep(tool="finalize", args={}, needs_evidence=True),
        ]
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_agent_planner.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agent/planner.py tests/test_agent_planner.py
git commit -m "feat(agent): add Knowledge-Grounded Planner with evidence-order validation"
```

---

### Task 6: Critique gate

**Files:**
- Create: `agent/critique.py`
- Test: `tests/test_agent_critique.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_agent_critique.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_agent_critique.py -q`
Expected: FAIL with import error

- [ ] **Step 3: Write minimal implementation**

```python
# agent/critique.py
from __future__ import annotations

from typing import List

from agent.types import Decision, TraceStep


def critique_run(goal: str, trace: List[TraceStep], answer_draft: str = "") -> Decision:
    sources = [s for step in trace for s in step.sources]
    failed = any(not step.ok for step in trace)
    if failed:
        return "replan"
    if not sources and answer_draft.strip():
        return "retrieve_more"
    if not sources:
        return "retrieve_more"
    return "continue"
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_agent_critique.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agent/critique.py tests/test_agent_critique.py
git commit -m "feat(agent): add evidence critique gate decisions"
```

---

### Task 7: AgentRuntime (budgets, retry, replan)

**Files:**
- Create: `agent/runtime.py`
- Modify: `agent/__init__.py`
- Modify: `config.py` (add agent budget defaults)
- Test: `tests/test_agent_runtime.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_agent_runtime.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_agent_runtime.py -q`
Expected: FAIL with import error

- [ ] **Step 3: Write minimal implementation**

Add to `config.py` (near other knobs):

```python
# Agent kernel budgets
AGENT_MAX_STEPS = int(get_config_value("AGENT_MAX_STEPS", "12"))
AGENT_MAX_REPLANS = int(get_config_value("AGENT_MAX_REPLANS", "2"))
AGENT_TOOL_RETRIES = int(get_config_value("AGENT_TOOL_RETRIES", "1"))
AGENT_GROUND_TOP_K = int(get_config_value("AGENT_GROUND_TOP_K", "3"))
```

```python
# agent/runtime.py
from __future__ import annotations

import time
import uuid
from typing import Callable, List, Optional

import config
from agent.critique import critique_run
from agent.planner import KnowledgeGroundedPlanner
from agent.registry import ToolRegistry
from agent.trace import TraceStore
from agent.types import AgentRunResult, Plan, PlanStep, TraceStep

LLMComplete = Callable[[str], str]


class AgentRuntime:
    def __init__(
        self,
        registry: ToolRegistry,
        planner_llm: LLMComplete,
        answer_llm: LLMComplete,
        max_steps: Optional[int] = None,
        max_replans: Optional[int] = None,
        tool_retries: Optional[int] = None,
    ):
        self.registry = registry
        self.planner = KnowledgeGroundedPlanner(registry, planner_llm, ground_top_k=config.AGENT_GROUND_TOP_K)
        self.answer_llm = answer_llm
        self.max_steps = max_steps if max_steps is not None else config.AGENT_MAX_STEPS
        self.max_replans = max_replans if max_replans is not None else config.AGENT_MAX_REPLANS
        self.tool_retries = tool_retries if tool_retries is not None else config.AGENT_TOOL_RETRIES

    def run(self, goal: str) -> AgentRunResult:
        run_id = str(uuid.uuid4())
        trace = TraceStore()
        replans = 0
        plan = self.planner.plan(goal)
        self._log_grounding(trace, plan)

        step_count = 0
        observations: List[str] = []

        while True:
            for step in plan.steps:
                if step.tool == "finalize":
                    break
                if step_count >= self.max_steps:
                    break
                step_count += 1
                obs = self._execute_step(step, trace, step_count)
                if obs:
                    observations.append(obs)

            answer = self._finalize(goal, plan, observations, trace)
            decision = critique_run(goal, trace.list(), answer_draft=answer)

            if decision == "continue" or decision == "stop":
                return AgentRunResult(
                    answer=answer,
                    intent=plan.intent,
                    plan=plan,
                    trace=trace.list(),
                    sources=trace.collect_sources(),
                    run_id=run_id,
                )

            if decision in {"retrieve_more", "replan"}:
                if replans >= self.max_replans or step_count >= self.max_steps:
                    limited = answer + "\n\n⚠️ 证据或步数预算不足，以上为部分回答。"
                    return AgentRunResult(
                        answer=limited,
                        intent=plan.intent,
                        plan=plan,
                        trace=trace.list(),
                        sources=trace.collect_sources(),
                        run_id=run_id,
                    )
                replans += 1
                # Force an extra retrieval step then replan
                if "kb.search" in {s.name for s in self.registry.list_specs()}:
                    forced = PlanStep(tool="kb.search", args={"query": goal, "top_k": 5}, needs_evidence=True)
                    step_count += 1
                    obs = self._execute_step(forced, trace, step_count)
                    if obs:
                        observations.append(obs)
                plan = self.planner.plan(goal)
                continue

            return AgentRunResult(
                answer=answer,
                intent=plan.intent,
                plan=plan,
                trace=trace.list(),
                sources=trace.collect_sources(),
                run_id=run_id,
            )

    def _log_grounding(self, trace: TraceStore, plan: Plan) -> None:
        trace.append(
            TraceStep(
                step_id=0,
                phase="ground",
                tool="kb.search" if plan.grounding_preview else None,
                args={},
                ok=True,
                latency_ms=0,
                observation_preview="\n".join(plan.grounding_preview)[:500],
                sources=[],
                support_score=1.0 if plan.grounding_preview else 0.0,
                decision="continue",
            )
        )

    def _execute_step(self, step: PlanStep, trace: TraceStore, step_id: int) -> str:
        attempts = 0
        last_err = ""
        while attempts <= self.tool_retries:
            attempts += 1
            started = time.time()
            try:
                result = self.registry.call(step.tool, step.args)
                latency = int((time.time() - started) * 1000)
                preview = str(result.get("results") or result.get("content") or result.get("context") or result)[:400]
                trace.append(
                    TraceStep(
                        step_id=step_id,
                        phase="execute",
                        tool=step.tool,
                        args=step.args,
                        ok=bool(result.get("ok", True)),
                        latency_ms=latency,
                        observation_preview=preview,
                        sources=list(result.get("sources") or []),
                        support_score=1.0 if result.get("sources") else 0.0,
                        decision="continue",
                    )
                )
                return preview
            except Exception as exc:  # noqa: BLE001 - surface tool failures into trace
                last_err = str(exc)
                if attempts <= self.tool_retries:
                    continue
                latency = int((time.time() - started) * 1000)
                trace.append(
                    TraceStep(
                        step_id=step_id,
                        phase="execute",
                        tool=step.tool,
                        args=step.args,
                        ok=False,
                        latency_ms=latency,
                        observation_preview=last_err,
                        sources=[],
                        support_score=0.0,
                        decision="replan",
                    )
                )
                return ""
        return ""

    def _finalize(self, goal: str, plan: Plan, observations: List[str], trace: TraceStore) -> str:
        sources = trace.collect_sources()
        prompt = (
            f"Answer the user goal using only the observations and cite source files.\n"
            f"Goal: {goal}\n"
            f"Intent: {plan.intent}\n"
            f"Grounding:\n" + "\n".join(plan.grounding_preview) + "\n"
            f"Observations:\n" + "\n".join(observations) + "\n"
            f"Sources: {sources}\n"
            "If evidence is insufficient, say what is missing."
        )
        return self.answer_llm(prompt)
```

Update `agent/__init__.py` to export `AgentRuntime`.

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_agent_runtime.py tests/test_agent_registry.py tests/test_agent_trace.py tests/test_agent_planner.py tests/test_agent_critique.py tests/test_agent_plugins.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agent/runtime.py agent/__init__.py config.py tests/test_agent_runtime.py
git commit -m "feat(agent): add AgentRuntime with retry, replan budgets, and finalize"
```

---

### Task 8: Streamlit Agent mode + Trace UI

**Files:**
- Modify: `app.py` (sidebar mode + chat path)
- Optional helper: `agent/ui_helpers.py` for formatting only if `app.py` would become too heavy

- [ ] **Step 1: Write a thin unit test for formatting helper**

```python
# tests/test_agent_ui_helpers.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_agent_ui_helpers.py -q`
Expected: FAIL with import error

- [ ] **Step 3: Implement helper + wire app**

```python
# agent/ui_helpers.py
from __future__ import annotations

import json
from typing import List

from agent.types import Plan, TraceStep


def format_plan_markdown(plan: Plan) -> str:
    lines = [f"**Intent:** `{plan.intent}`", "", "**Grounding:**"]
    if plan.grounding_preview:
        lines.extend(f"- {g}" for g in plan.grounding_preview)
    else:
        lines.append("- (none)")
    lines.extend(["", "**Plan:**"])
    for i, step in enumerate(plan.steps, 1):
        lines.append(
            f"{i}. `{step.tool}` args=`{json.dumps(step.args, ensure_ascii=False)}` "
            f"needs_evidence={step.needs_evidence}"
        )
    return "\n".join(lines)


def format_trace_markdown(trace: List[TraceStep]) -> str:
    lines = ["**Evidence Trace:**"]
    for step in trace:
        status = "OK" if step.ok else "FAIL"
        lines.append(
            f"- #{step.step_id} [{step.phase}] `{step.tool}` {status} "
            f"{step.latency_ms}ms decision={step.decision}"
        )
        if step.observation_preview:
            lines.append(f"  - obs: {step.observation_preview[:200]}")
    return "\n".join(lines)
```

In `app.py`:

1. Extend sidebar radio options to include engine mode when in 对话: add `st.radio("引擎", ["Classic RAG", "Agent"], key="engine_mode")`.
2. Add factory that builds `AgentRuntime` from the cached engine's retriever/graph/llm:

```python
def get_agent_runtime(engine):
    from pathlib import Path
    from agent.registry import ToolRegistry
    from agent.plugins import load_default_plugins
    from agent.runtime import AgentRuntime

    registry = ToolRegistry()
    load_default_plugins(
        registry,
        retriever=engine.retriever,
        graph=engine.graph_service,
        demo_fs_root=Path(__file__).parent / "demo_sandbox",
    )

    def llm_complete(prompt: str) -> str:
        return engine.llm.invoke(prompt).content

    return AgentRuntime(registry=registry, planner_llm=llm_complete, answer_llm=llm_complete)
```

3. In `render_chat`, if `st.session_state.get("engine_mode") == "Agent"`:
   - call `runtime.run(prompt)`
   - show answer
   - expander for plan markdown
   - expander for trace markdown
   - download button for `json.dumps(result.trace_dict(), ensure_ascii=False, indent=2)`

Keep Classic RAG path unchanged (`query_stream`).

Create `demo_sandbox/README.txt` with one sample file for `fs.*` demos:

```text
This sandbox proves the agent kernel can load non-KB plugins.
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_agent_ui_helpers.py tests/test_app_entrypoint.py -q`
Expected: PASS (update app entrypoint test only if imports break)

Manual smoke: `streamlit run app.py --server.port 8503` → switch Agent → ask「什么是 RAG？」→ confirm grounding/plan/trace visible.

- [ ] **Step 5: Commit**

```bash
git add agent/ui_helpers.py app.py demo_sandbox/README.txt tests/test_agent_ui_helpers.py
git commit -m "feat(ui): add Agent mode with plan, Evidence Trace, and JSON export"
```

---

### Task 9: Eval harness (RAG vs Agent)

**Files:**
- Create: `eval/gold_set.json`
- Create: `eval/run_compare.py`
- Test: `tests/test_eval_metrics.py`

- [ ] **Step 1: Write failing metric test**

```python
# tests/test_eval_metrics.py
from eval.metrics import citation_coverage, hedge_rate


def test_citation_coverage():
    answer = "RAG combines retrieval and generation [a.md]."
    sources = [{"source_file": "a.md"}]
    assert citation_coverage(answer, sources) == 1.0


def test_hedge_rate_detects_insufficient_evidence():
    assert hedge_rate("证据不足，无法确定") == 1.0
    assert hedge_rate("明确结论") == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_eval_metrics.py -q`
Expected: FAIL with import error

- [ ] **Step 3: Implement metrics + gold set + runner**

```python
# eval/metrics.py
from __future__ import annotations

from typing import Dict, List


def citation_coverage(answer: str, sources: List[Dict]) -> float:
    if not sources:
        return 0.0
    hits = 0
    for src in sources:
        name = str(src.get("source_file", ""))
        if name and name in answer:
            hits += 1
    return hits / max(len(sources), 1)


def hedge_rate(answer: str) -> float:
    markers = ["证据不足", "无法确定", "不确定", "missing evidence", "insufficient"]
    return 1.0 if any(m.lower() in answer.lower() for m in markers) else 0.0
```

```json
{
  "items": [
    {"id": "q1", "question": "什么是 RAG？", "must_cite_substring": ".md", "notes": "learn"},
    {"id": "q2", "question": "LoRA 微调实验怎么复现？", "must_cite_substring": ".md", "notes": "experiment"},
    {"id": "q3", "question": "Transformer 怎么学？", "must_cite_substring": ".md", "notes": "learn"},
    {"id": "q4", "question": "知识库增量索引的流程是什么？", "must_cite_substring": ".md", "notes": "workflow"},
    {"id": "q5", "question": "为什么选择 Chroma 做向量库？", "must_cite_substring": ".md", "notes": "decision"},
    {"id": "q6", "question": "MMR 检索有什么用？", "must_cite_substring": ".md", "notes": "learn"},
    {"id": "q7", "question": "Obsidian 双向链接如何参与检索？", "must_cite_substring": ".md", "notes": "explore"},
    {"id": "q8", "question": "实验笔记和 skill 笔记有什么区别？", "must_cite_substring": ".md", "notes": "learn"},
    {"id": "q9", "question": "如何做查询改写多路召回？", "must_cite_substring": ".md", "notes": "workflow"},
    {"id": "q10", "question": "知识图谱检索失败时系统应如何降级？", "must_cite_substring": ".md", "notes": "decision"}
  ]
}
```

Locally replace questions with real KB-specific prompts when available; keep these 10 as CI-safe seeds.

```python
# eval/run_compare.py
"""Compare Classic RAG vs Agent on gold_set.json. Requires configured LLM + index."""

from __future__ import annotations

import json
from pathlib import Path

from eval.metrics import citation_coverage, hedge_rate


def summarize(rows):
    if not rows:
        return {}
    n = len(rows)
    return {
        "n": n,
        "avg_citation_coverage": sum(r["citation_coverage"] for r in rows) / n,
        "hedge_rate": sum(r["hedge_rate"] for r in rows) / n,
        "avg_steps": sum(r.get("steps", 0) for r in rows) / n,
    }


def main():
    gold = json.loads(Path("eval/gold_set.json").read_text(encoding="utf-8"))
    # Lazy import real engine only when run as script
    print("Load your engine and fill rows for rag/agent modes.")
    print("Expected output: JSON table with summarize(rag_rows) vs summarize(agent_rows).")
    print(json.dumps({"gold_items": len(gold.get("items", []))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

Also add `eval/__init__.py` empty file.

Expand `run_compare.py` during implementation to actually call `ResearchRAGEngine.query` and `AgentRuntime.run` when vectorstore is available; keep metrics pure for unit tests.

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_eval_metrics.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/ tests/test_eval_metrics.py
git commit -m "feat(eval): add citation/hedge metrics and gold set scaffold"
```

---

### Task 10: README + resume bullets + final verification

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-08-17-research-agent-kernel-design.md` (status → Implemented) only if accurate after coding

- [ ] **Step 1: Update README sections**

Add:

```markdown
## Agent 模式（Planner–Executor）

- 引擎切换：Classic RAG | Agent
- Knowledge-Grounded Planning：规划前先检索并注入意图先验
- Evidence Trace：逐步工具调用、来源与重规划门控
- 插件：`research_kb`（默认）+ `demo_fs`（沙箱，证明可插拔）

### 简历要点（可删减）

- 设计可插拔 Planner–Executor Agent 内核，科研知识库与沙箱文件系统以 Plugin 注册
- 实现 Knowledge-Grounded Planning：检索与意图先验约束计划，降低空想步骤
- 实现 Evidence Trace 与重规划预算，支持可解释演示，并与 Classic RAG 做引用覆盖对比
```

- [ ] **Step 2: Full test suite**

Run: `python -m pytest tests/ -q`
Expected: all PASS (including pre-existing 28 + new agent/eval tests)

- [ ] **Step 3: Manual demo checklist**

1. Classic RAG still answers
2. Agent shows grounding + plan + trace
3. Trace JSON downloads
4. `fs.list` usable when planner chooses demo tools (optional prompt: 「列出 demo_sandbox 文件」)

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: document Agent mode, plugins, and resume narrative"
```

---

## Spec coverage checklist

| Spec requirement | Task |
|---|---|
| ToolSpec + registry + confirm gating | Task 1 |
| Evidence Trace schema/export | Task 2 |
| `demo_fs` stub plugin | Task 3 |
| `research_kb` tools | Task 4 |
| Knowledge-Grounded Planning + validate order | Task 5 |
| Critique decisions | Task 6 |
| Runtime budgets/retry/replan | Task 7 |
| Streamlit Agent UI + JSON export | Task 8 |
| Gold set + RAG vs Agent metrics | Task 9 |
| README / resume bullets | Task 10 |
| Classic RAG compatibility preserved | Task 8 (unchanged path) |
| No default vault write tools | Task 1+4 (`requires_confirm`, no write tools registered) |

## Self-review notes

- No TBD placeholders in task steps
- Types (`PlanStep`, `TraceStep`, `Decision`) consistent across tasks
- TDD order preserved per task
- Additive `agent/` package avoids rewriting `rag_engine.py`
