# Research Agent Kernel Design

**Date:** 2026-08-17  
**Status:** Approved for planning  
**Goal:** Upgrade the existing Research KB RAG app into a general Planner–Executor agent kernel with a default research-KB plugin, suitable for a resume-ready demo in 1–2 weeks.

## Context

The current project is a Retrieve-then-Generate RAG pipeline (intent rules → vector recall → optional rewrite/rerank/KG → answer). It is strong as domain RAG, but not a general agent architecture.

Resume priorities:

1. **Primary:** General agent framework (planning, tools, multi-step control, observability)
2. **Secondary:** Research KB depth, product demo polish, vertical packaging

Constraints:

- Domain strategy: **generic kernel + default research KB plugin** (plus one stub plugin to prove plugability)
- Timeline: **1–2 weeks** to demo + resume narrative
- Architecture choice: **Planner–Executor** (not pure ReAct tutorial, not full multi-agent)

## Non-goals (2-week scope)

- Multi-agent chat room / swarm orchestration
- Long-running autonomous loops without user turns
- Writing back into the user's Obsidian vault by default
- A second full business plugin beyond a minimal stub
- Claiming invention of a new agent paradigm; innovations must be mechanisms that can be demonstrated and evaluated

## Architecture overview

```text
User Goal
    ↓
1. Ground   — light retrieval + intent prior (Knowledge-Grounded Planning input)
    ↓
2. Plan     — ordered steps: tool, args, success criteria, needs_evidence
    ↓
3. Execute  — run tools step-by-step; local ReAct recovery on step failure
    ↓
4. Critique — evidence gate; replan if needed (budgeted)
    ↓
5. Trace    — Evidence Trace timeline + cited final answer
```

Layers:

| Layer | Responsibility |
|---|---|
| Agent Kernel | Runtime state machine, planning, critique, budgets |
| Plugin Layer | Tool packs registered via a common contract |
| Existing domain code | `knowledge/*`, `retrieval_policy.py` become tool implementations |
| Compatibility | Classic RAG mode remains available via `rag_engine` |

## Core components

### AgentRuntime

- Owns one run (`run_id`)
- Drives Ground → Plan → Execute → Critique/Replan → Finalize
- Enforces budgets:
  - max steps default **12**
  - max replans per run **2**
  - per-step tool retry **1**

### ToolRegistry / Plugin contract

Each tool declares a `ToolSpec`:

- `name`
- `description`
- JSON `schema` for arguments
- `side_effect` (`read` | `write` | `external`)
- `cost` (relative; used for planning hints)
- `requires_confirm` (boolean)

Plugins register a set of tools. Kernel never imports plugin internals directly beyond the registry.

### Planner (Knowledge-Grounded Planning)

Before emitting a plan, the planner must:

1. Run a light `kb.search` (small top-k) when the research plugin is enabled
2. Apply intent prior from existing `retrieval_policy` (note-type quotas as planning hints)
3. Produce steps that declare `needs_evidence` when a conclusion depends on KB support
4. Avoid leading with “summarize conclusion” steps that have no prior retrieve/read

This is the primary technical differentiator versus a generic Planner–Executor tutorial.

### Executor + TraceStore

- Executes one plan step at a time
- On tool failure: retry once, then escalate to critique
- Writes structured Evidence Trace records per step
- Final answer must cite sources present in the trace

Trace step schema (JSON-serializable):

```json
{
  "step_id": 1,
  "phase": "execute",
  "tool": "kb.search",
  "args": {"query": "...", "top_k": 3},
  "ok": true,
  "latency_ms": 120,
  "observation_preview": "...",
  "sources": [{"source_file": "...", "chunk_index": 0}],
  "support_score": 0.0,
  "decision": "continue"
}
```

`decision` is one of: `continue` | `retrieve_more` | `replan` | `stop`.

### Critique / Replan gate

After steps (or on demand), critique decides:

- `continue`
- `retrieve_more`
- `replan`
- `stop`

If evidence is insufficient for a claimed conclusion, force retrieve/read tools rather than free-form summarization.

## Plugins

### `research_kb` (default)

Wrap existing capabilities:

- `kb.search` — semantic search with optional type filter
- `kb.read_note` — fetch note/chunk content by source
- `kb.expand_links` — Obsidian wikilink neighborhood expansion
- `kb.graph_query` — optional KG context when enabled
- `kb.list_by_type` — typed listing using existing metadata

Write tools against the real vault are **out of default scope** (`requires_confirm=true` and disabled unless explicitly enabled later).

### `demo_fs` (stub for generality)

Minimal sandbox plugin:

- `fs.list`
- `fs.read`

Operates only inside a sandboxed demo directory. Purpose: prove the kernel is not KB-only.

## UI / demo surface

Streamlit modes:

1. **Classic RAG** — existing behavior for regression and A/B comparison
2. **Agent** — shows:
   - grounding snippets (proof KGP ran)
   - plan cards
   - Evidence Trace timeline
   - final sources
   - export trace JSON for interview walkthrough

## Error handling and safety

- Tool exception → one retry → critique
- Evidence-insufficient conclusion → force retrieval tools
- Replan budget exhausted → stop with partial answer + explicit limitation
- Side-effect tools default to confirm/disabled in week-1–2 build
- No unbounded loops: hard step and replan caps

## Evaluation (resume-facing)

Minimal gold set: **10–20** research Q&A items sampled from the existing KB.

Compare Classic RAG vs Agent on:

- citation coverage (answer claims supported by retrieved sources)
- refusal / hedge rate when evidence missing
- average steps / latency (cost awareness)

Unit tests required for:

- ToolRegistry registration and dispatch
- KGP constraints (plan must include retrieve/read before conclude when needs_evidence)
- replan budget enforcement
- Evidence Trace schema validity

## Relationship to current codebase

| Existing | Role after upgrade |
|---|---|
| `knowledge/*` | Tool implementations behind `research_kb` |
| `retrieval_policy.py` | Planning prior / skill hints |
| `rag_engine.py` | Classic RAG compatibility path |
| `app.py` | Mode switch + Agent Trace panel |
| `prompt_builder.py` | Shared final-answer prompting where useful |

Prefer additive modules (e.g. `agent/` package) over rewriting the whole app.

## Two-week milestones

| Days | Deliverable |
|---|---|
| D1–3 | Runtime + Registry + `research_kb` tools wired |
| D4–7 | KGP Planner + Critique/Replan + TraceStore |
| D8–10 | Streamlit Agent panel + `demo_fs` stub |
| D11–14 | Gold-set eval + README/resume bullets + hardening |

## Resume narrative (draft)

- Built a pluggable Planner–Executor agent kernel; research KB and sandbox filesystem register as plugins
- Implemented Knowledge-Grounded Planning: retrieval and intent priors constrain plans before execution
- Shipped Evidence Trace with replan gating for explainable demos and measurable citation quality vs classic RAG

## Success criteria

- Interviewer can see a live Agent run with plan + trace + citations
- Switching plugins (KB vs `demo_fs`) does not require changing kernel code
- At least one gold-set comparison table exists (RAG vs Agent)
- Classic RAG mode still works
