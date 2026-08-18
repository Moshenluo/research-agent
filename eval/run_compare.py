"""Compare Classic RAG vs Agent on gold_set.json. Requires configured LLM + index."""

from __future__ import annotations

import json
from pathlib import Path

try:
    from eval.metrics import citation_coverage, hedge_rate
except ModuleNotFoundError:
    from metrics import citation_coverage, hedge_rate

ROOT = Path(__file__).resolve().parent.parent
GOLD_PATH = Path(__file__).resolve().parent / "gold_set.json"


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


def _row(answer: str, sources, steps: int = 0) -> dict:
    return {
        "citation_coverage": citation_coverage(answer, sources or []),
        "hedge_rate": hedge_rate(answer),
        "steps": steps,
    }


def _try_run_engines(items):
    rag_rows = []
    agent_rows = []
    try:
        from rag_engine import init_engine
        from agent.plugins import load_default_plugins
        from agent.registry import ToolRegistry
        from agent.runtime import AgentRuntime
    except Exception as exc:
        print(json.dumps({"engine_unavailable": str(exc)}, ensure_ascii=False))
        return rag_rows, agent_rows

    # Native access-violation crashes (e.g. on Windows) cannot be caught here; out of band.
    try:
        engine = init_engine(force_rebuild=False)
        if engine is None or not getattr(engine, "llm", None):
            print(json.dumps({"engine_unavailable": "vectorstore or LLM not ready"}, ensure_ascii=False))
            return rag_rows, agent_rows

        registry = ToolRegistry()
        load_default_plugins(
            registry,
            retriever=engine.retriever,
            graph=getattr(engine, "graph_service", None),
            demo_fs_root=ROOT / "demo_sandbox",
        )

        def llm_complete(prompt: str) -> str:
            return engine.llm.invoke(prompt).content

        runtime = AgentRuntime(registry=registry, planner_llm=llm_complete, answer_llm=llm_complete)

        for item in items:
            question = item["question"]
            rag = engine.query(question)
            rag_answer = rag.get("answer", "")
            rag_sources = rag.get("sources") or []
            normalized = [
                {"source_file": s.get("source_file") or s.get("file") or ""}
                for s in rag_sources
            ]
            rag_rows.append(_row(rag_answer, normalized, steps=1))

            agent = runtime.run(question)
            agent_rows.append(_row(agent.answer, agent.sources, steps=len(agent.trace)))
    except Exception as exc:
        print(json.dumps({"engine_unavailable": str(exc)}, ensure_ascii=False))
        return [], []

    return rag_rows, agent_rows


def main():
    gold = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    items = gold.get("items", [])
    rag_rows, agent_rows = _try_run_engines(items)
    print(
        json.dumps(
            {
                "gold_items": len(items),
                "classic_rag": summarize(rag_rows),
                "agent": summarize(agent_rows),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
