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
