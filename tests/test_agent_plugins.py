import shutil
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


def test_demo_fs_read_succeeds_with_relative_root():
    root = Path("rel_sandbox_demo")
    try:
        root.mkdir(parents=True, exist_ok=True)
        (root / "note.txt").write_text("hello relative", encoding="utf-8")
        registry = ToolRegistry()
        register_demo_fs(registry, root=root)

        result = registry.call("fs.read", {"relative_path": "note.txt"})
        assert result["ok"] is True
        assert result["content"] == "hello relative"
    finally:
        shutil.rmtree(root, ignore_errors=True)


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
