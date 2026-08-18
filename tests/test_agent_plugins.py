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
