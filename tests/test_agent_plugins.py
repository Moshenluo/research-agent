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
