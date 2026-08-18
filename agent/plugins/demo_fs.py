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
    root = root.resolve()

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
