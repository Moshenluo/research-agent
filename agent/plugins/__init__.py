from __future__ import annotations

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
