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
        out = dict(result)
        out.setdefault("ok", True)
        out.setdefault("sources", [])
        return out
