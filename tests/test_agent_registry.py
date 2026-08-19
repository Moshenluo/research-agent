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


def test_call_does_not_mutate_handler_return_dict():
    registry = ToolRegistry()
    shared = {"text": "hi"}

    def echo() -> dict:
        return shared

    registry.register(
        ToolSpec(
            name="echo",
            description="echo text",
            schema={"type": "object", "properties": {}},
            side_effect="read",
            cost=1,
        ),
        echo,
    )

    result = registry.call("echo", {})
    assert result["ok"] is True
    assert result["sources"] == []
    assert "ok" not in shared
    assert "sources" not in shared
