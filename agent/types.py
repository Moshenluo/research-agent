from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional


SideEffect = Literal["read", "write", "external"]
Decision = Literal["continue", "retrieve_more", "replan", "stop"]


@dataclass
class ToolSpec:
    name: str
    description: str
    schema: Dict[str, Any]
    side_effect: SideEffect
    cost: int = 1
    requires_confirm: bool = False


@dataclass
class PlanStep:
    tool: str
    args: Dict[str, Any]
    success_criteria: str = ""
    needs_evidence: bool = False


@dataclass
class Plan:
    steps: List[PlanStep]
    intent: str = "general"
    grounding_preview: List[str] = field(default_factory=list)


@dataclass
class TraceStep:
    step_id: int
    phase: str
    tool: Optional[str]
    args: Dict[str, Any]
    ok: bool
    latency_ms: int
    observation_preview: str
    sources: List[Dict[str, Any]]
    support_score: float
    decision: Decision

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentRunResult:
    answer: str
    intent: str
    plan: Plan
    trace: List[TraceStep]
    sources: List[Dict[str, Any]]
    run_id: str

    def trace_dict(self) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in self.trace]
