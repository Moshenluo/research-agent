from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional

from retrieval_policy import classify_intent, retrieval_strategy
from agent.registry import ToolRegistry
from agent.types import Plan, PlanStep

LLMComplete = Callable[[str], str]

EVIDENCE_TOOLS = {"kb.search", "kb.read_note", "kb.list_by_type", "kb.expand_links", "kb.graph_query", "fs.read"}


def validate_plan(steps: List[PlanStep], available_tools: List[str]) -> List[PlanStep]:
    """Ensure needs_evidence plans retrieve before finalize."""
    cleaned = [s for s in steps if s.tool in available_tools or s.tool == "finalize"]
    if not cleaned:
        cleaned = [PlanStep(tool="kb.search", args={"query": ""}, needs_evidence=True)]

    needs = any(s.needs_evidence for s in cleaned) or any(s.tool == "finalize" for s in cleaned)
    first_evidence_idx = next((i for i, s in enumerate(cleaned) if s.tool in EVIDENCE_TOOLS), None)
    finalize_idx = next((i for i, s in enumerate(cleaned) if s.tool == "finalize"), None)

    if needs and (first_evidence_idx is None or (finalize_idx is not None and first_evidence_idx > finalize_idx)):
        query = ""
        for s in cleaned:
            if "query" in s.args:
                query = str(s.args["query"])
                break
        prefix = PlanStep(
            tool="kb.search" if "kb.search" in available_tools else available_tools[0],
            args={"query": query or "context"},
            success_criteria="retrieve supporting snippets",
            needs_evidence=True,
        )
        cleaned = [prefix] + [s for s in cleaned if s.tool != "finalize"]
        cleaned.append(PlanStep(tool="finalize", args={}, success_criteria="answer with citations", needs_evidence=True))
    return cleaned


class KnowledgeGroundedPlanner:
    def __init__(self, registry: ToolRegistry, llm_complete: LLMComplete, ground_top_k: int = 3):
        self.registry = registry
        self.llm_complete = llm_complete
        self.ground_top_k = ground_top_k

    def _ground(self, goal: str) -> List[str]:
        if "kb.search" not in {s.name for s in self.registry.list_specs()}:
            return []
        try:
            result = self.registry.call("kb.search", {"query": goal, "top_k": self.ground_top_k})
        except Exception:
            return []
        previews = []
        for item in result.get("results", [])[: self.ground_top_k]:
            previews.append(f"[{item.get('source_file','')}] {item.get('content','')[:180]}")
        return previews

    def plan(self, goal: str) -> Plan:
        intent = classify_intent(goal)
        strategy = retrieval_strategy(intent)
        grounding = self._ground(goal)
        tool_lines = [
            f"- {s.name}: {s.description} (cost={s.cost}, side_effect={s.side_effect})"
            for s in self.registry.list_specs()
        ]
        strategy_text = json.dumps(strategy, ensure_ascii=False) if strategy else "null"
        prompt = (
            "You are a planner for a research agent.\n"
            f"Goal: {goal}\n"
            f"Intent: {intent}\n"
            f"Intent retrieval prior: {strategy_text}\n"
            f"Grounding snippets:\n" + "\n".join(grounding) + "\n\n"
            "Available tools:\n" + "\n".join(tool_lines) + "\n\n"
            "Return ONLY JSON: {\"intent\": str, \"steps\":[{\"tool\":str,\"args\":dict,"
            "\"success_criteria\":str,\"needs_evidence\":bool}]}\n"
            "Rules: if the answer needs KB evidence, retrieve/read BEFORE finalize.\n"
            "You may use tool name \"finalize\" as the last step."
        )
        raw = self.llm_complete(prompt)
        steps = self._parse_steps(raw, goal)
        available = [s.name for s in self.registry.list_specs()] + ["finalize"]
        steps = validate_plan(steps, available)
        return Plan(steps=steps, intent=intent, grounding_preview=grounding)

    def _parse_steps(self, raw: str, goal: str) -> List[PlanStep]:
        try:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            data = json.loads(match.group(0) if match else raw)
            steps = []
            for item in data.get("steps", []):
                steps.append(
                    PlanStep(
                        tool=str(item.get("tool", "kb.search")),
                        args=dict(item.get("args") or {}),
                        success_criteria=str(item.get("success_criteria") or ""),
                        needs_evidence=bool(item.get("needs_evidence", True)),
                    )
                )
            if steps:
                return steps
        except Exception:
            pass
        return [
            PlanStep(tool="kb.search", args={"query": goal, "top_k": 5}, needs_evidence=True),
            PlanStep(tool="finalize", args={}, needs_evidence=True),
        ]
