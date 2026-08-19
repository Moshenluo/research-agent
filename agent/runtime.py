from __future__ import annotations

import time
import uuid
from typing import Callable, List, Optional

import config
from agent.critique import critique_run
from agent.planner import KnowledgeGroundedPlanner
from agent.registry import ToolRegistry
from agent.trace import TraceStore
from agent.types import AgentRunResult, Plan, PlanStep, TraceStep

LLMComplete = Callable[[str], str]


class AgentRuntime:
    def __init__(
        self,
        registry: ToolRegistry,
        planner_llm: LLMComplete,
        answer_llm: LLMComplete,
        max_steps: Optional[int] = None,
        max_replans: Optional[int] = None,
        tool_retries: Optional[int] = None,
    ):
        self.registry = registry
        self.planner = KnowledgeGroundedPlanner(
            registry,
            planner_llm,
            ground_top_k=int(getattr(config, "AGENT_GROUND_TOP_K", 3)),
        )
        self.answer_llm = answer_llm
        self.max_steps = max_steps if max_steps is not None else int(getattr(config, "AGENT_MAX_STEPS", 12))
        self.max_replans = max_replans if max_replans is not None else int(getattr(config, "AGENT_MAX_REPLANS", 2))
        self.tool_retries = tool_retries if tool_retries is not None else int(getattr(config, "AGENT_TOOL_RETRIES", 1))

    def run(self, goal: str) -> AgentRunResult:
        run_id = str(uuid.uuid4())
        trace = TraceStore()
        replans = 0
        plan = self.planner.plan(goal)
        self._log_grounding(trace, plan)

        step_count = 0
        observations: List[str] = []

        while True:
            for step in plan.steps:
                if step.tool == "finalize":
                    break
                if step_count >= self.max_steps:
                    break
                step_count += 1
                obs = self._execute_step(step, trace, step_count)
                if obs:
                    observations.append(obs)

            answer = self._finalize(goal, plan, observations, trace)
            decision = critique_run(goal, trace.list(), answer_draft=answer)

            if decision == "continue" or decision == "stop":
                return AgentRunResult(
                    answer=answer,
                    intent=plan.intent,
                    plan=plan,
                    trace=trace.list(),
                    sources=trace.collect_sources(),
                    run_id=run_id,
                )

            if decision in {"retrieve_more", "replan"}:
                if replans >= self.max_replans or step_count >= self.max_steps:
                    limited = answer + "\n\n⚠️ 证据或步数预算不足，以上为部分回答。"
                    return AgentRunResult(
                        answer=limited,
                        intent=plan.intent,
                        plan=plan,
                        trace=trace.list(),
                        sources=trace.collect_sources(),
                        run_id=run_id,
                    )
                replans += 1
                if "kb.search" in {s.name for s in self.registry.list_specs()}:
                    forced = PlanStep(tool="kb.search", args={"query": goal, "top_k": 5}, needs_evidence=True)
                    step_count += 1
                    obs = self._execute_step(forced, trace, step_count)
                    if obs:
                        observations.append(obs)
                plan = self.planner.plan(goal)
                continue

            return AgentRunResult(
                answer=answer,
                intent=plan.intent,
                plan=plan,
                trace=trace.list(),
                sources=trace.collect_sources(),
                run_id=run_id,
            )

    def _log_grounding(self, trace: TraceStore, plan: Plan) -> None:
        trace.append(
            TraceStep(
                step_id=0,
                phase="ground",
                tool="kb.search" if plan.grounding_preview else None,
                args={},
                ok=True,
                latency_ms=0,
                observation_preview="\n".join(plan.grounding_preview)[:500],
                sources=[],
                support_score=1.0 if plan.grounding_preview else 0.0,
                decision="continue",
            )
        )

    def _execute_step(self, step: PlanStep, trace: TraceStore, step_id: int) -> str:
        attempts = 0
        last_err = ""
        while attempts <= self.tool_retries:
            attempts += 1
            started = time.time()
            try:
                result = self.registry.call(step.tool, step.args)
                latency = int((time.time() - started) * 1000)
                preview = str(result.get("results") or result.get("content") or result.get("context") or result)[:400]
                trace.append(
                    TraceStep(
                        step_id=step_id,
                        phase="execute",
                        tool=step.tool,
                        args=step.args,
                        ok=bool(result.get("ok", True)),
                        latency_ms=latency,
                        observation_preview=preview,
                        sources=list(result.get("sources") or []),
                        support_score=1.0 if result.get("sources") else 0.0,
                        decision="continue",
                    )
                )
                return preview
            except Exception as exc:  # noqa: BLE001 - surface tool failures into trace
                last_err = str(exc)
                if attempts <= self.tool_retries:
                    continue
                latency = int((time.time() - started) * 1000)
                trace.append(
                    TraceStep(
                        step_id=step_id,
                        phase="execute",
                        tool=step.tool,
                        args=step.args,
                        ok=False,
                        latency_ms=latency,
                        observation_preview=last_err,
                        sources=[],
                        support_score=0.0,
                        decision="replan",
                    )
                )
                return ""
        return ""

    def _finalize(self, goal: str, plan: Plan, observations: List[str], trace: TraceStore) -> str:
        sources = trace.collect_sources()
        prompt = (
            f"Answer the user goal using only the observations and cite source files.\n"
            f"Goal: {goal}\n"
            f"Intent: {plan.intent}\n"
            f"Grounding:\n" + "\n".join(plan.grounding_preview) + "\n"
            f"Observations:\n" + "\n".join(observations) + "\n"
            f"Sources: {sources}\n"
            "If evidence is insufficient, say what is missing."
        )
        return self.answer_llm(prompt)
