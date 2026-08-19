from __future__ import annotations

import json
from typing import List

from agent.types import Plan, TraceStep


def format_plan_markdown(plan: Plan) -> str:
    lines = [f"**Intent:** `{plan.intent}`", "", "**Grounding:**"]
    if plan.grounding_preview:
        lines.extend(f"- {g}" for g in plan.grounding_preview)
    else:
        lines.append("- (none)")
    lines.extend(["", "**Plan:**"])
    for i, step in enumerate(plan.steps, 1):
        lines.append(
            f"{i}. `{step.tool}` args=`{json.dumps(step.args, ensure_ascii=False)}` "
            f"needs_evidence={step.needs_evidence}"
        )
    return "\n".join(lines)


def format_trace_markdown(trace: List[TraceStep]) -> str:
    lines = ["**Evidence Trace:**"]
    for step in trace:
        status = "OK" if step.ok else "FAIL"
        lines.append(
            f"- #{step.step_id} [{step.phase}] `{step.tool}` {status} "
            f"{step.latency_ms}ms decision={step.decision}"
        )
        if step.observation_preview:
            lines.append(f"  - obs: {step.observation_preview[:200]}")
    return "\n".join(lines)
