from __future__ import annotations

from typing import List

from agent.types import Decision, TraceStep


def critique_run(goal: str, trace: List[TraceStep], answer_draft: str = "") -> Decision:
    sources = [s for step in trace for s in step.sources]
    failed = any(not step.ok for step in trace)
    if failed:
        return "replan"
    if not sources and answer_draft.strip():
        return "retrieve_more"
    if not sources:
        return "retrieve_more"
    return "continue"
