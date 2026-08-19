from __future__ import annotations

from typing import Any, Dict, List

from agent.types import TraceStep


class TraceStore:
    def __init__(self):
        self._steps: List[TraceStep] = []

    def append(self, step: TraceStep) -> None:
        self._steps.append(step)

    def list(self) -> List[TraceStep]:
        return list(self._steps)

    def export(self) -> List[Dict[str, Any]]:
        return [s.to_dict() for s in self._steps]

    def collect_sources(self) -> List[Dict[str, Any]]:
        seen = set()
        out: List[Dict[str, Any]] = []
        for step in self._steps:
            for src in step.sources:
                key = (src.get("source_file"), src.get("chunk_index"))
                if key in seen:
                    continue
                seen.add(key)
                out.append(src)
        return out
