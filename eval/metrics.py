from __future__ import annotations

from typing import Dict, List


def citation_coverage(answer: str, sources: List[Dict]) -> float:
    if not sources:
        return 0.0
    hits = 0
    for src in sources:
        name = str(src.get("source_file", ""))
        if name and name in answer:
            hits += 1
    return hits / max(len(sources), 1)


def hedge_rate(answer: str) -> float:
    markers = ["证据不足", "无法确定", "不确定", "missing evidence", "insufficient"]
    return 1.0 if any(m.lower() in answer.lower() for m in markers) else 0.0
