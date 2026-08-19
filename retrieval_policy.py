"""Intent classification and retrieval planning for research KB queries."""

from typing import List, Optional, Tuple

RetrievalStrategy = Optional[List[Tuple[str, int]]]


INTENT_RETRIEVAL_STRATEGY = {
    "learn": [("knowledge", 3), ("source", 2), ("daily", 1)],
    "experiment": [("experiment", 3), ("skill", 2), ("knowledge", 1)],
    "decision": [("daily", 3), ("knowledge", 2)],
    "workflow": [("skill", 3), ("template", 2), ("knowledge", 1)],
    "explore": [("knowledge", 3), ("map", 1), ("source", 1)],
    "general": None,
}


def classify_intent(query: str) -> str:
    """
    Classify a query into a retrieval intent.

    Intents:
    - learn: learning concepts or routes
    - experiment: running, reproducing, or training experiments
    - decision: reasoning over choices or candidates
    - workflow: procedural questions
    - explore: brainstorming and discovery
    - general: fallback
    """
    learn_keywords = ["怎么学", "学习路线", "学习地图", "怎么理解", "什么是", "解释", "概念"]
    experiment_keywords = ["实验", "复现", "训练", "微调", "跑通", "smoke test"]
    decision_keywords = ["为什么", "决策", "选择", "入库", "评分", "候选"]
    workflow_keywords = ["怎么做", "流程", "工作流", "skill", "模板", "步骤"]
    explore_keywords = ["有什么", "创意", "idea", "想法", "灵感", "推荐"]

    query_lower = query.lower()

    for kw in experiment_keywords:
        if kw in query_lower:
            return "experiment"
    for kw in workflow_keywords:
        if kw in query_lower:
            return "workflow"
    for kw in decision_keywords:
        if kw in query_lower:
            return "decision"
    for kw in learn_keywords:
        if kw in query_lower:
            return "learn"
    for kw in explore_keywords:
        if kw in query_lower:
            return "explore"

    return "general"


def retrieval_strategy(intent: str) -> RetrievalStrategy:
    """Return the note-type retrieval plan for an intent."""
    return INTENT_RETRIEVAL_STRATEGY.get(intent, None)
