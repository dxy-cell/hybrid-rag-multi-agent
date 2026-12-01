from typing import Dict, List, TypedDict


class AgentState(TypedDict):
    query: str
    rewritten_query: str
    route: str                # "rag" | "direct"
    documents: List[Dict]
    relevance_ok: bool
    retry_count: int
    answer: str
    citations: List[str]
    cloud_tokens: int
