import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from config import MAX_RETRIES, SQLITE_DB_PATH
from graph.nodes import generate_answer, grade_and_rewrite, retrieve_docs, route_query
from graph.state import AgentState


def _route_after_intent(state: AgentState) -> str:
    return "generate" if state.get("route") == "direct" else "retrieve"


def _route_after_grade(state: AgentState) -> str:
    if state.get("relevance_ok", True):
        return "generate"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "generate"
    return "retrieve"


def build_app():
    workflow = StateGraph(AgentState)
    workflow.add_node("route", route_query)
    workflow.add_node("retrieve", retrieve_docs)
    workflow.add_node("grade", grade_and_rewrite)
    workflow.add_node("generate", generate_answer)

    workflow.set_entry_point("route")
    workflow.add_conditional_edges(
        "route", _route_after_intent, {"retrieve": "retrieve", "generate": "generate"}
    )
    workflow.add_edge("retrieve", "grade")
    workflow.add_conditional_edges(
        "grade", _route_after_grade, {"retrieve": "retrieve", "generate": "generate"}
    )
    workflow.add_edge("generate", END)

    conn = sqlite3.connect(str(SQLITE_DB_PATH), check_same_thread=False)
    memory = SqliteSaver(conn)
    return workflow.compile(checkpointer=memory)
