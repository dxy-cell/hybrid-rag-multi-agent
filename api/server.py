import json
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from graph.workflow import build_app

app = FastAPI(title="Hybrid-RAG Multi-Agent API")
graph_app = build_app()


class ChatRequest(BaseModel):
    query: str
    thread_id: str = "default-session"


@app.get("/health")
def health():
    return {"status": "ok"}


async def _event_stream(req: ChatRequest) -> AsyncGenerator[str, None]:
    config = {"configurable": {"thread_id": req.thread_id}}
    inputs = {"query": req.query}

    for event in graph_app.stream(inputs, config=config, stream_mode="updates"):
        for node_name, node_output in event.items():
            payload = {"node": node_name}
            if node_name == "generate":
                payload["answer"] = node_output.get("answer", "")
                payload["citations"] = node_output.get("citations", [])
                payload["cloud_tokens"] = node_output.get("cloud_tokens", 0)
            elif node_name == "route":
                payload["route"] = node_output.get("route")
            elif node_name == "retrieve":
                payload["num_docs"] = len(node_output.get("documents", []))
            elif node_name == "grade":
                payload["relevance_ok"] = node_output.get("relevance_ok")
                payload["rewritten_query"] = node_output.get("rewritten_query")
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    return StreamingResponse(_event_stream(req), media_type="text/event-stream")

from pydantic import BaseModel
from graph.nodes import get_retriever

class RetrieveRequest(BaseModel):
    query: str

@app.post("/retrieve")
def retrieve_only(req: RetrieveRequest):
    docs = get_retriever().retrieve(req.query, mode="hybrid")
    return {"documents": docs}