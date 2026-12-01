import json
import re
from typing import Dict

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import (
    CLOUD_LLM_API_KEY,
    CLOUD_LLM_BASE_URL,
    CLOUD_LLM_MODEL,
    LOCAL_LLM_API_KEY,
    LOCAL_LLM_BASE_URL,
    LOCAL_LLM_MODEL,
)
from graph.state import AgentState
from retrieval.hybrid_retriever import HybridRetriever

# L1-A: 高频直答意图（寒暄 + 通用写作/翻译/润色指令）
_DIRECT_PATTERN = re.compile(
    r"^(你好|您好|hi|hello|hey|早上好|晚上好|谢谢|再见|拜拜|介绍一下你|你是谁|你能做什么|你会什么)"
    r"|(翻译成|润色|周报|会议纪要|邮件结尾|回复邮件|帮我写|帮我拟|帮我起|写一段)",
    re.IGNORECASE,
)

# L1-B: 知识库强实体与核心领域术语（防止 1.7B 漏召回导致幻觉）
_RAG_ENTITY_PATTERN = re.compile(
    r"(WaveletKernelNet|HONAM|AnchorMoE|NodeGAM|NodeGA2M|"
    r"小波.*卷积核|连续小波.*卷积|高阶.*可加|锚点.*混合专家|基于锚点.*专家|"
    r"知识库里|那篇.*论文|论文里)",
    re.IGNORECASE,
)

# 精排置信度直通阈值：高于该分数直接跳过端侧 1.7B 自检与二次检索
RERANK_FAST_PASS_THRESHOLD = 0.70

# 精简 System Prompt，降低 1.7B 预填充延迟
_ROUTER_SYSTEM_PROMPT = (
    "你是端云协同系统的意图路由器。本地知识库仅包含三篇特定学术论文："
    "WaveletKernelNet（小波卷积核工业故障诊断）、HONAM（高阶神经可加模型）、AnchorMoE（锚点混合专家模型）。\n"
    "分类规则：\n"
    "- 输出 rag：问题明确涉及上述三篇论文、工业故障诊断/旋转机械、高阶可加模型、或锚点混合专家路由机制。\n"
    "- 输出 direct：所有其他问题，包括通用编程与计算机基础（Python/Git/SQL/Linux/Docker/HTTP/TCP/PyTorch/FastAPI/Redis/JSON/YAML/深度学习基础概念）、以及日常百科常识与效率方法。\n\n"
    "示例：\n"
    '用户：Python 中列表和字典的区别是什么？ -> {"route": "direct"}\n'
    '用户：PyTorch 中 eval() 和 no_grad() 有什么区别？ -> {"route": "direct"}\n'
    '用户：什么是通货膨胀？ -> {"route": "direct"}\n'
    '用户：一天应该睡几个小时比较合适？ -> {"route": "direct"}\n'
    '用户：工业振动信号诊断里把小波嵌入卷积有什么好处？ -> {"route": "rag"}\n'
    '用户：高阶可加神经网络和树模型对比结果如何？ -> {"route": "rag"}'
)


def _strip_think(text: str) -> str:
    """剥离 Qwen3 可能输出的思考过程（兼容无开标签的 </think> 截断情况）。"""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    return text.strip()


def _parse_json_safe(text: str, default: dict) -> dict:
    cleaned = _strip_think(text)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return default
    try:
        return json.loads(match.group(0))
    except Exception:
        return default


def _extract_total_tokens(resp) -> int:
    """兼容 LangChain usage_metadata 与 OpenAI response_metadata 提取总 Token 数。"""
    usage = getattr(resp, "usage_metadata", None) or {}
    if isinstance(usage, dict) and usage.get("total_tokens"):
        return int(usage["total_tokens"])
    meta_usage = (getattr(resp, "response_metadata", None) or {}).get("token_usage") or {}
    return int(meta_usage.get("total_tokens", 0))


# 端侧路由专用模型：启用 llama-server 语法约束解码（json_schema），严格输出 {"route": "direct"|"rag"}
local_router_llm = ChatOpenAI(
    base_url=LOCAL_LLM_BASE_URL,
    api_key=LOCAL_LLM_API_KEY,
    model=LOCAL_LLM_MODEL,
    temperature=0.0,
    max_tokens=16,
    http_client=httpx.Client(trust_env=False),
    extra_body={
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "route_decision",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "route": {"type": "string", "enum": ["direct", "rag"]}
                    },
                    "required": ["route"],
                    "additionalProperties": False,
                },
            },
        }
    },
)

# 端侧轻量模型：用于相关性判定与查询改写
local_fast_llm = ChatOpenAI(
    base_url=LOCAL_LLM_BASE_URL,
    api_key=LOCAL_LLM_API_KEY,
    model=LOCAL_LLM_MODEL,
    temperature=0.0,
    max_tokens=64,
    http_client=httpx.Client(trust_env=False),
)

# 端侧直答模型：用于日常寒暄与通用短答
local_chat_llm = ChatOpenAI(
    base_url=LOCAL_LLM_BASE_URL,
    api_key=LOCAL_LLM_API_KEY,
    model=LOCAL_LLM_MODEL,
    temperature=0.2,
    max_tokens=256,
    http_client=httpx.Client(trust_env=False),
)

# 云端主模型：用于复杂 RAG 综合与带引用生成
cloud_llm = ChatOpenAI(
    base_url=CLOUD_LLM_BASE_URL,
    api_key=CLOUD_LLM_API_KEY,
    model=CLOUD_LLM_MODEL,
    temperature=0.2,
    extra_body={"enable_thinking": False},
)

_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(use_reranker=True)
    return _retriever


def route_query(state: AgentState) -> Dict:
    """Cascaded Hybrid Router: L1 Entity/Intent Fast-Path (0 ms) + L2 GBNF Local 1.7B."""
    q = state["query"].strip()

    # L1 优先拦截明确的知识库实体（高召回优先，防幻觉）
    if _RAG_ENTITY_PATTERN.search(q):
        return {"route": "rag", "rewritten_query": q, "retry_count": 0}

    # L1 拦截高频寒暄与通用写作/翻译指令
    if _DIRECT_PATTERN.search(q):
        return {"route": "direct", "rewritten_query": q, "retry_count": 0}

    # L2 端侧 1.7B 约束解码语义兜底
    raw = local_router_llm.invoke(
        [
            SystemMessage(content=_ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=f"{q}\n/no_think"),
        ]
    ).content
    res = _parse_json_safe(raw, {"route": "rag"})
    route = "direct" if str(res.get("route", "")).lower() == "direct" else "rag"
    return {
        "route": route,
        "rewritten_query": q,
        "retry_count": 0,
    }


def retrieve_docs(state: AgentState) -> Dict:
    q = state.get("rewritten_query") or state["query"]
    docs = get_retriever().retrieve(q, mode="hybrid")
    return {"documents": docs}


def grade_and_rewrite(state: AgentState) -> Dict:
    """Confidence fast-pass + Local 1.7B grading & query rewriting."""
    docs = state.get("documents", [])
    current_q = state.get("rewritten_query", state["query"]).strip()

    if not docs:
        return {"relevance_ok": False, "retry_count": state.get("retry_count", 0) + 1}

    # 高置信度精排直通：Top-1 分数达标时直接放行，省去本地 LLM 判别与重复检索开销
    if float(docs[0].get("score", 0.0)) >= RERANK_FAST_PASS_THRESHOLD:
        return {
            "relevance_ok": True,
            "rewritten_query": current_q,
            "retry_count": state.get("retry_count", 0),
        }

    snippets = "\n".join([f"[{i+1}] {d['child_text'][:200]}" for i, d in enumerate(docs[:3])])
    prompt = (
        "判断以下检索片段是否包含回答用户问题的关键信息。"
        '请严格输出 JSON：{"relevant": true/false, "rewritten_query": "若不相关则给出更精准的检索词，否则留空"}\n'
        f"问题：{state['query']}\n"
        f"片段：\n{snippets}\n/no_think"
    )
    raw = local_fast_llm.invoke(prompt).content
    data = _parse_json_safe(raw, {"relevant": True, "rewritten_query": ""})

    relevant = bool(data.get("relevant", True))
    new_q = str(data.get("rewritten_query", "")).strip()

    if not relevant and (not new_q or new_q == current_q):
        relevant = True
        rewritten = current_q
    elif not relevant:
        rewritten = new_q
    else:
        rewritten = current_q

    return {
        "relevance_ok": relevant,
        "rewritten_query": rewritten,
        "retry_count": state.get("retry_count", 0) + (0 if relevant else 1),
    }


def generate_answer(state: AgentState) -> Dict:
    """Local 1.7B for direct chat; Cloud LLM for grounded RAG with citations."""
    if state.get("route") == "direct":
        raw = local_chat_llm.invoke(f"{state['query']}\n/no_think").content
        return {"answer": _strip_think(raw), "citations": [], "cloud_tokens": 0}

    docs = state.get("documents", [])
    context_blocks = []
    citations = []
    for idx, d in enumerate(docs, start=1):
        context_blocks.append(f"[{idx}] (来源: {d['source']})\n{d['text']}")
        citations.append(f"[{idx}] {d['source']} (score={d['score']:.3f})")

    context_str = "\n\n".join(context_blocks)
    prompt = (
        "你是一位严谨的技术研究助手。请严格依据下方提供的参考证据回答用户问题，"
        "在关键结论后使用 [1]、[2] 标注引用来源；若证据不足，请明确说明。\n\n"
        f"参考证据：\n{context_str}\n\n"
        f"用户问题：{state['query']}"
    )
    resp = cloud_llm.invoke(prompt)
    return {
        "answer": resp.content,
        "citations": citations,
        "cloud_tokens": _extract_total_tokens(resp),
    }