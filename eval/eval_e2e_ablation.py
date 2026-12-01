import json
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
from langchain_openai import ChatOpenAI

from config import (
    CLOUD_LLM_API_KEY,
    CLOUD_LLM_BASE_URL,
    CLOUD_LLM_MODEL,
)

STREAM_URL = "http://127.0.0.1:8000/chat/stream"
RETRIEVE_URL = "http://127.0.0.1:8000/retrieve"
REPORT_MD_PATH = Path("eval/ablation_report.md")
RESULTS_JSON_PATH = Path("eval/ablation_results.json")

# 16 条分层测试集：覆盖正则直答、端侧 1.7B 真实路由直答、标准论文 RAG、口语化/边界 RAG
TEST_CASES: List[Dict[str, str]] = [
    # 1. 正则快速通道 (2 条)
    {"category": "direct_regex", "query": "你好，介绍一下你能做什么", "expected_route": "direct"},
    {"category": "direct_regex", "query": "谢谢你的帮助，再见", "expected_route": "direct"},
    # 2. 端侧 1.7B 真实路由直答（不命中正则，5 条）
    {"category": "direct_llm", "query": "Python 中列表和元组的核心区别是什么？", "expected_route": "direct"},
    {"category": "direct_llm", "query": "HTTP 状态码 502 和 504 分别代表什么含义？", "expected_route": "direct"},
    {"category": "direct_llm", "query": "帮我写一句简短的英文邮件结尾致谢", "expected_route": "direct"},
    {"category": "direct_llm", "query": "解释一下 Git 中 merge 和 rebase 的主要差异", "expected_route": "direct"},
    {"category": "direct_llm", "query": "什么是 TCP 三次握手？用两句话概括", "expected_route": "direct"},
    # 3. 标准论文 RAG (6 条)
    {"category": "rag_standard", "query": "WaveletKernelNet 如何结合小波变换提升工业故障诊断的可解释性？", "expected_route": "rag"},
    {"category": "rag_standard", "query": "HONAM 相比传统 NAM 在高阶特征交互上有何改进？", "expected_route": "rag"},
    {"category": "rag_standard", "query": "对比一下 WaveletKernelNet 和 AnchorMoE 在可解释性设计上的核心区别", "expected_route": "rag"},
    {"category": "rag_standard", "query": "AnchorMoE 是如何通过锚点机制引导混合专家模型路由的？", "expected_route": "rag"},
    {"category": "rag_standard", "query": "HONAM 在表格数据集上与 NodeGAM 或 NodeGA2M 的性能对比结论是什么？", "expected_route": "rag"},
    {"category": "rag_standard", "query": "WaveletKernelNet 第一层卷积核的物理意义和参数化方式是什么？", "expected_route": "rag"},
    # 4. 边界/口语化 RAG 难例（测试低分自检与改写重检，3 条）
    {"category": "rag_hard", "query": "那篇用小波做卷积核的故障诊断论文，在噪声干扰下的鲁棒性表现怎么样？", "expected_route": "rag"},
    {"category": "rag_hard", "query": "高阶神经可加模型是怎么避免特征组合爆炸问题的？", "expected_route": "rag"},
    {"category": "rag_hard", "query": "混合专家模型里引入锚点后，对专家负载均衡和可解释性带来了什么影响？", "expected_route": "rag"},
]


def _extract_total_tokens(resp) -> int:
    usage = getattr(resp, "usage_metadata", None) or {}
    if isinstance(usage, dict) and usage.get("total_tokens"):
        return int(usage["total_tokens"])
    meta_usage = (getattr(resp, "response_metadata", None) or {}).get("token_usage") or {}
    return int(meta_usage.get("total_tokens", 0))


def run_edge_cloud_stream(query: str, thread_id: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    route = None
    answer = ""
    citations: List[str] = []
    nodes_visited: List[str] = []
    cloud_tokens = 0

    with httpx.Client(trust_env=False, timeout=180.0) as client:
        with client.stream(
            "POST",
            STREAM_URL,
            json={"query": query, "thread_id": thread_id},
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                event = json.loads(payload)
                node = event.get("node")
                if node:
                    nodes_visited.append(node)
                if node == "route":
                    route = event.get("route")
                elif node == "generate":
                    answer = event.get("answer", "")
                    citations = event.get("citations", [])
                    cloud_tokens = int(event.get("cloud_tokens", 0))

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return {
        "route": route,
        "nodes": nodes_visited,
        "retried": nodes_visited.count("retrieve") > 1,
        "latency_ms": elapsed_ms,
        "answer_chars": len(answer),
        "num_citations": len(citations),
        "cloud_called": route != "direct",
        "cloud_tokens": cloud_tokens,
    }


def run_cloud_only_baseline(query: str, cloud_llm: ChatOpenAI) -> Dict[str, Any]:
    """全云端基线：复用服务端检索器 + 与端云协同完全一致的 RAG Prompt。"""
    t0 = time.perf_counter()
    with httpx.Client(trust_env=False, timeout=60.0) as client:
        resp = client.post(RETRIEVE_URL, json={"query": query})
        resp.raise_for_status()
        docs = resp.json()["documents"]

    context_str = "\n\n".join(
        [f"[{i+1}] (来源: {d['source']})\n{d['text']}" for i, d in enumerate(docs)]
    )
    prompt = (
        "你是一位严谨的技术研究助手。请严格依据下方提供的参考证据回答用户问题，"
        "在关键结论后使用 [1]、[2] 标注引用来源；若证据不足，请明确说明。\n\n"
        f"参考证据：\n{context_str}\n\n"
        f"用户问题：{query}"
    )
    llm_resp = cloud_llm.invoke(prompt)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return {
        "latency_ms": elapsed_ms,
        "answer_chars": len(llm_resp.content),
        "cloud_called": True,
        "cloud_tokens": _extract_total_tokens(llm_resp),
    }


def _avg(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _pct_change(edge_val: float, cloud_val: float) -> str:
    if cloud_val == 0:
        return "N/A"
    diff = (edge_val - cloud_val) / cloud_val * 100
    return f"{diff:+.1f}%"


def export_markdown_report(
    edge_results: List[Dict[str, Any]],
    cloud_results: List[Dict[str, Any]],
    summary: Dict[str, Any],
) -> None:
    lines = [
        "# 端云协同 Agentic RAG 消融评测报告",
        "",
        f"- **测试集规模**：{summary['total']} 条（`direct_regex`: 2, `direct_llm`: 5, `rag_standard`: 6, `rag_hard`: 3）",
        f"- **触发改写重检次数**：{summary['retry_count']} 次",
        "",
        "## 1. 核心消融指标汇总",
        "",
        "| 评测指标 | Cloud-Only (全云端基线) | Edge-Cloud (端云协同) | 收益 / 变化 |",
        "| :--- | :---: | :---: | :---: |",
        f"| **总路由准确率 (Routing Accuracy)** | — | **{summary['route_acc']:.1f}%** ({summary['route_correct_cnt']}/{summary['total']}) | — |",
        f"| **端侧 1.7B 真实路由准确率 (`direct_llm`)** | — | **{summary['direct_llm_acc']:.1f}%** ({summary['direct_llm_ok']}/{summary['direct_llm_total']}) | 无正则兜底 |",
        f"| **Direct 分支平均延迟** | {summary['cloud_direct_ms']:.1f} ms | **{summary['edge_direct_ms']:.1f} ms** | **{_pct_change(summary['edge_direct_ms'], summary['cloud_direct_ms'])}** |",
        f"| **RAG 分支平均延迟** | {summary['cloud_rag_ms']:.1f} ms | **{summary['edge_rag_ms']:.1f} ms** | {_pct_change(summary['edge_rag_ms'], summary['cloud_rag_ms'])} |",
        f"| **端到端综合平均延迟** | {summary['cloud_all_ms']:.1f} ms | **{summary['edge_all_ms']:.1f} ms** | **{_pct_change(summary['edge_all_ms'], summary['cloud_all_ms'])}** |",
        f"| **云端 API 调用次数** | {summary['cloud_only_calls']} 次 | **{summary['edge_cloud_calls']} 次** | **节省 {summary['call_saved_pct']:.1f}%** |",
        f"| **云端 Token 总消耗** | {summary['cloud_tokens']} | **{summary['edge_tokens']}** | **节省 {summary['token_saved_pct']:.1f}%** |",
        "",
        "## 2. 逐条明细",
        "",
        "| # | 类别 | 期望路由 | 实际路由 | 重检 | Edge 延迟 (ms) | Cloud 延迟 (ms) | Edge Cloud Tokens | Cloud-Only Tokens |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for idx, (e, c) in enumerate(zip(edge_results, cloud_results), start=1):
        ok_mark = "✅" if e["route_correct"] else "❌"
        retry_mark = "是" if e["retried"] else "否"
        lines.append(
            f"| {idx} | `{e['category']}` | `{e['expected_route']}` | `{e['route']}` {ok_mark} | "
            f"{retry_mark} | {e['latency_ms']:.1f} | {c['latency_ms']:.1f} | "
            f"{e['cloud_tokens']} | {c['cloud_tokens']} |"
        )

    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print("Warming up retriever on server...")
    with httpx.Client(trust_env=False, timeout=120.0) as client:
        client.post(RETRIEVE_URL, json={"query": "warmup"})

    edge_results = []
    for idx, case in enumerate(TEST_CASES, start=1):
        res = run_edge_cloud_stream(case["query"], thread_id=f"ablation-v2-{idx}")
        res["category"] = case["category"]
        res["query"] = case["query"]
        res["expected_route"] = case["expected_route"]
        res["route_correct"] = res["route"] == case["expected_route"]
        edge_results.append(res)
        print(
            f"[Edge-Cloud #{idx:02d} | {case['category']}] route={res['route']} "
            f"(ok={res['route_correct']}, retry={res['retried']}) | "
            f"latency={res['latency_ms']:.1f} ms | cloud_tokens={res['cloud_tokens']}"
        )

    cloud_llm = ChatOpenAI(
        base_url=CLOUD_LLM_BASE_URL,
        api_key=CLOUD_LLM_API_KEY,
        model=CLOUD_LLM_MODEL,
        temperature=0.2,
        extra_body={"enable_thinking": False},
    )

    cloud_results = []
    for idx, case in enumerate(TEST_CASES, start=1):
        res = run_cloud_only_baseline(case["query"], cloud_llm)
        res["category"] = case["category"]
        res["expected_route"] = case["expected_route"]
        cloud_results.append(res)
        print(
            f"[Cloud-Only #{idx:02d} | {case['category']}] "
            f"latency={res['latency_ms']:.1f} ms | cloud_tokens={res['cloud_tokens']}"
        )

    total = len(TEST_CASES)
    route_correct_cnt = sum(1 for r in edge_results if r["route_correct"])
    direct_llm_cases = [r for r in edge_results if r["category"] == "direct_llm"]
    direct_llm_ok = sum(1 for r in direct_llm_cases if r["route_correct"])

    edge_cloud_calls = sum(1 for r in edge_results if r["cloud_called"])
    cloud_only_calls = sum(1 for r in cloud_results if r["cloud_called"])
    edge_tokens = sum(r["cloud_tokens"] for r in edge_results)
    cloud_tokens = sum(r["cloud_tokens"] for r in cloud_results)

    summary = {
        "total": total,
        "route_correct_cnt": route_correct_cnt,
        "route_acc": route_correct_cnt / total * 100,
        "direct_llm_ok": direct_llm_ok,
        "direct_llm_total": len(direct_llm_cases),
        "direct_llm_acc": (direct_llm_ok / len(direct_llm_cases) * 100) if direct_llm_cases else 0.0,
        "retry_count": sum(1 for r in edge_results if r["retried"]),
        "edge_direct_ms": _avg([r["latency_ms"] for r in edge_results if r["expected_route"] == "direct"]),
        "cloud_direct_ms": _avg([r["latency_ms"] for r in cloud_results if r["expected_route"] == "direct"]),
        "edge_rag_ms": _avg([r["latency_ms"] for r in edge_results if r["expected_route"] == "rag"]),
        "cloud_rag_ms": _avg([r["latency_ms"] for r in cloud_results if r["expected_route"] == "rag"]),
        "edge_all_ms": _avg([r["latency_ms"] for r in edge_results]),
        "cloud_all_ms": _avg([r["latency_ms"] for r in cloud_results]),
        "edge_cloud_calls": edge_cloud_calls,
        "cloud_only_calls": cloud_only_calls,
        "call_saved_pct": (cloud_only_calls - edge_cloud_calls) / cloud_only_calls * 100,
        "edge_tokens": edge_tokens,
        "cloud_tokens": cloud_tokens,
        "token_saved_pct": ((cloud_tokens - edge_tokens) / cloud_tokens * 100) if cloud_tokens > 0 else 0.0,
    }

    export_markdown_report(edge_results, cloud_results, summary)
    RESULTS_JSON_PATH.write_text(
        json.dumps({"summary": summary, "edge": edge_results, "cloud": cloud_results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== Ablation Summary (16 Cases) ===")
    print(f"Routing Accuracy            : {summary['route_acc']:.1f}% ({route_correct_cnt}/{total})")
    print(f"Direct-LLM Routing Accuracy : {summary['direct_llm_acc']:.1f}% ({direct_llm_ok}/{len(direct_llm_cases)})")
    print(f"RAG Rewrite Retries         : {summary['retry_count']}")
    print(f"Direct Mean Latency (E vs C): {summary['edge_direct_ms']:.1f} ms vs {summary['cloud_direct_ms']:.1f} ms")
    print(f"RAG Mean Latency    (E vs C): {summary['edge_rag_ms']:.1f} ms vs {summary['cloud_rag_ms']:.1f} ms")
    print(f"Overall Mean Latency(E vs C): {summary['edge_all_ms']:.1f} ms vs {summary['cloud_all_ms']:.1f} ms")
    print(f"Cloud API Calls Saved       : {cloud_only_calls - edge_cloud_calls}/{cloud_only_calls} ({summary['call_saved_pct']:.1f}%)")
    print(f"Cloud Tokens Saved          : {cloud_tokens - edge_tokens}/{cloud_tokens} ({summary['token_saved_pct']:.1f}%)")
    print(f"\nReport exported to: {REPORT_MD_PATH} & {RESULTS_JSON_PATH}")


if __name__ == "__main__":
    main()