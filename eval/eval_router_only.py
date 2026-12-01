import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from graph.nodes import route_query

REPORT_MD_PATH = Path("eval/router_benchmark_report.md")
RESULTS_JSON_PATH = Path("eval/router_benchmark_results.json")

# 60 条分层路由评测集（30 direct + 30 rag）
ROUTER_TEST_CASES: List[Dict[str, str]] = [
    # ==================== 1. direct_regex (6 条) ====================
    {"category": "direct_regex", "query": "你好，介绍一下你能做什么", "expected": "direct"},
    {"category": "direct_regex", "query": "谢谢你的帮助，再见", "expected": "direct"},
    {"category": "direct_regex", "query": "早上好，今天有什么可以帮我？", "expected": "direct"},
    {"category": "direct_regex", "query": "你是谁？", "expected": "direct"},
    {"category": "direct_regex", "query": "Hi, what can you do?", "expected": "direct"},
    {"category": "direct_regex", "query": "拜拜，下次再聊", "expected": "direct"},

    # ==================== 2. direct_llm_tech (12 条：通用编程/计算机基础) ====================
    {"category": "direct_llm_tech", "query": "Python 中列表和元组的核心区别是什么？", "expected": "direct"},
    {"category": "direct_llm_tech", "query": "HTTP 状态码 502 和 504 分别代表什么含义？", "expected": "direct"},
    {"category": "direct_llm_tech", "query": "解释一下 Git 中 merge 和 rebase 的主要差异", "expected": "direct"},
    {"category": "direct_llm_tech", "query": "什么是 TCP 三次握手？用两句话概括", "expected": "direct"},
    {"category": "direct_llm_tech", "query": "Docker 镜像和容器之间是什么关系？", "expected": "direct"},
    {"category": "direct_llm_tech", "query": "SQL 中 INNER JOIN 和 LEFT JOIN 有什么不同？", "expected": "direct"},
    {"category": "direct_llm_tech", "query": "Linux 下怎么查看某个端口被哪个进程占用？", "expected": "direct"},
    {"category": "direct_llm_tech", "query": "PyTorch 里 model.eval() 和 torch.no_grad() 分别起什么作用？", "expected": "direct"},
    {"category": "direct_llm_tech", "query": "FastAPI 相比 Flask 的主要优势有哪些？", "expected": "direct"},
    {"category": "direct_llm_tech", "query": "解释一下什么是梯度消失问题", "expected": "direct"},
    {"category": "direct_llm_tech", "query": "Redis 为什么读写速度这么快？", "expected": "direct"},
    {"category": "direct_llm_tech", "query": "JSON 和 YAML 格式各自的优缺点是什么？", "expected": "direct"},

    # ==================== 3. direct_llm_general (12 条：日常写作/翻译/通用常识) ====================
    {"category": "direct_llm_general", "query": "帮我写一句简短的英文邮件结尾致谢", "expected": "direct"},
    {"category": "direct_llm_general", "query": "把“端云协同可以显著降低推理成本”翻译成地道的英文", "expected": "direct"},
    {"category": "direct_llm_general", "query": "帮我拟一个 50 字以内的项目周报开头模板", "expected": "direct"},
    {"category": "direct_llm_general", "query": "请用通俗的语言解释一下什么是通货膨胀", "expected": "direct"},
    {"category": "direct_llm_general", "query": "写一段 30 字的会议纪要总结示例", "expected": "direct"},
    {"category": "direct_llm_general", "query": "把下面这句话润色得更正式：这个方案我觉得还行", "expected": "direct"},
    {"category": "direct_llm_general", "query": "一天喝多少水比较合适？", "expected": "direct"},
    {"category": "direct_llm_general", "query": "给我推荐 3 个提高专注力的时间管理方法", "expected": "direct"},
    {"category": "direct_llm_general", "query": "如何用英文礼貌地催促对方回复邮件？", "expected": "direct"},
    {"category": "direct_llm_general", "query": "总结一下高效做 PPT 的三个核心原则", "expected": "direct"},
    {"category": "direct_llm_general", "query": "什么是番茄工作法？", "expected": "direct"},
    {"category": "direct_llm_general", "query": "帮我起 3 个简洁的技术博客标题，主题是本地部署小模型", "expected": "direct"},

    # ==================== 4. rag_standard (18 条：明确涉及知识库论文) ====================
    {"category": "rag_standard", "query": "WaveletKernelNet 如何结合小波变换提升工业故障诊断的可解释性？", "expected": "rag"},
    {"category": "rag_standard", "query": "HONAM 相比传统 NAM 在高阶特征交互上有何改进？", "expected": "rag"},
    {"category": "rag_standard", "query": "对比一下 WaveletKernelNet 和 AnchorMoE 在可解释性设计上的核心区别", "expected": "rag"},
    {"category": "rag_standard", "query": "AnchorMoE 是如何通过锚点机制引导混合专家模型路由的？", "expected": "rag"},
    {"category": "rag_standard", "query": "HONAM 在表格数据集上与 NodeGAM 或 NodeGA2M 的性能对比结论是什么？", "expected": "rag"},
    {"category": "rag_standard", "query": "WaveletKernelNet 第一层卷积核的物理意义和参数化方式是什么？", "expected": "rag"},
    {"category": "rag_standard", "query": "WaveletKernelNet 中使用的是哪种小波基函数？", "expected": "rag"},
    {"category": "rag_standard", "query": "HONAM 的网络架构是如何对特征子集进行建模的？", "expected": "rag"},
    {"category": "rag_standard", "query": "AnchorMoE 的损失函数中包含哪些正则化项？", "expected": "rag"},
    {"category": "rag_standard", "query": "WaveletKernelNet 在轴承故障数据集上的准确率表现如何？", "expected": "rag"},
    {"category": "rag_standard", "query": "HONAM 如何平衡模型的可解释性与预测精度？", "expected": "rag"},
    {"category": "rag_standard", "query": "AnchorMoE 相比标准 MoE 在路由稳定性上有什么实验证据？", "expected": "rag"},
    {"category": "rag_standard", "query": "WaveletKernelNet 论文中是怎么做消融实验验证小波层有效性的？", "expected": "rag"},
    {"category": "rag_standard", "query": "HONAM 是否支持二阶以上的特征交互？具体怎么实现？", "expected": "rag"},
    {"category": "rag_standard", "query": "AnchorMoE 中的锚点是在训练过程中动态更新的还是固定的？", "expected": "rag"},
    {"category": "rag_standard", "query": "WaveletKernelNet 在不同信噪比条件下的实验结果有哪些特点？", "expected": "rag"},
    {"category": "rag_standard", "query": "HONAM 论文里提到的主要局限性或未来工作是什么？", "expected": "rag"},
    {"category": "rag_standard", "query": "AnchorMoE 在哪些公开基准数据集上进行了评估？", "expected": "rag"},

    # ==================== 5. rag_hard (12 条：口语化/无英文专有名词的论文难例) ====================
    {"category": "rag_hard", "query": "那篇用小波做卷积核的故障诊断论文，在噪声干扰下的鲁棒性表现怎么样？", "expected": "rag"},
    {"category": "rag_hard", "query": "高阶神经可加模型是怎么避免特征组合爆炸问题的？", "expected": "rag"},
    {"category": "rag_hard", "query": "混合专家模型里引入锚点后，对专家负载均衡和可解释性带来了什么影响？", "expected": "rag"},
    {"category": "rag_hard", "query": "工业振动信号诊断里，把连续小波嵌入第一层卷积有什么好处？", "expected": "rag"},
    {"category": "rag_hard", "query": "论文里那套可加模型怎么可视化高阶特征交互的贡献度？", "expected": "rag"},
    {"category": "rag_hard", "query": "基于锚点的专家路由机制如何缓解传统门控网络坍塌的问题？", "expected": "rag"},
    {"category": "rag_hard", "query": "用物理先验约束卷积核参数，相比普通 CNN 在旋转机械诊断上强在哪里？", "expected": "rag"},
    {"category": "rag_hard", "query": "表格数据建模中，高阶可加神经网络和树模型（如 XGBoost）对比结果如何？", "expected": "rag"},
    {"category": "rag_hard", "query": "知识库里那篇混合专家论文是怎么解释每个专家学到的语义分工的？", "expected": "rag"},
    {"category": "rag_hard", "query": "小波卷积层学出来的尺度和平移参数在故障特征频率提取上有什么规律？", "expected": "rag"},
    {"category": "rag_hard", "query": "神经可加模型扩展到高阶交互时，计算复杂度是怎么控制的？", "expected": "rag"},
    {"category": "rag_hard", "query": "锚点混合专家在推理阶段的额外计算开销大不大？", "expected": "rag"},
]


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def main() -> None:
    # 预热一次本地 llama-server，避免首条请求计入冷启动
    route_query({"query": "warmup"})

    records: List[Dict[str, Any]] = []
    for idx, case in enumerate(ROUTER_TEST_CASES, start=1):
        t0 = time.perf_counter()
        out = route_query({"query": case["query"]})
        latency_ms = (time.perf_counter() - t0) * 1000
        pred = out["route"]
        ok = pred == case["expected"]
        rec = {
            "id": idx,
            "category": case["category"],
            "query": case["query"],
            "expected": case["expected"],
            "predicted": pred,
            "correct": ok,
            "latency_ms": round(latency_ms, 1),
        }
        records.append(rec)
        mark = "OK" if ok else "MISS"
        print(
            f"[{idx:02d}/{len(ROUTER_TEST_CASES)} | {case['category']:18s}] "
            f"exp={case['expected']:6s} pred={pred:6s} ({mark:4s}) | {latency_ms:6.1f} ms"
        )

    total = len(records)
    correct = sum(1 for r in records if r["correct"])
    acc = correct / total * 100

    # 以 rag 为正类计算混淆矩阵
    tp = sum(1 for r in records if r["expected"] == "rag" and r["predicted"] == "rag")
    tn = sum(1 for r in records if r["expected"] == "direct" and r["predicted"] == "direct")
    fp = sum(1 for r in records if r["expected"] == "direct" and r["predicted"] == "rag")
    fn = sum(1 for r in records if r["expected"] == "rag" and r["predicted"] == "direct")

    rag_prec = tp / (tp + fp) * 100 if (tp + fp) else 0.0
    rag_rec = tp / (tp + fn) * 100 if (tp + fn) else 0.0
    rag_f1 = (2 * rag_prec * rag_rec / (rag_prec + rag_rec)) if (rag_prec + rag_rec) else 0.0

    # 纯 LLM 路由子集（剔除 direct_regex）
    llm_only = [r for r in records if r["category"] != "direct_regex"]
    llm_acc = sum(1 for r in llm_only if r["correct"]) / len(llm_only) * 100
    llm_latencies = [r["latency_ms"] for r in llm_only]
    all_latencies = [r["latency_ms"] for r in records]

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    misses = [r for r in records if not r["correct"]]

    summary = {
        "total": total,
        "correct": correct,
        "accuracy_pct": round(acc, 2),
        "llm_only_total": len(llm_only),
        "llm_only_accuracy_pct": round(llm_acc, 2),
        "confusion_matrix": {"tp_rag": tp, "tn_direct": tn, "fp_direct_as_rag": fp, "fn_rag_as_direct": fn},
        "rag_precision_pct": round(rag_prec, 2),
        "rag_recall_pct": round(rag_rec, 2),
        "rag_f1_pct": round(rag_f1, 2),
        "mean_latency_ms": round(sum(all_latencies) / total, 1),
        "llm_mean_latency_ms": round(sum(llm_latencies) / len(llm_latencies), 1),
        "llm_p50_latency_ms": round(_percentile(llm_latencies, 50), 1),
        "llm_p95_latency_ms": round(_percentile(llm_latencies, 95), 1),
    }

    # 导出 Markdown 报告
    md_lines = [
        "# 端侧路由专项评测报告（60 条分层基准）",
        "",
        "## 1. 核心指标汇总",
        "",
        "| 指标 | 数值 |",
        "| :--- | :---: |",
        f"| **总路由准确率 (60 条)** | **{acc:.1f}%** ({correct}/{total}) |",
        f"| **纯 1.7B LLM 路由准确率（剔除正则，54 条）** | **{llm_acc:.1f}%** ({sum(1 for r in llm_only if r['correct'])}/{len(llm_only)}) |",
        f"| **RAG 召回率 (Recall) / 精确率 (Precision) / F1** | **{rag_rec:.1f}%** / **{rag_prec:.1f}%** / **{rag_f1:.1f}%** |",
        f"| **混淆矩阵 (TP / TN / FP / FN)** | {tp} / {tn} / {fp} / {fn} |",
        f"| **纯 1.7B 路由延迟 (Mean / P50 / P95)** | {summary['llm_mean_latency_ms']} ms / {summary['llm_p50_latency_ms']} ms / {summary['llm_p95_latency_ms']} ms |",
        "",
        "## 2. 分类别准确率",
        "",
        "| 类别 | 样本数 | 正确数 | 准确率 | 平均延迟 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for cat in ["direct_regex", "direct_llm_tech", "direct_llm_general", "rag_standard", "rag_hard"]:
        items = by_cat[cat]
        ok_cnt = sum(1 for r in items if r["correct"])
        cat_acc = ok_cnt / len(items) * 100
        cat_ms = sum(r["latency_ms"] for r in items) / len(items)
        md_lines.append(f"| `{cat}` | {len(items)} | {ok_cnt} | **{cat_acc:.1f}%** | {cat_ms:.1f} |")

    md_lines.extend(["", "## 3. 误判样本明细", ""])
    if not misses:
        md_lines.append("无误判样本（100% 命中）。")
    else:
        md_lines.append("| # | 类别 | 期望 | 预测 | 问题 |")
        md_lines.append("| :---: | :--- | :---: | :---: | :--- |")
        for m in misses:
            md_lines.append(
                f"| {m['id']} | `{m['category']}` | `{m['expected']}` | `{m['predicted']}` | {m['query']} |"
            )

    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    RESULTS_JSON_PATH.write_text(
        json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== Router Benchmark Summary (60 Cases) ===")
    print(f"Overall Accuracy   : {acc:.1f}% ({correct}/{total})")
    print(f"LLM-Only Accuracy  : {llm_acc:.1f}% ({sum(1 for r in llm_only if r['correct'])}/{len(llm_only)})")
    print(f"RAG Precision/Rec  : {rag_prec:.1f}% / {rag_rec:.1f}% (F1={rag_f1:.1f}%)")
    print(f"Confusion Matrix   : TP={tp}, TN={tn}, FP={fp} (direct->rag), FN={fn} (rag->direct)")
    print(
        f"LLM Router Latency : mean={summary['llm_mean_latency_ms']} ms | "
        f"P50={summary['llm_p50_latency_ms']} ms | P95={summary['llm_p95_latency_ms']} ms"
    )
    print(f"Report saved to    : {REPORT_MD_PATH}")


if __name__ == "__main__":
    main()