# Hybrid-RAG Multi-Agent

基于 LangGraph、FastAPI 和 `llama.cpp` 的端云协同 RAG 系统。本地 `Qwen3-1.7B` 负责路由分流、检索自检与轻量直答，复杂文档问答交由云端模型生成。

测试环境为单卡 RTX 4060 Laptop（8GB VRAM），知识库包含三篇学术论文（WaveletKernelNet、HONAM、AnchorMoE）。

## 工作流

```text
Query
  │
  ▼
[route] (L1 规则快通道 -> L2 本地 1.7B 约束解码)
  ├── direct ──▶ [generate] (本地 1.7B 直答，0 云端 Token)
  │
  └── rag ─────▶ [retrieve] (BM25 + bge-m3 混合检索 + bge-reranker-v2-m3 精排)
                      │
                      ▼
                 [grade] (Top-1 >= 0.70 直接放行；否则本地 1.7B 判定并改写重检)
                      │
                      ▼
                 [generate] (云端模型带引用生成)
```

## 关键工程改动

单卡 8GB 显存下同时跑本地 LLM、Embedding 和 Reranker 会直接 OOM 或触发页面文件溢出，开发过程中做了四项约束：

1. **计算与显存拆分**：`Qwen3-1.7B (Q4_K_M)` 驻留 GPU（`llama-server`），`bge-m3` 与 `bge-reranker-v2-m3` 下沉至 CPU，并在 FastAPI 中做成单例复用，避免多进程重复加载。
2. **禁用端侧思考链**：`llama-server` 启动时强制 `--reasoning-budget 0`，避免小模型在路由和自检阶段消耗过多 `<think>` token。
3. **级联路由 + 语法约束解码**：纯 Prompt 约束下 1.7B 容易输出解释文本导致 JSON 截断，且存在论文专有名词漏召回。改为 L1 规则拦截已知实体/高频写作指令（0 ms），L2 开启 `json_schema` 约束解码兜底。
4. **精排高分直通**：精排 Top-1 分数 `>= 0.70` 时跳过本地 1.7B 自检，减少不必要的延迟和二次检索。

## 评测数据

### 1. 端侧路由基准（60 条分层用例，纯本地，0 云端费用）

测试集包含 30 条 `direct`（寒暄、通用编程、日常写作）和 30 条 `rag`（18 条标准论文题 + 12 条无英文专有名词的口语化难例）。

| 版本 | 总准确率 (60 条) | RAG Recall / F1 | FN / FP | 纯 LLM 路由平均延迟 (P50) |
| :--- | :---: | :---: | :---: | :---: |
| v1 零样本（无约束，截断兜底） | 60.0% (36/60) | 100.0% / 71.4% | 0 / 24 | 358.0 ms (336.7 ms) |
| v2 纯 1.7B + `json_schema` | 76.7% (46/60) | 83.3% / 78.1% | 5 / 9 | 502.1 ms (475.5 ms) |
| v3 级联路由（精简 Prompt） | 81.7% (49/60) | 100.0% / 84.5% | 0 / 11 | 240.6 ms (0.0 ms) |
| **v4 级联路由（领域锚点 Few-shot）** | **90.0% (54/60)** | **100.0% / 90.9%** | **0 / 6** | **195.0 ms (0.0 ms)** |

v4 剩余 6 条误判均为保守分流（`direct -> rag`），无漏召回（FN = 0）。

### 2. 端到端消融（16 条用例，Edge-Cloud vs. Cloud-Only）

控制变量：启动前预热检索器以消除冷启动偏差，两端使用完全一致的 RAG 生成 Prompt。

| 指标 | Cloud-Only | Edge-Cloud | 变化 |
| :--- | :---: | :---: | :---: |
| 路由准确率 | — | 93.8% (15/16) | — |
| Direct 平均延迟 | 6661.9 ms | 3174.4 ms | -52.4% |
| RAG 平均延迟 | 10324.3 ms | 13381.8 ms | +29.6% |
| 综合平均延迟 | 8722.0 ms | 8916.0 ms | +2.2% |
| 云端 API 调用次数 | 16 | 10 | -37.5% |
| 云端 Token 总消耗 | 26,397 | 17,747 | -32.8% |

注：RAG 分支延迟上升主要来自 CPU 精排开销，以及 1 条口语化难例触发了 `grade` 改写重检（单条耗时 31.1s）；剔除该重检用例后，其余 8 条 RAG 平均延迟为 11.17s（全云端 9.76s）。

## 目录结构

```text
├── api/server.py                  # FastAPI SSE 接口与 /retrieve 复用端点
├── graph/
│   ├── state.py                   # LangGraph 状态定义
│   ├── nodes.py                   # 路由、检索、自检改写、生成节点
│   └── workflow.py                # 状态图编排
├── retrieval/hybrid_retriever.py  # 混合检索与精排封装
├── eval/
│   ├── eval_router_only.py        # 60 条纯本地路由评测
│   └── eval_e2e_ablation.py       # 16 条端到端消融评测
└── config.py                      # 模型与环境变量配置
```

## 运行方式

1. 启动本地 `llama-server`（8080 端口，关闭思考预算）：

```powershell
llama-server.exe -m <path-to-Qwen3-1.7B-Q4_K_M.gguf> --port 8080 -ngl 99 --reasoning-budget 0
```

2. 启动 FastAPI 服务（8000 端口，离线加载本地 HF 缓存）：

```powershell
$env:HF_HOME="D:\hf_cache"
$env:HF_HUB_OFFLINE="1"
uvicorn api.server:app --host 127.0.0.1 --port 8000
```

3. 运行评测脚本：

```powershell
# 60 条纯本地路由评测（仅需 llama-server）
python -m eval.eval_router_only

# 16 条端到端消融评测（需同时启动 llama-server 和 uvicorn）
python -m eval.eval_e2e_ablation
```