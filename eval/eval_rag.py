import argparse
import json
import time
from pathlib import Path

from retrieval.hybrid_retriever import HybridRetriever


def evaluate_retrieval(eval_file: Path, mode: str, use_reranker: bool, top_k: int = 5):
    retriever = HybridRetriever(use_reranker=use_reranker)
    lines = [json.loads(l) for l in eval_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    hits = 0
    mrr_sum = 0.0
    latencies = []

    for item in lines:
        t0 = time.perf_counter()
        docs = retriever.retrieve(item["query"], top_k=top_k, mode=mode)
        latencies.append(time.perf_counter() - t0)

        gold = item["gold_source"]
        rank_found = None
        for rank, d in enumerate(docs, start=1):
            if gold in d["source"]:
                rank_found = rank
                break
        if rank_found is not None:
            hits += 1
            mrr_sum += 1.0 / rank_found

    n = max(1, len(lines))
    print(f"=== Mode: {mode} | Reranker: {use_reranker} | Top-{top_k} ===")
    print(f"Recall@{top_k}     : {hits / n * 100:.2f}%")
    print(f"MRR@{top_k}        : {mrr_sum / n:.4f}")
    print(f"Mean Latency : {sum(latencies) / n * 1000:.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_file", type=Path, default=Path("eval/sample_eval.jsonl"))
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("--no_reranker", action="store_true")
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()
    evaluate_retrieval(args.eval_file, args.mode, not args.no_reranker, args.top_k)
