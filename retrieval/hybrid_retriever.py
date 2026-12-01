import json
import pickle
from typing import Dict, List

import chromadb
import jieba
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import (
    BM25_PATH,
    CHROMA_DIR,
    DEVICE,
    DOCSTORE_PATH,
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    RRF_K,
    TOP_K_BM25,
    TOP_K_DENSE,
    TOP_K_RERANK,
)


def _tokenize(text: str) -> List[str]:
    return [t.strip().lower() for t in jieba.cut(text) if t.strip()]


class HybridRetriever:
    def __init__(self, use_reranker: bool = True):
        self.use_reranker = use_reranker
        #self.embedder = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
        self.embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        self.reranker = (
            #CrossEncoder(RERANKER_MODEL, device=DEVICE) if use_reranker else None
            CrossEncoder(RERANKER_MODEL, device="cpu") if use_reranker else None
        )

        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection("hybrid_rag_children")

        with open(BM25_PATH, "rb") as f:
            bm25_data = pickle.load(f)
        self.bm25 = bm25_data["bm25"]
        self.children = bm25_data["children"]
        self.child_map = {c["child_id"]: c for c in self.children}

        self.parent_docstore = json.loads(DOCSTORE_PATH.read_text(encoding="utf-8"))

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_RERANK,
        mode: str = "hybrid",
    ) -> List[Dict]:
        """mode: 'dense' | 'bm25' | 'hybrid'"""
        rrf_scores: Dict[str, float] = {}

        # 1. Dense retrieval
        if mode in ("dense", "hybrid"):
            q_emb = self.embedder.encode([query], normalize_embeddings=True)[0].tolist()
            res = self.collection.query(query_embeddings=[q_emb], n_results=TOP_K_DENSE)
            for rank, cid in enumerate(res["ids"][0], start=1):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)

        # 2. BM25 sparse retrieval
        if mode in ("bm25", "hybrid"):
            scores = self.bm25.get_scores(_tokenize(query))
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:TOP_K_BM25]
            for rank, idx in enumerate(top_indices, start=1):
                if scores[idx] <= 0:
                    continue
                cid = self.children[idx]["child_id"]
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)

        ranked_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:20]
        candidates = [self.child_map[cid] for cid in ranked_cids]

        # 3. Cross-Encoder Reranking
        if self.use_reranker and self.reranker is not None and candidates:
            pairs = [(query, c["text"]) for c in candidates]
            rerank_scores = self.reranker.predict(pairs)
            for c, s in zip(candidates, rerank_scores):
                c = dict(c)
                c["score"] = float(s)
            candidates = sorted(
                [dict(c, score=float(s)) for c, s in zip(candidates, rerank_scores)],
                key=lambda x: x["score"],
                reverse=True,
            )
        else:
            candidates = [dict(c, score=rrf_scores[c["child_id"]]) for c in candidates]

        # 4. Map back to unique parent chunks
        seen_parents = set()
        results: List[Dict] = []
        for c in candidates:
            pid = c["parent_id"]
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            parent = self.parent_docstore.get(pid, {})
            results.append(
                {
                    "parent_id": pid,
                    "source": c["source"],
                    "score": c["score"],
                    "child_text": c["text"],
                    "text": parent.get("text", c["text"]),
                }
            )
            if len(results) >= top_k:
                break

        return results
