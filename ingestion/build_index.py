import json
import pickle
import re
from pathlib import Path
from typing import List, Dict, Tuple

import chromadb
import jieba
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import (
    PARSED_MD_DIR,
    CHROMA_DIR,
    BM25_PATH,
    DOCSTORE_PATH,
    EMBEDDING_MODEL,
    DEVICE,
    CHILD_CHUNK_SIZE,
    CHILD_CHUNK_OVERLAP,
    PARENT_CHUNK_SIZE,
)


def tokenize_text(text: str) -> List[str]:
    return [t.strip().lower() for t in jieba.cut(text) if t.strip()]


def split_markdown_parent_child(
    md_text: str, source_name: str
) -> Tuple[Dict[str, Dict], List[Dict]]:
    """Split markdown by headings into parent chunks, then sliding-window child chunks."""
    sections = re.split(r"(?m)^(?=#{1,3}\s+)", md_text)
    parents: Dict[str, Dict] = {}
    children: List[Dict] = []

    p_idx = 0
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        # Further split oversized sections into parent chunks
        for start in range(0, len(sec), PARENT_CHUNK_SIZE):
            parent_text = sec[start : start + PARENT_CHUNK_SIZE].strip()
            if len(parent_text) < 30:
                continue
            parent_id = f"{source_name}::p{p_idx}"
            parents[parent_id] = {
                "parent_id": parent_id,
                "source": source_name,
                "text": parent_text,
            }

            # Build overlapping child chunks
            step = max(1, CHILD_CHUNK_SIZE - CHILD_CHUNK_OVERLAP)
            c_idx = 0
            for c_start in range(0, len(parent_text), step):
                child_text = parent_text[c_start : c_start + CHILD_CHUNK_SIZE].strip()
                if len(child_text) < 20:
                    continue
                children.append(
                    {
                        "child_id": f"{parent_id}::c{c_idx}",
                        "parent_id": parent_id,
                        "source": source_name,
                        "text": child_text,
                    }
                )
                c_idx += 1
            p_idx += 1

    return parents, children


def build_indices(md_dir: Path = PARSED_MD_DIR) -> None:
    md_files = sorted(md_dir.glob("*.md"))
    if not md_files:
        print(f"[WARN] No Markdown files found in {md_dir}. Run ingestion/parse_docling.py first.")
        return

    all_parents: Dict[str, Dict] = {}
    all_children: List[Dict] = []

    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8")
        parents, children = split_markdown_parent_child(text, md_file.name)
        all_parents.update(parents)
        all_children.extend(children)

    print(f"[INFO] Total parents: {len(all_parents)}, Total children: {len(all_children)}")

    # 1. Save parent docstore
    DOCSTORE_PATH.write_text(json.dumps(all_parents, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Build BM25 index over child chunks
    tokenized_corpus = [tokenize_text(c["text"]) for c in all_children]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "children": all_children}, f)
    print(f"[OK] Saved BM25 index -> {BM25_PATH}")

    # 3. Build Chroma dense vector index with BGE-M3
    print(f"[INFO] Loading embedding model {EMBEDDING_MODEL} on {DEVICE} ...")
    embedder = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
    texts = [c["text"] for c in all_children]
    embeddings = embedder.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection("hybrid_rag_children")
    except Exception:
        pass
    collection = client.create_collection(
        name="hybrid_rag_children", metadata={"hnsw:space": "cosine"}
    )

    batch_size = 256
    for i in range(0, len(all_children), batch_size):
        batch = all_children[i : i + batch_size]
        collection.add(
            ids=[c["child_id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings[i : i + batch_size].tolist(),
            metadatas=[{"parent_id": c["parent_id"], "source": c["source"]} for c in batch],
        )
    print(f"[OK] Saved Chroma vector store -> {CHROMA_DIR}")


if __name__ == "__main__":
    build_indices()
