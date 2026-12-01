import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_PDF_DIR = DATA_DIR / "raw_pdfs"
PARSED_MD_DIR = DATA_DIR / "parsed_md"
STORAGE_DIR = BASE_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma_db"
BM25_PATH = STORAGE_DIR / "bm25_index.pkl"
DOCSTORE_PATH = STORAGE_DIR / "parent_docstore.json"
SQLITE_DB_PATH = STORAGE_DIR / "langgraph_memory.sqlite"

for d in [RAW_PDF_DIR, PARSED_MD_DIR, STORAGE_DIR, CHROMA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Embedding & Reranker
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
DEVICE = os.getenv("DEVICE", "cuda")

# Retrieval Hyperparameters
CHILD_CHUNK_SIZE = 400
CHILD_CHUNK_OVERLAP = 60
PARENT_CHUNK_SIZE = 1200
TOP_K_DENSE = 20
TOP_K_BM25 = 20
TOP_K_RERANK = 5
RRF_K = 60

# Local Small Model (Qwen3-1.7B via llama-server)
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080/v1")
LOCAL_LLM_API_KEY = os.getenv("LOCAL_LLM_API_KEY", "local")
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "local-gguf")

# Cloud Main Model (DashScope / DeepSeek / OpenAI-compatible)
CLOUD_LLM_BASE_URL = os.getenv("CLOUD_LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
CLOUD_LLM_API_KEY = os.getenv("CLOUD_LLM_API_KEY", "")
CLOUD_LLM_MODEL = os.getenv("CLOUD_LLM_MODEL", "qwen-plus")

# Corrective RAG max rewrite retries
MAX_RETRIES = 2
