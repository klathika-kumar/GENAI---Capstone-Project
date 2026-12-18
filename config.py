import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

DOCS_DIR = BASE_DIR / "documents"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION = "company_docs"

EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
CANDIDATES_K = 10  # per retriever
FINAL_K = 4  # after reranking
MIN_RERANK_SCORE = 3.0  # LLM relevance score (0-10); below this = irrelevant
MEMORY_TURNS = 6

SUPPORTED_EXT = {".pdf", ".txt", ".md"}

# Secrets come only from the environment (.env is git-ignored).
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
