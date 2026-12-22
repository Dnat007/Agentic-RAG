import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

LLM_MODEL = os.getenv("LLM_MODEL","gpt-4.1-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL","text-embedding-3-small")

RERANKER_MODEL = os.getenv("RERANKER_MODEL","cross-encoder/ms-marco-MiniLM-L-6-v2")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "3"))


INDEX_DIR = PROJECT_ROOT / "data" / "index"

def validate_config(require_openai: bool = True,require_tavily: bool = False):
    """
    API keys are checked only when required.
    """

    if require_openai and not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is missing. "
            "Please configure it in the .env file."
        )

    if require_tavily and not TAVILY_API_KEY:
        raise ValueError(
            "TAVILY_API_KEY is missing. "
            "Please configure it in the .env file."
        )

    if RETRIEVAL_TOP_K <= 0:
        raise ValueError(
            "RETRIEVAL_TOP_K must be greater than zero."
        )

    if RERANK_TOP_K <= 0:
        raise ValueError(
            "RERANK_TOP_K must be greater than zero."
        )