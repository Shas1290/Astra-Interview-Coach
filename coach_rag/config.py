import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root first so `.env` loads even when Streamlit/shell cwd is elsewhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()  # optional: also honor cwd env for overrides

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
CHROMA_DIR = PROJECT_ROOT / "chroma_data"
# If you previously indexed with SentenceTransformer embeddings, delete the `chroma_data` folder once.
COLLECTION_NAME = "interview_coach_kb"

LLM_BACKEND = os.getenv("LLM_BACKEND", "groq").lower().strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

TOP_K = int(os.getenv("RAG_TOP_K", "5"))


def get_openai_key() -> str:
    """Re-read `.env` each time so Streamlit picks up changes without a full restart."""
    load_dotenv(PROJECT_ROOT / ".env")
    return (os.getenv("OPENAI_API_KEY") or "").strip()


def get_groq_key() -> str:
    """Re-read `.env` each time so Streamlit picks up changes without a full restart."""
    load_dotenv(PROJECT_ROOT / ".env")
    return (os.getenv("GROQ_API_KEY") or "").strip()
