from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from coach_rag.chunking import split_into_chunks
from coach_rag.config import CHROMA_DIR, COLLECTION_NAME, KNOWLEDGE_DIR, TOP_K
from coach_rag.debug_ndjson import agent_log

# One shared model instance per process (faster, matches how Chroma expects stable embeddings).
_EMBED = None


def _embedding_fn():
    global _EMBED
    if _EMBED is None:
        # ONNX MiniLM bundled with Chroma — no PyTorch/scipy (fewer Windows/OneDrive file locks).
        _EMBED = embedding_functions.DefaultEmbeddingFunction()
    return _EMBED


def get_client():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection():
    client = get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_embedding_fn(),
        metadata={"description": "Interview coaching knowledge"},
    )


def _doc_id(source: str, text: str) -> str:
    h = hashlib.sha256(f"{source}\0{text}".encode()).hexdigest()[:24]
    return f"{Path(source).name}:{h}"


def ingest_markdown_file(path: Path, collection=None) -> int:
    collection = collection or get_collection()
    text = path.read_text(encoding="utf-8", errors="replace")
    rel = str(path.relative_to(KNOWLEDGE_DIR)) if path.is_relative_to(KNOWLEDGE_DIR) else path.name
    chunks = split_into_chunks(text, source=rel)
    if not chunks:
        return 0

    ids = [_doc_id(c.source, c.text) for c in chunks]
    existing = collection.get(ids=ids)
    existing_ids = set(existing.get("ids") or [])
    to_add = [(c, i) for c, i in zip(chunks, ids) if i not in existing_ids]
    if not to_add:
        return 0

    collection.add(
        ids=[i for _, i in to_add],
        documents=[c.text for c, _ in to_add],
        metadatas=[{"source": c.source} for c, _ in to_add],
    )
    return len(to_add)


def ingest_knowledge_dir() -> int:
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    col = get_collection()
    for p in sorted(KNOWLEDGE_DIR.rglob("*.md")):
        total += ingest_markdown_file(p, col)
    return total


def retrieve(query: str, k: int | None = None) -> list[dict]:
    col = get_collection()
    n = col.count()
    if n == 0:
        # region agent log
        agent_log("H2", "store.py:retrieve", "empty collection", {})
        # endregion
        return []
    k = k if k is not None else TOP_K
    k = max(1, min(k, n))
    # region agent log
    agent_log(
        "H2",
        "store.py:retrieve_pre_query",
        "before chroma query",
        {"n": n, "k": k},
    )
    # endregion
    res = col.query(query_texts=[query], n_results=k)
    # region agent log
    agent_log("H2", "store.py:retrieve_post_query", "after chroma query", {})
    # endregion
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0] if res.get("distances") else [None] * len(docs)
    out = []
    for d, m, dist in zip(docs, metas, dists):
        if not d:
            continue
        out.append({"text": d, "source": (m or {}).get("source", ""), "distance": dist})
    return out


def collection_count() -> int:
    return get_collection().count()


def add_user_note(text: str, label: str = "user_note") -> str:
    col = get_collection()
    uid = str(uuid.uuid4())[:8]
    sid = f"{label}_{uid}.md"
    col.add(
        ids=[f"user:{uid}"],
        documents=[text.strip()],
        metadatas=[{"source": sid}],
    )
    return sid
