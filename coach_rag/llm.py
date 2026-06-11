from __future__ import annotations

import json
import urllib.error
import urllib.request

from openai import OpenAI

from coach_rag.config import (
    LLM_BACKEND,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPENAI_MODEL,
    GROQ_MODEL,
    get_openai_key,
    get_groq_key,
)
from coach_rag.debug_ndjson import agent_log


SYSTEM_PROMPT = """You are an expert interview coach. You help candidates prepare for job interviews with clear, actionable advice.

Rules:
- Ground your guidance in the CONTEXT snippets when they are relevant. If context is empty or not relevant, rely on general best practices and say so briefly.
- Be concise but specific. Use bullet points when helpful.
- When the user shares a draft answer, critique structure, clarity, and impact; suggest improvements without being harsh.
- If they ask for a full example answer, give a short sample they can adapt (not a script to memorize verbatim).
- Do not invent company-specific facts; speak in general terms unless the user named a company."""


def _build_user_message(question: str, context_blocks: list[dict]) -> str:
    ctx = ""
    for i, b in enumerate(context_blocks, 1):
        src = b.get("source") or "unknown"
        txt = (b.get("text") or "").strip()
        ctx += f"\n---\n[{i}] source: {src}\n{txt}"
    if not ctx.strip():
        ctx = "\n(no retrieved documents)"
    return f"CONTEXT from knowledge base:{ctx}\n\nUSER:\n{question}"


def complete(
    question: str,
    context_blocks: list[dict],
    api_key_override: str | None = None,
    backend: str | None = None,
    ollama_base_url: str | None = None,
    ollama_model: str | None = None,
    openai_model: str | None = None,
    groq_api_key: str | None = None,
    groq_model: str | None = None,
) -> str:
    user_msg = _build_user_message(question, context_blocks)
    use = (backend or LLM_BACKEND).lower().strip()
    # region agent log
    agent_log(
        "H3",
        "llm.py:complete",
        "routing",
        {"use": use, "ctx_blocks": len(context_blocks)},
    )
    # endregion
    if use == "ollama":
        return _ollama_chat(user_msg, base_url=ollama_base_url, model=ollama_model)
    if use == "openai":
        return _openai_chat(
            user_msg,
            api_key_override=api_key_override,
            model=openai_model,
        )
    if use == "groq":
        return _groq_chat(
            user_msg,
            api_key_override=groq_api_key,
            model=groq_model,
        )
    raise RuntimeError(f"Unknown LLM backend: {use}. Use 'ollama', 'openai', or 'groq'.")


def _openai_chat(
    user_msg: str,
    api_key_override: str | None = None,
    model: str | None = None,
) -> str:
    key = (api_key_override or "").strip() or get_openai_key()
    if not key:
        raise RuntimeError(
            "No OpenAI key in this app. Paste your key in the sidebar field **API key**, "
            "or put OPENAI_API_KEY in a `.env` file next to `app.py`. "
            "(Keys you type in Cursor chat are not sent to Streamlit.)"
        )
    mdl = (model or "").strip() or OPENAI_MODEL
    client = OpenAI(api_key=key, timeout=120.0)
    try:
        # region agent log
        agent_log(
            "H1",
            "llm.py:openai_pre",
            "before chat.completions.create",
            {"model": mdl[:48]},
        )
        # endregion
        r = client.chat.completions.create(
            model=mdl,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.4,
        )
        # region agent log
        agent_log("H1", "llm.py:openai_post", "after chat.completions.create", {})
        # endregion
    except Exception as e:
        err = str(e).lower()
        hint = ""
        if "401" in err or "invalid_api_key" in err or "incorrect api key" in err:
            hint = " Check the sidebar key or `.env`, and billing on platform.openai.com."
        raise RuntimeError(f"{e}{hint}") from e
    return (r.choices[0].message.content or "").strip()


def _groq_chat(
    user_msg: str,
    api_key_override: str | None = None,
    model: str | None = None,
) -> str:
    """Chat via Groq — free tier, OpenAI-compatible API."""
    key = (api_key_override or "").strip() or get_groq_key()
    if not key:
        raise RuntimeError(
            "No Groq API key found. Get a **free** key at https://console.groq.com/keys "
            "and paste it in the sidebar, or set GROQ_API_KEY in `.env`."
        )
    mdl = (model or "").strip() or GROQ_MODEL
    client = OpenAI(
        api_key=key,
        base_url="https://api.groq.com/openai/v1",
        timeout=120.0,
    )
    try:
        # region agent log
        agent_log(
            "H1",
            "llm.py:groq_pre",
            "before groq chat.completions.create",
            {"model": mdl[:48]},
        )
        # endregion
        r = client.chat.completions.create(
            model=mdl,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.4,
        )
        # region agent log
        agent_log("H1", "llm.py:groq_post", "after groq chat.completions.create", {})
        # endregion
    except Exception as e:
        err = str(e).lower()
        hint = ""
        if "401" in err or "invalid_api_key" in err or "invalid api key" in err:
            hint = " Get a free key at https://console.groq.com/keys"
        elif "model" in err and ("not found" in err or "does not exist" in err):
            hint = (
                f" Model `{mdl}` not available on Groq. "
                f"Try: llama-3.3-70b-versatile, llama-3.1-8b-instant, or gemma2-9b-it."
            )
        raise RuntimeError(f"{e}{hint}") from e
    return (r.choices[0].message.content or "").strip()


def _ollama_chat(
    user_msg: str,
    base_url: str | None = None,
    model: str | None = None,
) -> str:
    root = (base_url or "").strip().rstrip("/") or OLLAMA_BASE_URL
    mdl = (model or "").strip() or OLLAMA_MODEL
    url = f"{root}/api/chat"
    body = json.dumps(
        {
            "model": mdl,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        }
    ).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        # region agent log
        agent_log(
            "H1",
            "llm.py:ollama_pre",
            "before urlopen",
            {"url": url, "model": mdl[:48]},
        )
        # endregion
        with urllib.request.urlopen(req, timeout=360) as resp:
            data = json.loads(resp.read().decode())
        # region agent log
        agent_log(
            "H1",
            "llm.py:ollama_post",
            "after urlopen",
            {"has_message": bool(data.get("message"))},
        )
        # endregion
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RuntimeError(
                f"Ollama model `{mdl}` not found (404). Run: `ollama pull {mdl}` "
                f"(or change the model name in the sidebar)."
            ) from e
        raise RuntimeError(f"Ollama HTTP {e.code} at {url}: {e}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Ollama request failed ({url}). Is Ollama running? Try: ollama pull {mdl}. Error: {e}"
        ) from e
    msg = data.get("message") or {}
    return (msg.get("content") or "").strip()
