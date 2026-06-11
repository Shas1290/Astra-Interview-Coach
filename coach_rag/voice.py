"""Voice: Whisper transcription (OpenAI or Groq-free) + Edge TTS + browser speech fallback."""
from __future__ import annotations

import asyncio
import io
import json
import re
import uuid

import streamlit.components.v1 as components


def transcribe_audio_bytes(
    data: bytes,
    api_key: str,
    mime_hint: str = "",
    backend: str = "groq",
) -> str:
    """Transcribe recorded audio using Whisper.

    backend='groq'   → free Groq Whisper (default)
    backend='openai'  → OpenAI Whisper-1 (paid)
    """
    from openai import OpenAI

    if not api_key or not data:
        return ""

    if backend == "groq":
        client = OpenAI(
            api_key=api_key.strip(),
            base_url="https://api.groq.com/openai/v1",
            timeout=120.0,
        )
        whisper_model = "whisper-large-v3"
    else:
        client = OpenAI(api_key=api_key.strip(), timeout=120.0)
        whisper_model = "whisper-1"

    buf = io.BytesIO(data)
    # Whisper accepts webm/wav/mp3; name hint helps some stacks
    ext = ".webm"
    if "wav" in mime_hint.lower():
        ext = ".wav"
    elif "mp4" in mime_hint.lower() or "mpeg" in mime_hint.lower():
        ext = ".mp4"
    buf.name = f"recording{ext}"

    tr = client.audio.transcriptions.create(
        model=whisper_model,
        file=buf,
    )
    return (getattr(tr, "text", None) or "").strip()


def strip_for_speech(text: str) -> str:
    """Remove markdown so TTS reads natural sentences."""
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    t = re.sub(r"[#*_`]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:4000]


async def _edge_tts_bytes(text: str, voice: str = "en-US-AriaNeural") -> bytes:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice)
    buf = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.extend(chunk["data"])
    return bytes(buf)


def edge_tts_to_mp3(text: str) -> bytes | None:
    """
    Free neural TTS via Microsoft Edge voices (requires internet).
    Returns MP3 bytes for st.audio — works where browser speech in iframe does not.
    """
    plain = strip_for_speech(text)
    if not plain:
        return None
    try:
        return asyncio.run(_edge_tts_bytes(plain))
    except Exception:
        return None


def speak_button(text: str) -> None:
    """
    Read text aloud using Web Speech API.
    Streamlit embeds this in an iframe; many browsers block speech there,
    so prefer edge_tts_to_mp3 + st.audio as primary.
    """
    if not text:
        return
    safe = json.dumps(strip_for_speech(text)[:4000])
    uid = uuid.uuid4().hex[:12]
    components.html(
        f"""
<div style="margin:0.25rem 0;">
  <button type="button" id="btn_{uid}" style="
    padding:0.35rem 0.75rem;border-radius:8px;border:1px solid rgba(124,58,237,0.3);
    background:rgba(124,58,237,0.1);cursor:pointer;font-size:0.82rem;
    color:#c0c0d8;font-family:'Inter',sans-serif;transition:all 0.2s ease;">
    🔈 Browser read aloud
  </button>
</div>
<script>
(function() {{
  const t = {safe};
  function speakIn(w) {{
    try {{
      w.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(t);
      u.rate = 1;
      w.speechSynthesis.speak(u);
    }} catch (e) {{}}
  }}
  document.getElementById('btn_{uid}').onclick = function() {{
    try {{
      if (window.top && window.top !== window && window.top.speechSynthesis) {{
        speakIn(window.top);
        return;
      }}
    }} catch (e) {{}}
    speakIn(window);
  }};
  try {{
    window.speechSynthesis.getVoices();
    window.speechSynthesis.addEventListener('voiceschanged', function() {{
      window.speechSynthesis.getVoices();
    }});
  }} catch (e) {{}}
}})();
</script>
        """,
        height=56,
    )
