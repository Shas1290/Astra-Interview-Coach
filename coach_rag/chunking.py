from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str


def split_into_chunks(
    text: str,
    source: str,
    max_chars: int = 900,
    overlap: int = 120,
) -> list[Chunk]:
    text = text.strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []
    buf = ""

    for p in paragraphs:
        if len(p) > max_chars:
            if buf:
                chunks.extend(_window_chunk(buf, source, max_chars, overlap))
                buf = ""
            chunks.extend(_window_chunk(p, source, max_chars, overlap))
        elif len(buf) + len(p) + 2 <= max_chars:
            buf = f"{buf}\n\n{p}" if buf else p
        else:
            if buf:
                chunks.extend(_window_chunk(buf, source, max_chars, overlap))
            buf = p

    if buf:
        chunks.extend(_window_chunk(buf, source, max_chars, overlap))

    seen: set[tuple[str, str]] = set()
    out: list[Chunk] = []
    for c in chunks:
        key = (c.source, c.text[:240])
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def _window_chunk(text: str, source: str, max_chars: int, overlap: int) -> list[Chunk]:
    text = text.strip()
    if len(text) <= max_chars:
        return [Chunk(text=text, source=source)]

    out: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        piece = text[start:end].strip()
        if piece:
            out.append(Chunk(text=piece, source=source))
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return out
