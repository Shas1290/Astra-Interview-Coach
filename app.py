from __future__ import annotations

import concurrent.futures
import hashlib
import importlib
import json
import sys
import time
import uuid
import base64
import os
from datetime import datetime, timezone
from pathlib import Path

# So `python app.py` works even if the shell cwd is not this folder.
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Load `coach_rag.*` before Streamlit — package was `rag`; short name collided (KeyError 'rag').
_cfg = importlib.import_module("coach_rag.config")
llm = importlib.import_module("coach_rag.llm")
_dlog = importlib.import_module("coach_rag.debug_ndjson")
_store = importlib.import_module("coach_rag.store")
_voice = importlib.import_module("coach_rag.voice")

LLM_BACKEND = _cfg.LLM_BACKEND
OLLAMA_BASE_URL = _cfg.OLLAMA_BASE_URL
OPENAI_MODEL = _cfg.OPENAI_MODEL
OLLAMA_MODEL = _cfg.OLLAMA_MODEL
GROQ_MODEL = _cfg.GROQ_MODEL
TOP_K = _cfg.TOP_K
get_openai_key = _cfg.get_openai_key
get_groq_key = _cfg.get_groq_key
agent_log = _dlog.agent_log
add_user_note = _store.add_user_note
collection_count = _store.collection_count
ingest_knowledge_dir = _store.ingest_knowledge_dir
retrieve = _store.retrieve
transcribe_audio_bytes = _voice.transcribe_audio_bytes
speak_button = _voice.speak_button
edge_tts_to_mp3 = _voice.edge_tts_to_mp3

import streamlit as st
import streamlit.components.v1 as _stcomp

# ── Custom videocall component (browser-native recording + VAD) ──
_VIDEOCALL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videocall_component")
_videocall_component = _stcomp.declare_component("videocall", path=_VIDEOCALL_DIR)

# region agent log
try:
    agent_log(
        "BOOT",
        "app.py:post_import",
        "imports ok",
        {"root": str(_ROOT)},
    )
except OSError:
    pass
# endregion

# ─────────────────────────────────────────────────────────────
# PREMIUM CSS — Dark Glassmorphism Theme
# ─────────────────────────────────────────────────────────────

PREMIUM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── Reset & Global ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background:
        linear-gradient(135deg, rgba(35, 211, 238, 0.08), transparent 34%),
        linear-gradient(225deg, rgba(245, 158, 11, 0.07), transparent 36%),
        linear-gradient(180deg, #050914 0%, #07111d 46%, #0d1520 100%) !important;
    color: #e0e0f0 !important;
}

[data-testid="stHeader"] {
    background: rgba(10, 10, 26, 0.8) !important;
    backdrop-filter: blur(20px) !important;
    border-bottom: 1px solid rgba(124, 58, 237, 0.15) !important;
}

/* Hide Streamlit branding */
#MainMenu, footer, header [data-testid="stToolbar"] { display: none !important; }

/* ── Custom Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: rgba(10, 10, 26, 0.4); }
::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #7c3aed, #00d4ff);
    border-radius: 10px;
}
::-webkit-scrollbar-thumb:hover { background: #00d4ff; }

/* ── Main Container ── */
.main .block-container {
    padding: 1rem 1.25rem 6rem 1.25rem !important;
    max-width: 1240px !important;
    margin: 0 auto !important;
}

/* ── Glassmorphism Card ── */
.glass-card {
    background: rgba(255, 255, 255, 0.04) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
    margin-bottom: 1rem !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3),
                inset 0 0 0 1px rgba(255, 255, 255, 0.05) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
}
.glass-card:hover {
    border-color: rgba(0, 212, 255, 0.2) !important;
    box-shadow: 0 8px 32px rgba(0, 212, 255, 0.1),
                inset 0 0 0 1px rgba(0, 212, 255, 0.1) !important;
    transform: translateY(-1px) !important;
}

/* ── Hero Section ── */
.hero-title {
    font-size: clamp(2rem, 5vw, 3.2rem);
    font-weight: 900;
    background: linear-gradient(135deg, #00d4ff 0%, #7c3aed 50%, #ff006e 100%);
    background-size: 200% 200%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: shimmer 4s ease-in-out infinite;
    margin-bottom: 0.25rem;
    line-height: 1.15;
    letter-spacing: -0.03em;
}
@keyframes shimmer {
    0%, 100% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
}

.hero-subtitle {
    font-size: 1rem;
    font-weight: 400;
    color: rgba(224, 224, 240, 0.6);
    margin-bottom: 1.5rem;
    letter-spacing: 0.01em;
    line-height: 1.6;
}

/* Astra product shell */
.astra-hero {
    min-height: 430px;
    display: grid;
    grid-template-columns: minmax(0, 0.9fr) minmax(420px, 1.1fr);
    gap: 32px;
    align-items: center;
    padding: 42px 0 26px;
    position: relative;
}
.astra-kicker {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    color: #34d399;
    font-size: 0.72rem;
    font-weight: 900;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    margin-bottom: 18px;
}
.astra-kicker::before {
    content: "";
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #34d399;
    box-shadow: 0 0 18px rgba(52, 211, 153, 0.75);
}
.astra-hero h1 {
    margin: 0;
    max-width: 620px;
    font-size: clamp(2.6rem, 6vw, 5.6rem);
    line-height: 0.92;
    font-weight: 950;
    letter-spacing: 0;
    color: #f8fbff;
}
.astra-hero h1 span {
    color: #23d3ee;
}
.astra-hero p {
    max-width: 560px;
    margin: 22px 0 0;
    color: rgba(219, 234, 254, 0.68);
    font-size: 1rem;
    line-height: 1.75;
}
.astra-hero-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 26px;
}
.astra-chip {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 9px 13px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.055);
    border: 1px solid rgba(255, 255, 255, 0.095);
    color: rgba(240, 249, 255, 0.82);
    font-size: 0.78rem;
    font-weight: 800;
}
.astra-chip strong { color: #23d3ee; }
.astra-hero-visual {
    position: relative;
    overflow: hidden;
    border-radius: 28px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: #07111d;
    box-shadow: 0 30px 90px rgba(0, 0, 0, 0.46);
}
.astra-hero-visual img {
    display: block;
    width: 100%;
    aspect-ratio: 1.56 / 1;
    object-fit: cover;
}
.astra-story-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
    margin: 6px 0 22px;
}
.astra-story-card {
    overflow: hidden;
    border-radius: 18px;
    background: rgba(8, 16, 28, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.16);
    box-shadow: 0 18px 46px rgba(0, 0, 0, 0.24);
}
.astra-story-card img {
    display: block;
    width: 100%;
    aspect-ratio: 1.56 / 1;
    object-fit: cover;
}
.astra-story-body {
    padding: 16px 16px 18px;
}
.astra-story-label {
    color: #f59e0b;
    font-size: 0.66rem;
    font-weight: 900;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.astra-story-title {
    color: #f8fbff;
    font-size: 1rem;
    font-weight: 850;
    margin-bottom: 6px;
}
.astra-story-copy {
    color: rgba(203, 213, 225, 0.68);
    font-size: 0.82rem;
    line-height: 1.55;
}

/* ── Status Indicator ── */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 16px;
    border-radius: 100px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.status-online {
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.3);
    color: #10b981;
}
.status-offline {
    background: rgba(239, 68, 68, 0.12);
    border: 1px solid rgba(239, 68, 68, 0.3);
    color: #ef4444;
}
.pulse-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    animation: pulse 2s ease-in-out infinite;
}
.pulse-dot.online { background: #10b981; }
.pulse-dot.offline { background: #ef4444; }
@keyframes pulse {
    0%, 100% { opacity: 1; box-shadow: 0 0 0 0 currentColor; }
    50% { opacity: 0.6; box-shadow: 0 0 0 6px transparent; }
}

/* ── Mode Selector Tabs ── */
.mode-tabs {
    display: flex;
    gap: 8px;
    padding: 6px;
    background: rgba(255, 255, 255, 0.03);
    border-radius: 14px;
    border: 1px solid rgba(255, 255, 255, 0.06);
    margin-bottom: 1.5rem;
    flex-wrap: wrap;
}
.mode-tab {
    flex: 1;
    min-width: 120px;
    padding: 12px 16px;
    border-radius: 10px;
    border: none;
    cursor: pointer;
    font-family: 'Inter', sans-serif;
    font-size: 0.82rem;
    font-weight: 600;
    text-align: center;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    background: transparent;
    color: rgba(224, 224, 240, 0.5);
}
.mode-tab:hover {
    background: rgba(255, 255, 255, 0.06);
    color: rgba(224, 224, 240, 0.8);
}
.mode-tab.active {
    background: linear-gradient(135deg, rgba(0, 212, 255, 0.15), rgba(124, 58, 237, 0.15));
    color: #00d4ff;
    border: 1px solid rgba(0, 212, 255, 0.25);
    box-shadow: 0 4px 15px rgba(0, 212, 255, 0.1);
}

/* ── Quick Start Cards ── */
.quick-cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 12px;
    margin: 1rem 0;
}
.quick-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 14px;
    padding: 1.2rem;
    cursor: pointer;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    text-align: left;
}
.quick-card:hover {
    background: rgba(0, 212, 255, 0.06);
    border-color: rgba(0, 212, 255, 0.2);
    transform: translateY(-3px);
    box-shadow: 0 12px 40px rgba(0, 212, 255, 0.08);
}
.quick-card-icon {
    font-size: 1.8rem;
    margin-bottom: 0.6rem;
    display: block;
}
.quick-card-title {
    font-weight: 700;
    font-size: 0.9rem;
    color: #e0e0f0;
    margin-bottom: 0.3rem;
}
.quick-card-desc {
    font-size: 0.78rem;
    color: rgba(224, 224, 240, 0.45);
    line-height: 1.5;
}

/* ── Tip Cards (Knowledge) ── */
.tip-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 0.75rem;
    transition: all 0.3s ease;
}
.tip-card:hover {
    border-color: rgba(124, 58, 237, 0.3);
    background: rgba(124, 58, 237, 0.04);
}
.tip-card-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 0.8rem;
}
.tip-card-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.4rem;
    flex-shrink: 0;
}
.tip-card-title {
    font-weight: 700;
    font-size: 1rem;
    color: #e0e0f0;
}
.tip-card-body {
    font-size: 0.85rem;
    line-height: 1.7;
    color: rgba(224, 224, 240, 0.65);
}

/* ── Stats Bar ── */
.stats-bar {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin: 1rem 0 1.5rem;
}
.stat-item {
    min-width: 0;
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.78), rgba(8, 16, 28, 0.78));
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 16px;
    padding: 1.15rem;
    text-align: left;
    box-shadow: 0 16px 42px rgba(0, 0, 0, 0.2);
}
.stat-value {
    font-size: 1.85rem;
    font-weight: 800;
    background: linear-gradient(135deg, #23d3ee, #34d399 55%, #f59e0b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: rgba(203, 213, 225, 0.5);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 4px;
}

/* ── Readiness Gauge ── */
.readiness-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 1.5rem;
}
.readiness-ring {
    width: 120px;
    height: 120px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.8rem;
    font-weight: 800;
    position: relative;
    margin-bottom: 0.75rem;
}
.readiness-label {
    font-size: 0.82rem;
    font-weight: 600;
    color: rgba(224, 224, 240, 0.6);
    text-align: center;
}

/* ── Chat Enhancements ── */
[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.02) !important;
    border: 1px solid rgba(255, 255, 255, 0.04) !important;
    border-radius: 16px !important;
    padding: 1rem 1.2rem !important;
    margin-bottom: 0.75rem !important;
    animation: fadeSlideIn 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
    backdrop-filter: blur(8px) !important;
}
[data-testid="stChatMessage"]:hover {
    border-color: rgba(255, 255, 255, 0.08) !important;
}
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}

.msg-meta {
    font-size: 0.7rem;
    color: rgba(224, 224, 240, 0.3);
    margin-top: 0.5rem;
    display: flex;
    align-items: center;
    gap: 12px;
}

/* ── Chat Input ── */
[data-testid="stChatInput"] {
    border-color: rgba(255, 255, 255, 0.08) !important;
}
[data-testid="stChatInput"] textarea {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 14px !important;
    color: #e0e0f0 !important;
    font-family: 'Inter', sans-serif !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: rgba(0, 212, 255, 0.4) !important;
    box-shadow: 0 0 0 3px rgba(0, 212, 255, 0.08) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, rgba(35, 211, 238, 0.11), rgba(52, 211, 153, 0.08)) !important;
    border: 1px solid rgba(35, 211, 238, 0.24) !important;
    border-radius: 12px !important;
    color: #67e8f9 !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.2rem !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    letter-spacing: 0.01em !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, rgba(35, 211, 238, 0.18), rgba(52, 211, 153, 0.14)) !important;
    border-color: rgba(35, 211, 238, 0.42) !important;
    box-shadow: 0 4px 20px rgba(35, 211, 238, 0.15) !important;
    transform: translateY(-1px) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #23d3ee, #34d399 58%, #f59e0b) !important;
    border: none !important;
    color: #04111d !important;
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 25px rgba(0, 212, 255, 0.3) !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(10, 10, 30, 0.95) !important;
    backdrop-filter: blur(20px) !important;
    border-right: 1px solid rgba(124, 58, 237, 0.12) !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdown"] {
    color: #c0c0d8 !important;
}

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 12px !important;
    color: #e0e0f0 !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── Text Input / Select ── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stSelectbox > div > div {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 10px !important;
    color: #e0e0f0 !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── Radio / Tabs ── */
.stRadio > div { gap: 4px !important; }
.stRadio label {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 10px !important;
    padding: 8px 16px !important;
    transition: all 0.2s ease !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: rgba(255, 255, 255, 0.03) !important;
    border-radius: 14px !important;
    padding: 4px !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    gap: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px !important;
    color: rgba(224, 224, 240, 0.5) !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    padding: 10px 20px !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(35, 211, 238, 0.14), rgba(52, 211, 153, 0.12)) !important;
    color: #67e8f9 !important;
    border-bottom-color: transparent !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}
[data-testid="stMetricValue"] {
    color: #00d4ff !important;
    font-weight: 800 !important;
}

/* ── Spinner ── */
.stSpinner > div {
    border-top-color: #00d4ff !important;
}

/* ── Source Cards ── */
.source-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 12px;
    padding: 1rem;
    margin: 0.4rem 0;
    font-size: 0.82rem;
    transition: all 0.2s ease;
}
.source-card:hover {
    border-color: rgba(0, 212, 255, 0.15);
}
.source-name {
    font-weight: 700;
    color: #7c3aed;
    font-size: 0.78rem;
    margin-bottom: 0.4rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.source-text {
    color: rgba(224, 224, 240, 0.5);
    line-height: 1.6;
    font-size: 0.8rem;
}

/* ── Timer ── */
.timer-display {
    font-size: 2.4rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    background: linear-gradient(135deg, #00d4ff, #7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    margin: 1rem 0;
}
.timer-label {
    text-align: center;
    font-size: 0.78rem;
    color: rgba(224, 224, 240, 0.4);
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── Score Badge ── */
.score-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 14px;
    border-radius: 100px;
    font-size: 0.78rem;
    font-weight: 700;
}
.score-excellent {
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.3);
    color: #10b981;
}
.score-good {
    background: rgba(0, 212, 255, 0.12);
    border: 1px solid rgba(0, 212, 255, 0.3);
    color: #00d4ff;
}
.score-fair {
    background: rgba(251, 191, 36, 0.12);
    border: 1px solid rgba(251, 191, 36, 0.3);
    color: #fbbf24;
}
.score-needs-work {
    background: rgba(239, 68, 68, 0.12);
    border: 1px solid rgba(239, 68, 68, 0.3);
    color: #ef4444;
}

/* ── Dividers ── */
hr {
    border: none !important;
    height: 1px !important;
    background: linear-gradient(90deg, transparent, rgba(124, 58, 237, 0.2), transparent) !important;
    margin: 1.5rem 0 !important;
}

/* ── Mobile ── */
@media (max-width: 640px) {
    .main .block-container {
        padding: 0.75rem 0.75rem 5rem 0.75rem !important;
    }
    .astra-hero {
        grid-template-columns: 1fr;
        min-height: auto;
        gap: 18px;
        padding-top: 24px;
    }
    .astra-hero-visual { border-radius: 18px; }
    .astra-story-grid {
        grid-template-columns: 1fr;
    }
    .quick-cards { grid-template-columns: 1fr 1fr; }
    .stats-bar { grid-template-columns: 1fr 1fr; }
}
</style>
"""


# ─────────────────────────────────────────────────────────────
# KNOWLEDGE TOPICS — for Quick Tips mode
# ─────────────────────────────────────────────────────────────

KNOWLEDGE_TOPICS = [
    {
        "icon": "⭐",
        "title": "STAR Method",
        "desc": "Situation → Task → Action → Result framework for behavioral answers",
        "color": "#fbbf24",
        "file": "01_star_method.md",
        "practice_q": "Tell me about a time you took ownership of a difficult problem.",
    },
    {
        "icon": "🧠",
        "title": "Behavioral Questions",
        "desc": "Leadership, conflict, failure, deadlines — prepare two stories per theme",
        "color": "#7c3aed",
        "file": "02_behavioral_questions.md",
        "practice_q": "Describe a situation where you had to resolve a conflict with a colleague.",
    },
    {
        "icon": "💻",
        "title": "Technical Interviews",
        "desc": "Clarify → think aloud → start simple → test your code → system design",
        "color": "#00d4ff",
        "file": "03_technical_interviews.md",
        "practice_q": "Walk me through how you would design a URL shortening service.",
    },
    {
        "icon": "❓",
        "title": "Questions to Ask",
        "desc": "Role, team, culture, growth — show curiosity about impact, not just perks",
        "color": "#10b981",
        "file": "04_questions_to_ask.md",
        "practice_q": "What questions would you ask at the end of an interview at a startup?",
    },
    {
        "icon": "💰",
        "title": "Salary & Offers",
        "desc": "Research, anchoring, total comp, negotiation tactics & red flags",
        "color": "#ff006e",
        "file": "05_salary_and_offers.md",
        "practice_q": "The recruiter asks 'What are your salary expectations?' — how do you respond?",
    },
]

MOCK_CATEGORIES = {
    "Behavioral": [
        "Tell me about a time you demonstrated leadership.",
        "Describe a situation where you had to deal with a difficult team member.",
        "Give an example of a time you failed and what you learned from it.",
        "Tell me about a time you had to meet a tight deadline.",
        "Describe a situation where you had to work with ambiguity.",
        "Tell me about a time you had to influence someone without authority.",
        "Give an example of when you went above and beyond your role.",
    ],
    "Technical": [
        "Explain the difference between a process and a thread.",
        "How would you design an API rate limiter?",
        "What is the CAP theorem and how does it apply to distributed systems?",
        "Describe a complex technical problem you solved recently.",
        "How do you approach debugging a production issue?",
        "Walk me through how you'd optimize a slow database query.",
        "Explain how you would design a real-time chat system.",
    ],
    "Situational": [
        "Your manager asks you to deliver a feature in half the estimated time. What do you do?",
        "You discover a critical bug right before a release. How do you handle it?",
        "A stakeholder keeps changing requirements mid-sprint. How do you respond?",
        "You disagree with a senior engineer's technical decision. What's your approach?",
        "You're asked to take over a project with poor documentation. How do you proceed?",
        "Your team is falling behind on sprint goals. What steps do you take?",
        "A colleague takes credit for your work in a meeting. How do you handle it?",
    ],
}

WELCOME_STARTERS = [
    "How do I answer 'Tell me about yourself'?",
    "Help me prepare for a behavioral interview",
    "Review my answer to a leadership question",
    "What questions should I ask the interviewer?",
]


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def _init_session():
    """Initialize all session state keys."""
    defaults = {
        "bootstrapped": False,
        "messages": [],
        "session_start": time.time(),
        "questions_asked": 0,
        "topics_covered": set(),
        "thumbs_up": 0,
        "thumbs_down": 0,
        # Mock interview
        "mock_active": False,
        "mock_question": "",
        "mock_category": "Behavioral",
        "mock_timer_start": None,
        "mock_timer_duration": 180,
        "mock_scores": [],
        # Voice interview
        "vi_phase": "setup",  # setup | speaking | listening | processing | feedback
        "vi_question": "",
        "vi_question_audio": None,
        "vi_category": "Behavioral",
        "vi_answer_text": "",
        "vi_feedback": "",
        "vi_feedback_audio": None,
        "vi_history": [],  # list of {question, answer, feedback}
        "vi_round": 0,
        # Video interview (1-to-1 video call)
        "vidint_phase": "welcome",
        "vidint_name": "",
        "vidint_category": "Behavioral",
        "vidint_num_questions": 5,
        "vidint_question": "",
        "vidint_question_audio": None,
        "vidint_answer_text": "",
        "vidint_feedback": "",
        "vidint_feedback_audio": None,
        "vidint_round": 0,
        "vidint_history": [],
        "vidint_proctor_events": [],
        "vidint_call_state": "question",
        # LLM settings
        "llm_backend_choice": LLM_BACKEND if LLM_BACKEND in ("groq", "ollama", "openai") else "groq",
        "ollama_model_ui": OLLAMA_MODEL,
        "ollama_url_ui": OLLAMA_BASE_URL,
        "openai_model_ui": OPENAI_MODEL,
        "groq_model_ui": GROQ_MODEL,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _relative_time(ts: float) -> str:
    """Human-friendly relative time."""
    diff = time.time() - ts
    if diff < 60:
        return "just now"
    if diff < 3600:
        m = int(diff / 60)
        return f"{m} min ago"
    h = int(diff / 3600)
    return f"{h}h ago"


def _asset_data_uri(filename: str) -> str:
    """Return a local asset as a data URI for HTML-rendered Streamlit blocks."""
    path = _ROOT / "assets" / filename
    if not path.exists():
        return ""
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _readiness_score() -> int:
    """Calculate interview readiness 0-100."""
    score = 0
    q = st.session_state.get("questions_asked", 0)
    score += min(q * 8, 40)  # up to 40 for questions
    topics = st.session_state.get("topics_covered", set())
    score += len(topics) * 8  # up to 40 for coverage (5 topics)
    up = st.session_state.get("thumbs_up", 0)
    score += min(up * 5, 20)  # up to 20 for good answers
    return min(score, 100)


def _readiness_message(score: int) -> str:
    if score >= 80:
        return "🔥 You're crushing it! Ready to ace that interview."
    if score >= 60:
        return "💪 Great progress! A few more topics and you'll be fully prepared."
    if score >= 30:
        return "📈 Good start! Keep practicing to build confidence."
    return "🚀 Let's get started! Try a mock interview or explore tips."


def _render_hero():
    """Render the Astra product hero."""
    _b = st.session_state.llm_backend_choice
    if _b == "openai":
        _m = st.session_state.openai_model_ui
    elif _b == "groq":
        _m = st.session_state.get("groq_model_ui", GROQ_MODEL)
    else:
        _m = st.session_state.ollama_model_ui
    status_class = "online"
    status_text = f"{_b.upper()} · {_m}"
    live_img = _asset_data_uri("astra-live-interview.png")
    proctor_img = _asset_data_uri("astra-proctor-vision.png")
    feedback_img = _asset_data_uri("astra-answer-intelligence.png")

    st.markdown(
        f"""
        <section class="astra-hero">
            <div>
                <div class="astra-kicker">Astra Interview Coach</div>
                <h1>Train for the interview <span>before it trains you.</span></h1>
                <p>
                    Astra turns practice into a live coaching room: video interviews,
                    proctoring alerts, answer intelligence, and role-aware feedback in
                    one focused workspace.
                </p>
                <div class="astra-hero-actions">
                    <div class="status-badge status-{status_class}">
                        <span class="pulse-dot {status_class}"></span>
                        {status_text}
                    </div>
                    <div class="astra-chip"><strong>Live</strong> video rounds</div>
                    <div class="astra-chip"><strong>Proctored</strong> practice</div>
                    <div class="astra-chip"><strong>RAG</strong> coaching memory</div>
                </div>
            </div>
            <div class="astra-hero-visual">
                <img src="{live_img}" alt="Astra live video interview interface concept">
            </div>
        </section>
        <section class="astra-story-grid" aria-label="Astra coaching capabilities">
            <article class="astra-story-card">
                <img src="{live_img}" alt="Astra live interview example">
                <div class="astra-story-body">
                    <div class="astra-story-label">Live room</div>
                    <div class="astra-story-title">Real interview pressure</div>
                    <div class="astra-story-copy">AI asks, listens, records, and responds like a real interviewer.</div>
                </div>
            </article>
            <article class="astra-story-card">
                <img src="{proctor_img}" alt="Astra proctor vision example">
                <div class="astra-story-body">
                    <div class="astra-story-label">Integrity layer</div>
                    <div class="astra-story-title">Face visibility and cheating alerts</div>
                    <div class="astra-story-copy">Camera guardrails warn when the candidate leaves frame or switches context.</div>
                </div>
            </article>
            <article class="astra-story-card">
                <img src="{feedback_img}" alt="Astra answer feedback example">
                <div class="astra-story-body">
                    <div class="astra-story-label">Answer intelligence</div>
                    <div class="astra-story-title">Sharper next attempt</div>
                    <div class="astra-story-copy">Feedback turns each response into specific clarity, impact, and STAR improvements.</div>
                </div>
            </article>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _render_stats():
    """Session analytics bar."""
    q = st.session_state.get("questions_asked", 0)
    topics = len(st.session_state.get("topics_covered", set()))
    elapsed = time.time() - st.session_state.get("session_start", time.time())
    mins = int(elapsed / 60)
    score = _readiness_score()

    st.markdown(
        f"""
        <div class="stats-bar">
            <div class="stat-item">
                <div class="stat-value">{q}</div>
                <div class="stat-label">Questions</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">{topics}/5</div>
                <div class="stat-label">Topics</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">{mins}m</div>
                <div class="stat-label">Session</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">{score}%</div>
                <div class="stat-label">Readiness</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_welcome():
    """Welcome message with quick-start cards."""
    st.markdown(
        """
        <div class="glass-card" style="text-align: center; padding: 2rem;">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🎯</div>
            <div style="font-size: 1.1rem; font-weight: 700; color: #e0e0f0; margin-bottom: 0.5rem;">
                Welcome to your AI Interview Coach
            </div>
            <div style="font-size: 0.85rem; color: rgba(224, 224, 240, 0.5); line-height: 1.7; max-width: 500px; margin: 0 auto;">
                I'm here to help you prepare for your next interview.
                Ask me anything, practice mock interviews, or get your answers reviewed.
                Choose a mode above or start with a quick question below.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # Starter chips
    cols = st.columns(2)
    for i, starter in enumerate(WELCOME_STARTERS):
        with cols[i % 2]:
            if st.button(f"💬 {starter}", key=f"starter_{i}", use_container_width=True):
                st.session_state.pending_user_message = starter
                st.rerun()


def _render_sources(hits: list[dict]):
    """Styled source citations."""
    if not hits:
        return
    with st.expander("📚 Sources used", expanded=False):
        for s in hits:
            src = s.get("source", "unknown")
            txt = s.get("text", "")
            preview = txt[:500] + ("…" if len(txt) > 500 else "")
            st.markdown(
                f"""<div class="source-card">
                    <div class="source-name">📄 {src}</div>
                    <div class="source-text">{preview}</div>
                </div>""",
                unsafe_allow_html=True,
            )


def _call_llm(prompt: str, hits: list[dict]) -> str:
    """Run the LLM with current settings."""
    _backend = st.session_state.llm_backend_choice
    _timeout = 360.0 if _backend == "ollama" else 120.0

    def _do():
        return llm.complete(
            prompt,
            hits,
            backend=_backend,
            api_key_override=(st.session_state.get("openai_sk") or "").strip() or None,
            ollama_base_url=(st.session_state.get("ollama_url_ui") or "").strip() or None,
            ollama_model=(st.session_state.get("ollama_model_ui") or "").strip() or None,
            openai_model=(st.session_state.get("openai_model_ui") or "").strip() or None,
            groq_api_key=(st.session_state.get("groq_sk") or "").strip() or None,
            groq_model=(st.session_state.get("groq_model_ui") or "").strip() or None,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_do)
        return fut.result(timeout=_timeout)


def _process_chat(prompt: str):
    """Process a chat message: retrieve → LLM → display."""
    st.session_state.messages.append({"role": "user", "content": prompt, "ts": time.time()})
    st.session_state.questions_asked = st.session_state.get("questions_asked", 0) + 1

    # Track topic coverage
    prompt_lower = prompt.lower()
    topic_keywords = {
        "star": "STAR Method",
        "behavioral": "Behavioral",
        "technical": "Technical",
        "question to ask": "Questions to Ask",
        "questions to ask": "Questions to Ask",
        "salary": "Salary & Offers",
        "offer": "Salary & Offers",
        "negotiate": "Salary & Offers",
        "leadership": "Behavioral",
        "conflict": "Behavioral",
        "failure": "Behavioral",
        "system design": "Technical",
    }
    for kw, topic in topic_keywords.items():
        if kw in prompt_lower:
            st.session_state.topics_covered.add(topic)

    with st.chat_message("user"):
        st.markdown(prompt)

    agent_log("H2", "app.py:pre_retrieve", "before retrieve", {
        "backend": st.session_state.llm_backend_choice, "prompt_len": len(prompt)
    })
    hits = retrieve(prompt)
    agent_log("H2", "app.py:post_retrieve", "after retrieve", {"n_hits": len(hits)})

    with st.chat_message("assistant"):
        with st.spinner("✨ Thinking..."):
            try:
                agent_log("H1", "app.py:pre_complete", "before llm.complete", {
                    "backend": st.session_state.llm_backend_choice,
                    "ollama_model": (st.session_state.get("ollama_model_ui") or "")[:40],
                    "openai_model": (st.session_state.get("openai_model_ui") or "")[:40],
                    "has_openai_key_ui": bool((st.session_state.get("openai_sk") or "").strip()),
                })
                answer = _call_llm(prompt, hits)
                agent_log("H1", "app.py:post_complete", "after llm.complete", {"answer_len": len(answer or "")})
            except concurrent.futures.TimeoutError:
                agent_log("H1", "app.py:complete_timeout", "fut.result timeout", {
                    "backend": st.session_state.llm_backend_choice
                })
                answer = (
                    "**⏱️ Timed out** waiting for the LLM. For Ollama: first reply can take "
                    "several minutes on CPU — try again, use a smaller model (e.g. `llama3.2:1b`), "
                    "or check `ollama list`. For OpenAI: check network and API status."
                )
            except Exception as e:
                agent_log("H4", "app.py:complete_exc", "llm.complete raised", {
                    "err_type": type(e).__name__, "err": str(e)[:300]
                })
                answer = f"**Error:** {e}"

        st.markdown(answer)
        _ans = str(answer or "")

        # Voice: Edge TTS
        if _ans.strip() and not _ans.startswith("**Error:**") and not _ans.startswith("**⏱️"):
            col_voice1, col_voice2 = st.columns(2)
            with col_voice1:
                if st.button("🔊 Play coach voice", key=f"voice_{len(st.session_state.messages)}", use_container_width=True):
                    with st.spinner("Generating speech…"):
                        _mp3 = edge_tts_to_mp3(answer)
                    if _mp3:
                        st.audio(_mp3, format="audio/mp3")
                    else:
                        st.warning("Could not generate speech. Check internet connection.")
            with col_voice2:
                speak_button(answer)

        # Source citations
        _render_sources(hits)

        # Timestamp
        st.markdown(
            f'<div class="msg-meta">🕐 {_relative_time(time.time())}</div>',
            unsafe_allow_html=True,
        )

    st.session_state.messages.append({
        "role": "assistant", "content": answer, "sources": hits, "ts": time.time()
    })


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────

def _render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align: center; margin-bottom: 1rem;">
                <div style="font-size: 1.8rem; margin-bottom: 0.25rem;">🎯</div>
                <div style="font-size: 1rem; font-weight: 800;
                    background: linear-gradient(135deg, #00d4ff, #7c3aed);
                    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                    background-clip: text;">Interview Coach</div>
                <div style="font-size: 0.72rem; color: rgba(224,224,240,0.4);
                    text-transform: uppercase; letter-spacing: 0.08em; margin-top: 2px;">RAG-Powered</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Readiness Score ──
        score = _readiness_score()
        if score < 30:
            ring_color = "#ef4444"
        elif score < 60:
            ring_color = "#fbbf24"
        elif score < 80:
            ring_color = "#00d4ff"
        else:
            ring_color = "#10b981"

        st.markdown(
            f"""
            <div class="readiness-container">
                <div class="readiness-ring" style="
                    background: conic-gradient({ring_color} {score * 3.6}deg, rgba(255,255,255,0.05) 0deg);
                ">
                    <div style="
                        width: 90px; height: 90px; border-radius: 50%;
                        background: #0f0f2e;
                        display: flex; align-items: center; justify-content: center;
                        font-size: 1.5rem; font-weight: 800; color: {ring_color};
                    ">{score}%</div>
                </div>
                <div class="readiness-label">Interview Readiness</div>
                <div style="font-size: 0.75rem; color: rgba(224,224,240,0.45); margin-top: 6px; text-align: center;">
                    {_readiness_message(score)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        # ── Voice Section ──
        st.markdown("##### 🎙️ Voice Input")
        if hasattr(st, "audio_input"):
            _rec = st.audio_input(
                "Record your question",
                help="Tap record, speak, stop. Then press Transcribe & send.",
            )
            if st.button("🚀 Transcribe & Send", use_container_width=True, type="primary"):
                if _rec is None:
                    st.warning("Record audio first.")
                else:
                    # Use Groq key for free Whisper, fall back to OpenAI
                    _voice_backend = "groq"
                    _k = (st.session_state.get("groq_sk") or "").strip() or get_groq_key()
                    if not _k:
                        _voice_backend = "openai"
                        _k = (st.session_state.get("openai_sk") or "").strip() or get_openai_key()
                    if not _k:
                        st.error("Transcription needs a **Groq** or **OpenAI** API key. Groq is free!")
                    else:
                        with st.spinner("Transcribing…"):
                            _mime = getattr(_rec, "type", "") or ""
                            _raw = _rec.getvalue() if hasattr(_rec, "getvalue") else bytes(_rec)
                            _txt = transcribe_audio_bytes(_raw, _k, mime_hint=_mime, backend=_voice_backend)
                        if _txt:
                            st.session_state.pending_user_message = _txt
                            st.rerun()
                        else:
                            st.warning("Could not transcribe — try again.")
        else:
            st.caption("Update Streamlit for voice recording.")

        st.divider()

        # ── LLM Settings ──
        st.markdown("##### ⚡ LLM Backend")
        st.radio(
            "Backend",
            options=["groq", "ollama", "openai"],
            format_func=lambda x: {
                "groq": "⚡ Groq (cloud, FREE)",
                "ollama": "🟢 Ollama (local, free)",
                "openai": "🔵 OpenAI (cloud, paid)",
            }[x],
            key="llm_backend_choice",
            help="Groq is free and fast. Get a key at console.groq.com.",
            label_visibility="collapsed",
        )

        _backend = st.session_state.llm_backend_choice

        if _backend == "groq":
            st.text_input(
                "Groq API Key",
                type="password",
                placeholder="gsk_... paste free key here",
                key="groq_sk",
                help="Get a free key at console.groq.com/keys",
            )
            st.text_input("Model", key="groq_model_ui", placeholder="llama-3.3-70b-versatile")
            _env = bool(get_groq_key())
            _ui = bool((st.session_state.get("groq_sk") or "").strip())
            if _ui:
                st.caption("✅ Using key from sidebar.")
            elif _env:
                st.caption("✅ Using key from `.env`.")
            else:
                st.info("🆓 Get a **free** API key at [console.groq.com/keys](https://console.groq.com/keys)")
        elif _backend == "ollama":
            st.text_input("Model", key="ollama_model_ui", placeholder="llama3.2")
            st.text_input("Base URL", key="ollama_url_ui", placeholder="http://127.0.0.1:11434")
            st.caption(f"Run: `ollama pull {st.session_state.ollama_model_ui}`")
        else:
            st.text_input(
                "API Key",
                type="password",
                placeholder="sk-... paste here",
                key="openai_sk",
                help="Stored in this browser tab only.",
            )
            st.text_input("Model", key="openai_model_ui", placeholder="gpt-4o-mini")
            _env = bool(get_openai_key())
            _ui = bool((st.session_state.get("openai_sk") or "").strip())
            if _ui:
                st.caption("✅ Using key from sidebar.")
            elif _env:
                st.caption("✅ Using key from `.env`.")
            else:
                st.warning("Add an API key above or set `OPENAI_API_KEY` in `.env`.")

        st.divider()

        # ── Knowledge Base ──
        st.markdown("##### 📚 Knowledge Base")
        cnt = collection_count()
        st.markdown(
            f"""<div class="stat-item" style="margin-bottom: 0.5rem;">
                <div class="stat-value">{cnt}</div>
                <div class="stat-label">Indexed Chunks</div>
            </div>""",
            unsafe_allow_html=True,
        )
        if st.button("🔄 Re-index knowledge/", use_container_width=True):
            with st.spinner("Indexing…"):
                n = ingest_knowledge_dir()
            st.success(f"Added {n} new chunk(s).")

        st.divider()

        # ── Add Context ──
        st.markdown("##### 📝 Add Your Context")
        note = st.text_area(
            "Job description, company notes, STAR stories…",
            height=100,
            placeholder="Paste text to embed for this interview.",
            label_visibility="collapsed",
        )
        if st.button("💾 Save to knowledge", use_container_width=True):
            if note.strip():
                sid = add_user_note(note.strip())
                st.success(f"Saved as `{sid}`")
            else:
                st.warning("Paste some text first.")


# ─────────────────────────────────────────────────────────────
# MODE: FREE CHAT
# ─────────────────────────────────────────────────────────────

def _mode_free_chat():
    # Show chat history
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                if m.get("sources"):
                    _render_sources(m["sources"])
                ts = m.get("ts")
                if ts:
                    st.markdown(
                        f'<div class="msg-meta">🕐 {_relative_time(ts)}</div>',
                        unsafe_allow_html=True,
                    )

    # Welcome state
    if not st.session_state.messages:
        _render_welcome()

    # Chat input
    prompt = st.chat_input("Ask for feedback, practice a question, or paste your answer…")
    if st.session_state.get("pending_user_message"):
        prompt = st.session_state.pop("pending_user_message")

    if prompt:
        _process_chat(prompt)


# ─────────────────────────────────────────────────────────────
# MODE: MOCK INTERVIEW
# ─────────────────────────────────────────────────────────────

def _mode_mock_interview():
    import random

    st.markdown(
        """<div class="glass-card">
            <div style="font-size: 1.1rem; font-weight: 700; color: #e0e0f0; margin-bottom: 0.5rem;">
                🎯 Mock Interview Mode
            </div>
            <div style="font-size: 0.85rem; color: rgba(224,224,240,0.5); line-height: 1.6;">
                Practice with timed questions. Select a category, get a question,
                answer within the time limit, and receive structured feedback with scores.
            </div>
        </div>""",
        unsafe_allow_html=True,
    )

    # Settings row
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        category = st.selectbox(
            "Category",
            list(MOCK_CATEGORIES.keys()),
            key="mock_category_select",
        )
    with col2:
        timer_mins = st.selectbox("Timer", [2, 3, 5], index=1, key="mock_timer_select")
    with col3:
        st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
        start_btn = st.button("🎲 New Question", type="primary", use_container_width=True)

    if start_btn:
        q = random.choice(MOCK_CATEGORIES[category])
        st.session_state.mock_question = q
        st.session_state.mock_active = True
        st.session_state.mock_timer_start = time.time()
        st.session_state.mock_timer_duration = timer_mins * 60
        st.session_state.mock_category = category
        st.rerun()

    # Active question
    if st.session_state.get("mock_active") and st.session_state.get("mock_question"):
        q = st.session_state.mock_question

        # Question card
        st.markdown(
            f"""<div class="glass-card" style="border-left: 3px solid #7c3aed;">
                <div style="font-size: 0.72rem; font-weight: 700; color: #7c3aed;
                    text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.5rem;">
                    {st.session_state.mock_category} Question
                </div>
                <div style="font-size: 1.05rem; font-weight: 600; color: #e0e0f0; line-height: 1.6;">
                    {q}
                </div>
            </div>""",
            unsafe_allow_html=True,
        )

        # Timer
        if st.session_state.mock_timer_start:
            elapsed = time.time() - st.session_state.mock_timer_start
            remaining = max(0, st.session_state.mock_timer_duration - elapsed)
            mins_left = int(remaining // 60)
            secs_left = int(remaining % 60)
            timer_color = "#10b981" if remaining > 60 else ("#fbbf24" if remaining > 30 else "#ef4444")
            st.markdown(
                f"""<div class="timer-label">Time Remaining</div>
                <div class="timer-display" style="-webkit-text-fill-color: {timer_color}; color: {timer_color}; background: none;">
                    {mins_left:02d}:{secs_left:02d}
                </div>""",
                unsafe_allow_html=True,
            )

        # Answer input
        answer = st.text_area(
            "Your answer",
            height=200,
            placeholder="Type your answer here. Use the STAR method for behavioral questions...",
            key="mock_answer_input",
        )

        col_submit, col_skip = st.columns(2)
        with col_submit:
            if st.button("📤 Submit Answer", type="primary", use_container_width=True):
                if answer.strip():
                    st.session_state.mock_active = False
                    review_prompt = (
                        f"I'm practicing for a mock interview. The category is {st.session_state.mock_category}.\n\n"
                        f"**Interview Question:** {q}\n\n"
                        f"**My Answer:** {answer}\n\n"
                        f"Please evaluate my answer and provide:\n"
                        f"1. **Structure Score** (1-10): How well-organized is the answer?\n"
                        f"2. **Specificity Score** (1-10): How specific and detailed?\n"
                        f"3. **Impact Score** (1-10): How compelling is the result/outcome?\n"
                        f"4. **Communication Score** (1-10): Clarity and conciseness?\n"
                        f"5. **Overall Score** (1-10)\n\n"
                        f"Then provide specific feedback on strengths, weaknesses, and a suggested improved version."
                    )
                    _process_chat(review_prompt)
                    st.session_state.topics_covered.add(st.session_state.mock_category)
                else:
                    st.warning("Type your answer before submitting.")
        with col_skip:
            if st.button("⏭️ Skip Question", use_container_width=True):
                st.session_state.mock_active = False
                st.session_state.mock_question = ""
                st.rerun()

    # Past mock scores
    if st.session_state.messages:
        with st.expander("📊 Mock Interview History", expanded=False):
            mock_count = 0
            for m in st.session_state.messages:
                if m["role"] == "user" and "mock interview" in m.get("content", "").lower():
                    mock_count += 1
            if mock_count:
                st.markdown(f"**{mock_count}** mock question(s) practiced this session.")
            else:
                st.caption("No mock interviews completed yet.")


# ─────────────────────────────────────────────────────────────
# MODE: ANSWER REVIEW
# ─────────────────────────────────────────────────────────────

def _mode_answer_review():
    st.markdown(
        """<div class="glass-card">
            <div style="font-size: 1.1rem; font-weight: 700; color: #e0e0f0; margin-bottom: 0.5rem;">
                📝 Answer Review Mode
            </div>
            <div style="font-size: 0.85rem; color: rgba(224,224,240,0.5); line-height: 1.6;">
                Paste an interview question and your draft answer. Get a detailed STAR-method critique
                with actionable improvements.
            </div>
        </div>""",
        unsafe_allow_html=True,
    )

    question = st.text_input(
        "Interview question",
        placeholder="e.g., Tell me about a time you demonstrated leadership",
        key="review_question",
    )

    answer = st.text_area(
        "Your draft answer",
        height=250,
        placeholder=(
            "Paste your full answer here.\n\n"
            "Tip: Use the STAR format —\n"
            "  Situation: Set the scene\n"
            "  Task: What was your responsibility?\n"
            "  Action: What did YOU do? (most detail here)\n"
            "  Result: What was the outcome? (use metrics!)"
        ),
        key="review_answer",
    )

    review_type = st.radio(
        "Review focus",
        ["Full STAR Analysis", "Quick Feedback", "Rewrite Suggestion"],
        horizontal=True,
        key="review_type",
    )

    if st.button("🔍 Review My Answer", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("Enter the interview question.")
        elif not answer.strip():
            st.warning("Paste your answer to review.")
        else:
            focus_instructions = {
                "Full STAR Analysis": (
                    "Provide a comprehensive STAR-method analysis:\n"
                    "- Rate each STAR component (Situation/Task/Action/Result) on a scale of 1-10\n"
                    "- Identify what's missing or weak in each section\n"
                    "- Suggest specific improvements with example phrases\n"
                    "- Provide an overall score and a one-line verdict"
                ),
                "Quick Feedback": (
                    "Give concise, bullet-point feedback:\n"
                    "- Top 3 strengths\n"
                    "- Top 3 areas for improvement\n"
                    "- One-line overall verdict"
                ),
                "Rewrite Suggestion": (
                    "Rewrite the answer as a polished, interview-ready version.\n"
                    "Keep the same story/facts but improve:\n"
                    "- Structure (clear STAR flow)\n"
                    "- Specificity (add detail where vague)\n"
                    "- Impact (quantify results)\n"
                    "- Conciseness (cut fluff)\n"
                    "Then briefly note what you changed and why."
                ),
            }

            review_prompt = (
                f"I need you to review my interview answer.\n\n"
                f"**Question:** {question}\n\n"
                f"**My Answer:** {answer}\n\n"
                f"**Review Type:** {review_type}\n\n"
                f"{focus_instructions[review_type]}"
            )
            _process_chat(review_prompt)
            st.session_state.topics_covered.add("STAR Method")

    # Show chat history for context
    if st.session_state.messages:
        st.divider()
        st.markdown("##### 💬 Review History")
        for m in st.session_state.messages[-6:]:  # last 3 exchanges
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m["role"] == "assistant" and m.get("sources"):
                    _render_sources(m["sources"])


# ─────────────────────────────────────────────────────────────
# MODE: QUICK TIPS
# ─────────────────────────────────────────────────────────────

def _mode_quick_tips():
    st.markdown(
        """<div class="glass-card">
            <div style="font-size: 1.1rem; font-weight: 700; color: #e0e0f0; margin-bottom: 0.5rem;">
                📚 Quick Tips Library
            </div>
            <div style="font-size: 0.85rem; color: rgba(224,224,240,0.5); line-height: 1.6;">
                Browse interview preparation topics from the knowledge base.
                Expand any card to read the full guide, then practice with a related question.
            </div>
        </div>""",
        unsafe_allow_html=True,
    )

    knowledge_dir = _cfg.KNOWLEDGE_DIR

    for topic in KNOWLEDGE_TOPICS:
        # Read file content
        fpath = knowledge_dir / topic["file"]
        if fpath.exists():
            content = fpath.read_text(encoding="utf-8", errors="replace")
        else:
            content = f"*File `{topic['file']}` not found in knowledge directory.*"

        with st.expander(f"{topic['icon']} {topic['title']}", expanded=False):
            st.markdown(
                f"""<div class="tip-card-body" style="margin-bottom: 1rem;">
                    <div style="font-size: 0.82rem; color: rgba(224,224,240,0.5); margin-bottom: 1rem;">
                        {topic['desc']}
                    </div>
                </div>""",
                unsafe_allow_html=True,
            )

            st.markdown(content)

            st.divider()
            col1, col2 = st.columns(2)
            with col1:
                if st.button(
                    f"🎯 Practice this topic",
                    key=f"practice_{topic['file']}",
                    use_container_width=True,
                    type="primary",
                ):
                    st.session_state.pending_user_message = topic["practice_q"]
                    st.session_state.topics_covered.add(topic["title"])
                    st.rerun()
            with col2:
                if st.button(
                    f"💬 Ask about this",
                    key=f"ask_{topic['file']}",
                    use_container_width=True,
                ):
                    st.session_state.pending_user_message = f"Explain the key points about {topic['title'].lower()} for interview preparation."
                    st.session_state.topics_covered.add(topic["title"])
                    st.rerun()


# ─────────────────────────────────────────────────────────────
# MODE: VOICE INTERVIEW (Speaking Coach)
# ─────────────────────────────────────────────────────────────

def _auto_play_audio(audio_bytes: bytes, key: str = ""):
    """Auto-play audio using st.audio with autoplay."""
    if audio_bytes:
        st.audio(audio_bytes, format="audio/mp3", autoplay=True)


def _generate_question_audio(question: str) -> bytes | None:
    """Generate TTS audio for a question."""
    return edge_tts_to_mp3(question)


def _get_voice_transcription_key() -> tuple[str, str]:
    """Get API key and backend for voice transcription."""
    # Prefer Groq (free)
    _k = (st.session_state.get("groq_sk") or "").strip() or get_groq_key()
    if _k:
        return _k, "groq"
    # Fall back to OpenAI
    _k = (st.session_state.get("openai_sk") or "").strip() or get_openai_key()
    if _k:
        return _k, "openai"
    return "", ""


def _mode_voice_interview():
    """Voice-based interview with speaking coach."""
    import random
    import base64

    phase = st.session_state.get("vi_phase", "setup")

    # ── CSS for voice interview ──
    st.markdown("""
    <style>
    .vi-phase-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(124,58,237,0.2);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .vi-speaking-indicator {
        display: inline-flex;
        align-items: center;
        gap: 10px;
        padding: 10px 24px;
        border-radius: 100px;
        font-size: 0.85rem;
        font-weight: 700;
        animation: viPulse 1.5s ease-in-out infinite;
    }
    .vi-coach-speaking {
        background: rgba(124,58,237,0.15);
        border: 1px solid rgba(124,58,237,0.3);
        color: #a78bfa;
    }
    .vi-listening {
        background: rgba(239,68,68,0.12);
        border: 1px solid rgba(239,68,68,0.3);
        color: #ef4444;
    }
    @keyframes viPulse {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.03); opacity: 0.85; }
    }
    .vi-wave-bars {
        display: inline-flex;
        align-items: center;
        gap: 3px;
        height: 24px;
        margin-left: 8px;
    }
    .vi-wave-bar {
        width: 3px;
        border-radius: 2px;
        animation: viWave 1.2s ease-in-out infinite;
    }
    .vi-wave-bar:nth-child(1) { animation-delay: 0s; height: 8px; }
    .vi-wave-bar:nth-child(2) { animation-delay: 0.15s; height: 16px; }
    .vi-wave-bar:nth-child(3) { animation-delay: 0.3s; height: 24px; }
    .vi-wave-bar:nth-child(4) { animation-delay: 0.15s; height: 16px; }
    .vi-wave-bar:nth-child(5) { animation-delay: 0s; height: 8px; }
    @keyframes viWave {
        0%, 100% { transform: scaleY(0.5); }
        50% { transform: scaleY(1); }
    }
    .vi-question-box {
        background: linear-gradient(135deg, rgba(124,58,237,0.08), rgba(0,212,255,0.05));
        border: 1px solid rgba(124,58,237,0.2);
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
        font-size: 1.15rem;
        font-weight: 600;
        color: #e0e0f0;
        line-height: 1.6;
        text-align: center;
    }
    .vi-transcript-box {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(0,212,255,0.15);
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        margin: 0.75rem 0;
        font-size: 0.95rem;
        color: #c0c0e0;
        line-height: 1.7;
        min-height: 60px;
    }
    .vi-round-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 14px;
        border-radius: 100px;
        font-size: 0.72rem;
        font-weight: 700;
        background: rgba(0,212,255,0.1);
        border: 1px solid rgba(0,212,255,0.2);
        color: #00d4ff;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 1rem;
    }
    .vi-history-item {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 14px;
        padding: 1.2rem;
        margin-bottom: 0.75rem;
    }
    .vi-history-q {
        font-weight: 700;
        color: #a78bfa;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
    }
    .vi-history-a {
        color: rgba(224,224,240,0.6);
        font-size: 0.82rem;
        line-height: 1.6;
    }
    </style>
    """, unsafe_allow_html=True)

    # ────────────────────────────────────────
    # PHASE: SETUP
    # ────────────────────────────────────────
    if phase == "setup":
        st.markdown("""
        <div class="vi-phase-card">
            <div style="font-size: 3rem; margin-bottom: 0.75rem;">🎙️</div>
            <div style="font-size: 1.3rem; font-weight: 800; color: #e0e0f0; margin-bottom: 0.5rem;">
                Voice Interview Mode
            </div>
            <div style="font-size: 0.9rem; color: rgba(224,224,240,0.5); line-height: 1.7; max-width: 550px; margin: 0 auto 1.5rem;">
                Your AI coach will <strong style="color:#a78bfa">speak questions aloud</strong>.
                You <strong style="color:#00d4ff">answer by speaking</strong> into your microphone.
                The coach then gives spoken feedback. It's like a real interview!
            </div>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])
        with col1:
            vi_category = st.selectbox(
                "Interview Category",
                list(MOCK_CATEGORIES.keys()),
                key="vi_category_select",
                help="Choose the type of questions",
            )
        with col2:
            st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)

        if st.button("🎤 Start Voice Interview", type="primary", use_container_width=True):
            # Check for API key
            _k, _backend = _get_voice_transcription_key()

            # Pick a random question
            q = random.choice(MOCK_CATEGORIES[vi_category])

            # Generate TTS
            with st.spinner("🔊 Coach is preparing the question..."):
                q_audio = _generate_question_audio(
                    f"Okay, here's your interview question. {q}"
                )

            st.session_state.vi_category = vi_category
            st.session_state.vi_question = q
            st.session_state.vi_question_audio = q_audio
            st.session_state.vi_phase = "speaking"
            st.session_state.vi_round += 1
            st.session_state.vi_answer_text = ""
            st.session_state.vi_feedback = ""
            st.session_state.vi_feedback_audio = None
            st.rerun()

        # Show history
        if st.session_state.get("vi_history"):
            st.divider()
            st.markdown(f"##### 📊 Session History — {len(st.session_state.vi_history)} question(s)")
            for i, h in enumerate(reversed(st.session_state.vi_history), 1):
                with st.expander(f"Round {len(st.session_state.vi_history) - i + 1}: {h['question'][:60]}...", expanded=False):
                    st.markdown(f"**🎤 Your answer:**\n\n{h.get('answer', 'N/A')}")
                    st.divider()
                    st.markdown(f"**🧑‍🏫 Coach feedback:**\n\n{h.get('feedback', 'N/A')}")

    # ────────────────────────────────────────
    # PHASE: SPEAKING (Coach asks question)
    # ────────────────────────────────────────
    elif phase == "speaking":
        q = st.session_state.vi_question
        rnd = st.session_state.vi_round

        st.markdown(
            f'<div class="vi-round-badge">Round {rnd} · {st.session_state.vi_category}</div>',
            unsafe_allow_html=True,
        )

        # Speaking indicator
        st.markdown("""
        <div style="text-align: center; margin: 1rem 0;">
            <div class="vi-speaking-indicator vi-coach-speaking">
                🧑‍🏫 Coach is speaking
                <div class="vi-wave-bars">
                    <div class="vi-wave-bar" style="background: #a78bfa;"></div>
                    <div class="vi-wave-bar" style="background: #7c3aed;"></div>
                    <div class="vi-wave-bar" style="background: #a78bfa;"></div>
                    <div class="vi-wave-bar" style="background: #7c3aed;"></div>
                    <div class="vi-wave-bar" style="background: #a78bfa;"></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Auto-play the question
        q_audio = st.session_state.vi_question_audio
        if q_audio:
            _auto_play_audio(q_audio, key=f"q_audio_{rnd}")

        # Show question text
        st.markdown(f'<div class="vi-question-box">"{q}"</div>', unsafe_allow_html=True)

        st.markdown("""
        <div style="text-align: center; color: rgba(224,224,240,0.4); font-size: 0.82rem; margin: 1rem 0;">
            Listen to the question, then click <strong>Ready to Answer</strong> when you're ready to record your response.
        </div>
        """, unsafe_allow_html=True)

        if st.button("🎤 Ready to Answer", type="primary", use_container_width=True):
            st.session_state.vi_phase = "listening"
            st.rerun()

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🔊 Replay Question", use_container_width=True):
                st.rerun()  # replays autoplay
        with col_b:
            if st.button("⏭️ Skip Question", use_container_width=True):
                st.session_state.vi_phase = "setup"
                st.rerun()

    # ────────────────────────────────────────
    # PHASE: LISTENING (Candidate answers)
    # ────────────────────────────────────────
    elif phase == "listening":
        q = st.session_state.vi_question
        rnd = st.session_state.vi_round

        st.markdown(
            f'<div class="vi-round-badge">Round {rnd} · {st.session_state.vi_category}</div>',
            unsafe_allow_html=True,
        )

        # Show question for reference
        st.markdown(f'<div class="vi-question-box" style="font-size: 0.95rem; padding: 1rem 1.5rem;">"{q}"</div>', unsafe_allow_html=True)

        # Listening indicator
        st.markdown("""
        <div style="text-align: center; margin: 1rem 0;">
            <div class="vi-speaking-indicator vi-listening">
                🔴 Recording — Speak your answer now
                <div class="vi-wave-bars">
                    <div class="vi-wave-bar" style="background: #ef4444;"></div>
                    <div class="vi-wave-bar" style="background: #dc2626;"></div>
                    <div class="vi-wave-bar" style="background: #ef4444;"></div>
                    <div class="vi-wave-bar" style="background: #dc2626;"></div>
                    <div class="vi-wave-bar" style="background: #ef4444;"></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Audio recording widget
        st.markdown("""
        <div style="text-align: center; color: rgba(224,224,240,0.5); font-size: 0.82rem; margin-bottom: 0.5rem;">
            🎙️ Click the microphone below to start recording → speak → click again to stop
        </div>
        """, unsafe_allow_html=True)

        _rec = st.audio_input(
            "Record your answer",
            key=f"vi_recording_{rnd}",
            help="Click the mic to start recording, speak your answer, then click again to stop.",
        )

        if _rec is not None:
            st.success("✅ Recording captured! Click **Submit Answer** to continue.")

        col1, col2 = st.columns(2)
        with col1:
            submit_disabled = _rec is None
            if st.button(
                "📤 Submit Answer",
                type="primary",
                use_container_width=True,
                disabled=submit_disabled,
            ):
                if _rec is not None:
                    st.session_state.vi_phase = "processing"
                    st.session_state._vi_recording = _rec
                    st.rerun()
        with col2:
            if st.button("✍️ Type Instead", use_container_width=True):
                st.session_state.vi_phase = "typing"
                st.rerun()

    # ────────────────────────────────────────
    # PHASE: TYPING (fallback text input)
    # ────────────────────────────────────────
    elif phase == "typing":
        q = st.session_state.vi_question
        rnd = st.session_state.vi_round

        st.markdown(
            f'<div class="vi-round-badge">Round {rnd} · {st.session_state.vi_category}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="vi-question-box" style="font-size: 0.95rem; padding: 1rem 1.5rem;">"{q}"</div>', unsafe_allow_html=True)

        typed_answer = st.text_area(
            "Type your answer",
            height=200,
            placeholder="Type your response here...",
            key=f"vi_typed_{rnd}",
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("📤 Submit Answer", type="primary", use_container_width=True):
                if typed_answer.strip():
                    st.session_state.vi_answer_text = typed_answer.strip()
                    st.session_state.vi_phase = "evaluating"
                    st.rerun()
                else:
                    st.warning("Please type your answer.")
        with col2:
            if st.button("🎤 Back to Voice", use_container_width=True):
                st.session_state.vi_phase = "listening"
                st.rerun()

    # ────────────────────────────────────────
    # PHASE: PROCESSING (Transcribing audio)
    # ────────────────────────────────────────
    elif phase == "processing":
        st.markdown("""
        <div class="vi-phase-card">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">🔄</div>
            <div style="font-size: 1rem; font-weight: 700; color: #e0e0f0;">
                Processing your answer...
            </div>
        </div>
        """, unsafe_allow_html=True)

        _rec = st.session_state.get("_vi_recording")
        if _rec is not None:
            _k, _voice_backend = _get_voice_transcription_key()
            if _k:
                with st.spinner("🎧 Transcribing your answer..."):
                    _mime = getattr(_rec, "type", "") or ""
                    _raw = _rec.getvalue() if hasattr(_rec, "getvalue") else bytes(_rec)
                    _txt = transcribe_audio_bytes(_raw, _k, mime_hint=_mime, backend=_voice_backend)

                if _txt:
                    st.session_state.vi_answer_text = _txt
                    st.session_state.vi_phase = "confirm"
                    st.rerun()
                else:
                    st.error("Could not transcribe audio. Please try again or type your answer.")
                    if st.button("🎤 Try Again", type="primary"):
                        st.session_state.vi_phase = "listening"
                        st.rerun()
                    if st.button("✍️ Type Instead"):
                        st.session_state.vi_phase = "typing"
                        st.rerun()
            else:
                st.error("No API key found for transcription. Please add a Groq or OpenAI key in the sidebar.")
                if st.button("✍️ Type Instead", type="primary"):
                    st.session_state.vi_phase = "typing"
                    st.rerun()
        else:
            st.error("No recording found. Please try again.")
            if st.button("🎤 Try Again", type="primary"):
                st.session_state.vi_phase = "listening"
                st.rerun()

    # ────────────────────────────────────────
    # PHASE: CONFIRM (Review transcript)
    # ────────────────────────────────────────
    elif phase == "confirm":
        q = st.session_state.vi_question
        rnd = st.session_state.vi_round
        answer = st.session_state.vi_answer_text

        st.markdown(
            f'<div class="vi-round-badge">Round {rnd} · {st.session_state.vi_category}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="vi-question-box" style="font-size: 0.95rem; padding: 1rem 1.5rem;">"{q}"</div>', unsafe_allow_html=True)

        st.markdown("##### 📝 Your Answer (transcribed)")
        st.markdown(f'<div class="vi-transcript-box">{answer}</div>', unsafe_allow_html=True)

        edited = st.text_area(
            "Edit if needed (optional)",
            value=answer,
            height=120,
            key=f"vi_edit_{rnd}",
            label_visibility="collapsed",
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("✅ Get Feedback", type="primary", use_container_width=True):
                st.session_state.vi_answer_text = edited.strip() or answer
                st.session_state.vi_phase = "evaluating"
                st.rerun()
        with col2:
            if st.button("🎤 Re-record", use_container_width=True):
                st.session_state.vi_phase = "listening"
                st.rerun()
        with col3:
            if st.button("⏭️ Skip", use_container_width=True):
                st.session_state.vi_phase = "setup"
                st.rerun()

    # ────────────────────────────────────────
    # PHASE: EVALUATING (LLM + TTS)
    # ────────────────────────────────────────
    elif phase == "evaluating":
        q = st.session_state.vi_question
        answer = st.session_state.vi_answer_text

        st.markdown("""
        <div class="vi-phase-card">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">🧑‍🏫</div>
            <div style="font-size: 1rem; font-weight: 700; color: #e0e0f0;">
                Coach is evaluating your answer...
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Build prompt for evaluation
        eval_prompt = (
            f"I just answered an interview question in a voice mock interview.\n\n"
            f"**Question:** {q}\n\n"
            f"**My spoken answer (transcribed):** {answer}\n\n"
            f"Please give me concise spoken-style feedback as if you're talking to me face-to-face. "
            f"Keep it conversational and encouraging but honest. Include:\n"
            f"1. What I did well (briefly)\n"
            f"2. What could be stronger (specific suggestions)\n"
            f"3. A quick tip for next time\n"
            f"4. An overall rating: Excellent / Good / Fair / Needs Work\n\n"
            f"Keep your response under 200 words since it will be read aloud."
        )

        with st.spinner("🧠 Getting coach feedback..."):
            try:
                hits = retrieve(q)
                feedback = _call_llm(eval_prompt, hits)
                st.session_state.vi_feedback = feedback
            except Exception as e:
                st.session_state.vi_feedback = f"I had trouble evaluating your answer. Error: {e}. But keep practicing — the effort matters!"

        with st.spinner("🔊 Generating coach voice..."):
            fb_audio = _generate_question_audio(st.session_state.vi_feedback)
            st.session_state.vi_feedback_audio = fb_audio

        # Track stats
        st.session_state.questions_asked += 1
        st.session_state.topics_covered.add(st.session_state.vi_category)

        # Save to history
        st.session_state.vi_history.append({
            "question": q,
            "answer": answer,
            "feedback": st.session_state.vi_feedback,
            "category": st.session_state.vi_category,
            "round": st.session_state.vi_round,
        })

        st.session_state.vi_phase = "feedback"
        st.rerun()

    # ────────────────────────────────────────
    # PHASE: FEEDBACK (Coach speaks feedback)
    # ────────────────────────────────────────
    elif phase == "feedback":
        q = st.session_state.vi_question
        answer = st.session_state.vi_answer_text
        feedback = st.session_state.vi_feedback
        rnd = st.session_state.vi_round

        st.markdown(
            f'<div class="vi-round-badge">Round {rnd} · {st.session_state.vi_category} · Feedback</div>',
            unsafe_allow_html=True,
        )

        # Speaking indicator
        st.markdown("""
        <div style="text-align: center; margin: 0.75rem 0;">
            <div class="vi-speaking-indicator vi-coach-speaking">
                🧑‍🏫 Coach is giving feedback
                <div class="vi-wave-bars">
                    <div class="vi-wave-bar" style="background: #a78bfa;"></div>
                    <div class="vi-wave-bar" style="background: #7c3aed;"></div>
                    <div class="vi-wave-bar" style="background: #a78bfa;"></div>
                    <div class="vi-wave-bar" style="background: #7c3aed;"></div>
                    <div class="vi-wave-bar" style="background: #a78bfa;"></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Auto-play feedback
        fb_audio = st.session_state.vi_feedback_audio
        if fb_audio:
            _auto_play_audio(fb_audio, key=f"fb_audio_{rnd}")

        # Show question and answer
        with st.expander("📋 Your Q&A", expanded=False):
            st.markdown(f"**Q:** {q}")
            st.markdown(f"**A:** {st.session_state.vi_answer_text}")

def _mode_video_interview():
    """Seamless 1-to-1 video call interview — no submit buttons."""
    import random
    import html as _html
    import time
    import streamlit.components.v1 as components

    phase = st.session_state.get("vidint_phase", "welcome")

    # ── Inline CSS for Video Call (Premium Workspace Design) ──
    st.markdown("""
    <style>
    /* ═══ Preparation Workspace ═══ */
    .prep-workspace {
        display: grid; grid-template-columns: minmax(0, 0.9fr) minmax(420px, 1.1fr);
        gap: 28px; margin: 0.25rem 0 1.35rem; align-items: center;
    }
    .prep-label {
        font-size: 0.65rem; font-weight: 800; text-transform: uppercase;
        letter-spacing: 0.16em; color: #34d399; margin-bottom: 0.75rem;
    }
    .prep-heading {
        font-size: clamp(2rem, 4vw, 4.2rem); font-weight: 950; line-height: 0.98;
        color: #f8fbff; margin-bottom: 1rem; letter-spacing: 0;
    }
    .prep-subtext {
        font-size: 0.98rem; color: rgba(203,213,225,0.68);
        line-height: 1.75; margin-bottom: 1.35rem; max-width: 580px;
    }
    .prep-subtext strong { color: #67e8f9; font-weight: 800; }
    .prep-media {
        overflow: hidden; border-radius: 24px;
        border: 1px solid rgba(148,163,184,0.18);
        background: #07111d;
        box-shadow: 0 28px 80px rgba(0,0,0,0.38);
    }
    .prep-media img { width: 100%; display: block; aspect-ratio: 1.56 / 1; object-fit: cover; }
    .prep-proof {
        display: grid; grid-template-columns: repeat(3, 1fr);
        gap: 12px; margin: 0.75rem 0 1.1rem;
    }
    .prep-proof-item {
        padding: 12px 13px; border-radius: 14px;
        background: rgba(255,255,255,0.045);
        border: 1px solid rgba(255,255,255,0.08);
    }
    .prep-proof-num {
        font-size: 1.2rem; font-weight: 900;
        color: #f59e0b; margin-bottom: 2px;
    }
    .prep-proof-label {
        font-size: 0.7rem; font-weight: 800; letter-spacing: 0.08em;
        text-transform: uppercase; color: rgba(203,213,225,0.62);
    }

    /* ═══ Form Panel ═══ */
    .prep-form {
        background: linear-gradient(145deg, rgba(15,20,35,0.95), rgba(10,15,30,0.9));
        border: 1.5px solid rgba(124,58,237,0.15); border-radius: 20px;
        padding: 1.8rem; box-shadow: 0 12px 40px rgba(0,0,0,0.35);
    }
    .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.2rem; margin-bottom: 1.2rem; }
    .form-label {
        display: block; font-size: 0.62rem; font-weight: 800;
        text-transform: uppercase; letter-spacing: 0.12em;
        color: rgba(224,224,240,0.4); margin-bottom: 0.4rem;
    }

    /* ═══ Session Design Cards ═══ */
    .session-design { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin: 1.1rem 0; }
    .sd-card {
        overflow: hidden;
        background: linear-gradient(145deg, rgba(15,23,42,0.8), rgba(8,16,28,0.72));
        border: 1px solid rgba(148,163,184,0.16); border-radius: 18px; padding: 0;
        transition: all 0.35s ease;
    }
    .sd-card:hover {
        border-color: rgba(35,211,238,0.28); transform: translateY(-3px);
        box-shadow: 0 18px 46px rgba(0,0,0,0.28);
    }
    .sd-media { width: 100%; aspect-ratio: 1.56 / 1; object-fit: cover; display: block; }
    .sd-body { padding: 1rem; }
    .sd-icon {
        width: 36px; height: 36px; border-radius: 10px;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.1rem; margin-bottom: 0.8rem;
    }
    .sd-icon.purple { background: rgba(124,58,237,0.12); }
    .sd-icon.cyan   { background: rgba(0,212,255,0.1); }
    .sd-icon.green  { background: rgba(16,185,129,0.1); }
    .sd-title {
        font-size: 0.62rem; font-weight: 800; text-transform: uppercase;
        letter-spacing: 0.12em; color: #f59e0b; margin-bottom: 0.5rem;
    }
    .sd-text { font-size: 0.82rem; color: rgba(203,213,225,0.68); line-height: 1.6; }

    /* ═══ How it Works ═══ */
    .hw-steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 0.5rem 0 1rem; }
    .hw-step {
        text-align: center; padding: 1rem 0.6rem;
        background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); border-radius: 12px;
    }
    .hw-num {
        width: 28px; height: 28px; border-radius: 50%;
        background: rgba(124,58,237,0.15); color: #a78bfa;
        font-weight: 800; font-size: 0.72rem;
        display: inline-flex; align-items: center; justify-content: center; margin-bottom: 0.5rem;
    }
    .hw-label { font-size: 0.7rem; font-weight: 600; color: rgba(224,224,240,0.45); line-height: 1.5; }

    /* ═══ Phase Card ═══ */
    .vc-phase-card {
        background: rgba(255,255,255,0.03); border: 1px solid rgba(124,58,237,0.2);
        border-radius: 20px; padding: 2rem; text-align: center; margin: 1rem 0;
    }

    /* ═══ Responsive ═══ */
    @media (max-width: 700px) {
        .prep-workspace { grid-template-columns: 1fr; gap: 1.2rem; }
        .prep-media { border-radius: 18px; }
        .prep-proof { grid-template-columns: 1fr; }
        .session-design { grid-template-columns: 1fr; }
        .hw-steps { grid-template-columns: repeat(2, 1fr); }
        .prep-heading { font-size: 1.6rem; }
    }
    </style>
    """, unsafe_allow_html=True)

    # ── HTML Template: System Check + Webcam ──
    _SYSCHECK_HTML = """<!DOCTYPE html>
<html>
<head>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:transparent;font-family:'Inter',sans-serif;color:#e0e0f0}
.sc-wrap{display:flex;gap:28px;padding:12px 8px;min-height:440px}
.sc-left{flex:1.2;display:flex;flex-direction:column;justify-content:center}
.sc-right{flex:1;display:flex;align-items:center;justify-content:center}
.sc-greet{font-size:1.05rem;font-weight:500;color:rgba(224,224,240,.7);margin-bottom:6px}
.sc-title{font-size:1.7rem;font-weight:800;color:#e0e0f0;line-height:1.3;margin-bottom:10px}
.sc-sub{font-size:.84rem;color:rgba(224,224,240,.5);line-height:1.7;margin-bottom:24px}
.sc-checks{display:flex;flex-direction:column;gap:10px;margin-bottom:20px}
.sc-chk{display:flex;align-items:center;gap:14px;padding:14px 16px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.06);border-radius:12px;transition:all .3s ease}
.sc-chk.ok{border-color:rgba(16,185,129,.25);background:rgba(16,185,129,.05)}
.sc-chk.warn{border-color:rgba(251,191,36,.25);background:rgba(251,191,36,.05)}
.sc-chk.fail{border-color:rgba(239,68,68,.25);background:rgba(239,68,68,.05)}
.sc-icon{font-size:1.3rem;width:30px;text-align:center;flex-shrink:0}
.sc-ct{font-weight:600;font-size:.88rem;color:#e0e0f0}
.sc-cd{font-size:.73rem;color:rgba(224,224,240,.4);margin-top:2px}
.sc-retry{display:inline-flex;align-items:center;gap:8px;padding:10px 24px;border-radius:10px;border:1px solid rgba(0,212,255,.3);background:rgba(0,212,255,.08);color:#00d4ff;font-family:'Inter',sans-serif;font-size:.84rem;font-weight:600;cursor:pointer;transition:all .2s ease}
.sc-retry:hover{background:rgba(0,212,255,.15);border-color:rgba(0,212,255,.5)}
.sc-cam{width:100%;max-width:370px;border-radius:16px;overflow:hidden;position:relative;background:#12122a;border:2px solid rgba(124,58,237,.25);box-shadow:0 10px 36px rgba(0,0,0,.5)}
.sc-cam video{width:100%;display:none;transform:scaleX(-1)}
.sc-ntag{position:absolute;bottom:12px;left:12px;background:rgba(0,0,0,.65);backdrop-filter:blur(8px);padding:5px 14px;border-radius:8px;font-size:.8rem;font-weight:600;color:#fff}
.sc-ph{display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:280px;color:rgba(224,224,240,.3);font-size:.82rem}
.sc-ph .ic{font-size:3.5rem;margin-bottom:10px}
@keyframes spin{to{transform:rotate(360deg)}}
.sp{width:16px;height:16px;border:2px solid rgba(0,212,255,.2);border-top-color:#00d4ff;border-radius:50%;animation:spin .8s linear infinite;display:inline-block}
@media(max-width:600px){.sc-wrap{flex-direction:column}.sc-right{order:-1}}
</style>
</head>
<body>
<div class="sc-wrap">
<div class="sc-left">
<div class="sc-greet">Hi __NAME__!</div>
<div class="sc-title">Welcome to your<br>AI Interview</div>
<div class="sc-sub">Before starting, we'll run a quick system check to make sure your camera and microphone work seamlessly.</div>
<div class="sc-checks">
<div class="sc-chk" id="ci"><span class="sc-icon" id="ii"><span class="sp"></span></span><div><div class="sc-ct">Internet speed</div><div class="sc-cd" id="di">Checking...</div></div></div>
<div class="sc-chk" id="cc"><span class="sc-icon" id="ic"><span class="sp"></span></span><div><div class="sc-ct">Camera and microphone access</div><div class="sc-cd" id="dc">Requesting access...</div></div></div>
</div>
<button class="sc-retry" onclick="runChecks()">Try again</button>
</div>
<div class="sc-right">
<div class="sc-cam">
<video id="wc" autoplay muted playsinline></video>
<div class="sc-ntag">__NAME__</div>
<div id="ph" class="sc-ph"><div class="ic">&#x1F4F7;</div><div>Waiting for camera...</div></div>
</div>
</div>
</div>
<script>
var cs=null;
function chkNet(){var e=document.getElementById('ci'),i=document.getElementById('ii'),d=document.getElementById('di');i.innerHTML='<span class="sp"></span>';d.textContent='Checking...';e.className='sc-chk';return fetch('https://www.google.com/favicon.ico',{mode:'no-cors',cache:'no-store'}).then(function(){i.textContent='\\u2705';d.textContent='Connected';e.className='sc-chk ok';return true}).catch(function(){i.textContent='\\u274C';d.textContent='Connection failed';e.className='sc-chk fail';return false})}
function chkCam(){var e=document.getElementById('cc'),i=document.getElementById('ic'),d=document.getElementById('dc');i.innerHTML='<span class="sp"></span>';d.textContent='Requesting access...';e.className='sc-chk';return navigator.mediaDevices.getUserMedia({video:true,audio:true}).then(function(stream){if(cs){cs.getTracks().forEach(function(t){t.stop()})};cs=stream;var v=document.getElementById('wc');v.srcObject=cs;v.style.display='block';document.getElementById('ph').style.display='none';i.textContent='\\u2705';d.textContent='Camera and microphone connected';e.className='sc-chk ok';return true}).catch(function(x){i.textContent='\\u26A0\\uFE0F';d.textContent=x.name==='NotAllowedError'?'Please allow camera access and try again':'Could not access camera';e.className='sc-chk warn';document.getElementById('ph').innerHTML='<div class="ic">\\u26A0\\uFE0F</div><div>Please allow camera and microphone access.</div>';return false})}
function runChecks(){chkNet().then(function(){return chkCam()})}
runChecks();
</script>
</body>
</html>"""

    # ── HTML Template: Webcam Preview ──
    _WEBCAM_HTML = """<!DOCTYPE html>
<html>
<head>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:transparent;font-family:'Inter',sans-serif}
.cc{position:relative;width:100%;border-radius:16px;overflow:hidden;background:#12122a;border:2px solid rgba(124,58,237,.25);box-shadow:0 8px 28px rgba(0,0,0,.4)}
.cc video{width:100%;display:none;transform:scaleX(-1)}
.nt{position:absolute;bottom:12px;left:12px;background:rgba(0,0,0,.65);backdrop-filter:blur(8px);padding:5px 14px;border-radius:7px;font-size:.78rem;font-weight:600;color:#fff}
.lb{position:absolute;top:12px;right:12px;background:rgba(239,68,68,.85);padding:3px 10px;border-radius:6px;font-size:.68rem;font-weight:700;color:#fff;display:flex;align-items:center;gap:4px;animation:bk 2s infinite}
.ld{width:6px;height:6px;border-radius:50%;background:#fff}
@keyframes bk{0%,100%{opacity:1}50%{opacity:.5}}
.ph{display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:__MIN_H__;color:rgba(224,224,240,.3);font-size:.8rem}
.ph .pi{font-size:3rem;margin-bottom:8px}
</style>
</head>
<body>
<div class="cc">
<video id="wc" autoplay muted playsinline></video>
<div class="nt">__NAME__</div>
<div class="lb"><div class="ld"></div>LIVE</div>
<div id="ph" class="ph"><div class="pi">&#x1F4F7;</div><div>Starting camera...</div></div>
</div>
<script>
(function(){navigator.mediaDevices.getUserMedia({video:true,audio:false}).then(function(s){var v=document.getElementById('wc');v.srcObject=s;v.style.display='block';document.getElementById('ph').style.display='none'}).catch(function(){document.getElementById('ph').innerHTML='<div class="pi">&#x1F464;</div><div>Camera unavailable</div>'})})();
</script>
</body>
</html>"""

    def _webcam(name, height=380, min_h="260px"):
        h = (_WEBCAM_HTML
             .replace("__NAME__", _html.escape(name))
             .replace("__MIN_H__", min_h))
        components.html(h, height=height)

    live_img = _asset_data_uri("astra-live-interview.png")
    proctor_img = _asset_data_uri("astra-proctor-vision.png")
    feedback_img = _asset_data_uri("astra-answer-intelligence.png")
    # ═══════════════════════════════════════════════════════════
    # PHASE: WELCOME  (Preparation Workspace)
    # ═══════════════════════════════════════════════════════════
    if phase == "welcome":
        st.markdown(f"""
        <div class="prep-workspace">
            <div class="prep-left">
                <div class="prep-label">Astra Video Interview</div>
                <div class="prep-heading">
                    A modern interview room that watches the signal.
                </div>
                <div class="prep-subtext">
                    Practice in a live camera workflow with <strong>AI questions</strong>,
                    <strong>proctoring alerts</strong>, and answer feedback that feels
                    closer to a real hiring screen.
                </div>
                <div class="prep-proof">
                    <div class="prep-proof-item">
                        <div class="prep-proof-num">01</div>
                        <div class="prep-proof-label">Live video</div>
                    </div>
                    <div class="prep-proof-item">
                        <div class="prep-proof-num">02</div>
                        <div class="prep-proof-label">Face checks</div>
                    </div>
                    <div class="prep-proof-item">
                        <div class="prep-proof-num">03</div>
                        <div class="prep-proof-label">Coach review</div>
                    </div>
                </div>
            </div>
            <div class="prep-media">
                <img src="{proctor_img}" alt="Astra proctored interview concept">
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Session Design Cards ──
        st.markdown(f"""
        <div class="session-design">
            <div class="sd-card">
                <img class="sd-media" src="{live_img}" alt="Astra live interview room">
                <div class="sd-body">
                    <div class="sd-title">Live interview room</div>
                    <div class="sd-text">Astra speaks the question, records the answer, and keeps the flow moving without submit buttons.</div>
                </div>
            </div>
            <div class="sd-card">
                <img class="sd-media" src="{proctor_img}" alt="Astra proctoring guardrails">
                <div class="sd-body">
                    <div class="sd-title">Proctoring guardrails</div>
                    <div class="sd-text">Face visibility, tab switching, camera loss, and suspicious shortcuts become real-time alerts.</div>
                </div>
            </div>
            <div class="sd-card">
                <img class="sd-media" src="{feedback_img}" alt="Astra answer intelligence">
                <div class="sd-body">
                    <div class="sd-title">Answer intelligence</div>
                    <div class="sd-text">Every round ends with concise feedback on clarity, specificity, impact, and interview readiness.</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Form Fields ──
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input(
                "CANDIDATE",
                placeholder="Your full name",
                key="vidint_name_input",
            )
        with col2:
            category = st.selectbox(
                "INTERVIEW TRACK",
                list(MOCK_CATEGORIES.keys()),
                key="vidint_cat_select",
            )

        num_q = st.select_slider(
            "NUMBER OF QUESTIONS",
            options=[3, 5, 7, 10],
            value=5,
            key="vidint_num_q_slider",
        )

        # ── How it Works ──
        st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)

        if st.button("\U0001f680 Start Interview", type="primary", use_container_width=True):
            if name.strip():
                st.session_state.vidint_name = name.strip()
                st.session_state.vidint_category = category
                st.session_state.vidint_num_questions = num_q
                st.session_state.vidint_phase = "system_check"
                st.session_state.vidint_round = 0
                st.session_state.vidint_history = []
                st.session_state.vidint_proctor_events = []
                st.session_state.vidint_call_state = "question"
                st.rerun()
            else:
                st.warning("Please enter your name to continue.")

    # ═══════════════════════════════════════════════════════════
    # PHASE: SYSTEM CHECK
    # ═══════════════════════════════════════════════════════════
    elif phase == "system_check":
        name = _html.escape(st.session_state.get("vidint_name", "Candidate"))
        components.html(_SYSCHECK_HTML.replace("__NAME__", name), height=500)

        st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("\u2705 Start Video Call", type="primary", use_container_width=True):
                st.session_state.vidint_phase = "preparing"
                st.rerun()
        with col2:
            if st.button("\u2190 Back", use_container_width=True):
                st.session_state.vidint_phase = "welcome"
                st.rerun()

    # ═══════════════════════════════════════════════════════════
    # PHASE: PREPARING  (generate question + TTS, then jump to call)
    # ═══════════════════════════════════════════════════════════
    elif phase == "preparing":
        st.markdown("""
        <div class="vc-phase-card">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">&#x1F3AF;</div>
            <div style="font-size: 1.1rem; font-weight: 700; color: #e0e0f0;">
                Preparing your question\u2026
            </div>
        </div>
        """, unsafe_allow_html=True)

        with st.spinner("\U0001f3af Coach is preparing\u2026"):
            cat = st.session_state.vidint_category
            q = random.choice(MOCK_CATEGORIES[cat])
            q_audio = _generate_question_audio(
                f"Here's your interview question. {q}"
            )

        st.session_state.vidint_question = q
        st.session_state.vidint_question_audio = q_audio
        st.session_state.vidint_round += 1
        st.session_state.vidint_answer_text = ""
        st.session_state.vidint_feedback = ""
        st.session_state.vidint_feedback_audio = None
        st.session_state.vidint_call_state = "question"
        st.session_state.vidint_phase = "call"
        st.rerun()

    # ═══════════════════════════════════════════════════════════
    # PHASE: CALL  (real-time 1-to-1 video call — no buttons)
    # ═══════════════════════════════════════════════════════════
    elif phase == "call":
        name = st.session_state.vidint_name
        q = st.session_state.vidint_question
        rnd = st.session_state.vidint_round
        total = st.session_state.vidint_num_questions
        cat = st.session_state.vidint_category
        call_state = st.session_state.get("vidint_call_state", "question")

        # Encode audio bytes → base64 for JS component
        q_audio_b64 = ""
        if st.session_state.vidint_question_audio:
            q_audio_b64 = base64.b64encode(
                st.session_state.vidint_question_audio
            ).decode("ascii")

        fb_audio_b64 = ""
        if st.session_state.get("vidint_feedback_audio"):
            fb_audio_b64 = base64.b64encode(
                st.session_state.vidint_feedback_audio
            ).decode("ascii")

        # ── Render the custom videocall component ──
        result = _videocall_component(
            mode=call_state,
            question=q,
            questionAudioB64=q_audio_b64,
            feedback=st.session_state.get("vidint_feedback", ""),
            feedbackAudioB64=fb_audio_b64,
            userName=name,
            roundNum=rnd,
            totalRounds=total,
            category=cat,
            key="vc_main",
            default=None,
        )

        # ── Handle component events ──
        if result and isinstance(result, dict):

            # USER FINISHED SPEAKING → auto-transcribe + evaluate
            if result.get("type") == "audio_ready" and call_state == "question":
                audio_b64 = result.get("data", "")
                audio_mime = result.get("mime", "audio/webm")
                raw_proctor_events = result.get("proctorEvents", [])
                round_proctor_events = []
                def _proctor_int(value, default=0):
                    try:
                        return int(value)
                    except (TypeError, ValueError):
                        return default

                if isinstance(raw_proctor_events, list):
                    for ev in raw_proctor_events[:40]:
                        if not isinstance(ev, dict):
                            continue
                        round_proctor_events.append({
                            "id": str(ev.get("id", ""))[:80],
                            "round": _proctor_int(ev.get("round"), rnd),
                            "key": str(ev.get("key", "alert"))[:60],
                            "severity": str(ev.get("severity", "warn"))[:20],
                            "title": str(ev.get("title", "Proctor alert"))[:80],
                            "message": str(ev.get("message", ""))[:180],
                            "elapsedSec": _proctor_int(ev.get("elapsedSec"), 0),
                            "at": str(ev.get("at", ""))[:40],
                        })

                if audio_b64:
                    audio_bytes = base64.b64decode(audio_b64)

                    # 1) Transcribe
                    _k, _vb = _get_voice_transcription_key()
                    _txt = None
                    if _k:
                        _txt = transcribe_audio_bytes(
                            audio_bytes, _k,
                            mime_hint=audio_mime, backend=_vb,
                        )

                    if _txt:
                        st.session_state.vidint_answer_text = _txt
                        if round_proctor_events:
                            st.session_state.vidint_proctor_events.extend(
                                round_proctor_events
                            )

                        proctor_note = "No proctoring alerts were recorded."
                        if round_proctor_events:
                            proctor_note = "; ".join(
                                f"{ev['title']}: {ev['message']}"
                                for ev in round_proctor_events[:6]
                            )

                        # 2) Evaluate with LLM
                        eval_prompt = (
                            f"I answered this interview question in a live "
                            f"video call.\n\n"
                            f"**Question:** {q}\n\n"
                            f"**My answer:** {_txt}\n\n"
                            f"**Proctoring alerts:** {proctor_note}\n\n"
                            f"Give me quick, spoken-style feedback "
                            f"(max 60 words):\n"
                            f"1. What I did well\n"
                            f"2. What to improve\n"
                            f"3. Rating: Excellent / Good / Fair / "
                            f"Needs Work\n"
                            f"Keep it conversational — it will be "
                            f"read aloud."
                        )
                        try:
                            hits = retrieve(q)
                            feedback = _call_llm(eval_prompt, hits)
                        except Exception as e:
                            feedback = (
                                f"I had trouble evaluating. Error: {e}. "
                                f"Keep practicing!"
                            )

                        # 3) Generate feedback TTS
                        fb_audio = _generate_question_audio(feedback)

                        # 4) Save to history
                        st.session_state.vidint_feedback = feedback
                        st.session_state.vidint_feedback_audio = fb_audio
                        st.session_state.vidint_history.append({
                            "question": q,
                            "answer": _txt,
                            "feedback": feedback,
                            "proctor_events": round_proctor_events,
                            "category": cat,
                            "round": rnd,
                        })
                        st.session_state.questions_asked += 1
                        st.session_state.topics_covered.add(cat)

                        # 5) Switch to feedback mode
                        st.session_state.vidint_call_state = "feedback"
                        st.rerun()
                    else:
                        st.toast(
                            "Couldn't hear you clearly — speak a bit "
                            "louder. Listening again…",
                            icon="🎤",
                        )

            # FEEDBACK FINISHED → advance to next question
            # Guard: only process when call_state is "feedback" to
            # prevent the stale component value from firing repeatedly.
            elif (result.get("type") == "feedback_done"
                  and call_state == "feedback"):
                if rnd < total:
                    next_q = random.choice(MOCK_CATEGORIES[cat])
                    next_audio = _generate_question_audio(next_q)
                    st.session_state.vidint_question = next_q
                    st.session_state.vidint_question_audio = next_audio
                    st.session_state.vidint_round += 1
                    st.session_state.vidint_answer_text = ""
                    st.session_state.vidint_feedback = ""
                    st.session_state.vidint_feedback_audio = None
                    st.session_state.vidint_call_state = "question"
                else:
                    st.session_state.vidint_phase = "summary"
                st.rerun()

        # ── Small end-call button ──
        _, _, col_end = st.columns([5, 3, 2])
        with col_end:
            if st.button("\U0001f6d1 End Call", use_container_width=True):
                st.session_state.vidint_phase = "summary"
                st.rerun()



    # ═══════════════════════════════════════════════════════════
    # PHASE: SUMMARY
    # ═══════════════════════════════════════════════════════════
    elif phase == "summary":
        history = st.session_state.vidint_history

        st.markdown(f"""
        <div class="vc-phase-card">
            <div style="font-size: 3.5rem; margin-bottom: 0.5rem;">&#x1F3C6;</div>
            <div style="font-size: 1.4rem; font-weight: 800; color: #e0e0f0;
                margin-bottom: 0.5rem;">
                Interview Complete!
            </div>
            <div style="font-size: 0.9rem; color: rgba(224,224,240,0.5);
                line-height: 1.7;">
                You practiced
                <strong style="color:#00d4ff">{len(history)} question(s)</strong>
                this session. Review your performance below.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if history:
            summary_text = (
                f"Great job completing {len(history)} interview questions! "
                f"Review your answers and feedback below."
            )
            with st.spinner("\U0001f50a Coach wrapping up\u2026"):
                summary_audio = _generate_question_audio(summary_text)
            if summary_audio:
                st.audio(summary_audio, format="audio/mp3", autoplay=True)

            for i, h in enumerate(history, 1):
                _q_preview = h["question"][:50]
                with st.expander(
                    f"Round {i} \u2014 {h.get('category', '')} \u2014 "
                    f"{_q_preview}\u2026",
                    expanded=(i == len(history)),
                ):
                    st.markdown(f"**Question:** {h['question']}")
                    st.divider()
                    st.markdown(
                        f"**Your Answer:**\n\n{h.get('answer', 'N/A')}"
                    )
                    st.divider()
                    st.markdown(
                        f"**Coach Feedback:**\n\n{h.get('feedback', 'N/A')}"
                    )
                    events = h.get("proctor_events", [])
                    st.divider()
                    if events:
                        st.markdown("**Proctoring Alerts:**")
                        for ev in events[:10]:
                            elapsed = ev.get("elapsedSec", 0)
                            st.caption(
                                f"{elapsed}s - {ev.get('title', 'Alert')}: "
                                f"{ev.get('message', '')}"
                            )
                    else:
                        st.caption("Proctoring Alerts: none recorded.")

        if st.button(
            "\U0001f4f9 Start New Interview",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.vidint_phase = "welcome"
            st.session_state.vidint_round = 0
            st.session_state.vidint_history = []
            st.session_state.vidint_proctor_events = []
            st.session_state.vidint_call_state = "question"
            st.rerun()



# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Astra Interview Coach",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(PREMIUM_CSS, unsafe_allow_html=True)

    _init_session()

    # Bootstrap knowledge
    if not st.session_state.bootstrapped:
        if collection_count() == 0:
            with st.spinner("🔮 First run: indexing knowledge base…"):
                ingest_knowledge_dir()
        st.session_state.bootstrapped = True

    # Sidebar
    _render_sidebar()

    # Hero
    _render_hero()

    # Session Stats
    _render_stats()

    # Mode selector — Voice Interview is the primary tab
    tab_video, tab_voice, tab_chat, tab_mock, tab_review, tab_tips = st.tabs([
        "📹 Video Interview",
        "🎤 Voice Interview",
        "💬 Free Chat",
        "🎯 Mock Interview",
        "📝 Answer Review",
        "📚 Quick Tips",
    ])

    with tab_video:
        _mode_video_interview()

    with tab_voice:
        _mode_voice_interview()

    with tab_chat:
        _mode_free_chat()

    with tab_mock:
        _mode_mock_interview()

    with tab_review:
        _mode_answer_review()

    with tab_tips:
        _mode_quick_tips()


if __name__ == "__main__":
    main()

