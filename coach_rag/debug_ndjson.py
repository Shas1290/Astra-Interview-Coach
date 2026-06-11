"""Debug-mode NDJSON logger (session 4e28ba). Do not log secrets."""
from __future__ import annotations

import json
import time
from pathlib import Path

# Project folder (reliable write vs OneDrive Desktop root)
_LOG_PATH = Path(__file__).resolve().parents[1] / "debug-4e28ba.log"
_SESSION = "4e28ba"


def agent_log(
    hypothesis_id: str,
    location: str,
    message: str,
    data: dict | None = None,
    run_id: str = "pre-fix",
) -> None:
    payload = {
        "sessionId": _SESSION,
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data or {},
        "timestamp": int(time.time() * 1000),
    }
    try:
        with open(_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except OSError:
        pass
