"""JSON-file-backed persistence for content records, the audit log, and appeals.

Two files under ``data/``:
  - content.json    : {content_id: record}   — current state + status per submission
  - audit_log.json  : [event, ...]            — append-only, every decision & appeal

A module-level lock serializes read-modify-write so concurrent requests on the
Flask dev server don't corrupt the files. This is deliberately simple (no DB) per
the project's scope.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_CONTENT_PATH = os.path.join(_DATA_DIR, "content.json")
_LOG_PATH = os.path.join(_DATA_DIR, "audit_log.json")

_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_files() -> None:
    os.makedirs(_DATA_DIR, exist_ok=True)
    for path, empty in ((_CONTENT_PATH, {}), (_LOG_PATH, [])):
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(empty, fh)


def _read(path: str):
    _ensure_files()
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write(path: str, data) -> None:
    _ensure_files()
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _append_log(entry: dict) -> None:
    log = _read(_LOG_PATH)
    log.append(entry)
    _write(_LOG_PATH, log)


def record_submission(*, content: str, title: str | None, creator: str | None,
                      classification, label: dict) -> dict:
    """Persist a new submission + its decision, append an audit entry, return the record."""
    with _lock:
        content_id = uuid.uuid4().hex[:12]
        ts = _now()
        record = {
            "content_id": content_id,
            "title": title,
            "creator": creator,
            "content": content,
            "submitted_at": ts,
            "status": "classified",
            "decision": {
                "attribution": classification.attribution,
                "confidence": classification.confidence,
                "p_ai": classification.p_ai,
                "signals": classification.signals,
                "label": label,
            },
        }
        contents = _read(_CONTENT_PATH)
        contents[content_id] = record
        _write(_CONTENT_PATH, contents)

        _append_log({
            "event_id": uuid.uuid4().hex[:12],
            "timestamp": ts,
            "event": "submission",
            "content_id": content_id,
            "attribution": classification.attribution,
            "confidence": classification.confidence,
            "p_ai": classification.p_ai,
            "signals": classification.signals,
            "label_variant": label["variant"],
        })
        return record


def get_content(content_id: str) -> dict | None:
    with _lock:
        return _read(_CONTENT_PATH).get(content_id)


def record_appeal(*, content_id: str, reasoning: str) -> dict | None:
    """Log an appeal, flip status to 'under review'. Returns updated record or None."""
    with _lock:
        contents = _read(_CONTENT_PATH)
        record = contents.get(content_id)
        if record is None:
            return None

        ts = _now()
        previous_status = record["status"]
        record["status"] = "under review"
        record.setdefault("appeals", []).append({"reasoning": reasoning, "appealed_at": ts})
        contents[content_id] = record
        _write(_CONTENT_PATH, contents)

        _append_log({
            "event_id": uuid.uuid4().hex[:12],
            "timestamp": ts,
            "event": "appeal",
            "content_id": content_id,
            "reasoning": reasoning,
            "previous_status": previous_status,
            "new_status": "under review",
            "original_decision": record["decision"],
        })
        return record


def get_log(newest_first: bool = True) -> list:
    with _lock:
        log = _read(_LOG_PATH)
    return list(reversed(log)) if newest_first else log
