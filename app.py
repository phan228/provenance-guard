"""Provenance Guard — content attribution API.

Endpoints:
  POST /submit          submit text for attribution; returns decision + transparency label
  POST /appeal          contest a classification; flips status to 'under review'
  GET  /content/<id>    fetch a single content record (incl. decision + appeals)
  GET  /log             the structured audit log (newest first)
  GET  /                health / info
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

import labels
import pipeline
import storage

load_dotenv()

# --- Rate limit configuration (documented in README) ---------------------------
SUBMIT_RATE_LIMITS = "10 per minute; 50 per day"
MAX_CONTENT_CHARS = 20_000

app = Flask(__name__)
limiter = Limiter(get_remote_address, app=app, default_limits=[])


@app.get("/")
def index():
    return jsonify({
        "service": "provenance-guard",
        "description": "Text-content attribution (human vs AI) with a transparency label.",
        "endpoints": {
            "POST /submit": "submit text for attribution",
            "POST /appeal": "contest a classification",
            "GET /content/<id>": "fetch a content record",
            "GET /log": "structured audit log",
        },
        "submit_rate_limits": SUBMIT_RATE_LIMITS,
    })


@app.post("/submit")
@limiter.limit(SUBMIT_RATE_LIMITS)
def submit():
    data = request.get_json(silent=True) or {}
    content = (data.get("content") or "").strip()
    if not content:
        return jsonify({"error": "Field 'content' is required and must be non-empty."}), 400
    if len(content) > MAX_CONTENT_CHARS:
        return jsonify({"error": f"Content exceeds {MAX_CONTENT_CHARS} characters."}), 413

    classification = pipeline.classify(content)
    label = labels.build(classification.attribution, classification.confidence)
    record = storage.record_submission(
        content=content,
        title=data.get("title"),
        creator=data.get("creator"),
        classification=classification,
        label=label,
    )

    return jsonify({
        "content_id": record["content_id"],
        "attribution": classification.attribution,
        "confidence": classification.confidence,
        "p_ai": classification.p_ai,
        "signals": classification.signals,
        "label": label,
        "status": record["status"],
    }), 201


@app.post("/appeal")
def appeal():
    data = request.get_json(silent=True) or {}
    content_id = (data.get("content_id") or "").strip()
    reasoning = (data.get("reasoning") or "").strip()
    if not content_id:
        return jsonify({"error": "Field 'content_id' is required."}), 400
    if not reasoning:
        return jsonify({"error": "Field 'reasoning' is required and must be non-empty."}), 400

    record = storage.record_appeal(content_id=content_id, reasoning=reasoning)
    if record is None:
        return jsonify({"error": f"No content found with id '{content_id}'."}), 404

    return jsonify({
        "content_id": record["content_id"],
        "status": record["status"],
        "appeals": record.get("appeals", []),
        "original_decision": record["decision"],
        "message": "Appeal received. This content is now under review by a human moderator.",
    })


@app.get("/content/<content_id>")
def get_content(content_id: str):
    record = storage.get_content(content_id)
    if record is None:
        return jsonify({"error": f"No content found with id '{content_id}'."}), 404
    return jsonify(record)


@app.get("/log")
def get_log():
    entries = storage.get_log()
    return jsonify({"count": len(entries), "entries": entries})


@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify({
        "error": "Rate limit exceeded.",
        "limit": SUBMIT_RATE_LIMITS,
        "detail": str(e.description),
    }), 429


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=True)
