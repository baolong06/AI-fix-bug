"""
BugSense AI — Input Layer: Runtime Log Ingestion
Phase 1, Week 3-4

Handles:
- Receiving runtime logs from Datadog/ELK forwarders
- Parsing stack traces and clustering similar errors
- Publishing to bugsense.runtime.logs and bugsense.runtime.stacktraces
"""

import json
import logging
import re
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional
import hashlib

from confluent_kafka import Producer
from fastapi import FastAPI, Request

logger = logging.getLogger("bugsense.log_ingestion")

# ─────────────────────────────────────────────
# DATA MODELS
# ─────────────────────────────────────────────
@dataclass
class ParsedStackTrace:
    fingerprint: str         # hash of normalized stack for deduplication
    error_type: str          # NullPointerException | TypeError | etc.
    error_message: str
    language: str
    frames: list[dict]       # [{file, line, function, code_snippet}]
    raw: str
    project_id: Optional[str]
    environment: str         # production | staging | dev
    service_name: str
    timestamp: str

@dataclass
class RuntimeLog:
    level: str               # ERROR | WARN | INFO
    message: str
    service_name: str
    project_id: Optional[str]
    environment: str
    metadata: dict
    timestamp: str

# ─────────────────────────────────────────────
# STACK TRACE PARSERS
# ─────────────────────────────────────────────

# Python stack trace pattern
PYTHON_FRAME_RE = re.compile(
    r'File "(?P<file>[^"]+)", line (?P<line>\d+), in (?P<func>\S+)'
)
PYTHON_ERROR_RE = re.compile(r'^(?P<type>[\w.]+Error|[\w.]+Exception|[\w.]+Warning): (?P<msg>.+)$', re.MULTILINE)

# Java stack trace pattern
JAVA_FRAME_RE = re.compile(
    r'\s+at (?P<class>[\w.$]+)\.(?P<method>[\w$<>]+)\((?P<file>[^:)]+):?(?P<line>\d*)\)'
)
JAVA_ERROR_RE = re.compile(r'^(?P<type>[\w.]+(?:Exception|Error|Throwable)): (?P<msg>.+)$', re.MULTILINE)

# JS/Node stack trace pattern
JS_FRAME_RE = re.compile(
    r'\s+at (?:(?P<func>[\w.<>$\[\] ]+) \()?(?P<file>[^:)]+):(?P<line>\d+):(?P<col>\d+)\)?'
)
JS_ERROR_RE = re.compile(r'^(?P<type>\w+Error): (?P<msg>.+)$', re.MULTILINE)

def _normalize_frame(frame: dict) -> str:
    """Normalize a stack frame for fingerprinting (remove line numbers)."""
    return f"{frame.get('file', '')}:{frame.get('function', '')}"

def compute_fingerprint(error_type: str, frames: list[dict]) -> str:
    """Compute a stable fingerprint for deduplication across occurrences."""
    normalized = error_type + "|" + "|".join(_normalize_frame(f) for f in frames[:5])
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]

def parse_python_trace(raw: str) -> tuple[str, str, list[dict]]:
    error_match = PYTHON_ERROR_RE.search(raw)
    error_type = error_match.group("type") if error_match else "UnknownError"
    error_msg  = error_match.group("msg")  if error_match else raw.split("\n")[-1][:200]

    frames = []
    for m in PYTHON_FRAME_RE.finditer(raw):
        frames.append({
            "file":     m.group("file"),
            "line":     int(m.group("line")),
            "function": m.group("func"),
        })

    return error_type, error_msg, frames

def parse_java_trace(raw: str) -> tuple[str, str, list[dict]]:
    error_match = JAVA_ERROR_RE.search(raw)
    error_type = error_match.group("type") if error_match else "UnknownException"
    error_msg  = error_match.group("msg")  if error_match else raw.split("\n")[0][:200]

    frames = []
    for m in JAVA_FRAME_RE.finditer(raw):
        frames.append({
            "file":     m.group("file"),
            "line":     int(m.group("line")) if m.group("line") else 0,
            "function": f"{m.group('class')}.{m.group('method')}",
        })

    return error_type, error_msg, frames

def parse_js_trace(raw: str) -> tuple[str, str, list[dict]]:
    error_match = JS_ERROR_RE.search(raw)
    error_type = error_match.group("type") if error_match else "Error"
    error_msg  = error_match.group("msg")  if error_match else raw.split("\n")[0][:200]

    frames = []
    for m in JS_FRAME_RE.finditer(raw):
        frames.append({
            "file":     m.group("file"),
            "line":     int(m.group("line")),
            "function": m.group("func") or "<anonymous>",
        })

    return error_type, error_msg, frames

LANGUAGE_PARSERS = {
    "python": parse_python_trace,
    "java":   parse_java_trace,
    "javascript": parse_js_trace,
    "typescript": parse_js_trace,
    "nodejs": parse_js_trace,
}

def detect_language(raw: str) -> str:
    """Heuristic language detection from stack trace format."""
    if 'File "' in raw and ", line " in raw and " in " in raw:
        return "python"
    if "at " in raw and ".java:" in raw:
        return "java"
    if "at " in raw and (".js:" in raw or ".ts:" in raw):
        return "javascript"
    return "unknown"

def parse_stack_trace(
    raw: str,
    service_name: str,
    environment: str = "production",
    project_id: Optional[str] = None,
    language: Optional[str] = None,
) -> Optional[ParsedStackTrace]:
    """Parse a raw stack trace into a structured ParsedStackTrace."""
    raw = raw.strip()
    if not raw or len(raw) < 20:
        return None

    detected_lang = language or detect_language(raw)
    parser = LANGUAGE_PARSERS.get(detected_lang)

    if parser:
        error_type, error_msg, frames = parser(raw)
    else:
        error_type = "UnknownError"
        error_msg  = raw.split("\n")[0][:200]
        frames     = []

    fingerprint = compute_fingerprint(error_type, frames)

    return ParsedStackTrace(
        fingerprint=fingerprint,
        error_type=error_type,
        error_message=error_msg[:500],
        language=detected_lang,
        frames=frames[:20],  # cap at 20 frames
        raw=raw[:5000],
        project_id=project_id,
        environment=environment,
        service_name=service_name,
        timestamp=datetime.utcnow().isoformat(),
    )

# ─────────────────────────────────────────────
# ERROR CLUSTER CACHE (in-memory, Phase 1)
# Later: move to Redis
# ─────────────────────────────────────────────
_seen_fingerprints: dict[str, int] = {}  # fingerprint -> occurrence count

def is_new_or_spike(fingerprint: str, threshold: int = 10) -> bool:
    """Return True if this error is new OR has crossed a spike threshold."""
    count = _seen_fingerprints.get(fingerprint, 0)
    _seen_fingerprints[fingerprint] = count + 1
    return count == 0 or count % threshold == 0  # new, or every 10 occurrences

# ─────────────────────────────────────────────
# KAFKA PRODUCER
# ─────────────────────────────────────────────
import os
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")

_producer = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP, "client.id": "bugsense-log-ingestion"})

def publish(topic: str, key: str, payload: dict) -> None:
    _producer.produce(topic, key=key.encode(), value=json.dumps(payload, default=str).encode())
    _producer.poll(0)

# ─────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────
app = FastAPI(title="BugSense Log Ingestion", version="1.0.0")

@app.post("/ingest/logs")
async def ingest_logs(request: Request):
    """
    Endpoint for Datadog/ELK log forwarder.
    Accepts array of log entries.
    """
    body = await request.json()
    logs = body if isinstance(body, list) else [body]
    processed = 0

    for entry in logs:
        level   = entry.get("level", "INFO").upper()
        message = entry.get("message", "")
        service = entry.get("service", "unknown")
        env     = entry.get("environment", "production")
        project = entry.get("project_id")

        log = RuntimeLog(
            level=level,
            message=message[:1000],
            service_name=service,
            project_id=project,
            environment=env,
            metadata={k: v for k, v in entry.items() if k not in ("message", "level", "service", "environment", "project_id")},
            timestamp=entry.get("timestamp", datetime.utcnow().isoformat()),
        )
        publish("bugsense.runtime.logs", key=service, payload=asdict(log))

        # Check for embedded stack trace in ERROR logs
        if level == "ERROR" and ("Traceback" in message or "Exception" in message or "Error:" in message):
            parsed = parse_stack_trace(message, service_name=service, environment=env, project_id=project)
            if parsed and is_new_or_spike(parsed.fingerprint):
                publish("bugsense.runtime.stacktraces", key=parsed.fingerprint, payload=asdict(parsed))

                # Trigger analysis
                publish("bugsense.analysis.requests", key=service, payload={
                    "trigger": "runtime_error",
                    "service": service,
                    "project_id": project,
                    "fingerprint": parsed.fingerprint,
                    "error_type": parsed.error_type,
                    "priority": "high" if env == "production" else "normal",
                    "timestamp": datetime.utcnow().isoformat(),
                })
                logger.info(f"🔴 New error fingerprint {parsed.fingerprint} → analysis triggered")

        processed += 1

    return {"status": "ok", "processed": processed}

@app.post("/ingest/stacktrace")
async def ingest_stacktrace(request: Request):
    """Direct stack trace submission endpoint."""
    body = await request.json()
    raw     = body.get("stacktrace", "")
    service = body.get("service", "unknown")
    env     = body.get("environment", "production")
    project = body.get("project_id")
    lang    = body.get("language")

    parsed = parse_stack_trace(raw, service_name=service, environment=env, project_id=project, language=lang)
    if not parsed:
        return {"status": "error", "detail": "Could not parse stack trace"}

    publish("bugsense.runtime.stacktraces", key=parsed.fingerprint, payload=asdict(parsed))
    logger.info(f"Stack trace ingested: {parsed.error_type} [{parsed.fingerprint}]")

    return {
        "status": "ok",
        "fingerprint": parsed.fingerprint,
        "error_type": parsed.error_type,
        "frames_detected": len(parsed.frames),
        "language": parsed.language,
    }

@app.get("/health")
def health():
    return {"status": "healthy", "service": "bugsense-log-ingestion"}
