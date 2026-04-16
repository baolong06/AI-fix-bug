"""
BugSense AI — Bug Detector: Kafka Consumer Pipeline
Phase 1, Week 7-8

Consumes from:
  bugsense.runtime.stacktraces
  bugsense.cicd.results
  bugsense.analysis.requests

Produces to:
  bugsense.bugs.detected
"""

import json
import logging
import os
import uuid
from datetime import datetime

import psycopg2
import psycopg2.extras
from confluent_kafka import Consumer, Producer, KafkaError

from bug_detector import BugDetector, CoverageLine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("bugsense.detector_consumer")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
GROUP_ID        = "bugsense-bug-detector"
DB_DSN          = os.getenv("DATABASE_URL", "postgresql://bugsense_user:bugsense_secret_2025@localhost:5432/bugsense")

CONSUME_TOPICS = [
    "bugsense.runtime.stacktraces",
    "bugsense.cicd.results",
    "bugsense.analysis.requests",
]

# ─────────────────────────────────────────────
# KAFKA SETUP
# ─────────────────────────────────────────────
consumer = Consumer({
    "bootstrap.servers":       KAFKA_BOOTSTRAP,
    "group.id":                GROUP_ID,
    "auto.offset.reset":       "earliest",
    "enable.auto.commit":      False,
    "max.poll.interval.ms":    300_000,
})

producer = Producer({
    "bootstrap.servers": KAFKA_BOOTSTRAP,
    "client.id":         "bugsense-bug-detector-producer",
    "acks":              "all",
})

def publish(topic: str, key: str, payload: dict) -> None:
    producer.produce(topic, key=key.encode(), value=json.dumps(payload, default=str).encode())
    producer.poll(0)

# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────
def get_db_conn():
    return psycopg2.connect(DB_DSN)

def insert_bug_report(conn, report_dict: dict) -> str:
    """Insert bug report into PostgreSQL and return its ID."""
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO bug_reports
                (id, project_id, title, severity, status, file_path, line_start, line_end,
                 stack_trace, error_type, source, raw_data, detected_at)
            VALUES
                (%(id)s, %(project_id)s, %(title)s, %(severity)s, %(status)s,
                 %(file_path)s, %(line_start)s, %(line_end)s, %(stack_trace)s,
                 %(error_type)s, %(source)s, %(raw_data)s, %(detected_at)s)
            ON CONFLICT DO NOTHING
            RETURNING id
        """, {**report_dict, "raw_data": json.dumps(report_dict["raw_data"])})
        result = cur.fetchone()
        conn.commit()
        return result[0] if result else report_dict["id"]

def insert_analysis_event(conn, project_id: str, event_type: str, entity_id: str, payload: dict):
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO analysis_events (project_id, event_type, entity_id, payload)
            VALUES (%s, %s, %s, %s)
        """, (project_id, event_type, entity_id, json.dumps(payload)))
        conn.commit()

# ─────────────────────────────────────────────
# PROJECT RESOLVER
# ─────────────────────────────────────────────
_project_cache: dict[str, str] = {}

def resolve_project_id(conn, repo_name: str) -> str:
    """Map a repo name to a project UUID (with cache)."""
    if repo_name in _project_cache:
        return _project_cache[repo_name]

    with conn.cursor() as cur:
        cur.execute("SELECT id FROM projects WHERE repo_url LIKE %s LIMIT 1", (f"%{repo_name}%",))
        row = cur.fetchone()
        if row:
            _project_cache[repo_name] = str(row[0])
            return str(row[0])

    # Create project if not found
    project_id = str(uuid.uuid4())
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO projects (id, name, repo_url, platform)
            VALUES (%s, %s, %s, 'github')
            ON CONFLICT DO NOTHING
        """, (project_id, repo_name, f"https://github.com/{repo_name}"))
        conn.commit()

    _project_cache[repo_name] = project_id
    return project_id

# ─────────────────────────────────────────────
# MESSAGE HANDLERS
# ─────────────────────────────────────────────
def handle_stacktrace(payload: dict, conn) -> None:
    """Process a parsed stack trace and generate a BugReport."""
    project_id = payload.get("project_id") or resolve_project_id(conn, payload.get("service_name", "unknown"))
    detector   = BugDetector(project_id=project_id)

    report = detector.detect_from_stacktrace(
        fingerprint=payload.get("fingerprint", str(uuid.uuid4())[:16]),
        error_type_str=payload.get("error_type", "UnknownError"),
        error_message=payload.get("error_message", ""),
        stack_frames=payload.get("frames", []),
        raw_trace=payload.get("raw", ""),
        environment=payload.get("environment", "production"),
        occurrence_count=1,
    )

    # Persist to DB
    report_dict = detector.to_storage_dict(report)
    report_dict["project_id"] = project_id
    bug_id = insert_bug_report(conn, report_dict)

    insert_analysis_event(conn, project_id, "bug_detected", bug_id, {
        "bug_type": report.bug_type.value,
        "severity": report.severity.value,
        "fingerprint": payload.get("fingerprint"),
    })

    # Publish to output topic
    publish("bugsense.bugs.detected", key=bug_id, payload={
        "bug_id":     bug_id,
        "project_id": project_id,
        "severity":   report.severity.value,
        "bug_type":   report.bug_type.value,
        "file_path":  report.location.file_path,
        "line":       report.location.start_line,
        "confidence": report.location.confidence,
        "title":      report.title,
        "detected_at": report.detected_at,
    })

    logger.info(f"✅ Bug report created: {bug_id} [{report.severity.value}]")

def handle_cicd_result(payload: dict, conn) -> None:
    """Trigger analysis on CI failure."""
    if payload.get("conclusion") not in ("failure", "timed_out", "action_required"):
        return

    repo       = payload.get("repo", "unknown")
    project_id = resolve_project_id(conn, repo)

    # Log the CI failure event
    insert_analysis_event(conn, project_id, "ci_failure", str(uuid.uuid4()), {
        "check_name": payload.get("check_name"),
        "commit_sha": payload.get("commit_sha"),
        "output_summary": payload.get("output_summary"),
    })
    logger.info(f"CI failure logged for {repo}")

def handle_analysis_request(payload: dict, conn) -> None:
    """Handle explicit analysis requests."""
    trigger = payload.get("trigger")
    logger.info(f"Analysis request: trigger={trigger} priority={payload.get('priority', 'normal')}")
    # Phase 2: will route to Fix Generator based on trigger type

HANDLERS = {
    "bugsense.runtime.stacktraces": handle_stacktrace,
    "bugsense.cicd.results":        handle_cicd_result,
    "bugsense.analysis.requests":   handle_analysis_request,
}

# ─────────────────────────────────────────────
# MAIN CONSUMER LOOP
# ─────────────────────────────────────────────
def run():
    consumer.subscribe(CONSUME_TOPICS)
    logger.info(f"Bug Detector consumer started. Topics: {CONSUME_TOPICS}")

    conn = get_db_conn()

    try:
        while True:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                logger.error(f"Kafka error: {msg.error()}")
                continue

            topic   = msg.topic()
            payload = json.loads(msg.value().decode("utf-8"))
            handler = HANDLERS.get(topic)

            if handler:
                try:
                    handler(payload, conn)
                    consumer.commit(msg)
                except Exception as e:
                    logger.exception(f"Error processing message from {topic}: {e}")
                    # Don't commit — will retry on restart
            else:
                logger.warning(f"No handler for topic: {topic}")
                consumer.commit(msg)

    except KeyboardInterrupt:
        logger.info("Shutting down Bug Detector consumer...")
    finally:
        consumer.close()
        conn.close()
        producer.flush()

if __name__ == "__main__":
    run()
