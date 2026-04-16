#!/bin/bash
# ============================================================
# BugSense AI — Kafka Topics Setup Script
# Phase 1, Week 1-2
# Run after docker-compose up
# ============================================================

KAFKA_HOST="${KAFKA_HOST:-localhost:9092}"
REPLICATION_FACTOR=1
PARTITIONS=3

echo "╔══════════════════════════════════════════╗"
echo "║  BugSense AI — Kafka Topic Setup         ║"
echo "╚══════════════════════════════════════════╝"
echo "Connecting to: $KAFKA_HOST"
echo ""

create_topic() {
    local topic=$1
    local partitions=${2:-$PARTITIONS}
    local retention_ms=${3:-604800000}  # 7 days default

    echo "→ Creating topic: $topic"
    kafka-topics.sh \
        --bootstrap-server "$KAFKA_HOST" \
        --create \
        --if-not-exists \
        --topic "$topic" \
        --partitions "$partitions" \
        --replication-factor "$REPLICATION_FACTOR" \
        --config retention.ms="$retention_ms"
}

# ─── INPUT LAYER TOPICS ───────────────────────────────────────
echo "📥 Input Layer Topics"
create_topic "bugsense.git.events"          3   # PR, push, commit events
create_topic "bugsense.git.diffs"           3   # Code diffs per commit
create_topic "bugsense.cicd.results"        3   # Build/test results
create_topic "bugsense.runtime.logs"        6   # Runtime logs (high volume)
create_topic "bugsense.runtime.stacktraces" 3   # Stack traces from prod

# ─── ANALYSIS PIPELINE TOPICS ─────────────────────────────────
echo ""
echo "🔍 Analysis Pipeline Topics"
create_topic "bugsense.analysis.requests"   3   # Bug analysis job requests
create_topic "bugsense.context.built"       3   # Completed context objects
create_topic "bugsense.bugs.detected"       3   # Detected bugs from Bug Detector
create_topic "bugsense.risk.scored"         3   # Risk scores from Risk Predictor

# ─── OUTPUT LAYER TOPICS ──────────────────────────────────────
echo ""
echo "📤 Output Layer Topics"
create_topic "bugsense.fixes.generated"     3   # Generated fix packages
create_topic "bugsense.fixes.validated"     3   # Validated fixes ready for PR
create_topic "bugsense.alerts.risk"         3   # Risk alerts for Slack/IDE
create_topic "bugsense.pr.created"          1   # Auto PR creation events

# ─── FEEDBACK TOPICS ──────────────────────────────────────────
echo ""
echo "🔄 Feedback Loop Topics"
create_topic "bugsense.feedback.developer"  3   # Developer accept/reject actions
create_topic "bugsense.feedback.model"      1   # Model retraining triggers

echo ""
echo "✅ All topics created successfully!"
echo ""
echo "Listing all bugsense topics:"
kafka-topics.sh --bootstrap-server "$KAFKA_HOST" --list | grep bugsense
