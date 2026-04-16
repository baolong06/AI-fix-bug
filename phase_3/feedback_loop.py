"""
BugSense AI — Feedback Loop
Phase 3, Week 19-21

Captures developer accept/reject decisions on AI fixes and alerts,
stores structured feedback, and triggers fine-tuning pipeline.

Capabilities:
1. Accept/Reject/Modify tracking per fix and risk alert
2. Rejection reason categorization
3. Fine-tuning data preparation (prompt-completion pairs)
4. Confidence calibration — adjust thresholds based on real acceptance rates
5. Kafka consumer for feedback events
6. Model retraining trigger when sufficient new data accumulates
"""

import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

logger = logging.getLogger("bugsense.feedback_loop")


# ─────────────────────────────────────────────
# ENUMS & MODELS
# ─────────────────────────────────────────────
class FeedbackAction(str, Enum):
    ACCEPTED  = "accepted"    # developer applied fix as-is
    REJECTED  = "rejected"    # developer discarded fix
    MODIFIED  = "modified"    # developer edited fix before applying
    SNOOZED   = "snoozed"    # developer dismissed alert temporarily
    ESCALATED = "escalated"  # developer escalated alert to team


class RejectionCategory(str, Enum):
    WRONG_LOCATION    = "wrong_location"      # fix targets wrong file/line
    WRONG_APPROACH    = "wrong_approach"      # fix logic is incorrect
    INCOMPLETE_FIX    = "incomplete_fix"      # fix is too shallow
    BREAKS_OTHER      = "breaks_other"        # fix would break other functionality
    NOT_A_BUG         = "not_a_bug"           # AI misidentified as bug
    ALREADY_FIXED     = "already_fixed"       # bug already handled elsewhere
    STYLE_MISMATCH    = "style_mismatch"      # fix doesn't follow project conventions
    HALLUCINATION     = "hallucination"       # AI invented non-existent APIs/variables
    OTHER             = "other"


@dataclass
class FixFeedback:
    """Feedback on a generated fix."""
    id: str
    fix_id: str
    bug_report_id: str
    project_id: str
    developer_id: str
    action: FeedbackAction
    rejection_category: Optional[RejectionCategory]
    rejection_detail: str                    # free-text explanation
    modified_diff: Optional[str]             # if developer modified the fix
    fix_strategy: str                        # template | llm | search_based
    bug_type: str
    original_confidence: int                 # what AI scored (0-100)
    feedback_at: str
    # For fine-tuning
    original_prompt: Optional[str] = None   # LLM prompt that generated the fix
    original_response: Optional[str] = None # LLM response
    corrected_response: Optional[str] = None # what the correct response should be


@dataclass
class AlertFeedback:
    """Feedback on a risk alert."""
    id: str
    alert_id: str
    project_id: str
    developer_id: str
    action: FeedbackAction               # accepted (acted on) | rejected (false positive) | snoozed
    is_false_positive: bool
    false_positive_reason: Optional[str]
    risk_level: str                      # critical | high | medium | low
    original_risk_score: int
    feedback_at: str


@dataclass
class FeedbackStats:
    """Aggregated feedback statistics for a project."""
    project_id: str
    period_days: int
    total_fixes: int
    accepted_fixes: int
    rejected_fixes: int
    modified_fixes: int
    acceptance_rate: float               # accepted / total
    modification_rate: float             # modified / total
    false_positive_rate: float           # for alerts
    top_rejection_categories: list[dict]
    strategy_acceptance: dict[str, float]  # per strategy rates
    bug_type_acceptance: dict[str, float]  # per bug type rates
    avg_confidence_accepted: float
    avg_confidence_rejected: float
    computed_at: str


@dataclass
class FineTuningExample:
    """A single training example for model fine-tuning."""
    id: str
    example_type: str       # fix_correction | false_positive | acceptance
    prompt: str
    completion: str         # what the ideal output should be
    metadata: dict
    created_at: str


# ─────────────────────────────────────────────
# REJECTION CATEGORY CLASSIFIER
# ─────────────────────────────────────────────
REJECTION_KEYWORDS = {
    RejectionCategory.WRONG_LOCATION: [
        "wrong file", "wrong line", "wrong function", "wrong place", "not here"
    ],
    RejectionCategory.WRONG_APPROACH: [
        "wrong approach", "incorrect", "wrong logic", "bad solution", "doesn't solve"
    ],
    RejectionCategory.INCOMPLETE_FIX: [
        "incomplete", "partial", "not enough", "misses the point", "shallow"
    ],
    RejectionCategory.BREAKS_OTHER: [
        "breaks", "regression", "side effect", "other tests", "would break"
    ],
    RejectionCategory.NOT_A_BUG: [
        "not a bug", "false positive", "intended behavior", "by design", "working as"
    ],
    RejectionCategory.ALREADY_FIXED: [
        "already fixed", "already handled", "duplicate", "fixed in"
    ],
    RejectionCategory.STYLE_MISMATCH: [
        "style", "convention", "coding standard", "doesn't match", "formatting"
    ],
    RejectionCategory.HALLUCINATION: [
        "doesn't exist", "made up", "hallucin", "non-existent", "invented", "fabricated"
    ],
}


def classify_rejection(reason_text: str) -> RejectionCategory:
    """Classify a free-text rejection reason into a structured category."""
    if not reason_text:
        return RejectionCategory.OTHER
    lower = reason_text.lower()
    for category, keywords in REJECTION_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return category
    return RejectionCategory.OTHER


# ─────────────────────────────────────────────
# CONFIDENCE CALIBRATOR
# ─────────────────────────────────────────────
@dataclass
class ConfidenceCalibration:
    """Calibrated confidence thresholds based on actual acceptance data."""
    project_id: str
    # Adjusted thresholds (start at Phase 2 defaults)
    auto_pr_threshold: int       = 80
    draft_pr_threshold: int      = 60
    alert_suppress_below: int    = 40  # don't alert for risk scores below this
    # Calibration data
    sample_size: int             = 0
    actual_acceptance_at_80: float = 0.0
    actual_acceptance_at_60: float = 0.0
    calibrated_at: str           = ""


def calibrate_thresholds(
    stats: FeedbackStats,
    current_calibration: ConfidenceCalibration,
) -> ConfidenceCalibration:
    """
    Adjust auto-PR and draft-PR thresholds based on real acceptance data.

    Logic:
    - If acceptance rate at current auto_pr_threshold < 70% → raise threshold by 5
    - If acceptance rate at current threshold > 90% → lower threshold by 5 (more aggressive)
    - Clamp thresholds to sane ranges (50-95 for auto-PR, 40-80 for draft-PR)
    """
    calibration = ConfidenceCalibration(
        project_id=stats.project_id,
        auto_pr_threshold=current_calibration.auto_pr_threshold,
        draft_pr_threshold=current_calibration.draft_pr_threshold,
        alert_suppress_below=current_calibration.alert_suppress_below,
        sample_size=stats.total_fixes,
        calibrated_at=datetime.utcnow().isoformat(),
    )

    # Need at least 20 samples for calibration
    if stats.total_fixes < 20:
        logger.info(f"Insufficient data for calibration: {stats.total_fixes} samples (need 20)")
        return calibration

    acceptance = stats.acceptance_rate

    # Adjust auto-PR threshold
    if acceptance < 0.70:
        calibration.auto_pr_threshold = min(95, current_calibration.auto_pr_threshold + 5)
        logger.info(f"Low acceptance ({acceptance:.0%}), raising auto-PR threshold to {calibration.auto_pr_threshold}")
    elif acceptance > 0.90:
        calibration.auto_pr_threshold = max(50, current_calibration.auto_pr_threshold - 5)
        logger.info(f"High acceptance ({acceptance:.0%}), lowering auto-PR threshold to {calibration.auto_pr_threshold}")

    # Draft-PR threshold always 20 points below auto-PR
    calibration.draft_pr_threshold = max(40, calibration.auto_pr_threshold - 20)

    # Adjust alert suppression based on false positive rate
    if stats.false_positive_rate > 0.25:
        calibration.alert_suppress_below = min(60, current_calibration.alert_suppress_below + 5)
    elif stats.false_positive_rate < 0.10:
        calibration.alert_suppress_below = max(30, current_calibration.alert_suppress_below - 5)

    return calibration


# ─────────────────────────────────────────────
# FINE-TUNING DATA BUILDER
# ─────────────────────────────────────────────
def build_finetuning_example(feedback: FixFeedback) -> Optional[FineTuningExample]:
    """
    Convert developer feedback into a fine-tuning training example.

    For REJECTED fixes: teach the model what NOT to generate.
    For MODIFIED fixes: teach the model the correct fix.
    For ACCEPTED fixes: reinforce successful patterns.
    """
    if not feedback.original_prompt:
        return None

    metadata = {
        "fix_strategy":    feedback.fix_strategy,
        "bug_type":        feedback.bug_type,
        "action":          feedback.action.value,
        "project_id":      feedback.project_id,
    }

    if feedback.action == FeedbackAction.MODIFIED and feedback.modified_diff:
        # Best training signal: developer showed us the correct fix
        example_type = "fix_correction"
        completion = json.dumps({
            "step5_fixed_code": feedback.modified_diff,
            "confidence":       1.0,
            "correction_note":  f"Developer modified: {feedback.rejection_detail or 'improved fix'}"
        })

    elif feedback.action == FeedbackAction.ACCEPTED:
        # Reinforce: this response was correct
        example_type = "acceptance"
        completion = feedback.original_response or ""
        if not completion:
            return None

    elif feedback.action == FeedbackAction.REJECTED:
        # Teach: this response was wrong, here's why
        example_type = "fix_correction"
        completion = json.dumps({
            "step5_fixed_code": "",
            "confidence":       0.0,
            "rejection_reason": feedback.rejection_detail,
            "rejection_category": feedback.rejection_category.value if feedback.rejection_category else "other",
        })
        metadata["rejection_category"] = (
            feedback.rejection_category.value if feedback.rejection_category else "other"
        )
    else:
        return None

    return FineTuningExample(
        id=str(uuid.uuid4()),
        example_type=example_type,
        prompt=feedback.original_prompt,
        completion=completion,
        metadata=metadata,
        created_at=datetime.utcnow().isoformat(),
    )


def export_finetuning_dataset(
    examples: list[FineTuningExample],
    output_path: str,
    format: str = "jsonl",
) -> int:
    """
    Export fine-tuning examples to JSONL format (compatible with OpenAI / Anthropic fine-tuning).
    Returns number of examples written.
    """
    written = 0
    with open(output_path, "w") as f:
        for ex in examples:
            if ex.example_type == "fix_correction" and not ex.completion:
                continue
            record = {
                "messages": [
                    {"role": "user",      "content": ex.prompt},
                    {"role": "assistant", "content": ex.completion},
                ],
                "metadata": ex.metadata,
            }
            f.write(json.dumps(record) + "\n")
            written += 1
    logger.info(f"Exported {written} fine-tuning examples to {output_path}")
    return written


# ─────────────────────────────────────────────
# FEEDBACK AGGREGATOR
# ─────────────────────────────────────────────
class FeedbackAggregator:
    """
    Aggregates feedback data and computes statistics.
    In production: reads from PostgreSQL developer_feedback table.
    """

    def __init__(self, db_conn=None):
        self.db_conn = db_conn
        # In-memory store for Phase 3 (Redis in production)
        self._feedback_store: list[FixFeedback] = []
        self._alert_feedback_store: list[AlertFeedback] = []

    def record_fix_feedback(self, feedback: FixFeedback) -> str:
        """Record developer feedback on a fix."""
        if feedback.rejection_detail and not feedback.rejection_category:
            feedback.rejection_category = classify_rejection(feedback.rejection_detail)

        self._feedback_store.append(feedback)

        if self.db_conn:
            self._persist_fix_feedback(feedback)

        logger.info(
            f"Feedback recorded: fix={feedback.fix_id[:8]} "
            f"action={feedback.action.value} "
            f"dev={feedback.developer_id}"
        )
        return feedback.id

    def record_alert_feedback(self, feedback: AlertFeedback) -> str:
        """Record developer feedback on a risk alert."""
        self._alert_feedback_store.append(feedback)
        if self.db_conn:
            self._persist_alert_feedback(feedback)
        return feedback.id

    def _persist_fix_feedback(self, feedback: FixFeedback) -> None:
        """Persist fix feedback to PostgreSQL."""
        try:
            with self.db_conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO developer_feedback
                        (id, fix_record_id, developer_id, action, reason, modified_diff, feedback_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                """, (
                    feedback.id,
                    feedback.fix_id,
                    feedback.developer_id,
                    feedback.action.value,
                    json.dumps({
                        "rejection_detail":   feedback.rejection_detail,
                        "rejection_category": feedback.rejection_category.value
                                              if feedback.rejection_category else None,
                    }),
                    feedback.modified_diff,
                    feedback.feedback_at,
                ))
                self.db_conn.commit()
        except Exception as e:
            logger.error(f"Failed to persist fix feedback: {e}")

    def _persist_alert_feedback(self, feedback: AlertFeedback) -> None:
        """Persist alert feedback to PostgreSQL (custom table)."""
        logger.info(f"Alert feedback recorded (in-memory): {feedback.id}")

    def compute_stats(
        self,
        project_id: str,
        period_days: int = 30,
    ) -> FeedbackStats:
        """Compute aggregated feedback statistics for a project."""
        cutoff = datetime.utcnow() - timedelta(days=period_days)

        project_feedback = [
            f for f in self._feedback_store
            if f.project_id == project_id
            and datetime.fromisoformat(f.feedback_at) >= cutoff
        ]

        total    = len(project_feedback)
        accepted = sum(1 for f in project_feedback if f.action == FeedbackAction.ACCEPTED)
        rejected = sum(1 for f in project_feedback if f.action == FeedbackAction.REJECTED)
        modified = sum(1 for f in project_feedback if f.action == FeedbackAction.MODIFIED)

        # Strategy breakdown
        strategies = {}
        for f in project_feedback:
            s = f.fix_strategy
            if s not in strategies:
                strategies[s] = {"total": 0, "accepted": 0}
            strategies[s]["total"] += 1
            if f.action == FeedbackAction.ACCEPTED:
                strategies[s]["accepted"] += 1
        strategy_acceptance = {
            s: v["accepted"] / v["total"] if v["total"] > 0 else 0.0
            for s, v in strategies.items()
        }

        # Bug type breakdown
        bug_types = {}
        for f in project_feedback:
            bt = f.bug_type
            if bt not in bug_types:
                bug_types[bt] = {"total": 0, "accepted": 0}
            bug_types[bt]["total"] += 1
            if f.action == FeedbackAction.ACCEPTED:
                bug_types[bt]["accepted"] += 1
        bug_type_acceptance = {
            bt: v["accepted"] / v["total"] if v["total"] > 0 else 0.0
            for bt, v in bug_types.items()
        }

        # Rejection categories
        rej_categories: dict[str, int] = {}
        for f in project_feedback:
            if f.action == FeedbackAction.REJECTED and f.rejection_category:
                cat = f.rejection_category.value
                rej_categories[cat] = rej_categories.get(cat, 0) + 1
        top_rejections = sorted(
            [{"category": k, "count": v} for k, v in rej_categories.items()],
            key=lambda x: x["count"], reverse=True
        )[:5]

        # Confidence correlation
        accepted_confs = [f.original_confidence for f in project_feedback
                          if f.action == FeedbackAction.ACCEPTED]
        rejected_confs = [f.original_confidence for f in project_feedback
                          if f.action == FeedbackAction.REJECTED]

        avg_conf_acc = sum(accepted_confs) / len(accepted_confs) if accepted_confs else 0.0
        avg_conf_rej = sum(rejected_confs) / len(rejected_confs) if rejected_confs else 0.0

        # False positive rate (from alert feedback)
        alert_feedback = [
            f for f in self._alert_feedback_store
            if f.project_id == project_id
            and datetime.fromisoformat(f.feedback_at) >= cutoff
        ]
        total_alerts = len(alert_feedback)
        false_positives = sum(1 for f in alert_feedback if f.is_false_positive)
        fp_rate = false_positives / total_alerts if total_alerts > 0 else 0.0

        return FeedbackStats(
            project_id=project_id,
            period_days=period_days,
            total_fixes=total,
            accepted_fixes=accepted,
            rejected_fixes=rejected,
            modified_fixes=modified,
            acceptance_rate=accepted / total if total > 0 else 0.0,
            modification_rate=modified / total if total > 0 else 0.0,
            false_positive_rate=fp_rate,
            top_rejection_categories=top_rejections,
            strategy_acceptance=strategy_acceptance,
            bug_type_acceptance=bug_type_acceptance,
            avg_confidence_accepted=avg_conf_acc,
            avg_confidence_rejected=avg_conf_rej,
            computed_at=datetime.utcnow().isoformat(),
        )

    def build_finetuning_dataset(self, project_id: str) -> list[FineTuningExample]:
        """Build a fine-tuning dataset from all feedback for a project."""
        examples = []
        for feedback in self._feedback_store:
            if feedback.project_id != project_id:
                continue
            example = build_finetuning_example(feedback)
            if example:
                examples.append(example)
        logger.info(f"Built {len(examples)} fine-tuning examples for project {project_id}")
        return examples


# ─────────────────────────────────────────────
# RETRAINING TRIGGER
# ─────────────────────────────────────────────
RETRAIN_THRESHOLD = int(os.getenv("RETRAIN_THRESHOLD", "50"))  # trigger after N new samples


class RetrainingTrigger:
    """
    Watches feedback accumulation and triggers model retraining
    when sufficient new labeled examples have been collected.
    """

    def __init__(self, aggregator: FeedbackAggregator, kafka_producer=None):
        self.aggregator    = aggregator
        self.kafka_producer = kafka_producer
        self._last_retrain: dict[str, int] = {}  # project_id → count at last retrain

    def check_and_trigger(self, project_id: str) -> bool:
        """
        Check if retraining should be triggered for a project.
        Returns True if retraining was triggered.
        """
        current_count = len([
            f for f in self.aggregator._feedback_store
            if f.project_id == project_id
        ])
        last_count = self._last_retrain.get(project_id, 0)
        new_samples = current_count - last_count

        if new_samples < RETRAIN_THRESHOLD:
            logger.debug(
                f"Project {project_id}: {new_samples}/{RETRAIN_THRESHOLD} new samples for retraining"
            )
            return False

        logger.info(
            f"Retraining triggered for project {project_id}: "
            f"{new_samples} new feedback samples"
        )

        # Build dataset and export
        examples = self.aggregator.build_finetuning_dataset(project_id)
        export_path = f"/tmp/bugsense_finetune_{project_id[:8]}_{datetime.utcnow().strftime('%Y%m%d')}.jsonl"
        written = export_finetuning_dataset(examples, export_path)

        # Publish retraining trigger to Kafka
        if self.kafka_producer and written > 0:
            self.kafka_producer.produce(
                "bugsense.feedback.model",
                key=project_id.encode(),
                value=json.dumps({
                    "trigger":      "retrain",
                    "project_id":   project_id,
                    "sample_count": written,
                    "dataset_path": export_path,
                    "triggered_at": datetime.utcnow().isoformat(),
                }).encode(),
            )

        self._last_retrain[project_id] = current_count
        return True


# ─────────────────────────────────────────────
# KAFKA CONSUMER PIPELINE
# ─────────────────────────────────────────────
def run_feedback_consumer(aggregator: FeedbackAggregator, trigger: RetrainingTrigger):
    """
    Kafka consumer that processes developer feedback events.
    Consumes from: bugsense.feedback.developer
    """
    import os
    from confluent_kafka import Consumer, KafkaError

    KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
    consumer = Consumer({
        "bootstrap.servers":  KAFKA_BOOTSTRAP,
        "group.id":           "bugsense-feedback-loop",
        "auto.offset.reset":  "earliest",
        "enable.auto.commit": False,
    })
    consumer.subscribe(["bugsense.feedback.developer"])
    logger.info("Feedback Loop consumer started")

    try:
        while True:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() != KafkaError._PARTITION_EOF:
                    logger.error(f"Kafka error: {msg.error()}")
                continue

            payload = json.loads(msg.value().decode())

            try:
                action = FeedbackAction(payload.get("action", "rejected"))
                rej_category = None
                if payload.get("rejection_category"):
                    try:
                        rej_category = RejectionCategory(payload["rejection_category"])
                    except ValueError:
                        rej_category = classify_rejection(payload.get("rejection_detail", ""))

                feedback = FixFeedback(
                    id=str(uuid.uuid4()),
                    fix_id=payload["fix_id"],
                    bug_report_id=payload.get("bug_report_id", ""),
                    project_id=payload["project_id"],
                    developer_id=payload.get("developer_id", "unknown"),
                    action=action,
                    rejection_category=rej_category,
                    rejection_detail=payload.get("rejection_detail", ""),
                    modified_diff=payload.get("modified_diff"),
                    fix_strategy=payload.get("fix_strategy", "unknown"),
                    bug_type=payload.get("bug_type", "Unknown"),
                    original_confidence=payload.get("confidence_score", 0),
                    feedback_at=datetime.utcnow().isoformat(),
                    original_prompt=payload.get("original_prompt"),
                    original_response=payload.get("original_response"),
                )
                aggregator.record_fix_feedback(feedback)
                trigger.check_and_trigger(feedback.project_id)
                consumer.commit(msg)

            except Exception as e:
                logger.exception(f"Error processing feedback: {e}")

    except KeyboardInterrupt:
        logger.info("Feedback consumer shutting down")
    finally:
        consumer.close()
