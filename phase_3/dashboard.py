"""
BugSense AI — Health Dashboard v1
Phase 3, Week 27-28

Backend data layer for the Health Dashboard.
Computes all metrics needed by the frontend:
1. Bug trend chart (daily/weekly counts by severity)
2. Risk heatmap (file/function risk scores)
3. MTTR (Mean Time to Resolve)
4. Fix acceptance rate over time
5. Coverage trend per module
6. Developer activity and contribution metrics

Designed to serve a React/Next.js frontend via REST API (FastAPI).
"""

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger("bugsense.dashboard")


# ─────────────────────────────────────────────
# DASHBOARD DATA MODELS
# ─────────────────────────────────────────────
@dataclass
class TimeSeriesPoint:
    timestamp: str
    value: float
    label: Optional[str] = None


@dataclass
class BugTrendData:
    """Daily bug counts segmented by severity."""
    project_id: str
    period_days: int
    series: dict[str, list[TimeSeriesPoint]]  # severity → points
    total_detected: int
    total_resolved: int
    open_bugs: int
    trend_direction: str      # "improving" | "stable" | "degrading"
    generated_at: str


@dataclass
class RiskHeatmapEntry:
    """One entry in the risk heatmap."""
    file_path: str
    function_name: Optional[str]
    risk_score: int
    risk_level: str
    cyclomatic_complexity: int
    test_coverage: float
    last_updated: str


@dataclass
class MTTRData:
    """Mean Time to Resolve metrics."""
    project_id: str
    mttr_hours_current: float      # last 30 days
    mttr_hours_previous: float     # 30-60 days ago
    mttr_change_pct: float         # positive = getting better
    mttr_with_bugsense: float      # for bugs where AI fix was accepted
    mttr_without_bugsense: float   # for bugs resolved manually
    by_severity: dict[str, float]  # P0/P1/P2/P3 → avg hours


@dataclass
class AcceptanceRateData:
    """Fix acceptance rate over time."""
    project_id: str
    current_rate: float
    target_rate: float              # 70% goal
    weekly_trend: list[TimeSeriesPoint]
    by_strategy: dict[str, float]
    by_bug_type: dict[str, float]
    total_fixes_generated: int
    total_fixes_accepted: int


@dataclass
class CoverageTrendEntry:
    """Coverage trend for one module/directory."""
    module: str
    current_coverage: float
    previous_coverage: float
    delta: float
    trend: str          # "improving" | "stable" | "degrading"
    at_risk: bool       # True if below 50%


@dataclass
class DeveloperMetrics:
    """Per-developer activity metrics."""
    developer_id: str
    bugs_resolved: int
    fixes_accepted: int
    fixes_rejected: int
    acceptance_rate: float
    avg_time_to_review: float  # hours from fix generated to feedback


@dataclass
class DashboardSummary:
    """Top-level dashboard KPI cards."""
    project_id: str
    project_name: str
    # KPI cards
    open_bugs: int
    bugs_detected_today: int
    fixes_pending_review: int
    high_risk_files: int
    # Trends (vs last period)
    bug_trend_pct: float          # negative = improving
    fix_acceptance_rate: float
    mttr_hours: float
    avg_risk_score: float
    # Targets
    target_acceptance_rate: float = 0.70
    target_false_positive_rate: float = 0.15
    target_mttr_reduction_pct: float = 0.40
    generated_at: str = ""

    def __post_init__(self):
        if not self.generated_at:
            self.generated_at = datetime.utcnow().isoformat()


# ─────────────────────────────────────────────
# METRICS COMPUTER
# ─────────────────────────────────────────────
class DashboardMetricsComputer:
    """
    Computes all dashboard metrics from stored data.
    Production: queries PostgreSQL views; this implementation
    uses in-memory data for Phase 3 with DB-ready interfaces.
    """

    def __init__(self, db_conn=None):
        self.db_conn = db_conn

    def compute_bug_trend(
        self,
        project_id: str,
        bug_reports: list[dict],
        period_days: int = 30,
    ) -> BugTrendData:
        """Compute daily bug counts by severity over the period."""
        cutoff = datetime.utcnow() - timedelta(days=period_days)
        in_period = [
            r for r in bug_reports
            if r.get("project_id") == project_id
            and datetime.fromisoformat(r.get("detected_at", datetime.utcnow().isoformat())) >= cutoff
        ]

        # Build daily time series per severity
        severities = ["P0", "P1", "P2", "P3"]
        series: dict[str, list[TimeSeriesPoint]] = {s: [] for s in severities}

        for day_offset in range(period_days):
            day_start = cutoff + timedelta(days=day_offset)
            day_end   = day_start + timedelta(days=1)
            day_str   = day_start.strftime("%Y-%m-%d")

            day_bugs = [
                r for r in in_period
                if day_start <= datetime.fromisoformat(r.get("detected_at", "2000-01-01")) < day_end
            ]

            for sev in severities:
                count = sum(1 for r in day_bugs if r.get("severity") == sev)
                series[sev].append(TimeSeriesPoint(timestamp=day_str, value=count))

        total_detected = len(in_period)
        total_resolved = sum(1 for r in in_period if r.get("status") in ("fixed", "closed"))
        open_bugs      = sum(1 for r in in_period if r.get("status") == "open")

        # Trend: compare first half vs second half of period
        mid = period_days // 2
        first_half_bugs  = [r for r in in_period
                            if datetime.fromisoformat(r.get("detected_at", "2000-01-01")) < cutoff + timedelta(days=mid)]
        second_half_bugs = [r for r in in_period
                            if datetime.fromisoformat(r.get("detected_at", "2000-01-01")) >= cutoff + timedelta(days=mid)]
        if len(second_half_bugs) < len(first_half_bugs) * 0.85:
            trend = "improving"
        elif len(second_half_bugs) > len(first_half_bugs) * 1.15:
            trend = "degrading"
        else:
            trend = "stable"

        return BugTrendData(
            project_id=project_id,
            period_days=period_days,
            series=series,
            total_detected=total_detected,
            total_resolved=total_resolved,
            open_bugs=open_bugs,
            trend_direction=trend,
            generated_at=datetime.utcnow().isoformat(),
        )

    def compute_risk_heatmap(
        self,
        project_id: str,
        risk_scores: list[dict],
        top_n: int = 50,
    ) -> list[RiskHeatmapEntry]:
        """Return top-N highest risk files/functions."""
        project_scores = [r for r in risk_scores if r.get("project_id") == project_id]

        # Keep latest score per file+function
        latest: dict[str, dict] = {}
        for score in project_scores:
            key = f"{score.get('file_path')}::{score.get('function_name', '')}"
            existing = latest.get(key)
            if not existing or score.get("scored_at", "") > existing.get("scored_at", ""):
                latest[key] = score

        entries = sorted(latest.values(), key=lambda x: x.get("risk_score", 0), reverse=True)[:top_n]

        return [
            RiskHeatmapEntry(
                file_path=e.get("file_path", ""),
                function_name=e.get("function_name"),
                risk_score=e.get("risk_score", 0),
                risk_level=e.get("risk_level", "low"),
                cyclomatic_complexity=e.get("cyclomatic_complexity", 0),
                test_coverage=e.get("test_coverage", 1.0),
                last_updated=e.get("scored_at", ""),
            )
            for e in entries
        ]

    def compute_mttr(
        self,
        project_id: str,
        bug_reports: list[dict],
        fix_records: list[dict],
        developer_feedback: list[dict],
    ) -> MTTRData:
        """Compute Mean Time to Resolve (hours)."""
        now    = datetime.utcnow()
        cutoff = now - timedelta(days=30)
        prev   = now - timedelta(days=60)

        def compute_avg_hours(reports: list[dict]) -> float:
            times = []
            for r in reports:
                if r.get("status") not in ("fixed", "closed"):
                    continue
                detected = datetime.fromisoformat(r.get("detected_at", now.isoformat()))
                updated  = datetime.fromisoformat(r.get("updated_at", now.isoformat()))
                hours = (updated - detected).total_seconds() / 3600
                if 0 < hours < 8760:   # sanity: between 0 and 1 year
                    times.append(hours)
            return sum(times) / len(times) if times else 0.0

        project_bugs = [r for r in bug_reports if r.get("project_id") == project_id]

        current_bugs  = [r for r in project_bugs if datetime.fromisoformat(r.get("detected_at", "2000-01-01")) >= cutoff]
        previous_bugs = [r for r in project_bugs
                         if prev <= datetime.fromisoformat(r.get("detected_at", "2000-01-01")) < cutoff]

        mttr_current  = compute_avg_hours(current_bugs)
        mttr_previous = compute_avg_hours(previous_bugs)

        change_pct = 0.0
        if mttr_previous > 0:
            change_pct = (mttr_previous - mttr_current) / mttr_previous * 100

        # Separate AI-assisted vs manual resolution
        accepted_fix_bug_ids = set()
        for fb in developer_feedback:
            if fb.get("action") == "accepted":
                fix_id = fb.get("fix_record_id")
                for fr in fix_records:
                    if fr.get("id") == fix_id:
                        accepted_fix_bug_ids.add(fr.get("bug_report_id"))

        ai_bugs     = [r for r in current_bugs if r.get("id") in accepted_fix_bug_ids]
        manual_bugs = [r for r in current_bugs if r.get("id") not in accepted_fix_bug_ids]

        mttr_ai     = compute_avg_hours(ai_bugs)
        mttr_manual = compute_avg_hours(manual_bugs)

        # Per severity
        by_severity = {}
        for sev in ["P0", "P1", "P2", "P3"]:
            sev_bugs = [r for r in current_bugs if r.get("severity") == sev]
            by_severity[sev] = compute_avg_hours(sev_bugs)

        return MTTRData(
            project_id=project_id,
            mttr_hours_current=mttr_current,
            mttr_hours_previous=mttr_previous,
            mttr_change_pct=change_pct,
            mttr_with_bugsense=mttr_ai,
            mttr_without_bugsense=mttr_manual,
            by_severity=by_severity,
        )

    def compute_acceptance_rate(
        self,
        project_id: str,
        fix_records: list[dict],
        developer_feedback: list[dict],
        period_days: int = 60,
    ) -> AcceptanceRateData:
        """Compute fix acceptance rate over time."""
        cutoff = datetime.utcnow() - timedelta(days=period_days)

        project_fixes    = [f for f in fix_records if f.get("project_id") == project_id]
        project_feedback = [fb for fb in developer_feedback
                            if any(f.get("id") == fb.get("fix_record_id")
                                   for f in project_fixes)]

        recent_feedback = [
            fb for fb in project_feedback
            if datetime.fromisoformat(fb.get("feedback_at", "2000-01-01")) >= cutoff
        ]

        total    = len(recent_feedback)
        accepted = sum(1 for fb in recent_feedback if fb.get("action") == "accepted")
        current_rate = accepted / total if total > 0 else 0.0

        # Weekly trend
        weekly_trend = []
        for week in range(period_days // 7):
            week_start = cutoff + timedelta(weeks=week)
            week_end   = week_start + timedelta(weeks=1)
            week_fb    = [
                fb for fb in project_feedback
                if week_start <= datetime.fromisoformat(fb.get("feedback_at", "2000-01-01")) < week_end
            ]
            week_acc   = sum(1 for fb in week_fb if fb.get("action") == "accepted")
            rate       = week_acc / len(week_fb) if week_fb else 0.0
            weekly_trend.append(TimeSeriesPoint(
                timestamp=week_start.strftime("%Y-%m-%d"),
                value=rate,
                label=f"W{week + 1}",
            ))

        # By strategy
        by_strategy: dict[str, dict] = {}
        for fr in project_fixes:
            strategy = fr.get("strategy", "unknown")
            if strategy not in by_strategy:
                by_strategy[strategy] = {"total": 0, "accepted": 0}
            fix_fb = [fb for fb in project_feedback if fb.get("fix_record_id") == fr.get("id")]
            by_strategy[strategy]["total"] += len(fix_fb)
            by_strategy[strategy]["accepted"] += sum(1 for fb in fix_fb if fb.get("action") == "accepted")

        strategy_rates = {
            k: v["accepted"] / v["total"] if v["total"] > 0 else 0.0
            for k, v in by_strategy.items()
        }

        return AcceptanceRateData(
            project_id=project_id,
            current_rate=current_rate,
            target_rate=0.70,
            weekly_trend=weekly_trend,
            by_strategy=strategy_rates,
            by_bug_type={},
            total_fixes_generated=len(project_fixes),
            total_fixes_accepted=accepted,
        )

    def compute_coverage_trends(
        self,
        project_id: str,
        risk_scores: list[dict],
    ) -> list[CoverageTrendEntry]:
        """Compute coverage trends per top-level module/directory."""
        project_scores = [r for r in risk_scores if r.get("project_id") == project_id]

        # Group by top-level directory
        modules: dict[str, list[dict]] = {}
        for score in project_scores:
            file_path = score.get("file_path", "")
            module    = file_path.split("/")[0] if "/" in file_path else file_path
            modules.setdefault(module, []).append(score)

        entries = []
        for module, scores in modules.items():
            recent   = sorted(scores, key=lambda x: x.get("scored_at", ""), reverse=True)
            latest   = recent[:5]
            previous = recent[5:10]

            avg_cov_latest   = sum(s.get("test_coverage", 0.7) for s in latest) / len(latest) if latest else 0.7
            avg_cov_previous = sum(s.get("test_coverage", 0.7) for s in previous) / len(previous) if previous else avg_cov_latest

            delta = avg_cov_latest - avg_cov_previous

            if delta > 0.02:
                trend = "improving"
            elif delta < -0.02:
                trend = "degrading"
            else:
                trend = "stable"

            entries.append(CoverageTrendEntry(
                module=module,
                current_coverage=avg_cov_latest,
                previous_coverage=avg_cov_previous,
                delta=delta,
                trend=trend,
                at_risk=avg_cov_latest < 0.50,
            ))

        return sorted(entries, key=lambda e: e.current_coverage)

    def compute_summary(
        self,
        project_id: str,
        project_name: str,
        bug_reports: list[dict],
        risk_scores: list[dict],
        fix_records: list[dict],
        developer_feedback: list[dict],
    ) -> DashboardSummary:
        """Compute top-level KPI summary."""
        now    = datetime.utcnow()
        today  = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        cutoff = now - timedelta(days=30)

        project_bugs    = [r for r in bug_reports    if r.get("project_id") == project_id]
        project_fixes   = [f for f in fix_records    if f.get("project_id") == project_id]
        project_scores  = [s for s in risk_scores    if s.get("project_id") == project_id]
        project_fb      = [fb for fb in developer_feedback
                           if any(f.get("id") == fb.get("fix_record_id") for f in project_fixes)]

        open_bugs      = sum(1 for r in project_bugs if r.get("status") == "open")
        bugs_today     = sum(1 for r in project_bugs
                             if datetime.fromisoformat(r.get("detected_at", "2000-01-01")) >= today)
        fixes_pending  = sum(1 for f in project_fixes if f.get("status") == "pending")

        # High risk files
        high_risk = len([s for s in project_scores if s.get("risk_level") in ("critical", "high")])

        # Acceptance rate
        recent_fb  = [fb for fb in project_fb
                      if datetime.fromisoformat(fb.get("feedback_at", "2000-01-01")) >= cutoff]
        accepted   = sum(1 for fb in recent_fb if fb.get("action") == "accepted")
        acceptance = accepted / len(recent_fb) if recent_fb else 0.0

        # Average risk score
        recent_scores = [s for s in project_scores
                         if datetime.fromisoformat(s.get("scored_at", "2000-01-01")) >= cutoff]
        avg_risk = sum(s.get("risk_score", 0) for s in recent_scores) / len(recent_scores) if recent_scores else 0.0

        # Bug trend (vs last period)
        prev_cutoff = now - timedelta(days=60)
        recent_bugs  = len([r for r in project_bugs
                            if datetime.fromisoformat(r.get("detected_at", "2000-01-01")) >= cutoff])
        prev_bugs    = len([r for r in project_bugs
                            if prev_cutoff <= datetime.fromisoformat(r.get("detected_at", "2000-01-01")) < cutoff])
        bug_trend_pct = (recent_bugs - prev_bugs) / prev_bugs * 100 if prev_bugs > 0 else 0.0

        # MTTR
        mttr = self.compute_mttr(project_id, bug_reports, fix_records, developer_feedback)

        return DashboardSummary(
            project_id=project_id,
            project_name=project_name,
            open_bugs=open_bugs,
            bugs_detected_today=bugs_today,
            fixes_pending_review=fixes_pending,
            high_risk_files=high_risk,
            bug_trend_pct=bug_trend_pct,
            fix_acceptance_rate=acceptance,
            mttr_hours=mttr.mttr_hours_current,
            avg_risk_score=avg_risk,
        )


# ─────────────────────────────────────────────
# FASTAPI DASHBOARD API
# ─────────────────────────────────────────────
app = FastAPI(
    title="BugSense Health Dashboard API",
    version="1.0.0",
    description="Backend API for BugSense AI Health Dashboard — Phase 3",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory data store (production: PostgreSQL queries)
_bug_reports: list[dict] = []
_fix_records: list[dict] = []
_risk_scores: list[dict] = []
_developer_feedback: list[dict] = []
_projects: dict[str, str] = {}   # project_id → name

_computer = DashboardMetricsComputer()


def _get_project_name(project_id: str) -> str:
    return _projects.get(project_id, f"Project {project_id[:8]}")


@app.get("/api/dashboard/{project_id}/summary")
def get_summary(project_id: str):
    """Get KPI summary cards for the dashboard."""
    summary = _computer.compute_summary(
        project_id=project_id,
        project_name=_get_project_name(project_id),
        bug_reports=_bug_reports,
        risk_scores=_risk_scores,
        fix_records=_fix_records,
        developer_feedback=_developer_feedback,
    )
    return {
        "project_id":           summary.project_id,
        "project_name":         summary.project_name,
        "open_bugs":            summary.open_bugs,
        "bugs_detected_today":  summary.bugs_detected_today,
        "fixes_pending_review": summary.fixes_pending_review,
        "high_risk_files":      summary.high_risk_files,
        "bug_trend_pct":        round(summary.bug_trend_pct, 1),
        "fix_acceptance_rate":  round(summary.fix_acceptance_rate * 100, 1),
        "mttr_hours":           round(summary.mttr_hours, 1),
        "avg_risk_score":       round(summary.avg_risk_score, 1),
        "targets": {
            "acceptance_rate":      summary.target_acceptance_rate,
            "false_positive_rate":  summary.target_false_positive_rate,
            "mttr_reduction_pct":   summary.target_mttr_reduction_pct,
        },
        "generated_at": summary.generated_at,
    }


@app.get("/api/dashboard/{project_id}/bug-trend")
def get_bug_trend(
    project_id: str,
    period_days: int = Query(default=30, ge=7, le=90),
):
    """Get bug trend time series data."""
    trend = _computer.compute_bug_trend(project_id, _bug_reports, period_days)
    return {
        "project_id":     trend.project_id,
        "period_days":    trend.period_days,
        "total_detected": trend.total_detected,
        "total_resolved": trend.total_resolved,
        "open_bugs":      trend.open_bugs,
        "trend":          trend.trend_direction,
        "series": {
            severity: [
                {"date": p.timestamp, "count": int(p.value)}
                for p in points
            ]
            for severity, points in trend.series.items()
        },
        "generated_at": trend.generated_at,
    }


@app.get("/api/dashboard/{project_id}/risk-heatmap")
def get_risk_heatmap(
    project_id: str,
    top_n: int = Query(default=50, ge=10, le=200),
    min_risk: int = Query(default=40, ge=0, le=100),
):
    """Get risk heatmap data."""
    heatmap = _computer.compute_risk_heatmap(project_id, _risk_scores, top_n)
    filtered = [e for e in heatmap if e.risk_score >= min_risk]
    return {
        "project_id":  project_id,
        "entries": [
            {
                "file_path":     e.file_path,
                "function_name": e.function_name,
                "risk_score":    e.risk_score,
                "risk_level":    e.risk_level,
                "complexity":    e.cyclomatic_complexity,
                "coverage":      round(e.test_coverage * 100, 1),
                "last_updated":  e.last_updated,
            }
            for e in filtered
        ],
        "total":       len(filtered),
        "generated_at": datetime.utcnow().isoformat(),
    }


@app.get("/api/dashboard/{project_id}/mttr")
def get_mttr(project_id: str):
    """Get MTTR metrics."""
    mttr = _computer.compute_mttr(
        project_id, _bug_reports, _fix_records, _developer_feedback
    )
    improvement_pct = round(mttr.mttr_change_pct, 1)
    return {
        "project_id":             project_id,
        "mttr_hours_current":     round(mttr.mttr_hours_current, 1),
        "mttr_hours_previous":    round(mttr.mttr_hours_previous, 1),
        "improvement_pct":        improvement_pct,
        "on_track":               improvement_pct >= 40.0,
        "mttr_with_bugsense":     round(mttr.mttr_with_bugsense, 1),
        "mttr_without_bugsense":  round(mttr.mttr_without_bugsense, 1),
        "bugsense_speedup_factor": round(
            mttr.mttr_without_bugsense / mttr.mttr_with_bugsense, 2
        ) if mttr.mttr_with_bugsense > 0 else 0,
        "by_severity": {k: round(v, 1) for k, v in mttr.by_severity.items()},
        "generated_at": datetime.utcnow().isoformat(),
    }


@app.get("/api/dashboard/{project_id}/acceptance-rate")
def get_acceptance_rate(
    project_id: str,
    period_days: int = Query(default=60, ge=14, le=180),
):
    """Get fix acceptance rate metrics."""
    data = _computer.compute_acceptance_rate(
        project_id, _fix_records, _developer_feedback, period_days
    )
    return {
        "project_id":           project_id,
        "current_rate_pct":     round(data.current_rate * 100, 1),
        "target_rate_pct":      round(data.target_rate * 100, 1),
        "on_track":             data.current_rate >= data.target_rate,
        "total_generated":      data.total_fixes_generated,
        "total_accepted":       data.total_fixes_accepted,
        "weekly_trend": [
            {"week": p.label, "date": p.timestamp, "rate_pct": round(p.value * 100, 1)}
            for p in data.weekly_trend
        ],
        "by_strategy": {k: round(v * 100, 1) for k, v in data.by_strategy.items()},
        "generated_at": datetime.utcnow().isoformat(),
    }


@app.get("/api/dashboard/{project_id}/coverage-trends")
def get_coverage_trends(project_id: str):
    """Get test coverage trends by module."""
    trends = _computer.compute_coverage_trends(project_id, _risk_scores)
    return {
        "project_id": project_id,
        "modules": [
            {
                "module":    t.module,
                "coverage":  round(t.current_coverage * 100, 1),
                "previous":  round(t.previous_coverage * 100, 1),
                "delta_pct": round(t.delta * 100, 1),
                "trend":     t.trend,
                "at_risk":   t.at_risk,
            }
            for t in trends
        ],
        "at_risk_count":  sum(1 for t in trends if t.at_risk),
        "generated_at":   datetime.utcnow().isoformat(),
    }


# ── Ingest endpoints (receive data from pipeline) ────────────
@app.post("/internal/ingest/bug-report")
def ingest_bug_report(report: dict):
    _bug_reports.append(report)
    return {"status": "ok", "id": report.get("id")}


@app.post("/internal/ingest/risk-score")
def ingest_risk_score(score: dict):
    _risk_scores.append(score)
    return {"status": "ok"}


@app.post("/internal/ingest/fix-record")
def ingest_fix_record(record: dict):
    _fix_records.append(record)
    return {"status": "ok", "id": record.get("id")}


@app.post("/internal/ingest/feedback")
def ingest_feedback(feedback: dict):
    _developer_feedback.append(feedback)
    return {"status": "ok"}


@app.post("/internal/ingest/project")
def ingest_project(project: dict):
    _projects[project["id"]] = project.get("name", project["id"])
    return {"status": "ok"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "bugsense-dashboard",
        "stats": {
            "bug_reports":    len(_bug_reports),
            "risk_scores":    len(_risk_scores),
            "fix_records":    len(_fix_records),
            "feedback":       len(_developer_feedback),
        }
    }


# ─────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("dashboard:app", host="0.0.0.0", port=8003, reload=True)
