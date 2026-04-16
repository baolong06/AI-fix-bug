"""
BugSense AI — Risk Predictor v1
Phase 2, Week 15-16

Risk signals:
1. Code complexity metrics (cyclomatic, cognitive, LOC, nesting)
2. Change velocity (churn rate, diff size, late-stage commits)
3. Test coverage signals (coverage gap, flaky test ratio)
4. Dependency risk (outdated deps, CVE alerts)

Scoring model v1: Weighted rule-based (Phase 3 will add ML ensemble)
"""

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

logger = logging.getLogger("bugsense.risk_predictor")


# ─────────────────────────────────────────────
# ENUMS & MODELS
# ─────────────────────────────────────────────
class RiskLevel(str, Enum):
    CRITICAL = "critical"   # 80-100: Alert immediately, block merge
    HIGH     = "high"       # 60-79:  Warning, request review
    MEDIUM   = "medium"     # 40-59:  Dashboard display
    LOW      = "low"        # 0-39:   Log and monitor


@dataclass
class ComplexityMetrics:
    cyclomatic_complexity: int = 0
    cognitive_complexity: int  = 0
    lines_of_code: int         = 0
    nesting_depth: int         = 0
    parameter_count: int       = 0
    return_count: int          = 0   # multiple returns → complex control flow


@dataclass
class ChangeVelocityMetrics:
    commit_count_30d: int      = 0   # commits in last 30 days
    commit_count_7d: int       = 0   # commits in last 7 days
    last_diff_additions: int   = 0
    last_diff_deletions: int   = 0
    days_since_last_change: int = 999
    is_near_deadline: bool     = False
    author_count_30d: int      = 1   # # unique authors touching this file


@dataclass
class CoverageMetrics:
    line_coverage: float       = 1.0   # 0.0–1.0
    branch_coverage: float     = 1.0
    flaky_test_count: int      = 0
    untested_functions: int    = 0
    coverage_trend: float      = 0.0   # positive = improving, negative = degrading


@dataclass
class DependencyRisk:
    outdated_deps: list[str]   = field(default_factory=list)
    cve_deps: list[str]        = field(default_factory=list)   # deps with CVEs
    deprecated_apis: list[str] = field(default_factory=list)


@dataclass
class RiskSignal:
    """Individual risk signal with its contribution."""
    name: str
    score: float          # 0.0–1.0
    weight: float
    details: str
    is_blocker: bool = False  # if True, minimum final score = 70


@dataclass
class RiskScore:
    """Complete risk assessment for a file or function."""
    id: str
    project_id: str
    file_path: str
    function_name: Optional[str]
    risk_score: int               # 0–100
    risk_level: RiskLevel
    signals: list[RiskSignal]
    complexity: ComplexityMetrics
    velocity: ChangeVelocityMetrics
    coverage: CoverageMetrics
    recommendations: list[str]
    scored_at: str
    blockers: list[str] = field(default_factory=list)

    def to_storage_dict(self) -> dict:
        return {
            "project_id":             self.project_id,
            "file_path":              self.file_path,
            "function_name":          self.function_name,
            "risk_score":             self.risk_score,
            "risk_level":             self.risk_level.value,
            "cyclomatic_complexity":  self.complexity.cyclomatic_complexity,
            "cognitive_complexity":   self.complexity.cognitive_complexity,
            "lines_of_code":          self.complexity.lines_of_code,
            "churn_rate":             self.velocity.commit_count_30d / 30.0,
            "test_coverage":          self.coverage.line_coverage,
            "details": {
                "signals":           [{"name": s.name, "score": s.score, "details": s.details}
                                      for s in self.signals],
                "recommendations":   self.recommendations,
                "blockers":          self.blockers,
            },
            "scored_at": self.scored_at,
        }


# ─────────────────────────────────────────────
# SIGNAL SCORERS
# ─────────────────────────────────────────────

def score_complexity(metrics: ComplexityMetrics) -> RiskSignal:
    """
    Complexity risk signal.
    Weights: cyclomatic (40%), cognitive (30%), LOC (20%), nesting (10%)
    """
    # Cyclomatic: 1-5=low, 6-10=medium, 11-20=high, 21+=critical
    cc = metrics.cyclomatic_complexity
    if cc <= 5:
        cc_score = cc / 5 * 0.2
    elif cc <= 10:
        cc_score = 0.2 + (cc - 5) / 5 * 0.3
    elif cc <= 20:
        cc_score = 0.5 + (cc - 10) / 10 * 0.3
    else:
        cc_score = min(1.0, 0.8 + (cc - 20) / 20 * 0.2)

    # Cognitive complexity (subjective "hard to understand" score)
    cog = metrics.cognitive_complexity
    cog_score = min(1.0, cog / 30)

    # LOC: >50 = risky, >100 = very risky
    loc = metrics.lines_of_code
    if loc <= 20:
        loc_score = loc / 20 * 0.1
    elif loc <= 50:
        loc_score = 0.1 + (loc - 20) / 30 * 0.3
    elif loc <= 100:
        loc_score = 0.4 + (loc - 50) / 50 * 0.4
    else:
        loc_score = min(1.0, 0.8 + (loc - 100) / 100 * 0.2)

    # Nesting depth
    nd = metrics.nesting_depth
    nd_score = min(1.0, nd / 6)

    combined = cc_score * 0.4 + cog_score * 0.3 + loc_score * 0.2 + nd_score * 0.1

    detail_parts = []
    if cc > 10:
        detail_parts.append(f"cyclomatic={cc} (high)")
    if cog > 15:
        detail_parts.append(f"cognitive={cog} (complex)")
    if loc > 50:
        detail_parts.append(f"LOC={loc} (long function)")
    if nd > 4:
        detail_parts.append(f"nesting={nd} (deep)")

    return RiskSignal(
        name="complexity",
        score=round(combined, 3),
        weight=0.30,
        details=", ".join(detail_parts) or f"cyclomatic={cc}, LOC={loc}",
        is_blocker=(cc > 30 or nd > 6),
    )


def score_change_velocity(metrics: ChangeVelocityMetrics) -> RiskSignal:
    """
    Change velocity risk signal.
    High churn + large diffs + near deadline = high risk.
    """
    # Churn rate: >5 commits/week = risky
    weekly_churn = metrics.commit_count_7d
    if weekly_churn <= 1:
        churn_score = weekly_churn * 0.1
    elif weekly_churn <= 3:
        churn_score = 0.1 + (weekly_churn - 1) / 2 * 0.2
    elif weekly_churn <= 7:
        churn_score = 0.3 + (weekly_churn - 3) / 4 * 0.4
    else:
        churn_score = min(1.0, 0.7 + weekly_churn / 20)

    # Large diff
    diff_size = metrics.last_diff_additions + metrics.last_diff_deletions
    if diff_size <= 50:
        diff_score = diff_size / 50 * 0.1
    elif diff_size <= 200:
        diff_score = 0.1 + (diff_size - 50) / 150 * 0.3
    elif diff_size <= 500:
        diff_score = 0.4 + (diff_size - 200) / 300 * 0.4
    else:
        diff_score = min(1.0, 0.8 + (diff_size - 500) / 500 * 0.2)

    # Multiple authors = coordination risk
    author_score = min(1.0, (metrics.author_count_30d - 1) * 0.2)

    # Deadline pressure
    deadline_bonus = 0.15 if metrics.is_near_deadline else 0.0

    combined = (churn_score * 0.5 + diff_score * 0.3 + author_score * 0.2) + deadline_bonus
    combined = min(1.0, combined)

    detail_parts = []
    if weekly_churn > 3:
        detail_parts.append(f"{weekly_churn} commits this week")
    if diff_size > 200:
        detail_parts.append(f"diff size={diff_size} lines")
    if metrics.author_count_30d > 2:
        detail_parts.append(f"{metrics.author_count_30d} authors")
    if metrics.is_near_deadline:
        detail_parts.append("near deadline")

    return RiskSignal(
        name="change_velocity",
        score=round(combined, 3),
        weight=0.25,
        details=", ".join(detail_parts) or "low churn",
    )


def score_test_coverage(metrics: CoverageMetrics) -> RiskSignal:
    """
    Test coverage risk signal.
    Low coverage + flaky tests + declining trend = high risk.
    """
    # Line coverage gap
    cov_gap = 1.0 - metrics.line_coverage
    cov_score = cov_gap ** 0.5  # sqrt to be less harsh at moderate gaps

    # Branch coverage gap (more important than line coverage)
    branch_gap   = 1.0 - metrics.branch_coverage
    branch_score = branch_gap ** 0.5

    # Flaky tests signal instability
    flaky_score = min(1.0, metrics.flaky_test_count * 0.2)

    # Coverage trend
    if metrics.coverage_trend < -0.05:   # declining by >5%
        trend_score = min(1.0, abs(metrics.coverage_trend) * 5)
    else:
        trend_score = 0.0

    combined = (
        cov_score    * 0.35 +
        branch_score * 0.35 +
        flaky_score  * 0.20 +
        trend_score  * 0.10
    )

    detail_parts = []
    if metrics.line_coverage < 0.7:
        detail_parts.append(f"line_coverage={metrics.line_coverage:.0%}")
    if metrics.branch_coverage < 0.6:
        detail_parts.append(f"branch_coverage={metrics.branch_coverage:.0%}")
    if metrics.flaky_test_count > 0:
        detail_parts.append(f"{metrics.flaky_test_count} flaky tests")
    if metrics.untested_functions > 0:
        detail_parts.append(f"{metrics.untested_functions} untested functions")

    return RiskSignal(
        name="test_coverage",
        score=round(combined, 3),
        weight=0.25,
        details=", ".join(detail_parts) or f"coverage={metrics.line_coverage:.0%}",
        is_blocker=(metrics.line_coverage < 0.3),
    )


def score_dependency_risk(dep_risk: DependencyRisk) -> RiskSignal:
    """Dependency risk signal."""
    cve_score      = min(1.0, len(dep_risk.cve_deps) * 0.4)
    outdated_score = min(1.0, len(dep_risk.outdated_deps) * 0.1)
    deprecated_sc  = min(1.0, len(dep_risk.deprecated_apis) * 0.15)

    combined = cve_score * 0.6 + outdated_score * 0.25 + deprecated_sc * 0.15

    details = []
    if dep_risk.cve_deps:
        details.append(f"CVE deps: {', '.join(dep_risk.cve_deps[:3])}")
    if dep_risk.outdated_deps:
        details.append(f"{len(dep_risk.outdated_deps)} outdated packages")
    if dep_risk.deprecated_apis:
        details.append(f"deprecated APIs: {', '.join(dep_risk.deprecated_apis[:2])}")

    return RiskSignal(
        name="dependency_risk",
        score=round(combined, 3),
        weight=0.20,
        details=", ".join(details) or "no dependency issues",
        is_blocker=(len(dep_risk.cve_deps) > 0),
    )


# ─────────────────────────────────────────────
# RECOMMENDATION ENGINE
# ─────────────────────────────────────────────

def generate_recommendations(
    signals: list[RiskSignal],
    complexity: ComplexityMetrics,
    coverage: CoverageMetrics,
    velocity: ChangeVelocityMetrics,
) -> list[str]:
    """Generate actionable, prioritized recommendations."""
    recs = []

    # Complexity recommendations
    if complexity.cyclomatic_complexity > 15:
        recs.append(
            f"🔴 Cyclomatic complexity {complexity.cyclomatic_complexity} is very high. "
            "Split this function into smaller, single-purpose functions using Extract Function refactoring."
        )
    elif complexity.cyclomatic_complexity > 8:
        recs.append(
            f"⚠️  Cyclomatic complexity {complexity.cyclomatic_complexity}. "
            "Consider Guard Clauses to reduce nesting, or extract helper methods."
        )

    if complexity.nesting_depth > 4:
        recs.append(
            f"⚠️  Nesting depth {complexity.nesting_depth} is excessive. "
            "Invert conditions and use early returns to flatten the structure."
        )

    if complexity.lines_of_code > 100:
        recs.append(
            f"⚠️  Function is {complexity.lines_of_code} lines. "
            "Functions over 50 lines tend to have more bugs. Consider splitting by responsibility."
        )

    # Coverage recommendations
    if coverage.line_coverage < 0.5:
        recs.append(
            f"🔴 Line coverage at {coverage.line_coverage:.0%} — below 50%. "
            "Add unit tests covering the main happy path and at least one error path."
        )
    elif coverage.line_coverage < 0.8:
        recs.append(
            f"⚠️  Line coverage at {coverage.line_coverage:.0%}. "
            "Add edge case tests: null inputs, boundary values, and error conditions."
        )

    if coverage.branch_coverage < 0.6:
        recs.append(
            "⚠️  Branch coverage is low. "
            "Add tests for all conditional branches including the else/default paths."
        )

    if coverage.flaky_test_count > 0:
        recs.append(
            f"⚠️  {coverage.flaky_test_count} flaky tests detected. "
            "Flaky tests often indicate race conditions or state leakage. Investigate and stabilize."
        )

    # Velocity recommendations
    if velocity.commit_count_7d > 5:
        recs.append(
            f"⚠️  {velocity.commit_count_7d} commits this week indicates instability. "
            "Consider a code freeze on this module while investigating root causes."
        )

    if velocity.last_diff_additions + velocity.last_diff_deletions > 500:
        recs.append(
            "⚠️  Last PR had a very large diff (>500 lines). "
            "Break large PRs into smaller, focused changes to improve reviewability."
        )

    if velocity.author_count_30d > 3:
        recs.append(
            f"ℹ️  {velocity.author_count_30d} different developers have modified this file recently. "
            "Ensure changes are coordinated to avoid integration bugs."
        )

    if not recs:
        recs.append("✅ No immediate action required. Continue monitoring.")

    return recs


# ─────────────────────────────────────────────
# RISK PREDICTOR — MAIN CLASS
# ─────────────────────────────────────────────

class RiskPredictor:
    """
    Computes risk scores for files and functions.
    v1: Rule-based weighted scoring.
    v2 (Phase 3): ML ensemble (Random Forest + LSTM + GNN).
    """

    def __init__(self, project_id: str):
        self.project_id = project_id

    def score_function(
        self,
        file_path: str,
        function_name: Optional[str],
        complexity: ComplexityMetrics,
        velocity: ChangeVelocityMetrics,
        coverage: CoverageMetrics,
        dep_risk: Optional[DependencyRisk] = None,
    ) -> RiskScore:
        """Compute risk score for a single function or file."""
        import uuid

        signals: list[RiskSignal] = []

        # Gather all signals
        signals.append(score_complexity(complexity))
        signals.append(score_change_velocity(velocity))
        signals.append(score_test_coverage(coverage))
        if dep_risk:
            signals.append(score_dependency_risk(dep_risk))
        else:
            signals.append(RiskSignal("dependency_risk", 0.0, 0.20, "No dependency data"))

        # Weighted combination
        total_weight = sum(s.weight for s in signals)
        if total_weight > 0:
            raw_score = sum(s.score * s.weight for s in signals) / total_weight
        else:
            raw_score = 0.0

        # Apply blocker floor
        blockers = [s for s in signals if s.is_blocker]
        if blockers:
            raw_score = max(raw_score, 0.70)   # minimum 70 if any blocker present

        final_score = min(100, max(0, int(round(raw_score * 100))))

        # Determine risk level
        if final_score >= 80:
            risk_level = RiskLevel.CRITICAL
        elif final_score >= 60:
            risk_level = RiskLevel.HIGH
        elif final_score >= 40:
            risk_level = RiskLevel.MEDIUM
        else:
            risk_level = RiskLevel.LOW

        recommendations = generate_recommendations(signals, complexity, coverage, velocity)

        result = RiskScore(
            id=str(uuid.uuid4()),
            project_id=self.project_id,
            file_path=file_path,
            function_name=function_name,
            risk_score=final_score,
            risk_level=risk_level,
            signals=signals,
            complexity=complexity,
            velocity=velocity,
            coverage=coverage,
            recommendations=recommendations,
            scored_at=datetime.utcnow().isoformat(),
            blockers=[s.name for s in blockers],
        )

        logger.info(
            f"Risk scored: {file_path}{'::' + function_name if function_name else ''} "
            f"→ {risk_level.value.upper()} ({final_score}/100)"
        )
        return result

    def score_from_ast(
        self,
        file_ast,       # FileAST from ast_parser.py
        velocity: ChangeVelocityMetrics,
        coverage: CoverageMetrics,
        dep_risk: Optional[DependencyRisk] = None,
    ) -> list[RiskScore]:
        """
        Score all functions in a parsed FileAST.
        Returns list of RiskScore, one per function.
        """
        from ast_parser import FileAST, FunctionNode
        scores = []

        for fn in file_ast.functions:
            # Estimate cognitive complexity (simplified: nesting * branching)
            cognitive = fn.nesting_depth * max(1, fn.cyclomatic_complexity // 3)

            complexity = ComplexityMetrics(
                cyclomatic_complexity=fn.cyclomatic_complexity,
                cognitive_complexity=cognitive,
                lines_of_code=fn.lines_of_code,
                nesting_depth=fn.nesting_depth,
                parameter_count=len(fn.parameters),
            )

            score = self.score_function(
                file_path=fn.file_path,
                function_name=fn.name,
                complexity=complexity,
                velocity=velocity,
                coverage=coverage,
                dep_risk=dep_risk,
            )
            scores.append(score)

        # Also score at file level (aggregate)
        if file_ast.functions:
            agg_complexity = ComplexityMetrics(
                cyclomatic_complexity=file_ast.complexity_total,
                cognitive_complexity=sum(
                    fn.nesting_depth * max(1, fn.cyclomatic_complexity // 3)
                    for fn in file_ast.functions
                ),
                lines_of_code=file_ast.total_lines,
                nesting_depth=max((fn.nesting_depth for fn in file_ast.functions), default=0),
            )
            file_score = self.score_function(
                file_path=file_ast.file_path,
                function_name=None,  # file-level
                complexity=agg_complexity,
                velocity=velocity,
                coverage=coverage,
                dep_risk=dep_risk,
            )
            scores.append(file_score)

        return scores

    def score_pr_diff(
        self,
        changed_files: list[dict],  # [{file_path, additions, deletions, language}]
        commit_count: int,
        is_large_pr: bool,
    ) -> dict:
        """
        Quick risk assessment for a pull request.
        Returns a summary dict for PR comments.
        """
        total_changes = sum(f.get("additions", 0) + f.get("deletions", 0) for f in changed_files)
        file_count    = len(changed_files)

        pr_risk_score = 0

        # Large diff penalty
        if total_changes > 500:
            pr_risk_score += 30
        elif total_changes > 200:
            pr_risk_score += 15

        # Many files changed
        if file_count > 10:
            pr_risk_score += 25
        elif file_count > 5:
            pr_risk_score += 10

        # Multiple commits = more complex history to review
        if commit_count > 10:
            pr_risk_score += 20
        elif commit_count > 5:
            pr_risk_score += 10

        pr_risk_score = min(100, pr_risk_score)

        if pr_risk_score >= 70:
            level = RiskLevel.CRITICAL
        elif pr_risk_score >= 50:
            level = RiskLevel.HIGH
        elif pr_risk_score >= 30:
            level = RiskLevel.MEDIUM
        else:
            level = RiskLevel.LOW

        recommendations = []
        if total_changes > 500:
            recommendations.append("Consider splitting this PR into smaller, focused changes")
        if file_count > 10:
            recommendations.append(f"PR touches {file_count} files — harder to review thoroughly")
        if pr_risk_score < 30:
            recommendations.append("PR size looks appropriate for thorough review")

        return {
            "pr_risk_score":   pr_risk_score,
            "risk_level":      level.value,
            "total_changes":   total_changes,
            "file_count":      file_count,
            "recommendations": recommendations,
            "scored_at":       datetime.utcnow().isoformat(),
        }
