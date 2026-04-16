"""
BugSense AI — Bug Detector: Fault Localization (SBFL) + Root Cause Analysis
Phase 1, Week 7-8

Core capabilities:
1. Spectrum-Based Fault Localization using the Ochiai formula
2. Stack trace → source file mapping
3. Root Cause Analysis via call graph tracing
4. Bug report generation with severity scoring
"""

import logging
import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

logger = logging.getLogger("bugsense.bug_detector")

# ─────────────────────────────────────────────
# ENUMS
# ─────────────────────────────────────────────
class Severity(str, Enum):
    CRITICAL = "P0"   # Production down
    HIGH     = "P1"   # Major feature broken
    MEDIUM   = "P2"   # Minor impact
    LOW      = "P3"   # Cosmetic / edge case

class BugType(str, Enum):
    RUNTIME_EXCEPTION = "RuntimeException"
    NULL_POINTER      = "NullPointerException"
    TYPE_MISMATCH     = "TypeMismatch"
    LOGIC_ERROR       = "LogicError"
    MEMORY_LEAK       = "MemoryLeak"
    RACE_CONDITION    = "RaceCondition"
    OFF_BY_ONE        = "OffByOne"
    RESOURCE_LEAK     = "ResourceLeak"
    UNHANDLED_PROMISE = "UnhandledPromise"
    UNKNOWN           = "Unknown"

# ─────────────────────────────────────────────
# DATA MODELS
# ─────────────────────────────────────────────
@dataclass
class CoverageLine:
    """Single line's coverage across all test runs."""
    file_path:  str
    line_no:    int
    passed_covered:   int = 0   # # passing tests that covered this line
    failed_covered:   int = 0   # # failing tests that covered this line
    passed_uncovered: int = 0   # # passing tests that did NOT cover this line
    failed_uncovered: int = 0   # # failing tests that did NOT cover this line

@dataclass
class SuspiciousLine:
    file_path:            str
    line_no:              int
    suspiciousness_score: float      # 0.0 – 1.0  (Ochiai)
    rank:                 int
    code_snippet:         str = ""

@dataclass
class BugLocation:
    file_path:   str
    start_line:  int
    end_line:    int
    function:    Optional[str]
    confidence:  float            # 0.0 – 1.0

@dataclass
class RootCauseAnalysis:
    summary:           str
    root_location:     BugLocation
    propagation_path:  list[BugLocation]   # from root to symptom
    affected_callers:  list[str]           # qualified function IDs
    hypothesis:        str                 # natural language explanation
    evidence:          list[str]           # supporting evidence items

@dataclass
class BugReport:
    id:               str
    project_id:       str
    title:            str
    bug_type:         BugType
    severity:         Severity
    location:         BugLocation
    stack_trace:      Optional[str]
    error_message:    str
    rca:              Optional[RootCauseAnalysis]
    suspicious_lines: list[SuspiciousLine]
    reproduction_steps: list[str]
    affected_users_estimate: int
    detected_at:      str
    fingerprint:      str
    source:           str  # runtime_log | ci_failure | static_analysis

# ─────────────────────────────────────────────
# SBFL — OCHIAI FORMULA
# ─────────────────────────────────────────────
def ochiai_score(ef: int, ep: int, nf: int) -> float:
    """
    Ochiai suspiciousness formula.
    ef = # failing tests that covered this line
    ep = # passing tests that covered this line
    nf = # total failing tests
    """
    denominator = math.sqrt(nf * (ef + ep)) if nf > 0 and (ef + ep) > 0 else 0
    if denominator == 0:
        return 0.0
    return ef / denominator

def tarantula_score(ef: int, ep: int, nf: int, np: int) -> float:
    """
    Tarantula formula (alternative to Ochiai).
    np = # total passing tests
    """
    if nf == 0 or np == 0:
        return 0.0
    failed_ratio = ef / nf
    passed_ratio = ep / np
    if failed_ratio + passed_ratio == 0:
        return 0.0
    return failed_ratio / (failed_ratio + passed_ratio)

def compute_sbfl(
    coverage_data: list[CoverageLine],
    formula: str = "ochiai",
) -> list[SuspiciousLine]:
    """
    Compute suspiciousness scores for all covered lines.
    Returns ranked list of SuspiciousLine, most suspicious first.
    """
    total_failing = sum(1 for c in coverage_data if c.failed_covered > 0 or c.failed_uncovered > 0)
    total_passing = sum(1 for c in coverage_data if c.passed_covered > 0 or c.passed_uncovered > 0)

    scored: list[SuspiciousLine] = []

    for cov in coverage_data:
        ef = cov.failed_covered
        ep = cov.passed_covered
        nf = total_failing
        np = total_passing

        if formula == "ochiai":
            score = ochiai_score(ef, ep, nf)
        else:
            score = tarantula_score(ef, ep, nf, np)

        scored.append(SuspiciousLine(
            file_path=cov.file_path,
            line_no=cov.line_no,
            suspiciousness_score=round(score, 4),
            rank=0,  # will be assigned after sort
        ))

    # Sort descending by suspiciousness
    scored.sort(key=lambda x: x.suspiciousness_score, reverse=True)
    for i, s in enumerate(scored):
        s.rank = i + 1

    return scored

# ─────────────────────────────────────────────
# BUG TYPE CLASSIFIER
# ─────────────────────────────────────────────
BUG_TYPE_PATTERNS = {
    BugType.NULL_POINTER: [
        "NullPointerException", "AttributeError: 'NoneType'",
        "Cannot read properties of null", "TypeError: null",
        "undefined is not", "Cannot read property",
    ],
    BugType.TYPE_MISMATCH: [
        "TypeError", "ClassCastException", "type error",
        "expected int got", "cannot convert",
    ],
    BugType.UNHANDLED_PROMISE: [
        "UnhandledPromiseRejection", "UnhandledPromiseRejectionWarning",
        "PromiseRejection",
    ],
    BugType.RACE_CONDITION: [
        "ConcurrentModificationException", "race condition",
        "deadlock", "ThreadInterruptedException",
    ],
    BugType.MEMORY_LEAK: [
        "OutOfMemoryError", "MemoryError", "heap space",
        "JavaScript heap out of memory",
    ],
    BugType.RESOURCE_LEAK: [
        "ResourceLeakException", "connection leak",
        "file descriptor", "socket not closed",
    ],
    BugType.OFF_BY_ONE: [
        "IndexError", "ArrayIndexOutOfBoundsException",
        "list index out of range", "index out of bounds",
    ],
}

def classify_bug_type(error_message: str, stack_trace: str = "") -> BugType:
    """Classify bug type from error message and stack trace."""
    combined = (error_message + " " + stack_trace).lower()
    for bug_type, patterns in BUG_TYPE_PATTERNS.items():
        if any(p.lower() in combined for p in patterns):
            return bug_type
    return BugType.RUNTIME_EXCEPTION

# ─────────────────────────────────────────────
# SEVERITY SCORER
# ─────────────────────────────────────────────
def score_severity(
    environment: str,
    error_type: BugType,
    occurrence_count: int,
    affected_endpoints: int = 0,
) -> Severity:
    """Heuristic severity scoring."""
    if environment == "production":
        if occurrence_count > 100 or affected_endpoints > 5:
            return Severity.CRITICAL
        if occurrence_count > 10 or error_type in (BugType.NULL_POINTER, BugType.MEMORY_LEAK):
            return Severity.HIGH
        return Severity.MEDIUM
    elif environment == "staging":
        if error_type in (BugType.MEMORY_LEAK, BugType.RACE_CONDITION):
            return Severity.HIGH
        return Severity.MEDIUM
    else:
        return Severity.LOW

# ─────────────────────────────────────────────
# ROOT CAUSE ANALYSIS ENGINE
# ─────────────────────────────────────────────
def analyze_root_cause(
    suspicious_lines: list[SuspiciousLine],
    stack_frames: list[dict],
    call_graph=None,       # CallGraph from context-builder
    source_files: dict[str, list[str]] = None,  # {file_path: lines}
) -> Optional[RootCauseAnalysis]:
    """
    Trace from the top suspicious lines back through the call graph
    to find the most likely root cause.
    """
    if not suspicious_lines and not stack_frames:
        return None

    # Start from top suspicious line or first stack frame
    if suspicious_lines:
        top = suspicious_lines[0]
        root_file  = top.file_path
        root_line  = top.line_no
    else:
        frame = stack_frames[0]
        root_file  = frame.get("file", "unknown")
        root_line  = frame.get("line", 0)

    root_loc = BugLocation(
        file_path=root_file,
        start_line=max(1, root_line - 2),
        end_line=root_line + 2,
        function=stack_frames[0].get("function") if stack_frames else None,
        confidence=suspicious_lines[0].suspiciousness_score if suspicious_lines else 0.5,
    )

    # Build propagation path from stack frames
    propagation = []
    for frame in stack_frames[1:5]:  # top 4 frames
        propagation.append(BugLocation(
            file_path=frame.get("file", "unknown"),
            start_line=frame.get("line", 0),
            end_line=frame.get("line", 0),
            function=frame.get("function"),
            confidence=0.7,
        ))

    # Impact: callers of root function (via call graph)
    affected_callers = []
    if call_graph and root_loc.function:
        node_id = f"{root_file}::{root_loc.function}"
        callers_map = call_graph.impact_radius(node_id, max_depth=3)
        affected_callers = list(callers_map.keys())[:10]  # top 10

    # Generate natural language hypothesis
    fn_name = root_loc.function or "the function"
    hypothesis = (
        f"The root cause appears to be in `{fn_name}` at "
        f"{root_file}:{root_line}. "
        f"Based on SBFL analysis and stack trace correlation, this location "
        f"is most frequently covered by failing tests. "
        f"{f'This affects {len(affected_callers)} other call sites.' if affected_callers else ''}"
    )

    evidence = [
        f"Ochiai score {suspicious_lines[0].suspiciousness_score:.3f} (rank #{suspicious_lines[0].rank})" if suspicious_lines else "",
        f"Appears in stack trace at frame depth 1" if stack_frames else "",
        f"Located in file with {len(stack_frames)} related frames",
    ]
    evidence = [e for e in evidence if e]

    return RootCauseAnalysis(
        summary=f"Bug in {fn_name} ({root_file}:{root_line})",
        root_location=root_loc,
        propagation_path=propagation,
        affected_callers=affected_callers,
        hypothesis=hypothesis,
        evidence=evidence,
    )

# ─────────────────────────────────────────────
# BUG DETECTOR — MAIN CLASS
# ─────────────────────────────────────────────
class BugDetector:
    """
    Main Bug Detector engine.
    Consumes parsed stack traces + coverage data and produces BugReports.
    """

    def __init__(self, project_id: str, call_graph=None):
        self.project_id = project_id
        self.call_graph = call_graph

    def detect_from_stacktrace(
        self,
        fingerprint:     str,
        error_type_str:  str,
        error_message:   str,
        stack_frames:    list[dict],
        raw_trace:       str,
        environment:     str = "production",
        occurrence_count: int = 1,
        coverage_data:   Optional[list[CoverageLine]] = None,
    ) -> BugReport:
        """
        Given a parsed stack trace, produce a full BugReport.
        """
        bug_type = classify_bug_type(error_message, raw_trace)
        severity = score_severity(environment, bug_type, occurrence_count)

        # SBFL if coverage data available
        suspicious_lines = []
        if coverage_data:
            suspicious_lines = compute_sbfl(coverage_data)
            logger.info(f"SBFL: {len(suspicious_lines)} lines scored. Top: {suspicious_lines[0] if suspicious_lines else 'none'}")

        # Root cause analysis
        rca = analyze_root_cause(
            suspicious_lines=suspicious_lines,
            stack_frames=stack_frames,
            call_graph=self.call_graph,
        )

        # Location from top frame (or SBFL top)
        if suspicious_lines:
            loc = BugLocation(
                file_path=suspicious_lines[0].file_path,
                start_line=suspicious_lines[0].line_no,
                end_line=suspicious_lines[0].line_no,
                function=stack_frames[0].get("function") if stack_frames else None,
                confidence=suspicious_lines[0].suspiciousness_score,
            )
        elif stack_frames:
            frame = stack_frames[0]
            loc = BugLocation(
                file_path=frame.get("file", "unknown"),
                start_line=frame.get("line", 0),
                end_line=frame.get("line", 0),
                function=frame.get("function"),
                confidence=0.6,
            )
        else:
            loc = BugLocation("unknown", 0, 0, None, 0.0)

        title = f"[{bug_type.value}] {error_message[:80]}"

        repro_steps = [
            "Trigger the code path leading to the error location",
            f"Error occurs at {loc.file_path}:{loc.start_line}",
            "Check the stack trace for the exact call sequence",
        ]

        report = BugReport(
            id=str(uuid.uuid4()),
            project_id=self.project_id,
            title=title,
            bug_type=bug_type,
            severity=severity,
            location=loc,
            stack_trace=raw_trace[:3000],
            error_message=error_message[:500],
            rca=rca,
            suspicious_lines=suspicious_lines[:10],  # top 10
            reproduction_steps=repro_steps,
            affected_users_estimate=min(occurrence_count * 10, 10000),
            detected_at=datetime.utcnow().isoformat(),
            fingerprint=fingerprint,
            source="runtime_log",
        )

        logger.info(
            f"Bug detected [{severity.value}] {bug_type.value} "
            f"in {loc.file_path}:{loc.start_line} "
            f"(confidence: {loc.confidence:.2f})"
        )
        return report

    def to_storage_dict(self, report: BugReport) -> dict:
        """Convert BugReport to a flat dict for PostgreSQL storage."""
        return {
            "id":           report.id,
            "project_id":   report.project_id,
            "title":        report.title,
            "severity":     report.severity.value,
            "status":       "open",
            "file_path":    report.location.file_path,
            "line_start":   report.location.start_line,
            "line_end":     report.location.end_line,
            "stack_trace":  report.stack_trace,
            "error_type":   report.bug_type.value,
            "source":       report.source,
            "raw_data": {
                "error_message":    report.error_message,
                "rca_summary":      report.rca.summary if report.rca else None,
                "rca_hypothesis":   report.rca.hypothesis if report.rca else None,
                "suspicious_lines": [
                    {"file": s.file_path, "line": s.line_no, "score": s.suspiciousness_score}
                    for s in report.suspicious_lines
                ],
                "reproduction_steps": report.reproduction_steps,
                "affected_callers": report.rca.affected_callers if report.rca else [],
                "fingerprint":      report.fingerprint,
            },
            "detected_at": report.detected_at,
        }
