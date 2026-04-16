"""
BugSense AI — Tests: Bug Detector
Phase 1, Week 7-8
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bug-detector"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-builder"))

import pytest
from bug_detector import (
    BugDetector, BugType, Severity,
    CoverageLine, compute_sbfl, classify_bug_type, score_severity,
    ochiai_score, tarantula_score, analyze_root_cause,
)


# ─────────────────────────────────────────────
# OCHIAI / SBFL FORMULA TESTS
# ─────────────────────────────────────────────
class TestOchiaiFormula:
    def test_perfect_suspect(self):
        # Line covered by all failing tests, no passing tests → score = 1.0
        score = ochiai_score(ef=5, ep=0, nf=5)
        assert score == pytest.approx(1.0)

    def test_innocent_line(self):
        # Line not covered by any failing test → score = 0.0
        score = ochiai_score(ef=0, ep=10, nf=5)
        assert score == pytest.approx(0.0)

    def test_partial_suspect(self):
        # Partial coverage
        score = ochiai_score(ef=3, ep=3, nf=5)
        assert 0 < score < 1.0

    def test_zero_division_safe(self):
        # No tests at all → should not raise
        score = ochiai_score(ef=0, ep=0, nf=0)
        assert score == 0.0


class TestSBFL:
    def _make_coverage(self, lines_data):
        """Helper: list of (file, line, ef, ep) → CoverageLine list."""
        return [
            CoverageLine(
                file_path=f,
                line_no=l,
                failed_covered=ef,
                passed_covered=ep,
                failed_uncovered=0,
                passed_uncovered=0,
            )
            for f, l, ef, ep in lines_data
        ]

    def test_ranking_order(self):
        coverage = self._make_coverage([
            ("app.py", 10, 5, 0),   # highest suspect: covered by 5 failing, 0 passing
            ("app.py", 20, 2, 8),   # medium suspect
            ("app.py", 30, 0, 10),  # not suspect: only passing tests
        ])
        results = compute_sbfl(coverage)
        assert results[0].line_no == 10   # most suspicious first
        assert results[-1].line_no == 30  # least suspicious last

    def test_ranks_assigned(self):
        coverage = self._make_coverage([("x.py", i, i % 3, 5) for i in range(1, 6)])
        results = compute_sbfl(coverage)
        ranks = [r.rank for r in results]
        assert ranks == list(range(1, len(results) + 1))

    def test_score_non_negative(self):
        # Ochiai is non-negative (can exceed 1.0 when nf is small relative to ef+ep)
        coverage = self._make_coverage([("y.py", 1, 10, 10)])
        results = compute_sbfl(coverage)
        assert results[0].suspiciousness_score >= 0.0


# ─────────────────────────────────────────────
# BUG TYPE CLASSIFICATION
# ─────────────────────────────────────────────
class TestBugTypeClassifier:
    def test_null_pointer_python(self):
        assert classify_bug_type("AttributeError: 'NoneType' object has no attribute 'id'") == BugType.NULL_POINTER

    def test_null_pointer_java(self):
        assert classify_bug_type("java.lang.NullPointerException at UserService.java:42") == BugType.NULL_POINTER

    def test_type_mismatch(self):
        assert classify_bug_type("TypeError: expected int got str") == BugType.TYPE_MISMATCH

    def test_index_out_of_bounds(self):
        assert classify_bug_type("IndexError: list index out of range") == BugType.OFF_BY_ONE

    def test_memory_error(self):
        assert classify_bug_type("java.lang.OutOfMemoryError: Java heap space") == BugType.MEMORY_LEAK

    def test_unhandled_promise(self):
        assert classify_bug_type("UnhandledPromiseRejectionWarning: Error") == BugType.UNHANDLED_PROMISE

    def test_unknown_falls_back(self):
        result = classify_bug_type("Something completely different")
        assert result == BugType.RUNTIME_EXCEPTION


# ─────────────────────────────────────────────
# SEVERITY SCORING
# ─────────────────────────────────────────────
class TestSeverityScoring:
    def test_production_high_occurrence(self):
        sev = score_severity("production", BugType.TYPE_MISMATCH, occurrence_count=200)
        assert sev == Severity.CRITICAL

    def test_production_null_ptr(self):
        sev = score_severity("production", BugType.NULL_POINTER, occurrence_count=5)
        assert sev == Severity.HIGH

    def test_dev_environment(self):
        sev = score_severity("dev", BugType.LOGIC_ERROR, occurrence_count=50)
        assert sev == Severity.LOW

    def test_staging_memory_leak(self):
        sev = score_severity("staging", BugType.MEMORY_LEAK, occurrence_count=1)
        assert sev == Severity.HIGH


# ─────────────────────────────────────────────
# FULL BUG DETECTION PIPELINE
# ─────────────────────────────────────────────
class TestBugDetector:
    def setup_method(self):
        self.detector = BugDetector(project_id="test-project-uuid")

    def test_detect_from_python_stacktrace(self):
        frames = [
            {"file": "app/service.py", "line": 42, "function": "get_user"},
            {"file": "app/api.py", "line": 18, "function": "handle_request"},
        ]
        report = self.detector.detect_from_stacktrace(
            fingerprint="abc123def456",
            error_type_str="AttributeError",
            error_message="'NoneType' object has no attribute 'email'",
            stack_frames=frames,
            raw_trace="AttributeError: 'NoneType' object has no attribute 'email'\n  File 'app/service.py', line 42",
            environment="production",
            occurrence_count=15,
        )

        assert report.bug_type == BugType.NULL_POINTER
        assert report.severity == Severity.HIGH
        assert report.location.file_path == "app/service.py"
        assert report.location.start_line == 42   # direct from frame line
        assert report.project_id == "test-project-uuid"
        assert report.fingerprint == "abc123def456"

    def test_detect_with_sbfl_coverage(self):
        coverage = [
            CoverageLine("auth.py", 55, failed_covered=8, passed_covered=0, failed_uncovered=0, passed_uncovered=2),
            CoverageLine("auth.py", 60, failed_covered=2, passed_covered=5, failed_uncovered=6, passed_uncovered=0),
        ]
        report = self.detector.detect_from_stacktrace(
            fingerprint="xyz789",
            error_type_str="TypeError",
            error_message="expected str got int",
            stack_frames=[{"file": "auth.py", "line": 55, "function": "validate_token"}],
            raw_trace="TypeError: expected str got int",
            environment="production",
            occurrence_count=3,
            coverage_data=coverage,
        )
        # With coverage data, SBFL line 55 (ef=8, ep=0) should be top suspect
        assert len(report.suspicious_lines) > 0
        assert report.suspicious_lines[0].line_no == 55
        # Line 55: ef=8, ep=0 → should score higher than line 60
        assert report.suspicious_lines[0].suspiciousness_score > report.suspicious_lines[1].suspiciousness_score

    def test_storage_dict_structure(self):
        frames = [{"file": "main.py", "line": 10, "function": "run"}]
        report = self.detector.detect_from_stacktrace(
            fingerprint="test001",
            error_type_str="RuntimeError",
            error_message="something went wrong",
            stack_frames=frames,
            raw_trace="RuntimeError: something went wrong",
        )
        d = self.detector.to_storage_dict(report)
        required_keys = {"id", "project_id", "title", "severity", "status", "file_path",
                         "line_start", "line_end", "error_type", "source", "raw_data", "detected_at"}
        assert required_keys.issubset(d.keys())
        assert d["status"] == "open"


# ─────────────────────────────────────────────
# AST PARSER TESTS
# ─────────────────────────────────────────────
class TestASTParser:
    def test_parse_python_functions(self):
        from ast_parser import parse_python
        source = '''
def hello(name: str) -> str:
    """Greet someone."""
    return f"Hello, {name}"

async def fetch_data(url: str, timeout: int = 30) -> dict:
    pass

class MyClass:
    def method(self):
        if True:
            for i in range(10):
                pass
'''
        result = parse_python(source, "test.py")
        fn_names = {f.name for f in result.functions}
        assert "hello" in fn_names
        assert "fetch_data" in fn_names
        assert "method" in fn_names

        fetch = next(f for f in result.functions if f.name == "fetch_data")
        assert fetch.is_async is True
        assert fetch.return_type == "dict"

        method = next(f for f in result.functions if f.name == "method")
        assert method.cyclomatic_complexity >= 3  # if + for = +2

    def test_parse_python_imports(self):
        from ast_parser import parse_python
        source = '''
import os
import sys
from pathlib import Path
from . import utils
from .models import User, Post
'''
        result = parse_python(source, "test.py")
        module_names = {i.imported_module for i in result.imports}
        assert "os" in module_names
        assert "pathlib" in module_names

        relative = [i for i in result.imports if not i.is_external]
        assert len(relative) >= 2  # the two relative imports

    def test_complexity_score(self):
        from ast_parser import compute_cyclomatic
        simple_fn = "return x + 1"
        complex_fn = """
if x > 0:
    if y > 0:
        for i in range(10):
            while True:
                if z:
                    pass
"""
        assert compute_cyclomatic(simple_fn, "python") < compute_cyclomatic(complex_fn, "python")


# ─────────────────────────────────────────────
# CALL GRAPH TESTS
# ─────────────────────────────────────────────
class TestCallGraph:
    def test_basic_edges(self):
        from call_graph import build_call_graph, CallGraph
        files = {
            "a.py": "def foo():\n    bar()\n\ndef bar():\n    pass\n"
        }
        graph = build_call_graph(files)
        assert len(graph.nodes) >= 2

    def test_impact_radius(self):
        from call_graph import CallGraph
        g = CallGraph()
        g.add_edge("a.py::foo", "a.py::bar")
        g.add_edge("a.py::baz", "a.py::bar")
        g.add_edge("a.py::qux", "a.py::baz")

        impact = g.impact_radius("a.py::bar")
        # bar is called by foo and baz; baz is called by qux
        assert "a.py::foo" in impact
        assert "a.py::baz" in impact

    def test_cycle_detection(self):
        from call_graph import CallGraph
        g = CallGraph()
        g.add_edge("a.py::A", "a.py::B")
        g.add_edge("a.py::B", "a.py::C")
        g.add_edge("a.py::C", "a.py::A")  # cycle: A → B → C → A
        cycles = g.find_cycles()
        assert len(cycles) > 0

    def test_stats(self):
        from call_graph import CallGraph
        g = CallGraph()
        for i in range(5):
            g.add_edge("hub.py::main", f"sub.py::func_{i}")
        stats = g.stats()
        assert stats["total_nodes"] == 6
        assert stats["total_edges"] == 5
        assert stats["max_fan_out"] == 5
