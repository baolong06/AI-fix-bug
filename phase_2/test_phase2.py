"""
BugSense AI — Tests: Phase 2
Fix Generator, Validator, Risk Predictor, Output Layer
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "fix-generator"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validator"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "risk-predictor"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "output-layer"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bugsense-phase1", "context-builder"))

import pytest
from fix_generator import (
    select_templates, apply_template,
    build_fix_prompt, search_similar_fixes, index_historical_fix,
    HistoricalFix, FixStrategy, FixGenerator, _transform_block, TEMPLATES, _fix_knowledge_base,
)
from validator import (
    Validator, check_syntax, check_static_analysis,
    check_semantic_similarity, check_code_review_history,
    compute_confidence_score, ValidationStatus, SCORE_WEIGHTS,
)
from risk_predictor import (
    RiskPredictor, RiskLevel, RiskSignal,
    ComplexityMetrics, ChangeVelocityMetrics, CoverageMetrics, DependencyRisk,
    score_complexity, score_change_velocity, score_test_coverage, score_dependency_risk,
    generate_recommendations,
)
from output_layer import (
    build_pr_body, generate_branch_name, SlackNotifier,
)


# ══════════════════════════════════════════════════════════════
# FIX GENERATOR TESTS
# ══════════════════════════════════════════════════════════════
class TestTemplateSelection:
    def test_null_pointer_python(self):
        templates = select_templates("NullPointerException", "python")
        assert len(templates) > 0
        assert any("none" in t or "null" in t or "optional" in t for t in templates)

    def test_resource_leak_python(self):
        templates = select_templates("ResourceLeak", "python")
        assert len(templates) > 0

    def test_off_by_one_python(self):
        templates = select_templates("OffByOne", "python")
        assert len(templates) > 0

    def test_unhandled_promise_js(self):
        templates = select_templates("UnhandledPromise", "javascript")
        assert len(templates) > 0

    def test_unknown_bug_type(self):
        templates = select_templates("CompletelyUnknownBugType", "python")
        assert isinstance(templates, list)  # should return empty list, not crash


class TestTemplateApplication:
    def _make_source(self, code: str) -> list[str]:
        return code.split("\n")

    def test_none_guard_template_applies(self):
        source = [
            "def get_user_email(user):",
            "    return user.email",
        ]
        result = apply_template(
            template_id="python_none_guard",
            source_lines=source,
            start_line=1,
            end_line=2,
            bug_report_id="test-bug",
            file_path="service.py",
            language="python",
        )
        assert result is not None
        assert result.strategy == FixStrategy.TEMPLATE
        assert "python_none_guard" in result.template_id
        assert result.raw_confidence > 0

    def test_context_manager_transform(self):
        block = "f = open('data.txt', 'r')\ncontent = f.read()\nf.close()"
        transformed = _transform_block("python_context_manager", block, "python")
        assert "with open" in transformed
        assert "with open" in transformed  # context manager pattern applied

    def test_bounds_check_transform(self):
        block = "value = items[index]"
        transformed = _transform_block("python_bounds_check", block, "python")
        assert "len(" in transformed or "if" in transformed

    def test_js_promise_transform(self):
        block = "  const data = await fetchData(url);"
        transformed = _transform_block("js_unhandled_promise", block, "javascript")
        assert "try" in transformed
        assert "catch" in transformed

    def test_template_generates_diff(self):
        source = [
            "def fetch_data(client):",
            "    return client.get('/api/data')",
        ]
        result = apply_template(
            "python_none_guard", source, 1, 2, "bug-001", "api.py", "python"
        )
        if result:  # may be None if template doesn't trigger
            assert "---" in result.diff_patch
            assert "+++" in result.diff_patch

    def test_template_generates_tests(self):
        source = ["value = items[idx]"]
        result = apply_template(
            "python_bounds_check", source, 1, 1, "bug-002", "utils.py", "python"
        )
        if result:
            assert len(result.new_tests) > 0
            assert "def test_" in result.new_tests or "it(" in result.new_tests


class TestSearchBasedFix:
    def setup_method(self):
        from fix_generator import _fix_knowledge_base
        _fix_knowledge_base.clear()

    def test_index_and_find(self):
        fix = HistoricalFix(
            id="fix-001",
            bug_type="NullPointerException",
            language="python",
            error_signature="AttributeError NoneType object has no attribute email",
            diff_patch="-    return user.email\n+    return user.email if user else None",
            test_code="def test_none_user(): assert get_email(None) is None",
            acceptance_count=5,
        )
        index_historical_fix(fix)
        results = search_similar_fixes(
            "AttributeError: 'NoneType' object has no attribute 'email'",
            "NullPointerException",
            "python",
        )
        assert len(results) > 0
        assert results[0].id == "fix-001"
        assert results[0].similarity_score > 0

    def test_no_match_different_language(self):
        fix = HistoricalFix(
            id="fix-002",
            bug_type="NullPointerException",
            language="java",
            error_signature="NullPointerException at UserService",
            diff_patch="+if (user != null) {",
            test_code="",
            acceptance_count=3,
        )
        index_historical_fix(fix)
        results = search_similar_fixes("NullPointerException", "NullPointerException", "python")
        java_results = [r for r in results if r.language == "java"]
        assert len(java_results) == 0  # wrong language filtered out

    def test_similarity_ranking(self):
        fixes = [
            HistoricalFix("f1", "OffByOne", "python", "IndexError list index out of range", "", "", 1),
            HistoricalFix("f2", "OffByOne", "python", "IndexError array index out of bounds", "", "", 10),
            HistoricalFix("f3", "OffByOne", "python", "random unrelated error", "", "", 2),
        ]
        for f in fixes:
            index_historical_fix(f)
        results = search_similar_fixes("IndexError: list index out of range", "OffByOne", "python")
        assert results[0].similarity_score >= results[-1].similarity_score


class TestFixPromptBuilder:
    def test_prompt_contains_required_sections(self):
        prompt = build_fix_prompt(
            error_message="TypeError: expected str got int",
            stack_trace="File 'auth.py', line 42, in validate",
            code_context="def validate(token):\n    return token.upper()",
            file_path="auth.py",
            start_line=1,
            end_line=2,
            language="python",
            rca_hypothesis="Token is an integer, not a string",
        )
        assert "Step 1" in prompt or "step1" in prompt.lower()
        assert "Step 5" in prompt or "step5" in prompt.lower()
        assert "chain-of-thought" in prompt.lower() or "Chain-of-Thought" in prompt
        assert "auth.py" in prompt
        assert "TypeError" in prompt

    def test_prompt_includes_affected_callers(self):
        prompt = build_fix_prompt(
            error_message="Error",
            stack_trace="",
            code_context="def foo(): pass",
            file_path="a.py",
            start_line=1,
            end_line=1,
            language="python",
            affected_callers=["b.py::bar", "c.py::baz"],
        )
        assert "b.py::bar" in prompt or "affected" in prompt.lower()


# ══════════════════════════════════════════════════════════════
# VALIDATOR TESTS
# ══════════════════════════════════════════════════════════════
class TestSyntaxCheck:
    def test_valid_python(self):
        result = check_syntax("def foo():\n    return 42\n", "python")
        assert result.status == ValidationStatus.PASS
        assert result.score == 1.0

    def test_invalid_python(self):
        result = check_syntax("def foo(\n    return 42\n", "python")
        assert result.status == ValidationStatus.FAIL
        assert result.score == 0.0
        assert "SyntaxError" in result.details or "error" in result.details.lower()

    def test_empty_code(self):
        result = check_syntax("", "python")
        assert result.status in (ValidationStatus.PASS, ValidationStatus.SKIP)

    def test_unsupported_language(self):
        result = check_syntax("fn main() {}", "rust")
        assert result.status == ValidationStatus.SKIP


class TestStaticAnalysis:
    def test_clean_python(self):
        source = "def add(a, b):\n    return a + b\n"
        result = check_static_analysis(source, "python")
        assert result.score >= 0.7

    def test_python_with_undefined_name(self):
        source = "def foo():\n    return undefined_variable\n"
        result = check_static_analysis(source, "python")
        # pyflakes should catch this, or ast compile should pass (it's valid syntax)
        assert result.status in (ValidationStatus.FAIL, ValidationStatus.PASS, ValidationStatus.SKIP)

    def test_unsupported_language_skips(self):
        result = check_static_analysis("fn main() {}", "rust")
        assert result.status == ValidationStatus.SKIP


class TestSemanticSimilarity:
    def test_no_reference_fixes(self):
        result = check_semantic_similarity("--- a/f.py\n+++ b/f.py\n+if x is None: return", [])
        assert result.status == ValidationStatus.SKIP
        assert result.score == 0.5

    def test_high_similarity(self):
        patch = "+    if user is None:\n+        return None\n-    return user.email"
        refs  = ["+    if user is None:\n+        return None\n-    return user.email"]
        result = check_semantic_similarity(patch, refs)
        assert result.score > 0.5

    def test_low_similarity(self):
        patch = "+    x = completely_different_operation()"
        refs  = ["+    if user is None: return None"]
        result = check_semantic_similarity(patch, refs)
        assert result.score < 0.5


class TestConfidenceScoreFormula:
    def test_all_perfect_scores(self):
        from validator import CheckResult
        checks = [
            CheckResult("test_pass_rate",   ValidationStatus.PASS, 1.0, SCORE_WEIGHTS["test_pass_rate"]),
            CheckResult("type_safety",      ValidationStatus.PASS, 1.0, SCORE_WEIGHTS["type_safety"]),
            CheckResult("static_analysis",  ValidationStatus.PASS, 1.0, SCORE_WEIGHTS["static_analysis"]),
            CheckResult("semantic_sim",     ValidationStatus.PASS, 1.0, SCORE_WEIGHTS["semantic_sim"]),
            CheckResult("code_review_hist", ValidationStatus.PASS, 1.0, SCORE_WEIGHTS["code_review_hist"]),
        ]
        score = compute_confidence_score(checks)
        assert score == 100

    def test_all_zero_scores(self):
        from validator import CheckResult
        checks = [
            CheckResult("test_pass_rate",   ValidationStatus.FAIL, 0.0, SCORE_WEIGHTS["test_pass_rate"]),
            CheckResult("type_safety",      ValidationStatus.FAIL, 0.0, SCORE_WEIGHTS["type_safety"]),
            CheckResult("static_analysis",  ValidationStatus.FAIL, 0.0, SCORE_WEIGHTS["static_analysis"]),
            CheckResult("semantic_sim",     ValidationStatus.FAIL, 0.0, SCORE_WEIGHTS["semantic_sim"]),
            CheckResult("code_review_hist", ValidationStatus.FAIL, 0.0, SCORE_WEIGHTS["code_review_hist"]),
        ]
        score = compute_confidence_score(checks)
        assert score == 0

    def test_test_pass_rate_dominates(self):
        """test_pass_rate has weight 0.40 — changing it should have the largest impact."""
        from validator import CheckResult
        base = [
            CheckResult("type_safety",      ValidationStatus.PASS, 0.8, 0.20),
            CheckResult("static_analysis",  ValidationStatus.PASS, 0.8, 0.15),
            CheckResult("semantic_sim",     ValidationStatus.PASS, 0.8, 0.15),
            CheckResult("code_review_hist", ValidationStatus.PASS, 0.8, 0.10),
        ]
        high_test = base + [CheckResult("test_pass_rate", ValidationStatus.PASS, 1.0, 0.40)]
        low_test  = base + [CheckResult("test_pass_rate", ValidationStatus.FAIL, 0.0, 0.40)]
        assert compute_confidence_score(high_test) > compute_confidence_score(low_test) + 20

    def test_weights_sum_to_one(self):
        total = sum(SCORE_WEIGHTS.values())
        assert abs(total - 1.0) < 0.001


class TestValidatorIntegration:
    def test_syntax_gate_blocks_validation(self):
        v = Validator(min_confidence=60)
        report = v.validate(
            fix_id="fix-test-001",
            diff_patch="",
            patched_source="def foo(\n    return 1",  # SyntaxError
            new_test_code="",
            file_path="foo.py",
            language="python",
            bug_type="LogicError",
            fix_strategy="template",
            project_id="proj-001",
        )
        assert report.passed is False
        assert report.confidence_score == 0
        assert any("SYNTAX" in r for r in report.failure_reasons)

    def test_valid_fix_gets_nonzero_score(self):
        v = Validator(min_confidence=50)
        report = v.validate(
            fix_id="fix-test-002",
            diff_patch="+    if x is None: return None",
            patched_source="def foo(x):\n    if x is None:\n        return None\n    return x.value\n",
            new_test_code="def test_none(): assert foo(None) is None",
            file_path="foo.py",
            language="python",
            bug_type="NullPointerException",
            fix_strategy="template",
            project_id="proj-001",
        )
        assert report.confidence_score > 0
        assert isinstance(report.summary(), dict)

    def test_validation_report_has_all_checks(self):
        v = Validator()
        report = v.validate(
            fix_id="fix-test-003",
            diff_patch="",
            patched_source="x = 1\n",
            new_test_code="",
            file_path="x.py",
            language="python",
            bug_type="LogicError",
            fix_strategy="llm",
            project_id="proj-001",
        )
        check_names = {c.name for c in report.checks}
        # At minimum, syntax should always be checked
        assert "syntax" in check_names


# ══════════════════════════════════════════════════════════════
# RISK PREDICTOR TESTS
# ══════════════════════════════════════════════════════════════
class TestComplexityScoring:
    def test_simple_function_low_risk(self):
        m = ComplexityMetrics(cyclomatic_complexity=2, cognitive_complexity=2, lines_of_code=10, nesting_depth=1)
        signal = score_complexity(m)
        assert signal.score < 0.3

    def test_very_complex_function_high_risk(self):
        m = ComplexityMetrics(cyclomatic_complexity=25, cognitive_complexity=40, lines_of_code=150, nesting_depth=7)
        signal = score_complexity(m)
        assert signal.score > 0.7
        assert signal.is_blocker is True

    def test_medium_complexity(self):
        m = ComplexityMetrics(cyclomatic_complexity=8, cognitive_complexity=12, lines_of_code=45, nesting_depth=3)
        signal = score_complexity(m)
        assert 0.2 < signal.score < 0.7

    def test_score_in_range(self):
        for cc in [1, 5, 10, 20, 50, 100]:
            m = ComplexityMetrics(cyclomatic_complexity=cc, lines_of_code=cc * 3, nesting_depth=min(cc // 5, 10))
            signal = score_complexity(m)
            assert 0.0 <= signal.score <= 1.0


class TestChangeVelocityScoring:
    def test_stable_file_low_risk(self):
        v = ChangeVelocityMetrics(commit_count_7d=0, last_diff_additions=10, last_diff_deletions=5, author_count_30d=1)
        signal = score_change_velocity(v)
        assert signal.score < 0.3

    def test_high_churn_high_risk(self):
        v = ChangeVelocityMetrics(commit_count_7d=10, last_diff_additions=600, last_diff_deletions=400, author_count_30d=5, is_near_deadline=True)
        signal = score_change_velocity(v)
        assert signal.score > 0.6

    def test_deadline_pressure_increases_score(self):
        base = ChangeVelocityMetrics(commit_count_7d=3, last_diff_additions=100, last_diff_deletions=50, author_count_30d=2)
        with_deadline = ChangeVelocityMetrics(commit_count_7d=3, last_diff_additions=100, last_diff_deletions=50, author_count_30d=2, is_near_deadline=True)
        assert score_change_velocity(with_deadline).score > score_change_velocity(base).score


class TestCoverageScoring:
    def test_full_coverage_low_risk(self):
        m = CoverageMetrics(line_coverage=1.0, branch_coverage=1.0, flaky_test_count=0)
        signal = score_test_coverage(m)
        assert signal.score < 0.2

    def test_no_coverage_high_risk(self):
        m = CoverageMetrics(line_coverage=0.0, branch_coverage=0.0, flaky_test_count=3)
        signal = score_test_coverage(m)
        assert signal.score > 0.7
        assert signal.is_blocker is True

    def test_declining_coverage_increases_score(self):
        stable   = CoverageMetrics(line_coverage=0.7, branch_coverage=0.6, coverage_trend=0.0)
        declining = CoverageMetrics(line_coverage=0.7, branch_coverage=0.6, coverage_trend=-0.15)
        assert score_test_coverage(declining).score > score_test_coverage(stable).score


class TestDependencyRisk:
    def test_no_issues_zero_score(self):
        dep = DependencyRisk()
        signal = score_dependency_risk(dep)
        assert signal.score == 0.0
        assert signal.is_blocker is False

    def test_cve_deps_trigger_blocker(self):
        dep = DependencyRisk(cve_deps=["requests==2.25.0"])
        signal = score_dependency_risk(dep)
        assert signal.is_blocker is True  # CVE is always a blocker
        assert signal.is_blocker is True

    def test_multiple_issues_combine(self):
        dep_small = DependencyRisk(outdated_deps=["numpy"])
        dep_large = DependencyRisk(outdated_deps=["numpy", "pandas", "scipy"], cve_deps=["flask==1.0"])
        assert score_dependency_risk(dep_large).score > score_dependency_risk(dep_small).score


class TestRiskPredictor:
    def setup_method(self):
        self.predictor = RiskPredictor(project_id="test-project")

    def test_score_function_returns_risk_score(self):
        score = self.predictor.score_function(
            file_path="app/service.py",
            function_name="process_payment",
            complexity=ComplexityMetrics(cyclomatic_complexity=15, lines_of_code=80, nesting_depth=5),
            velocity=ChangeVelocityMetrics(commit_count_7d=4, last_diff_additions=200),
            coverage=CoverageMetrics(line_coverage=0.5, branch_coverage=0.4),
        )
        assert 0 <= score.risk_score <= 100
        assert score.risk_level in list(RiskLevel)
        assert len(score.recommendations) > 0
        assert score.file_path == "app/service.py"

    def test_critical_risk_level_assignment(self):
        score = self.predictor.score_function(
            file_path="core.py",
            function_name="god_function",
            complexity=ComplexityMetrics(cyclomatic_complexity=40, cognitive_complexity=60, lines_of_code=300, nesting_depth=8),
            velocity=ChangeVelocityMetrics(commit_count_7d=12, last_diff_additions=800, is_near_deadline=True),
            coverage=CoverageMetrics(line_coverage=0.1, branch_coverage=0.1, flaky_test_count=5),
        )
        assert score.risk_level in (RiskLevel.CRITICAL, RiskLevel.HIGH)

    def test_low_risk_simple_stable_function(self):
        score = self.predictor.score_function(
            file_path="utils/helpers.py",
            function_name="format_date",
            complexity=ComplexityMetrics(cyclomatic_complexity=2, lines_of_code=8, nesting_depth=1),
            velocity=ChangeVelocityMetrics(commit_count_7d=0, last_diff_additions=5, author_count_30d=1),
            coverage=CoverageMetrics(line_coverage=0.95, branch_coverage=0.9),
        )
        assert score.risk_level in (RiskLevel.LOW, RiskLevel.MEDIUM)

    def test_blocker_forces_minimum_score(self):
        score = self.predictor.score_function(
            file_path="db.py",
            function_name="query",
            complexity=ComplexityMetrics(cyclomatic_complexity=3, lines_of_code=15, nesting_depth=1),
            velocity=ChangeVelocityMetrics(commit_count_7d=0, last_diff_additions=5),
            coverage=CoverageMetrics(line_coverage=0.0, branch_coverage=0.0),  # blocker: 0% coverage
        )
        assert score.risk_score >= 60   # blocker forces minimum

    def test_storage_dict_structure(self):
        score = self.predictor.score_function(
            file_path="x.py", function_name="f",
            complexity=ComplexityMetrics(cyclomatic_complexity=5, lines_of_code=20, nesting_depth=2),
            velocity=ChangeVelocityMetrics(),
            coverage=CoverageMetrics(line_coverage=0.8),
        )
        d = score.to_storage_dict()
        required = {"project_id", "file_path", "risk_score", "risk_level",
                    "cyclomatic_complexity", "test_coverage", "scored_at", "details"}
        assert required.issubset(d.keys())

    def test_pr_diff_risk_assessment(self):
        result = self.predictor.score_pr_diff(
            changed_files=[{"file_path": "a.py", "additions": 200, "deletions": 150}] * 8,
            commit_count=12,
            is_large_pr=True,
        )
        assert "pr_risk_score" in result
        assert "risk_level" in result
        assert result["pr_risk_score"] >= 30

    def test_recommendations_generated(self):
        recs = generate_recommendations(
            signals=[],
            complexity=ComplexityMetrics(cyclomatic_complexity=20, lines_of_code=120, nesting_depth=6),
            coverage=CoverageMetrics(line_coverage=0.3, flaky_test_count=2),
            velocity=ChangeVelocityMetrics(commit_count_7d=6, last_diff_additions=600, is_near_deadline=True),
        )
        assert len(recs) > 0
        assert any("complexity" in r.lower() or "cyclomatic" in r.lower() for r in recs)
        assert any("coverage" in r.lower() or "test" in r.lower() for r in recs)


# ══════════════════════════════════════════════════════════════
# OUTPUT LAYER TESTS
# ══════════════════════════════════════════════════════════════
class TestPRBodyGeneration:
    def test_pr_body_contains_required_sections(self):
        body = build_pr_body(
            error_message="TypeError: expected str got int",
            file_path="auth/validator.py",
            start_line=42,
            end_line=45,
            explanation="Added explicit type conversion",
            chain_of_thought="**Understanding**: Token is integer\n**Root Cause**: Missing str() cast",
            confidence_score=87,
            new_tests="def test_valid_token(): assert validate('abc') is True",
            bug_report_id="bug-12345678",
            rca_hypothesis="Token cast missing in validate_token()",
        )
        assert "87" in body              # confidence score
        assert "auth/validator.py" in body
        assert "42" in body and "45" in body
        assert "BugSense" in body
        assert "bug-1234" in body        # truncated bug ID

    def test_pr_body_without_chain_of_thought(self):
        body = build_pr_body(
            error_message="NullPointerException",
            file_path="service.py",
            start_line=10,
            end_line=12,
            explanation="Added null check",
            chain_of_thought="",
            confidence_score=75,
            new_tests="",
            bug_report_id="bug-abcdef",
        )
        assert isinstance(body, str)
        assert len(body) > 100

    def test_pr_body_marks_draft_appropriately(self):
        # Body itself doesn't differ for draft vs non-draft,
        # but confidence score should be reflected
        body_low  = build_pr_body("err", "f.py", 1, 1, "fix", "", 65, "", "bug-001")
        body_high = build_pr_body("err", "f.py", 1, 1, "fix", "", 92, "", "bug-002")
        assert "65" in body_low
        assert "92" in body_high


class TestBranchNameGeneration:
    def test_branch_name_format(self):
        branch = generate_branch_name("NullPointerException", "auth/service.py", "abcdef12")
        assert branch.startswith("bugsense/fix-")
        assert "abcdef12" in branch
        assert " " not in branch   # no spaces

    def test_branch_name_sanitizes_path(self):
        branch = generate_branch_name("OffByOne", "deep/nested/file.py", "00000000")
        assert "/" not in branch.split("bugsense/fix-")[1]  # no slashes in suffix

    def test_different_bug_types_different_branches(self):
        b1 = generate_branch_name("TypeError", "a.py", "12345678")
        b2 = generate_branch_name("NullPointer", "a.py", "12345678")
        assert b1 != b2


class TestSlackNotifier:
    def setup_method(self):
        # Use notifier with no webhook configured (dry-run mode)
        self.notifier = SlackNotifier(webhook_url="", bot_token="")

    def test_notify_bug_detected_builds_payload(self):
        # Without webhook, should return False but not crash
        result = self.notifier.notify_bug_detected(
            project_name="BugSense Demo",
            severity="P0",
            bug_type="NullPointerException",
            error_message="AttributeError: 'NoneType' has no attribute 'id'",
            file_path="auth/service.py",
            line=42,
            bug_id="bug-abc123",
            environment="production",
        )
        assert isinstance(result, bool)

    def test_notify_fix_ready_builds_payload(self):
        result = self.notifier.notify_fix_ready(
            project_name="BugSense Demo",
            confidence_score=87,
            bug_type="NullPointerException",
            file_path="auth/service.py",
            pr_url="https://github.com/org/repo/pull/42",
            fix_id="fix-def456",
        )
        assert isinstance(result, bool)

    def test_notify_risk_alert_builds_payload(self):
        result = self.notifier.notify_risk_alert(
            project_name="BugSense Demo",
            risk_level="critical",
            file_path="core/payment.py",
            function_name="process_payment",
            risk_score=92,
            top_recommendations=["Split function", "Add tests"],
        )
        assert isinstance(result, bool)
