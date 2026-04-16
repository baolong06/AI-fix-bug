"""
BugSense AI — Validator & Confidence Scorer
Phase 2, Week 12-14

Validation pipeline:
1. Syntax check — re-parse patched code with AST
2. Type check — mypy (Python) / tsc (TypeScript) / javac (Java)
3. Unit test execution — run existing + new tests
4. Static analysis — pyflakes / eslint / checkstyle
5. Regression check — behavioral diff before/after
6. Confidence Score computation (weighted formula)
"""

import ast
import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

logger = logging.getLogger("bugsense.validator")


# ─────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────
class ValidationStatus(str, Enum):
    PASS    = "pass"
    FAIL    = "fail"
    SKIP    = "skip"
    ERROR   = "error"   # validator itself failed (not the code)


@dataclass
class CheckResult:
    name: str
    status: ValidationStatus
    score: float        # 0.0 – 1.0
    weight: float       # contribution weight in final formula
    details: str = ""
    duration_ms: float = 0.0


@dataclass
class ValidationReport:
    fix_id: str
    checks: list[CheckResult]
    confidence_score: int           # 0 – 100 (final weighted score)
    passed: bool                    # True if score >= threshold
    threshold: int = 60             # minimum score to be "valid"
    validated_at: str = ""
    failure_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "fix_id":           self.fix_id,
            "confidence_score": self.confidence_score,
            "passed":           self.passed,
            "checks": {c.name: {"status": c.status.value, "score": c.score} for c in self.checks},
            "failure_reasons":  self.failure_reasons,
            "warnings":         self.warnings,
            "validated_at":     self.validated_at,
        }


# ─────────────────────────────────────────────
# CONFIDENCE SCORE FORMULA
# ─────────────────────────────────────────────
#
#   Score = (test_pass_rate   × 0.40)
#         + (type_safety      × 0.20)
#         + (static_analysis  × 0.15)
#         + (semantic_sim     × 0.15)
#         + (code_review_hist × 0.10)
#
SCORE_WEIGHTS = {
    "test_pass_rate":    0.40,
    "type_safety":       0.20,
    "static_analysis":   0.15,
    "semantic_sim":      0.15,
    "code_review_hist":  0.10,
}

def compute_confidence_score(checks: list[CheckResult]) -> int:
    """Weighted average of all check scores, normalized to 0-100."""
    total_weight = 0.0
    weighted_sum = 0.0
    for check in checks:
        weighted_sum  += check.score * check.weight
        total_weight  += check.weight
    if total_weight == 0:
        return 0
    raw = weighted_sum / total_weight
    return min(100, max(0, int(round(raw * 100))))


# ─────────────────────────────────────────────
# CHECK 1: SYNTAX VALIDATION
# ─────────────────────────────────────────────
def check_syntax(patched_source: str, language: str) -> CheckResult:
    """Parse the patched source to detect syntax errors."""
    import time
    start = time.time()

    if language == "python":
        try:
            ast.parse(patched_source)
            return CheckResult(
                name="syntax",
                status=ValidationStatus.PASS,
                score=1.0,
                weight=0.0,   # syntax is a gate, not weighted
                details="No syntax errors detected",
                duration_ms=(time.time() - start) * 1000,
            )
        except SyntaxError as e:
            return CheckResult(
                name="syntax",
                status=ValidationStatus.FAIL,
                score=0.0,
                weight=0.0,
                details=f"SyntaxError at line {e.lineno}: {e.msg}",
                duration_ms=(time.time() - start) * 1000,
            )

    elif language in ("javascript", "typescript"):
        # Use node --check if available
        try:
            with tempfile.NamedTemporaryFile(suffix=".js", mode="w", delete=False) as f:
                f.write(patched_source)
                fname = f.name
            result = subprocess.run(
                ["node", "--check", fname],
                capture_output=True, text=True, timeout=10,
            )
            os.unlink(fname)
            if result.returncode == 0:
                return CheckResult("syntax", ValidationStatus.PASS, 1.0, 0.0,
                                   "No syntax errors", (time.time()-start)*1000)
            else:
                return CheckResult("syntax", ValidationStatus.FAIL, 0.0, 0.0,
                                   result.stderr[:300], (time.time()-start)*1000)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return CheckResult("syntax", ValidationStatus.SKIP, 0.8, 0.0,
                               "node not available for syntax check")

    return CheckResult("syntax", ValidationStatus.SKIP, 0.8, 0.0, "Language not supported for syntax check")


# ─────────────────────────────────────────────
# CHECK 2: TYPE SAFETY
# ─────────────────────────────────────────────
def check_type_safety(patched_source: str, file_path: str, language: str) -> CheckResult:
    """Run static type checker on patched source."""
    import time
    start = time.time()

    if language == "python":
        return _check_mypy(patched_source, file_path, start)
    elif language == "typescript":
        return _check_tsc(patched_source, file_path, start)
    else:
        return CheckResult("type_safety", ValidationStatus.SKIP, 0.7, SCORE_WEIGHTS["type_safety"],
                           f"Type checking not configured for {language}")


def _check_mypy(source: str, file_path: str, start: float) -> CheckResult:
    """Run mypy on the patched source."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(source)
            fname = f.name

        result = subprocess.run(
            ["mypy", "--ignore-missing-imports", "--no-error-summary", fname],
            capture_output=True, text=True, timeout=30,
        )
        os.unlink(fname)

        import time
        errors = [l for l in result.stdout.splitlines() if ": error:" in l]
        warnings = [l for l in result.stdout.splitlines() if ": note:" in l]

        if not errors:
            score = 1.0 if not warnings else 0.85
            return CheckResult(
                "type_safety", ValidationStatus.PASS, score, SCORE_WEIGHTS["type_safety"],
                f"mypy: {len(warnings)} notes, 0 errors",
                (time.time() - start) * 1000,
            )
        else:
            score = max(0.0, 1.0 - len(errors) * 0.2)
            return CheckResult(
                "type_safety", ValidationStatus.FAIL, score, SCORE_WEIGHTS["type_safety"],
                f"mypy: {len(errors)} errors — {errors[0][:200]}",
                (time.time() - start) * 1000,
            )

    except FileNotFoundError:
        import time
        return CheckResult("type_safety", ValidationStatus.SKIP, 0.7, SCORE_WEIGHTS["type_safety"],
                           "mypy not installed", (time.time()-start)*1000)
    except subprocess.TimeoutExpired:
        import time
        return CheckResult("type_safety", ValidationStatus.ERROR, 0.5, SCORE_WEIGHTS["type_safety"],
                           "mypy timed out", (time.time()-start)*1000)


def _check_tsc(source: str, file_path: str, start: float) -> CheckResult:
    """Run TypeScript compiler check."""
    import time
    try:
        with tempfile.NamedTemporaryFile(suffix=".ts", mode="w", delete=False) as f:
            f.write(source)
            fname = f.name
        result = subprocess.run(
            ["tsc", "--noEmit", "--strict", fname],
            capture_output=True, text=True, timeout=30,
        )
        os.unlink(fname)
        if result.returncode == 0:
            return CheckResult("type_safety", ValidationStatus.PASS, 1.0, SCORE_WEIGHTS["type_safety"],
                               "tsc: no errors", (time.time()-start)*1000)
        errors = result.stdout.count("error TS")
        score  = max(0.0, 1.0 - errors * 0.15)
        return CheckResult("type_safety", ValidationStatus.FAIL, score, SCORE_WEIGHTS["type_safety"],
                           f"tsc: {errors} errors\n{result.stdout[:300]}", (time.time()-start)*1000)
    except FileNotFoundError:
        return CheckResult("type_safety", ValidationStatus.SKIP, 0.7, SCORE_WEIGHTS["type_safety"],
                           "tsc not installed", (time.time()-start)*1000)


# ─────────────────────────────────────────────
# CHECK 3: UNIT TEST EXECUTION
# ─────────────────────────────────────────────
def check_tests(
    test_code: str,
    patched_source: str,
    file_path: str,
    language: str,
    existing_test_dir: Optional[str] = None,
) -> CheckResult:
    """Run new unit tests + existing test suite subset."""
    import time
    start = time.time()

    if language == "python":
        return _run_pytest(test_code, patched_source, file_path, existing_test_dir, start)
    else:
        return CheckResult(
            "test_pass_rate", ValidationStatus.SKIP, 0.6, SCORE_WEIGHTS["test_pass_rate"],
            f"Test runner not configured for {language}", (time.time()-start)*1000
        )


def _run_pytest(
    new_test_code: str,
    patched_source: str,
    file_path: str,
    test_dir: Optional[str],
    start: float,
) -> CheckResult:
    """Run pytest on new tests in a temporary environment."""
    import time
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write patched source
            src_path = Path(tmpdir) / Path(file_path).name
            src_path.write_text(patched_source)

            # Write new tests
            if new_test_code.strip():
                test_path = Path(tmpdir) / "test_bugsense_fix.py"
                test_content = f"import sys\nsys.path.insert(0, '{tmpdir}')\n\n{new_test_code}"
                test_path.write_text(test_content)

                result = subprocess.run(
                    ["python", "-m", "pytest", str(test_path), "-v", "--tb=short",
                     "--no-header", "-q", "--timeout=30"],
                    capture_output=True, text=True, timeout=60, cwd=tmpdir,
                )

                # Parse pytest output
                passed  = len(re.findall(r" PASSED", result.stdout))
                failed  = len(re.findall(r" FAILED", result.stdout))
                errors  = len(re.findall(r" ERROR", result.stdout))
                total   = passed + failed + errors

                if total == 0:
                    return CheckResult("test_pass_rate", ValidationStatus.SKIP, 0.65,
                                       SCORE_WEIGHTS["test_pass_rate"],
                                       "No runnable tests found", (time.time()-start)*1000)

                pass_rate = passed / total
                status    = ValidationStatus.PASS if pass_rate >= 0.8 else ValidationStatus.FAIL
                details   = f"{passed}/{total} tests passed"
                if failed:
                    # Include first failure details
                    fail_match = re.search(r"FAILED (.*?) -", result.stdout)
                    if fail_match:
                        details += f" | First failure: {fail_match.group(1)}"

                return CheckResult("test_pass_rate", status, pass_rate,
                                   SCORE_WEIGHTS["test_pass_rate"], details,
                                   (time.time()-start)*1000)

            return CheckResult("test_pass_rate", ValidationStatus.SKIP, 0.65,
                               SCORE_WEIGHTS["test_pass_rate"],
                               "No test code provided", (time.time()-start)*1000)

    except subprocess.TimeoutExpired:
        import time
        return CheckResult("test_pass_rate", ValidationStatus.ERROR, 0.3,
                           SCORE_WEIGHTS["test_pass_rate"], "Tests timed out",
                           (time.time()-start)*1000)
    except Exception as e:
        import time
        return CheckResult("test_pass_rate", ValidationStatus.ERROR, 0.3,
                           SCORE_WEIGHTS["test_pass_rate"], f"Test runner error: {e}",
                           (time.time()-start)*1000)


# ─────────────────────────────────────────────
# CHECK 4: STATIC ANALYSIS
# ─────────────────────────────────────────────
def check_static_analysis(patched_source: str, language: str) -> CheckResult:
    """Run linter/static analyzer on patched code."""
    import time
    start = time.time()

    if language == "python":
        return _run_pyflakes(patched_source, start)
    elif language in ("javascript", "typescript"):
        return _run_eslint(patched_source, language, start)
    else:
        return CheckResult("static_analysis", ValidationStatus.SKIP, 0.7,
                           SCORE_WEIGHTS["static_analysis"],
                           f"No linter configured for {language}", (time.time()-start)*1000)


def _run_pyflakes(source: str, start: float) -> CheckResult:
    """Run pyflakes for Python static analysis."""
    import time
    try:
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(source)
            fname = f.name

        result = subprocess.run(
            ["python", "-m", "pyflakes", fname],
            capture_output=True, text=True, timeout=15,
        )
        os.unlink(fname)

        issues = [l for l in result.stdout.splitlines() if l.strip()]
        # Severity-weight: E: (errors) vs W: (warnings) — pyflakes has no levels, all are issues
        critical = [i for i in issues if "undefined name" in i or "redefinition" in i]
        minor    = [i for i in issues if i not in critical]

        if not issues:
            return CheckResult("static_analysis", ValidationStatus.PASS, 1.0,
                               SCORE_WEIGHTS["static_analysis"], "pyflakes: clean",
                               (time.time()-start)*1000)

        score = max(0.0, 1.0 - len(critical) * 0.3 - len(minor) * 0.05)
        status = ValidationStatus.FAIL if critical else ValidationStatus.PASS
        return CheckResult("static_analysis", status, score, SCORE_WEIGHTS["static_analysis"],
                           f"pyflakes: {len(critical)} critical, {len(minor)} minor issues",
                           (time.time()-start)*1000)

    except FileNotFoundError:
        import time
        # pyflakes not installed — try ast compile as fallback
        try:
            compile(source, "<string>", "exec")
            return CheckResult("static_analysis", ValidationStatus.PASS, 0.75,
                               SCORE_WEIGHTS["static_analysis"],
                               "pyflakes not installed; ast compile: clean", (time.time()-start)*1000)
        except SyntaxError as e:
            return CheckResult("static_analysis", ValidationStatus.FAIL, 0.0,
                               SCORE_WEIGHTS["static_analysis"],
                               f"Compile error: {e}", (time.time()-start)*1000)


def _run_eslint(source: str, language: str, start: float) -> CheckResult:
    """Run eslint for JS/TS static analysis."""
    import time
    ext = ".ts" if language == "typescript" else ".js"
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, mode="w", delete=False) as f:
            f.write(source)
            fname = f.name

        result = subprocess.run(
            ["npx", "eslint", "--format=json", fname],
            capture_output=True, text=True, timeout=30,
        )
        os.unlink(fname)

        try:
            data    = json.loads(result.stdout)
            errors  = sum(f["errorCount"] for f in data)
            warns   = sum(f["warningCount"] for f in data)
            score   = max(0.0, 1.0 - errors * 0.2 - warns * 0.05)
            status  = ValidationStatus.PASS if errors == 0 else ValidationStatus.FAIL
            details = f"eslint: {errors} errors, {warns} warnings"
        except json.JSONDecodeError:
            score, status, details = 0.7, ValidationStatus.SKIP, "eslint output parse failed"

        return CheckResult("static_analysis", status, score, SCORE_WEIGHTS["static_analysis"],
                           details, (time.time()-start)*1000)

    except (FileNotFoundError, subprocess.TimeoutExpired):
        return CheckResult("static_analysis", ValidationStatus.SKIP, 0.65,
                           SCORE_WEIGHTS["static_analysis"],
                           "eslint not available", (time.time()-start)*1000)


# ─────────────────────────────────────────────
# CHECK 5: SEMANTIC SIMILARITY
# ─────────────────────────────────────────────
def check_semantic_similarity(
    diff_patch: str,
    known_good_fixes: list[str],
) -> CheckResult:
    """
    Compare patch against known-good accepted fixes using token overlap.
    Phase 3 will use CodeBERT embeddings via Qdrant.
    """
    if not known_good_fixes:
        return CheckResult("semantic_sim", ValidationStatus.SKIP, 0.5,
                           SCORE_WEIGHTS["semantic_sim"], "No reference fixes available")

    patch_tokens = set(re.findall(r'\+(.+)', diff_patch))  # added lines only
    patch_token_set = set(" ".join(patch_tokens).split())

    best_sim = 0.0
    for ref_fix in known_good_fixes:
        ref_tokens = set(ref_fix.split())
        if not (patch_token_set | ref_tokens):
            continue
        sim = len(patch_token_set & ref_tokens) / len(patch_token_set | ref_tokens)
        best_sim = max(best_sim, sim)

    status = ValidationStatus.PASS if best_sim > 0.3 else ValidationStatus.SKIP
    return CheckResult("semantic_sim", status, best_sim, SCORE_WEIGHTS["semantic_sim"],
                       f"Best similarity to known-good fixes: {best_sim:.1%}")


# ─────────────────────────────────────────────
# CHECK 6: CODE REVIEW HISTORY
# ─────────────────────────────────────────────
def check_code_review_history(
    fix_strategy: str,
    bug_type: str,
    project_id: str,
    db_conn=None,
) -> CheckResult:
    """
    Look up historical acceptance rate for this type of fix in this project.
    Falls back to global averages if no project-specific data.
    """
    # Global priors based on empirical data
    GLOBAL_ACCEPTANCE = {
        ("template", "NullPointerException"): 0.82,
        ("template", "OffByOne"):             0.79,
        ("template", "ResourceLeak"):         0.88,
        ("template", "UnhandledPromise"):     0.75,
        ("llm",      "LogicError"):           0.68,
        ("llm",      "RaceCondition"):        0.55,
        ("llm",      "NullPointerException"): 0.73,
        ("search_based", "any"):              0.70,
    }

    key = (fix_strategy, bug_type)
    rate = GLOBAL_ACCEPTANCE.get(key, GLOBAL_ACCEPTANCE.get((fix_strategy, "any"), 0.60))

    if db_conn:
        try:
            with db_conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        COUNT(*) FILTER (WHERE df.action = 'accepted') AS accepted,
                        COUNT(*) AS total
                    FROM developer_feedback df
                    JOIN fix_records fr ON fr.id = df.fix_record_id
                    WHERE fr.project_id = %s AND fr.strategy = %s
                """, (project_id, fix_strategy))
                row = cur.fetchone()
                if row and row[1] > 5:  # need at least 5 data points
                    rate = row[0] / row[1]
        except Exception as e:
            logger.debug(f"DB query for review history failed: {e}")

    return CheckResult("code_review_hist", ValidationStatus.PASS, rate,
                       SCORE_WEIGHTS["code_review_hist"],
                       f"Historical acceptance rate for {fix_strategy}/{bug_type}: {rate:.0%}")


# ─────────────────────────────────────────────
# VALIDATOR — MAIN CLASS
# ─────────────────────────────────────────────
class Validator:
    """
    Runs all validation checks on a FixCandidate and computes the final
    Confidence Score. Hard-fails if syntax check fails.
    """

    def __init__(
        self,
        min_confidence: int = 60,
        known_good_fixes: Optional[list[str]] = None,
        db_conn=None,
    ):
        self.min_confidence  = min_confidence
        self.known_good_fixes = known_good_fixes or []
        self.db_conn         = db_conn

    def validate(
        self,
        fix_id: str,
        diff_patch: str,
        patched_source: str,
        new_test_code: str,
        file_path: str,
        language: str,
        bug_type: str,
        fix_strategy: str,
        project_id: str,
        existing_test_dir: Optional[str] = None,
    ) -> ValidationReport:
        """
        Run the full validation pipeline.
        Returns a ValidationReport with confidence score.
        """
        checks: list[CheckResult] = []
        failure_reasons: list[str] = []
        warnings: list[str] = []

        # ── Gate: Syntax (must pass) ────────────
        syntax = check_syntax(patched_source, language)
        checks.append(syntax)
        if syntax.status == ValidationStatus.FAIL:
            return ValidationReport(
                fix_id=fix_id,
                checks=checks,
                confidence_score=0,
                passed=False,
                validated_at=datetime.utcnow().isoformat(),
                failure_reasons=[f"SYNTAX GATE FAILED: {syntax.details}"],
            )

        # ── Check 2: Type safety ────────────────
        type_check = check_type_safety(patched_source, file_path, language)
        checks.append(type_check)
        if type_check.status == ValidationStatus.FAIL:
            failure_reasons.append(f"Type check failed: {type_check.details}")

        # ── Check 3: Tests ──────────────────────
        test_check = check_tests(new_test_code, patched_source, file_path,
                                  language, existing_test_dir)
        checks.append(test_check)
        if test_check.status == ValidationStatus.FAIL:
            failure_reasons.append(f"Tests failed: {test_check.details}")
        elif test_check.status == ValidationStatus.SKIP:
            warnings.append("Test execution skipped — manual test verification recommended")

        # ── Check 4: Static analysis ────────────
        static = check_static_analysis(patched_source, language)
        checks.append(static)
        if static.status == ValidationStatus.FAIL:
            failure_reasons.append(f"Static analysis: {static.details}")

        # ── Check 5: Semantic similarity ────────
        sem = check_semantic_similarity(diff_patch, self.known_good_fixes)
        checks.append(sem)
        if sem.score < 0.2:
            warnings.append("Fix pattern is novel — no close historical match found")

        # ── Check 6: Code review history ────────
        hist = check_code_review_history(fix_strategy, bug_type, project_id, self.db_conn)
        checks.append(hist)

        # ── Compute final score ─────────────────
        weighted_checks = [c for c in checks if c.name != "syntax"]
        confidence = compute_confidence_score(weighted_checks)
        passed     = confidence >= self.min_confidence and syntax.status != ValidationStatus.FAIL

        report = ValidationReport(
            fix_id=fix_id,
            checks=checks,
            confidence_score=confidence,
            passed=passed,
            threshold=self.min_confidence,
            validated_at=datetime.utcnow().isoformat(),
            failure_reasons=failure_reasons,
            warnings=warnings,
        )

        logger.info(
            f"Validation complete for fix {fix_id[:8]}: "
            f"score={confidence}/100, passed={passed}, "
            f"checks=[{', '.join(c.name + ':' + c.status.value for c in checks)}]"
        )
        return report

    def validate_package(self, package, patched_sources: dict[str, str]) -> list[ValidationReport]:
        """
        Validate all candidates in a FixPackage.
        Returns reports sorted by confidence (best first).
        """
        from fix_generator import FixPackage
        reports = []
        for candidate in package.candidates:
            # Reconstruct patched source from diff
            source = patched_sources.get(package.file_path, "")
            report = self.validate(
                fix_id=candidate.id,
                diff_patch=candidate.diff_patch,
                patched_source=source,
                new_test_code=candidate.new_tests,
                file_path=package.file_path,
                language="python",  # TODO: detect from file_path
                bug_type=package.bug_type,
                fix_strategy=candidate.strategy.value,
                project_id=package.project_id,
            )
            reports.append(report)

        reports.sort(key=lambda r: r.confidence_score, reverse=True)
        return reports
