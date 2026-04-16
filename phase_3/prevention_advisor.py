"""
BugSense AI — Prevention Advisor
Phase 3, Week 25-26

Analyzes code quality trends and generates long-term refactoring
and prevention suggestions tailored to each project's patterns.

Capabilities:
1. Refactoring suggestions (Extract Function, Guard Clauses, etc.)
2. Design pattern recommendations per context
3. Testing strategy recommendations
4. Anti-pattern detection
5. Project-specific learning — adapts to team's recurring issues
6. ROI-ranked suggestions (effort vs risk reduction)
"""

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

logger = logging.getLogger("bugsense.prevention_advisor")


# ─────────────────────────────────────────────
# ENUMS & MODELS
# ─────────────────────────────────────────────
class SuggestionType(str, Enum):
    REFACTORING   = "refactoring"
    DESIGN_PATTERN = "design_pattern"
    TESTING       = "testing"
    ARCHITECTURE  = "architecture"
    SECURITY      = "security"
    PERFORMANCE   = "performance"


class EffortLevel(str, Enum):
    LOW    = "low"     # < 1 hour
    MEDIUM = "medium"  # 1-4 hours
    HIGH   = "high"    # > 4 hours / multi-day


class ImpactLevel(str, Enum):
    HIGH   = "high"    # prevents many/severe bugs
    MEDIUM = "medium"  # prevents some bugs
    LOW    = "low"     # nice to have


@dataclass
class PreventionSuggestion:
    """A single prevention or refactoring suggestion."""
    id: str
    project_id: str
    file_path: str
    function_name: Optional[str]
    suggestion_type: SuggestionType
    title: str
    description: str
    rationale: str                   # why this is recommended
    code_before: Optional[str]       # example of current problematic pattern
    code_after: Optional[str]        # example of improved pattern
    effort: EffortLevel
    impact: ImpactLevel
    roi_score: float                 # (impact_value / effort_value) — 0.0-1.0
    related_bug_types: list[str]
    related_patterns: list[str]
    priority: int                    # 1=highest, auto-assigned
    created_at: str

    def to_dict(self) -> dict:
        return {
            "id":              self.id,
            "type":            self.suggestion_type.value,
            "title":           self.title,
            "description":     self.description,
            "rationale":       self.rationale,
            "file_path":       self.file_path,
            "function_name":   self.function_name,
            "effort":          self.effort.value,
            "impact":          self.impact.value,
            "roi_score":       round(self.roi_score, 2),
            "related_bugs":    self.related_bug_types,
            "priority":        self.priority,
        }


@dataclass
class ProjectProfile:
    """
    Learned profile of a project's recurring issues and patterns.
    Built from bug history and developer feedback.
    """
    project_id: str
    top_bug_types: list[str]           # most common bug types
    recurring_files: list[str]         # files with repeated bugs
    team_weak_patterns: list[str]      # anti-patterns team repeatedly introduces
    language: str
    framework_hints: list[str]         # e.g. ["django", "react", "fastapi"]
    avg_test_coverage: float
    avg_complexity: float
    total_bugs_30d: int
    total_fixes_accepted: int
    updated_at: str


# ─────────────────────────────────────────────
# EFFORT / IMPACT SCORING
# ─────────────────────────────────────────────
EFFORT_VALUES = {
    EffortLevel.LOW:    1.0,
    EffortLevel.MEDIUM: 3.0,
    EffortLevel.HIGH:   8.0,
}
IMPACT_VALUES = {
    ImpactLevel.HIGH:   3.0,
    ImpactLevel.MEDIUM: 2.0,
    ImpactLevel.LOW:    1.0,
}

def compute_roi(effort: EffortLevel, impact: ImpactLevel) -> float:
    """ROI = impact_value / effort_value, normalized to 0-1."""
    raw = IMPACT_VALUES[impact] / EFFORT_VALUES[effort]
    return min(1.0, raw / 3.0)   # max ROI = HIGH impact / LOW effort = 3.0/1.0 = 3.0


# ─────────────────────────────────────────────
# REFACTORING RULE LIBRARY
# ─────────────────────────────────────────────
@dataclass
class RefactoringRule:
    """A rule that detects a refactoring opportunity."""
    id: str
    name: str
    trigger_condition: str   # description of what triggers this
    suggestion_type: SuggestionType
    effort: EffortLevel
    impact: ImpactLevel
    related_bug_types: list[str]


REFACTORING_RULES: list[RefactoringRule] = [

    # ── Complexity rules ────────────────────────
    RefactoringRule(
        id="extract_function",
        name="Extract Function",
        trigger_condition="cyclomatic_complexity > 10 or lines_of_code > 50",
        suggestion_type=SuggestionType.REFACTORING,
        effort=EffortLevel.MEDIUM,
        impact=ImpactLevel.HIGH,
        related_bug_types=["LogicError", "OffByOne", "RuntimeException"],
    ),

    RefactoringRule(
        id="guard_clauses",
        name="Introduce Guard Clauses",
        trigger_condition="nesting_depth > 3 and has_null_checks",
        suggestion_type=SuggestionType.REFACTORING,
        effort=EffortLevel.LOW,
        impact=ImpactLevel.HIGH,
        related_bug_types=["NullPointerException", "LogicError"],
    ),

    RefactoringRule(
        id="parameter_object",
        name="Introduce Parameter Object",
        trigger_condition="parameter_count > 5",
        suggestion_type=SuggestionType.REFACTORING,
        effort=EffortLevel.MEDIUM,
        impact=ImpactLevel.MEDIUM,
        related_bug_types=["TypeMismatch", "LogicError"],
    ),

    RefactoringRule(
        id="replace_conditional_polymorphism",
        name="Replace Conditional with Polymorphism",
        trigger_condition="large_if_else_chain and same_variable_checked",
        suggestion_type=SuggestionType.DESIGN_PATTERN,
        effort=EffortLevel.HIGH,
        impact=ImpactLevel.HIGH,
        related_bug_types=["LogicError", "RuntimeException"],
    ),

    RefactoringRule(
        id="decompose_conditional",
        name="Decompose Complex Conditional",
        trigger_condition="cognitive_complexity > 15",
        suggestion_type=SuggestionType.REFACTORING,
        effort=EffortLevel.LOW,
        impact=ImpactLevel.MEDIUM,
        related_bug_types=["LogicError"],
    ),

    # ── Resource management ─────────────────────
    RefactoringRule(
        id="resource_manager",
        name="Use Context Manager / try-with-resources",
        trigger_condition="resource_leak_bug_history",
        suggestion_type=SuggestionType.REFACTORING,
        effort=EffortLevel.LOW,
        impact=ImpactLevel.HIGH,
        related_bug_types=["ResourceLeak", "MemoryLeak"],
    ),

    RefactoringRule(
        id="circuit_breaker",
        name="Implement Circuit Breaker Pattern",
        trigger_condition="external_api_calls without timeout or retry",
        suggestion_type=SuggestionType.DESIGN_PATTERN,
        effort=EffortLevel.MEDIUM,
        impact=ImpactLevel.HIGH,
        related_bug_types=["RuntimeException", "UnhandledPromise"],
    ),

    # ── Design patterns ─────────────────────────
    RefactoringRule(
        id="repository_pattern",
        name="Introduce Repository Pattern",
        trigger_condition="database_logic mixed with business_logic",
        suggestion_type=SuggestionType.DESIGN_PATTERN,
        effort=EffortLevel.HIGH,
        impact=ImpactLevel.HIGH,
        related_bug_types=["LogicError", "RaceCondition"],
    ),

    RefactoringRule(
        id="observer_pattern",
        name="Replace Tight Coupling with Observer Pattern",
        trigger_condition="high_fan_out > 8 and direct_references",
        suggestion_type=SuggestionType.DESIGN_PATTERN,
        effort=EffortLevel.HIGH,
        impact=ImpactLevel.MEDIUM,
        related_bug_types=["RaceCondition", "LogicError"],
    ),

    # ── Testing ─────────────────────────────────
    RefactoringRule(
        id="boundary_tests",
        name="Add Boundary Condition Tests",
        trigger_condition="off_by_one_history or low_branch_coverage",
        suggestion_type=SuggestionType.TESTING,
        effort=EffortLevel.LOW,
        impact=ImpactLevel.HIGH,
        related_bug_types=["OffByOne", "LogicError"],
    ),

    RefactoringRule(
        id="property_testing",
        name="Add Property-Based / Fuzz Tests",
        trigger_condition="input_validation_function with low coverage",
        suggestion_type=SuggestionType.TESTING,
        effort=EffortLevel.MEDIUM,
        impact=ImpactLevel.HIGH,
        related_bug_types=["TypeMismatch", "RuntimeException", "OffByOne"],
    ),

    RefactoringRule(
        id="contract_testing",
        name="Implement Contract Tests for API Boundaries",
        trigger_condition="microservices with shared_schema",
        suggestion_type=SuggestionType.TESTING,
        effort=EffortLevel.MEDIUM,
        impact=ImpactLevel.MEDIUM,
        related_bug_types=["TypeMismatch", "RuntimeException"],
    ),

    RefactoringRule(
        id="fix_flaky_tests",
        name="Stabilize Flaky Tests",
        trigger_condition="flaky_test_count > 2",
        suggestion_type=SuggestionType.TESTING,
        effort=EffortLevel.MEDIUM,
        impact=ImpactLevel.HIGH,
        related_bug_types=["RaceCondition"],
    ),
]

# Lookup by rule ID
RULE_MAP: dict[str, RefactoringRule] = {r.id: r for r in REFACTORING_RULES}


# ─────────────────────────────────────────────
# CODE EXAMPLE GENERATOR
# ─────────────────────────────────────────────
def get_code_examples(rule_id: str, language: str = "python") -> tuple[Optional[str], Optional[str]]:
    """Return (before, after) code examples for a refactoring rule."""

    examples = {
        "extract_function": {
            "python": (
                """def process_order(order):
    # Validate
    if not order.get('items'):
        raise ValueError('No items')
    if order.get('total', 0) <= 0:
        raise ValueError('Invalid total')
    # Calculate tax
    subtotal = sum(i['price'] * i['qty'] for i in order['items'])
    tax = subtotal * 0.1
    if order.get('region') == 'EU':
        tax = subtotal * 0.2
    # Apply discount
    discount = 0
    if order.get('customer_tier') == 'gold':
        discount = subtotal * 0.15
    elif order.get('customer_tier') == 'silver':
        discount = subtotal * 0.05
    return subtotal + tax - discount""",

                """def validate_order(order):
    if not order.get('items'):
        raise ValueError('No items')
    if order.get('total', 0) <= 0:
        raise ValueError('Invalid total')

def calculate_tax(subtotal: float, region: str) -> float:
    return subtotal * (0.2 if region == 'EU' else 0.1)

def calculate_discount(subtotal: float, tier: str) -> float:
    rates = {'gold': 0.15, 'silver': 0.05}
    return subtotal * rates.get(tier, 0)

def process_order(order):
    validate_order(order)
    subtotal = sum(i['price'] * i['qty'] for i in order['items'])
    tax      = calculate_tax(subtotal, order.get('region', ''))
    discount = calculate_discount(subtotal, order.get('customer_tier', ''))
    return subtotal + tax - discount"""
            )
        },
        "guard_clauses": {
            "python": (
                """def get_user_email(user):
    if user is not None:
        if user.profile is not None:
            if user.profile.contact is not None:
                return user.profile.contact.email
    return None""",

                """def get_user_email(user):
    if user is None:
        return None
    if user.profile is None:
        return None
    if user.profile.contact is None:
        return None
    return user.profile.contact.email"""
            )
        },
        "parameter_object": {
            "python": (
                """def create_report(title, author, date, format,
                   max_rows, include_charts, theme, locale):
    ...""",

                """@dataclass
class ReportConfig:
    title: str
    author: str
    date: str
    format: str = 'pdf'
    max_rows: int = 1000
    include_charts: bool = True
    theme: str = 'default'
    locale: str = 'en'

def create_report(config: ReportConfig):
    ..."""
            )
        },
        "resource_manager": {
            "python": (
                """f = open('data.csv', 'r')
data = f.read()
# ... processing ...
f.close()  # might not run if exception occurs""",

                """with open('data.csv', 'r') as f:
    data = f.read()
    # ... processing ...
# file automatically closed even if exception occurs"""
            )
        },
        "boundary_tests": {
            "python": (
                """# Only tests the happy path
def test_get_item():
    items = [1, 2, 3]
    assert get_item(items, 1) == 2""",

                """# Tests all boundary conditions
def test_get_item_valid():
    items = [1, 2, 3]
    assert get_item(items, 0) == 1   # min index
    assert get_item(items, 2) == 3   # max index

def test_get_item_empty():
    with pytest.raises(IndexError):
        get_item([], 0)

def test_get_item_out_of_bounds():
    items = [1, 2, 3]
    with pytest.raises(IndexError):
        get_item(items, 3)   # off by one
    with pytest.raises(IndexError):
        get_item(items, -1)  # negative"""
            )
        },
        "circuit_breaker": {
            "python": (
                """def call_payment_api(order):
    # No timeout, no retry, no circuit breaker
    return requests.post(PAYMENT_URL, json=order).json()""",

                """from tenacity import retry, stop_after_attempt, wait_exponential

class CircuitBreaker:
    def __init__(self, failure_threshold=5, timeout=60):
        self.failures = 0
        self.threshold = failure_threshold
        self.open_until = None

    def call(self, fn, *args, **kwargs):
        if self.open_until and datetime.now() < self.open_until:
            raise RuntimeError("Circuit open — service unavailable")
        try:
            result = fn(*args, **kwargs)
            self.failures = 0
            return result
        except Exception as e:
            self.failures += 1
            if self.failures >= self.threshold:
                self.open_until = datetime.now() + timedelta(seconds=self.timeout)
            raise

payment_breaker = CircuitBreaker()

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
def call_payment_api(order):
    return payment_breaker.call(
        requests.post, PAYMENT_URL, json=order, timeout=5
    ).json()"""
            )
        },
    }

    rule_examples = examples.get(rule_id, {})
    lang_examples = rule_examples.get(language, rule_examples.get("python", (None, None)))
    return lang_examples


# ─────────────────────────────────────────────
# ANTI-PATTERN DETECTOR
# ─────────────────────────────────────────────
@dataclass
class AntiPatternMatch:
    pattern_name: str
    file_path: str
    line_range: tuple[int, int]
    severity: str
    description: str
    suggestion_id: str    # which refactoring rule to apply


ANTI_PATTERNS = {
    "magic_numbers": {
        "description": "Unexplained numeric literals in business logic",
        "severity":    "medium",
        "suggestion":  "decompose_conditional",
    },
    "god_function": {
        "description": "Single function doing too many things (>50 LOC, CC>10)",
        "severity":    "high",
        "suggestion":  "extract_function",
    },
    "deep_nesting": {
        "description": "Code nested more than 4 levels deep",
        "severity":    "high",
        "suggestion":  "guard_clauses",
    },
    "long_parameter_list": {
        "description": "Function accepts more than 5 parameters",
        "severity":    "medium",
        "suggestion":  "parameter_object",
    },
    "primitive_obsession": {
        "description": "Using primitive types instead of small domain objects",
        "severity":    "low",
        "suggestion":  "parameter_object",
    },
    "missing_error_handling": {
        "description": "External calls without try/except or .catch()",
        "severity":    "high",
        "suggestion":  "circuit_breaker",
    },
    "test_without_assertions": {
        "description": "Test function with no assert statements",
        "severity":    "medium",
        "suggestion":  "boundary_tests",
    },
    "duplicate_code": {
        "description": "Similar code blocks repeated in multiple places",
        "severity":    "high",
        "suggestion":  "extract_function",
    },
}


def detect_anti_patterns(
    file_path: str,
    cyclomatic_complexity: int,
    lines_of_code: int,
    nesting_depth: int,
    parameter_count: int,
    has_external_calls: bool = False,
    has_flaky_tests: bool = False,
) -> list[AntiPatternMatch]:
    """Detect anti-patterns from code metrics."""
    matches = []

    if lines_of_code > 50 and cyclomatic_complexity > 10:
        matches.append(AntiPatternMatch(
            pattern_name="god_function",
            file_path=file_path,
            line_range=(1, lines_of_code),
            severity="high",
            description=ANTI_PATTERNS["god_function"]["description"],
            suggestion_id="extract_function",
        ))

    if nesting_depth > 4:
        matches.append(AntiPatternMatch(
            pattern_name="deep_nesting",
            file_path=file_path,
            line_range=(1, lines_of_code),
            severity="high",
            description=ANTI_PATTERNS["deep_nesting"]["description"],
            suggestion_id="guard_clauses",
        ))

    if parameter_count > 5:
        matches.append(AntiPatternMatch(
            pattern_name="long_parameter_list",
            file_path=file_path,
            line_range=(1, 1),
            severity="medium",
            description=ANTI_PATTERNS["long_parameter_list"]["description"],
            suggestion_id="parameter_object",
        ))

    if has_external_calls and cyclomatic_complexity < 3:
        matches.append(AntiPatternMatch(
            pattern_name="missing_error_handling",
            file_path=file_path,
            line_range=(1, lines_of_code),
            severity="high",
            description=ANTI_PATTERNS["missing_error_handling"]["description"],
            suggestion_id="circuit_breaker",
        ))

    return matches


# ─────────────────────────────────────────────
# PREVENTION ADVISOR — MAIN CLASS
# ─────────────────────────────────────────────
class PreventionAdvisor:
    """
    Generates actionable, prioritized prevention suggestions.
    Adapts recommendations to project-specific patterns and team history.
    """

    def __init__(self, project_id: str, language: str = "python"):
        self.project_id = project_id
        self.language   = language
        self._suggestion_history: list[PreventionSuggestion] = []

    def analyze_function(
        self,
        file_path: str,
        function_name: Optional[str],
        cyclomatic_complexity: int,
        cognitive_complexity: int,
        lines_of_code: int,
        nesting_depth: int,
        parameter_count: int,
        test_coverage: float,
        branch_coverage: float,
        flaky_test_count: int,
        bug_history: list[str],      # list of BugType strings for this location
        has_external_calls: bool = False,
    ) -> list[PreventionSuggestion]:
        """
        Analyze a function and generate prioritized prevention suggestions.
        """
        suggestions: list[PreventionSuggestion] = []

        # Detect anti-patterns
        anti_patterns = detect_anti_patterns(
            file_path, cyclomatic_complexity, lines_of_code,
            nesting_depth, parameter_count, has_external_calls, flaky_test_count > 0
        )

        # Map anti-patterns to suggestions
        for ap in anti_patterns:
            rule = RULE_MAP.get(ap.suggestion_id)
            if rule:
                sug = self._build_suggestion(rule, file_path, function_name, bug_history)
                suggestions.append(sug)

        # Coverage-specific suggestions
        if test_coverage < 0.5:
            rule = RULE_MAP["boundary_tests"]
            sug  = self._build_suggestion(rule, file_path, function_name, bug_history)
            sug.description = (
                f"Line coverage is only {test_coverage:.0%}. Add tests for the main execution "
                f"path, error conditions, and boundary values to prevent undetected regressions."
            )
            suggestions.append(sug)

        if flaky_test_count > 0:
            rule = RULE_MAP["fix_flaky_tests"]
            sug  = self._build_suggestion(rule, file_path, function_name, bug_history)
            sug.description = (
                f"{flaky_test_count} flaky test(s) detected in this module. "
                f"Flaky tests typically indicate race conditions, global state leakage, "
                f"or timing dependencies. Investigate and stabilize before adding more tests."
            )
            suggestions.append(sug)

        # Bug-history driven suggestions
        if "RaceCondition" in bug_history or "ResourceLeak" in bug_history:
            rule = RULE_MAP.get("resource_manager")
            if rule:
                suggestions.append(self._build_suggestion(rule, file_path, function_name, bug_history))

        if bug_history.count("NullPointerException") >= 2:
            rule = RULE_MAP["guard_clauses"]
            sug  = self._build_suggestion(rule, file_path, function_name, bug_history)
            sug.rationale = (
                f"This location has had {bug_history.count('NullPointerException')} "
                f"NullPointerException bugs. Guard clauses will systematically eliminate "
                f"this class of error."
            )
            suggestions.append(sug)

        # De-duplicate and rank by ROI
        seen_ids = set()
        unique = []
        for s in suggestions:
            if s.title not in seen_ids:
                seen_ids.add(s.title)
                unique.append(s)

        unique.sort(key=lambda s: s.roi_score, reverse=True)
        for i, s in enumerate(unique):
            s.priority = i + 1

        self._suggestion_history.extend(unique)
        return unique

    def _build_suggestion(
        self,
        rule: RefactoringRule,
        file_path: str,
        function_name: Optional[str],
        bug_history: list[str],
    ) -> PreventionSuggestion:
        """Build a PreventionSuggestion from a RefactoringRule."""
        code_before, code_after = get_code_examples(rule.id, self.language)
        roi = compute_roi(rule.effort, rule.impact)

        related_bugs = [bt for bt in rule.related_bug_types if bt in bug_history]
        rationale = (
            f"This refactoring addresses recurring {', '.join(related_bugs) or 'code quality'} "
            f"issues. "
            f"Effort: {rule.effort.value}. Impact: {rule.impact.value}. "
            f"ROI score: {roi:.0%}."
        )

        return PreventionSuggestion(
            id=str(uuid.uuid4()),
            project_id=self.project_id,
            file_path=file_path,
            function_name=function_name,
            suggestion_type=rule.suggestion_type,
            title=rule.name,
            description=f"Apply '{rule.name}' to improve maintainability and reduce bug risk. "
                        f"Triggered by: {rule.trigger_condition}.",
            rationale=rationale,
            code_before=code_before,
            code_after=code_after,
            effort=rule.effort,
            impact=rule.impact,
            roi_score=roi,
            related_bug_types=rule.related_bug_types,
            related_patterns=[rule.id],
            priority=0,    # assigned after sorting
            created_at=datetime.utcnow().isoformat(),
        )

    def generate_project_report(
        self,
        project_profile: "ProjectProfile",
        all_file_suggestions: list[list[PreventionSuggestion]],
    ) -> dict:
        """
        Aggregate all per-file suggestions into a project-level prevention report.
        Groups by type, ranks by ROI, and highlights recurring patterns.
        """
        flat: list[PreventionSuggestion] = [
            s for file_sug in all_file_suggestions for s in file_sug
        ]

        # Group by suggestion type
        by_type: dict[str, list[PreventionSuggestion]] = {}
        for s in flat:
            t = s.suggestion_type.value
            by_type.setdefault(t, []).append(s)

        # Find recurring suggestions across files
        title_counts: dict[str, int] = {}
        for s in flat:
            title_counts[s.title] = title_counts.get(s.title, 0) + 1
        recurring = sorted(
            [{"title": k, "count": v} for k, v in title_counts.items() if v > 1],
            key=lambda x: x["count"], reverse=True
        )

        # Top ROI suggestions
        top_roi = sorted(flat, key=lambda s: s.roi_score, reverse=True)[:10]

        # Summary metrics
        high_effort_total = sum(1 for s in flat if s.effort == EffortLevel.HIGH)
        low_effort_total  = sum(1 for s in flat if s.effort == EffortLevel.LOW)
        quick_wins        = [s for s in flat if s.effort == EffortLevel.LOW and s.impact == ImpactLevel.HIGH]

        return {
            "project_id":           self.project_id,
            "total_suggestions":    len(flat),
            "by_type":              {k: len(v) for k, v in by_type.items()},
            "recurring_patterns":   recurring[:5],
            "top_roi_suggestions":  [s.to_dict() for s in top_roi],
            "quick_wins":           [s.to_dict() for s in quick_wins],
            "effort_breakdown": {
                "high":   high_effort_total,
                "medium": sum(1 for s in flat if s.effort == EffortLevel.MEDIUM),
                "low":    low_effort_total,
            },
            "top_bug_types_addressed": list(set(
                bt for s in flat for bt in s.related_bug_types
            ))[:10],
            "generated_at": datetime.utcnow().isoformat(),
        }

    def get_llm_suggestions(
        self,
        code_context: str,
        bug_history: list[str],
        project_profile: Optional["ProjectProfile"] = None,
        api_client=None,
    ) -> list[dict]:
        """
        Use LLM to generate custom, context-aware prevention suggestions
        beyond the rule-based system.
        """
        if api_client is None:
            try:
                import anthropic
                api_client = anthropic.Anthropic()
            except ImportError:
                logger.warning("anthropic SDK not available for LLM suggestions")
                return []

        profile_context = ""
        if project_profile:
            profile_context = f"""
Project profile:
- Language: {project_profile.language}
- Top recurring bugs: {', '.join(project_profile.top_bug_types[:3])}
- Team patterns to avoid: {', '.join(project_profile.team_weak_patterns[:3])}
- Average test coverage: {project_profile.avg_test_coverage:.0%}
"""

        prompt = f"""You are BugSense AI's Prevention Advisor. Analyze this code and suggest 
3-5 specific, actionable improvements to prevent future bugs.

{profile_context}

Bug history for this location: {', '.join(bug_history[:5]) or 'None'}

Code:
```
{code_context[:3000]}
```

For each suggestion, respond in JSON array format:
[
  {{
    "title": "Suggestion name",
    "description": "What to do and why",
    "code_example": "Brief before/after if applicable",
    "effort": "low|medium|high",
    "impact": "low|medium|high",
    "prevents_bug_types": ["BugType1", "BugType2"]
  }}
]

Focus on: code structure, error handling, testability, and patterns matching the bug history.
Respond ONLY with the JSON array."""

        try:
            import re
            response = api_client.messages.create(
                model="claude-opus-4-6",
                max_tokens=2048,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
            raw = re.sub(r"\s*```$", "", raw, flags=re.MULTILINE)
            return json.loads(raw)
        except Exception as e:
            logger.error(f"LLM suggestion generation failed: {e}")
            return []


# ─────────────────────────────────────────────
# PROJECT PROFILE BUILDER
# ─────────────────────────────────────────────
def select_templates_for_bug(bug_type: str, language: str = "python") -> list[RefactoringRule]:
    """Return applicable refactoring rules for a given bug type."""
    return [r for r in REFACTORING_RULES if bug_type in r.related_bug_types]


def build_project_profile(
    project_id: str,
    bug_reports: list[dict],
    risk_scores: list[dict],
    fix_feedback: list[dict],
    language: str = "python",
) -> "ProjectProfile":
    """Build a ProjectProfile from historical data."""
    # Count bug types
    bug_type_counts: dict[str, int] = {}
    recurring_files: dict[str, int] = {}
    for report in bug_reports:
        bt = report.get("error_type", "Unknown")
        bug_type_counts[bt] = bug_type_counts.get(bt, 0) + 1
        fp = report.get("file_path", "")
        if fp:
            recurring_files[fp] = recurring_files.get(fp, 0) + 1

    top_bugs = sorted(bug_type_counts, key=lambda k: bug_type_counts[k], reverse=True)[:5]
    top_files = sorted(recurring_files, key=lambda k: recurring_files[k], reverse=True)[:5]

    # Compute averages
    coverages    = [r.get("test_coverage", 0.7) for r in risk_scores if r.get("test_coverage")]
    complexities = [r.get("cyclomatic_complexity", 5) for r in risk_scores if r.get("cyclomatic_complexity")]
    avg_coverage    = sum(coverages) / len(coverages) if coverages else 0.7
    avg_complexity  = sum(complexities) / len(complexities) if complexities else 5.0

    # Determine weak patterns from rejection categories
    rejection_patterns = []
    for fb in fix_feedback:
        reason = fb.get("reason", {})
        if isinstance(reason, str):
            try:
                reason = json.loads(reason)
            except Exception:
                reason = {}
        cat = reason.get("rejection_category")
        if cat and cat not in rejection_patterns:
            rejection_patterns.append(cat)

    accepted = sum(1 for fb in fix_feedback if fb.get("action") == "accepted")

    return ProjectProfile(
        project_id=project_id,
        top_bug_types=top_bugs,
        recurring_files=top_files,
        team_weak_patterns=rejection_patterns[:5],
        language=language,
        framework_hints=[],
        avg_test_coverage=avg_coverage,
        avg_complexity=avg_complexity,
        total_bugs_30d=len(bug_reports),
        total_fixes_accepted=accepted,
        updated_at=datetime.utcnow().isoformat(),
    )
