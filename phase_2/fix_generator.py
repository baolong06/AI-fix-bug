"""
BugSense AI — Fix Generator
Phase 2, Week 9-11

Capabilities:
1. Template-based fixes for common bug patterns (null checks, off-by-one, resource leaks)
2. LLM-based fixes via Claude/GPT-4o with chain-of-thought reasoning
3. Search-based fixes from historical knowledge base
4. Fix Package assembly with diff, explanation, tests, and confidence pre-score
"""

import hashlib
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

logger = logging.getLogger("bugsense.fix_generator")

# ─────────────────────────────────────────────
# ENUMS & MODELS
# ─────────────────────────────────────────────
class FixStrategy(str, Enum):
    TEMPLATE   = "template"
    LLM        = "llm"
    SEARCH     = "search_based"
    HYBRID     = "hybrid"      # template + llm refinement

class FixStatus(str, Enum):
    PENDING    = "pending"
    VALIDATED  = "validated"
    APPLIED    = "applied"
    REJECTED   = "rejected"
    SUPERSEDED = "superseded"

@dataclass
class FixCandidate:
    """A single fix candidate before validation."""
    id: str
    strategy: FixStrategy
    diff_patch: str          # unified diff
    explanation: str
    new_tests: str           # test code
    regression_tests: str
    raw_confidence: float    # 0.0-1.0 pre-validation estimate
    template_id: Optional[str] = None
    llm_chain_of_thought: Optional[str] = None

@dataclass
class FixPackage:
    """Complete fix package ready for Validator."""
    id: str
    bug_report_id: str
    project_id: str
    candidates: list[FixCandidate]
    primary_candidate: FixCandidate
    alternatives: list[FixCandidate]
    bug_type: str
    file_path: str
    start_line: int
    end_line: int
    context_window: str      # code context sent to LLM
    created_at: str
    strategy_used: FixStrategy

# ─────────────────────────────────────────────
# TEMPLATE-BASED FIX ENGINE
# ─────────────────────────────────────────────

# Each template: match pattern → fix transformer
TEMPLATES: dict[str, dict] = {

    # ── Null / None checks ──────────────────
    "python_none_guard": {
        "applies_to": ["NullPointerException", "AttributeError"],
        "language":   "python",
        "description": "Add early-return None guard before attribute access",
        "pattern":    r'(\w+)\.(\w+)',   # obj.attr
        "confidence": 0.75,
    },

    "python_optional_chain": {
        "applies_to": ["AttributeError"],
        "language":   "python",
        "description": "Use getattr with default instead of direct attribute access",
        "confidence": 0.70,
    },

    # ── Resource leaks ──────────────────────
    "python_context_manager": {
        "applies_to": ["ResourceLeak"],
        "language":   "python",
        "description": "Wrap resource in 'with' statement (context manager)",
        "confidence": 0.85,
    },

    "python_try_finally": {
        "applies_to": ["ResourceLeak"],
        "language":   "python",
        "description": "Add try/finally to ensure resource cleanup",
        "confidence": 0.80,
    },

    # ── Off-by-one ──────────────────────────
    "python_bounds_check": {
        "applies_to": ["OffByOne", "IndexError"],
        "language":   "python",
        "description": "Add bounds check before list/array access",
        "confidence": 0.78,
    },

    "python_range_clamp": {
        "applies_to": ["OffByOne"],
        "language":   "python",
        "description": "Use min/max to clamp index within valid range",
        "confidence": 0.72,
    },

    # ── Async / Promises ────────────────────
    "js_unhandled_promise": {
        "applies_to": ["UnhandledPromise"],
        "language":   "javascript",
        "description": "Add .catch() handler or try/catch around await",
        "confidence": 0.82,
    },

    "js_async_await_wrap": {
        "applies_to": ["UnhandledPromise"],
        "language":   "javascript",
        "description": "Convert .then() chain to async/await with error handling",
        "confidence": 0.78,
    },

    # ── Type mismatches ─────────────────────
    "python_type_coerce": {
        "applies_to": ["TypeMismatch"],
        "language":   "python",
        "description": "Add explicit type conversion (int(), str(), float())",
        "confidence": 0.73,
    },

    # ── Java null pointer ───────────────────
    "java_null_check": {
        "applies_to": ["NullPointerException"],
        "language":   "java",
        "description": "Add Objects.requireNonNull() or null check before usage",
        "confidence": 0.80,
    },

    "java_optional_wrap": {
        "applies_to": ["NullPointerException"],
        "language":   "java",
        "description": "Wrap nullable value with Optional<T>",
        "confidence": 0.75,
    },
}


def select_templates(bug_type: str, language: str) -> list[str]:
    """Return template IDs applicable for the given bug type and language."""
    applicable = []
    for tid, tmpl in TEMPLATES.items():
        if bug_type in tmpl.get("applies_to", []):
            if language == "unknown" or tmpl.get("language", language) == language:
                applicable.append(tid)
    return applicable


def apply_template(
    template_id: str,
    source_lines: list[str],
    start_line: int,
    end_line: int,
    bug_report_id: str,
    file_path: str,
    language: str,
) -> Optional[FixCandidate]:
    """
    Apply a template fix to the given source region.
    Returns a FixCandidate with the generated diff.
    """
    tmpl = TEMPLATES.get(template_id)
    if not tmpl:
        return None

    original_block = "\n".join(source_lines[start_line - 1 : end_line])
    fixed_block    = _transform_block(template_id, original_block, language)

    if fixed_block == original_block:
        return None   # template didn't change anything

    diff = _make_unified_diff(
        original=source_lines,
        fixed_block_lines=fixed_block.split("\n"),
        start_line=start_line,
        end_line=end_line,
        file_path=file_path,
    )

    test_code = _generate_template_tests(template_id, file_path, start_line, language)

    return FixCandidate(
        id=str(uuid.uuid4()),
        strategy=FixStrategy.TEMPLATE,
        diff_patch=diff,
        explanation=f"[Template: {template_id}] {tmpl['description']}",
        new_tests=test_code,
        regression_tests="# Run existing test suite to verify no regressions",
        raw_confidence=tmpl["confidence"],
        template_id=template_id,
    )


def _transform_block(template_id: str, block: str, language: str) -> str:
    """Apply the transformation for a given template to a code block."""

    if template_id == "python_none_guard":
        lines = block.split("\n")
        new_lines = []
        for line in lines:
            stripped = line.lstrip()
            indent   = line[: len(line) - len(stripped)]
            # Detect potential None access patterns
            if re.search(r'(\w+)\.(\w+)\s*\(', stripped) or re.search(r'(\w+)\.(\w+)', stripped):
                match = re.search(r'(\w+)\.\w+', stripped)
                if match:
                    obj = match.group(1)
                    if obj not in ("self", "cls", "super", "os", "sys", "re", "json", "math"):
                        new_lines.append(f"{indent}if {obj} is None:")
                        new_lines.append(f"{indent}    return None")
            new_lines.append(line)
        return "\n".join(new_lines)

    elif template_id == "python_context_manager":
        # Detect file/connection open patterns and wrap with 'with'
        lines = block.split("\n")
        new_lines = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.lstrip()
            indent   = line[: len(line) - len(stripped)]
            open_match = re.search(r'(\w+)\s*=\s*open\s*\(', stripped)
            if open_match:
                var_name = open_match.group(1)
                args_match = re.search(r'open\s*(\([^)]+\))', stripped)
                args = args_match.group(1) if args_match else '(...)'
                new_lines.append(f"{indent}with open{args} as {var_name}:")
                # Indent following lines that use this var
                i += 1
                while i < len(lines) and (lines[i].startswith(indent + "    ") or not lines[i].strip()):
                    new_lines.append("    " + lines[i])
                    i += 1
                continue
            new_lines.append(line)
            i += 1
        return "\n".join(new_lines)

    elif template_id == "python_bounds_check":
        lines = block.split("\n")
        new_lines = []
        for line in lines:
            stripped = line.lstrip()
            indent   = line[: len(line) - len(stripped)]
            idx_match = re.search(r'(\w+)\[(\w+)\]', stripped)
            if idx_match:
                collection, index = idx_match.group(1), idx_match.group(2)
                if re.match(r'^[a-z_]\w*$', index) and index not in ("i", "j", "k", "n"):
                    new_lines.append(f"{indent}if not (0 <= {index} < len({collection})):")
                    new_lines.append(f"{indent}    raise IndexError(f'Index out of range for {collection}')")
            new_lines.append(line)
        return "\n".join(new_lines)

    elif template_id == "js_unhandled_promise":
        # Wrap in try/catch for async/await
        if "await " in block:
            lines = block.split("\n")
            first = lines[0]
            indent = first[: len(first) - len(first.lstrip())]
            wrapped  = [f"{indent}try {{"]
            for line in lines:
                wrapped.append("  " + line)
            wrapped += [
                f"{indent}}} catch (error) {{",
                f"{indent}  logger.error('Unhandled error:', error);",
                f"{indent}  throw error;",
                f"{indent}}}",
            ]
            return "\n".join(wrapped)
        elif ".then(" in block:
            return block.rstrip() + "\n  .catch(error => { console.error('Unhandled:', error); throw error; })"

    elif template_id == "python_type_coerce":
        # Find int/str comparisons and add explicit cast
        block = re.sub(r'(\w+)\s*==\s*"(\d+)"', r'str(\1) == "\2"', block)
        block = re.sub(r'"(\d+)"\s*==\s*(\w+)', r'"\1" == str(\2)', block)

    elif template_id == "java_null_check":
        lines = block.split("\n")
        new_lines = []
        for line in lines:
            stripped = line.lstrip()
            indent   = line[: len(line) - len(stripped)]
            dot_match = re.search(r'(\w+)\.(\w+)\(', stripped)
            if dot_match:
                obj = dot_match.group(1)
                if obj not in ("this", "super", "System", "Math", "Objects", "String"):
                    new_lines.append(f"{indent}Objects.requireNonNull({obj}, \"{obj} must not be null\");")
            new_lines.append(line)
        return "\n".join(new_lines)

    return block  # fallback: no change


def _make_unified_diff(
    original: list[str],
    fixed_block_lines: list[str],
    start_line: int,
    end_line: int,
    file_path: str,
) -> str:
    """Generate a simplified unified diff patch."""
    lines = []
    lines.append(f"--- a/{file_path}")
    lines.append(f"+++ b/{file_path}")

    # Context: 3 lines before
    context_start = max(0, start_line - 4)
    context_before = original[context_start : start_line - 1]
    old_block = original[start_line - 1 : end_line]

    hunk_old_start = context_start + 1
    hunk_old_count = len(context_before) + len(old_block) + 3
    hunk_new_count = len(context_before) + len(fixed_block_lines) + 3

    lines.append(f"@@ -{hunk_old_start},{hunk_old_count} +{hunk_old_start},{hunk_new_count} @@")

    for l in context_before:
        lines.append(f" {l}")
    for l in old_block:
        lines.append(f"-{l}")
    for l in fixed_block_lines:
        lines.append(f"+{l}")

    # Context: 3 lines after
    for l in original[end_line : end_line + 3]:
        lines.append(f" {l}")

    return "\n".join(lines)


def _generate_template_tests(template_id: str, file_path: str, line: int, language: str) -> str:
    """Generate minimal test stubs for the template fix."""
    module = file_path.replace("/", ".").rstrip(".py")

    templates_to_tests = {
        "python_none_guard": f"""# Auto-generated test for None guard fix at {file_path}:{line}
def test_none_guard_returns_none():
    \"\"\"Ensure function handles None input gracefully.\"\"\"
    result = function_under_test(None)
    assert result is None

def test_none_guard_valid_input():
    \"\"\"Ensure function works correctly with valid input.\"\"\"
    result = function_under_test(valid_fixture())
    assert result is not None
""",
        "python_context_manager": f"""# Auto-generated test for context manager fix at {file_path}:{line}
import os
def test_file_resource_closed_on_success(tmp_path):
    test_file = tmp_path / "test.txt"
    test_file.write_text("data")
    # After fix, file handle should be closed automatically
    process_file(str(test_file))
    # If we get here without ResourceWarning, the fix works

def test_file_resource_closed_on_exception(tmp_path):
    import pytest
    with pytest.raises(Exception):
        process_file("/nonexistent/path")
    # Resource should still be cleaned up
""",
        "python_bounds_check": f"""# Auto-generated test for bounds check fix at {file_path}:{line}
import pytest
def test_bounds_check_valid_index():
    result = access_element(collection=[1, 2, 3], index=1)
    assert result == 2

def test_bounds_check_out_of_bounds():
    with pytest.raises(IndexError):
        access_element(collection=[1, 2, 3], index=10)

def test_bounds_check_negative_index():
    with pytest.raises(IndexError):
        access_element(collection=[1, 2, 3], index=-1)
""",
        "js_unhandled_promise": f"""// Auto-generated test for Promise error handling fix at {file_path}:{line}
describe('Error handling', () => {{
  it('should handle async errors without crashing', async () => {{
    await expect(asyncFunction()).resolves.not.toThrow();
  }});

  it('should propagate errors correctly', async () => {{
    mockDependency.mockRejectedValue(new Error('Network error'));
    await expect(asyncFunction()).rejects.toThrow('Network error');
  }});
}});
""",
    }
    return templates_to_tests.get(template_id, f"# TODO: Add tests for fix at {file_path}:{line}\n")


# ─────────────────────────────────────────────
# LLM-BASED FIX ENGINE
# ─────────────────────────────────────────────

def build_fix_prompt(
    error_message: str,
    stack_trace: str,
    code_context: str,
    file_path: str,
    start_line: int,
    end_line: int,
    language: str,
    rca_hypothesis: str = "",
    affected_callers: list[str] = None,
) -> str:
    """Build the chain-of-thought prompt for LLM-based fix generation."""
    callers_section = ""
    if affected_callers:
        callers_section = f"""
## Affected Call Sites (must not break)
{chr(10).join(f'- {c}' for c in affected_callers[:5])}
"""

    return f"""You are an expert software engineer performing surgical bug fixes.

## Bug Information
- **File**: `{file_path}` (lines {start_line}–{end_line})
- **Language**: {language}
- **Error**: {error_message}
- **Root Cause Hypothesis**: {rca_hypothesis or "See stack trace below"}

## Stack Trace
```
{stack_trace[:2000]}
```

## Code to Fix
```{language}
{code_context}
```
{callers_section}

## Instructions (Chain-of-Thought — REQUIRED)

### Step 1: Understand
Explain in 2-3 sentences what is ACTUALLY happening and why the error occurs.

### Step 2: Identify root cause
Pinpoint the EXACT line(s) causing the bug. Be specific.

### Step 3: Consider approaches
List 2-3 possible ways to fix it. Briefly note trade-offs of each.

### Step 4: Choose best fix
State which approach you chose and WHY (correctness, safety, minimal diff).

### Step 5: Generate the fix
Provide the corrected code block (NOT a diff — just the fixed version of the code shown above).

### Step 6: Write tests
Write 2-3 targeted unit tests that:
a) Reproduce the bug (would have caught it before)
b) Verify the fix works
c) Check edge cases

### Step 7: Self-review
Check: Does the fix (a) solve the root cause, (b) avoid breaking callers, (c) introduce no new issues?

## Output Format (JSON)
```json
{{
  "step1_understanding": "...",
  "step2_root_cause": "exact line X: ...",
  "step3_approaches": ["approach 1", "approach 2"],
  "step4_choice": "...",
  "step5_fixed_code": "...full fixed code block...",
  "step6_tests": "...test code...",
  "step7_review": "...",
  "confidence": 0.85
}}
```
"""


async def generate_llm_fix(
    prompt: str,
    model: str = "claude-opus-4-6",
    api_client=None,
) -> Optional[dict]:
    """
    Call LLM API with chain-of-thought fix generation prompt.
    Returns parsed JSON response or None on failure.
    """
    if api_client is None:
        # Lazy import — allows module to be imported without API client
        try:
            import anthropic
            api_client = anthropic.Anthropic()
        except ImportError:
            logger.warning("anthropic SDK not installed; skipping LLM fix")
            return None

    try:
        response = api_client.messages.create(
            model=model,
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
            system=(
                "You are BugSense AI — a senior software engineer who writes minimal, "
                "correct bug fixes. Always respond in valid JSON as specified. "
                "Never hallucinate APIs or functions that don't exist in the provided code."
            ),
        )
        raw = response.content[0].text
        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.MULTILINE)
        raw = re.sub(r"\s*```$", "", raw.strip(), flags=re.MULTILINE)

        import json
        return json.loads(raw)

    except Exception as e:
        logger.error(f"LLM fix generation failed: {e}")
        return None


def llm_response_to_candidate(
    llm_response: dict,
    original_lines: list[str],
    start_line: int,
    end_line: int,
    file_path: str,
) -> FixCandidate:
    """Convert LLM JSON response into a FixCandidate."""
    fixed_code = llm_response.get("step5_fixed_code", "")
    fixed_lines = fixed_code.split("\n")

    diff = _make_unified_diff(
        original=original_lines,
        fixed_block_lines=fixed_lines,
        start_line=start_line,
        end_line=end_line,
        file_path=file_path,
    )

    chain_of_thought = "\n\n".join([
        f"**Understanding**: {llm_response.get('step1_understanding', '')}",
        f"**Root Cause**: {llm_response.get('step2_root_cause', '')}",
        f"**Approaches Considered**: {', '.join(llm_response.get('step3_approaches', []))}",
        f"**Chosen Approach**: {llm_response.get('step4_choice', '')}",
        f"**Self-Review**: {llm_response.get('step7_review', '')}",
    ])

    return FixCandidate(
        id=str(uuid.uuid4()),
        strategy=FixStrategy.LLM,
        diff_patch=diff,
        explanation=llm_response.get("step4_choice", "LLM-generated fix"),
        new_tests=llm_response.get("step6_tests", ""),
        regression_tests="# Run full test suite after applying this fix",
        raw_confidence=float(llm_response.get("confidence", 0.7)),
        llm_chain_of_thought=chain_of_thought,
    )


# ─────────────────────────────────────────────
# SEARCH-BASED FIX ENGINE
# ─────────────────────────────────────────────

@dataclass
class HistoricalFix:
    """A fix from the historical knowledge base."""
    id: str
    bug_type: str
    language: str
    error_signature: str    # normalized error message
    diff_patch: str
    test_code: str
    acceptance_count: int   # how many times this fix was accepted
    similarity_score: float = 0.0

# In-memory store (Phase 2); Phase 3 will use Qdrant vector search
_fix_knowledge_base: list[HistoricalFix] = []


def index_historical_fix(fix: HistoricalFix) -> None:
    """Add an accepted fix to the knowledge base."""
    _fix_knowledge_base.append(fix)
    logger.info(f"Indexed historical fix {fix.id} for {fix.bug_type}/{fix.language}")


def search_similar_fixes(
    error_message: str,
    bug_type: str,
    language: str,
    top_k: int = 3,
) -> list[HistoricalFix]:
    """
    Simple keyword-based similarity search (Phase 2).
    Phase 3 will replace this with Qdrant vector search using CodeBERT embeddings.
    """
    candidates = [
        f for f in _fix_knowledge_base
        if f.language == language and f.bug_type == bug_type
    ]

    # Score by token overlap
    query_tokens = set(error_message.lower().split())
    for fix in candidates:
        sig_tokens = set(fix.error_signature.lower().split())
        overlap = len(query_tokens & sig_tokens)
        total   = len(query_tokens | sig_tokens)
        fix.similarity_score = overlap / total if total > 0 else 0.0

    candidates.sort(key=lambda x: (x.similarity_score, x.acceptance_count), reverse=True)
    return candidates[:top_k]


def search_based_candidate(
    similar_fix: HistoricalFix,
    new_file_path: str,
    new_start_line: int,
) -> FixCandidate:
    """Adapt a historical fix to a new location."""
    return FixCandidate(
        id=str(uuid.uuid4()),
        strategy=FixStrategy.SEARCH,
        diff_patch=similar_fix.diff_patch,
        explanation=(
            f"Adapted from historical fix #{similar_fix.id[:8]} "
            f"(accepted {similar_fix.acceptance_count} times, "
            f"similarity: {similar_fix.similarity_score:.0%})"
        ),
        new_tests=similar_fix.test_code,
        regression_tests="# Verify with full regression suite",
        raw_confidence=min(0.60 + similar_fix.similarity_score * 0.25, 0.85),
    )


# ─────────────────────────────────────────────
# FIX GENERATOR — MAIN CLASS
# ─────────────────────────────────────────────

class FixGenerator:
    """
    Orchestrates template, LLM, and search-based fix strategies.
    Assembles a FixPackage with ranked candidates.
    """

    def __init__(self, api_client=None):
        self.api_client = api_client  # Anthropic or OpenAI client

    async def generate(
        self,
        bug_report_id: str,
        project_id: str,
        bug_type: str,
        error_message: str,
        stack_trace: str,
        file_path: str,
        start_line: int,
        end_line: int,
        source_lines: list[str],
        language: str = "python",
        rca_hypothesis: str = "",
        affected_callers: list[str] = None,
    ) -> FixPackage:
        """
        Generate a complete FixPackage by trying all strategies.
        Returns the package with the best primary candidate.
        """
        candidates: list[FixCandidate] = []

        # ── Strategy 1: Templates ──────────────────
        template_ids = select_templates(bug_type, language)
        for tid in template_ids[:2]:  # max 2 template fixes
            cand = apply_template(
                template_id=tid,
                source_lines=source_lines,
                start_line=start_line,
                end_line=end_line,
                bug_report_id=bug_report_id,
                file_path=file_path,
                language=language,
            )
            if cand:
                candidates.append(cand)
                logger.info(f"Template fix generated: {tid} (confidence={cand.raw_confidence:.2f})")

        # ── Strategy 2: Search-based ───────────────
        similar = search_similar_fixes(error_message, bug_type, language)
        for sf in similar[:1]:  # top-1 historical fix
            candidates.append(search_based_candidate(sf, file_path, start_line))
            logger.info(f"Search-based fix adapted from {sf.id[:8]} (sim={sf.similarity_score:.2f})")

        # ── Strategy 3: LLM ──────────────────────
        code_context = "\n".join(
            source_lines[max(0, start_line - 10) : min(len(source_lines), end_line + 10)]
        )
        prompt = build_fix_prompt(
            error_message=error_message,
            stack_trace=stack_trace,
            code_context=code_context,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            language=language,
            rca_hypothesis=rca_hypothesis,
            affected_callers=affected_callers or [],
        )
        llm_result = await generate_llm_fix(prompt, api_client=self.api_client)
        if llm_result:
            llm_cand = llm_response_to_candidate(
                llm_result, source_lines, start_line, end_line, file_path
            )
            candidates.append(llm_cand)
            logger.info(f"LLM fix generated (confidence={llm_cand.raw_confidence:.2f})")

        if not candidates:
            # Fallback: empty diff with explanation
            candidates.append(FixCandidate(
                id=str(uuid.uuid4()),
                strategy=FixStrategy.TEMPLATE,
                diff_patch="",
                explanation="No automatic fix could be generated. Manual investigation required.",
                new_tests="",
                regression_tests="",
                raw_confidence=0.0,
            ))

        # ── Rank candidates ────────────────────────
        candidates.sort(key=lambda c: c.raw_confidence, reverse=True)
        primary     = candidates[0]
        alternatives = candidates[1:]

        # ── Determine overall strategy ─────────────
        strategies = {c.strategy for c in candidates}
        if len(strategies) > 1:
            strategy_used = FixStrategy.HYBRID
        else:
            strategy_used = candidates[0].strategy

        package = FixPackage(
            id=str(uuid.uuid4()),
            bug_report_id=bug_report_id,
            project_id=project_id,
            candidates=candidates,
            primary_candidate=primary,
            alternatives=alternatives,
            bug_type=bug_type,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            context_window=code_context[:5000],
            created_at=datetime.utcnow().isoformat(),
            strategy_used=strategy_used,
        )

        logger.info(
            f"FixPackage assembled: {len(candidates)} candidates, "
            f"primary strategy={primary.strategy.value}, "
            f"pre-validation confidence={primary.raw_confidence:.2f}"
        )
        return package

    def to_storage_dict(self, package: FixPackage, validated_score: Optional[int] = None) -> dict:
        """Convert FixPackage to dict for PostgreSQL storage."""
        p = package.primary_candidate
        return {
            "id":                str(uuid.uuid4()),
            "bug_report_id":     package.bug_report_id,
            "project_id":        package.project_id,
            "strategy":          p.strategy.value,
            "diff_patch":        p.diff_patch,
            "explanation":       p.explanation,
            "confidence_score":  validated_score or int(p.raw_confidence * 100),
            "new_tests":         p.new_tests,
            "regression_tests":  p.regression_tests,
            "alternatives": [
                {
                    "id":         a.id,
                    "strategy":   a.strategy.value,
                    "confidence": a.raw_confidence,
                    "explanation": a.explanation,
                }
                for a in package.alternatives
            ],
            "status":      FixStatus.PENDING.value,
            "created_at":  package.created_at,
        }
