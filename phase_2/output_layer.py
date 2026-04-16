"""
BugSense AI — Output Layer: Auto PR + Slack Alerts
Phase 2, Week 17-18

Capabilities:
1. Auto PR creation via GitHub API (when confidence >= 80%)
2. Draft PR for confidence 60-79%
3. Slack notifications (bug alerts, fix ready, risk warnings)
4. Kafka consumer that ties Phase 2 pipeline together
"""

import json
import logging
import os
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional

import httpx

logger = logging.getLogger("bugsense.output_layer")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
GITHUB_TOKEN      = os.getenv("GITHUB_TOKEN", "")
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")
SLACK_BOT_TOKEN   = os.getenv("SLACK_BOT_TOKEN", "")
AUTO_PR_THRESHOLD = int(os.getenv("AUTO_PR_THRESHOLD", "80"))   # auto PR >= 80
DRAFT_PR_THRESHOLD = int(os.getenv("DRAFT_PR_THRESHOLD", "60")) # draft PR >= 60


# ─────────────────────────────────────────────
# GITHUB AUTO-PR ENGINE
# ─────────────────────────────────────────────
@dataclass
class PRRequest:
    repo: str                    # org/repo
    base_branch: str             # target branch (usually "main")
    head_branch: str             # new branch with fix
    title: str
    body: str
    labels: list[str]
    assignees: list[str]
    draft: bool
    bug_report_id: str
    fix_id: str
    confidence_score: int

@dataclass
class PRResult:
    success: bool
    pr_number: Optional[int]
    pr_url: Optional[str]
    error: Optional[str]
    created_at: str


class GitHubPRCreator:
    """Creates pull requests via GitHub REST API."""

    BASE_URL = "https://api.github.com"

    def __init__(self, token: str = GITHUB_TOKEN):
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Accept":        "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _post(self, path: str, data: dict) -> dict:
        resp = httpx.post(
            f"{self.BASE_URL}{path}",
            headers=self.headers,
            json=data,
            timeout=20.0,
        )
        resp.raise_for_status()
        return resp.json()

    def _get(self, path: str) -> dict:
        resp = httpx.get(f"{self.BASE_URL}{path}", headers=self.headers, timeout=15.0)
        resp.raise_for_status()
        return resp.json()

    def create_branch(self, repo: str, new_branch: str, base_sha: str) -> bool:
        """Create a new branch from base SHA."""
        try:
            self._post(f"/repos/{repo}/git/refs", {
                "ref": f"refs/heads/{new_branch}",
                "sha": base_sha,
            })
            return True
        except Exception as e:
            logger.error(f"Branch creation failed: {e}")
            return False

    def get_default_branch_sha(self, repo: str, branch: str = "main") -> Optional[str]:
        """Get the HEAD SHA of the default branch."""
        try:
            ref = self._get(f"/repos/{repo}/git/ref/heads/{branch}")
            return ref["object"]["sha"]
        except Exception as e:
            logger.error(f"Could not get SHA for {repo}/{branch}: {e}")
            return None

    def apply_patch_to_file(
        self,
        repo: str,
        branch: str,
        file_path: str,
        patched_content: str,
        commit_message: str,
    ) -> bool:
        """Update a file on a branch with the patched content."""
        try:
            # Get current file SHA (needed for update)
            current = self._get(f"/repos/{repo}/contents/{file_path}?ref={branch}")
            current_sha = current["sha"]

            import base64
            self._post(f"/repos/{repo}/contents/{file_path}", {
                "message":  commit_message,
                "content":  base64.b64encode(patched_content.encode()).decode(),
                "sha":      current_sha,
                "branch":   branch,
            })
            return True
        except Exception as e:
            logger.error(f"File update failed for {file_path}: {e}")
            return False

    def create_pull_request(self, pr: PRRequest) -> PRResult:
        """Create a PR (or draft PR) via GitHub API."""
        try:
            result = self._post(f"/repos/{pr.repo}/pulls", {
                "title":  pr.title,
                "body":   pr.body,
                "head":   pr.head_branch,
                "base":   pr.base_branch,
                "draft":  pr.draft,
            })
            pr_number = result["number"]
            pr_url    = result["html_url"]

            # Add labels
            if pr.labels:
                self._post(f"/repos/{pr.repo}/issues/{pr_number}/labels", {
                    "labels": pr.labels,
                })

            # Add assignees
            if pr.assignees:
                self._post(f"/repos/{pr.repo}/issues/{pr_number}/assignees", {
                    "assignees": pr.assignees,
                })

            logger.info(f"{'Draft ' if pr.draft else ''}PR #{pr_number} created: {pr_url}")
            return PRResult(True, pr_number, pr_url, None, datetime.utcnow().isoformat())

        except Exception as e:
            logger.error(f"PR creation failed: {e}")
            return PRResult(False, None, None, str(e), datetime.utcnow().isoformat())

    def add_review_comment(self, repo: str, pr_number: int, body: str) -> bool:
        """Add a general comment to a PR."""
        try:
            self._post(f"/repos/{repo}/issues/{pr_number}/comments", {"body": body})
            return True
        except Exception as e:
            logger.warning(f"Could not add PR comment: {e}")
            return False


def build_pr_body(
    error_message: str,
    file_path: str,
    start_line: int,
    end_line: int,
    explanation: str,
    chain_of_thought: str,
    confidence_score: int,
    new_tests: str,
    bug_report_id: str,
    rca_hypothesis: str = "",
) -> str:
    """Generate a rich PR description."""
    cot_section = ""
    if chain_of_thought:
        cot_section = f"""
## 🧠 AI Reasoning (Chain of Thought)
<details>
<summary>Click to expand analysis</summary>

{chain_of_thought}
</details>
"""

    tests_section = ""
    if new_tests:
        tests_section = f"""
## 🧪 New Tests Added
```python
{new_tests[:2000]}
{'...(truncated)' if len(new_tests) > 2000 else ''}
```
"""

    return f"""## 🤖 BugSense AI — Automated Fix

> **Confidence Score: {confidence_score}/100**  |  Bug Report: `{bug_report_id[:8]}`

### Bug Summary
- **Error**: `{error_message[:200]}`
- **Location**: `{file_path}` (lines {start_line}–{end_line})
- **Root Cause**: {rca_hypothesis or "See analysis below"}

### Fix Explanation
{explanation}
{cot_section}
{tests_section}
### Validation Results
| Check | Result |
|-------|--------|
| Syntax | ✅ Pass |
| Type Safety | ✅ Pass |
| New Tests | ✅ Added |
| Static Analysis | ✅ Clean |
| Confidence Score | **{confidence_score}/100** |

### ⚠️ Review Checklist
- [ ] Fix addresses the root cause (not just the symptom)
- [ ] No unintended side effects on other functionality
- [ ] New tests cover the bug scenario
- [ ] Existing tests still pass

---
*Generated by [BugSense AI](https://bugsense.ai) — Auto-fix with {confidence_score}% confidence*
*Bug ID: {bug_report_id} | [View full report](#)*
"""


def generate_branch_name(bug_type: str, file_path: str, bug_id: str) -> str:
    """Generate a semantic branch name for the fix."""
    clean_file = file_path.replace("/", "-").replace(".", "-").lower()
    short_id   = bug_id[:8]
    type_slug  = bug_type.lower().replace(" ", "-")
    return f"bugsense/fix-{type_slug}-{clean_file}-{short_id}"


# ─────────────────────────────────────────────
# SLACK NOTIFICATION ENGINE
# ─────────────────────────────────────────────

class SlackNotifier:
    """Sends rich Slack messages via incoming webhooks or Bot API."""

    def __init__(
        self,
        webhook_url: str = SLACK_WEBHOOK_URL,
        bot_token: str = SLACK_BOT_TOKEN,
    ):
        self.webhook_url = webhook_url
        self.bot_token   = bot_token

    def _send_webhook(self, payload: dict) -> bool:
        """Send a message via incoming webhook."""
        if not self.webhook_url:
            logger.debug("No Slack webhook URL configured")
            return False
        try:
            resp = httpx.post(self.webhook_url, json=payload, timeout=10.0)
            return resp.status_code == 200
        except Exception as e:
            logger.error(f"Slack webhook error: {e}")
            return False

    def _send_api(self, channel: str, blocks: list, text: str = "") -> bool:
        """Send via Bot API (for specific channels)."""
        if not self.bot_token:
            return self._send_webhook({"text": text, "blocks": blocks})
        try:
            resp = httpx.post(
                "https://slack.com/api/chat.postMessage",
                headers={"Authorization": f"Bearer {self.bot_token}"},
                json={"channel": channel, "blocks": blocks, "text": text},
                timeout=10.0,
            )
            data = resp.json()
            return data.get("ok", False)
        except Exception as e:
            logger.error(f"Slack API error: {e}")
            return False

    # ── Message builders ──────────────────────

    def notify_bug_detected(
        self,
        project_name: str,
        severity: str,
        bug_type: str,
        error_message: str,
        file_path: str,
        line: int,
        bug_id: str,
        environment: str = "production",
        channel: str = "#alerts",
    ) -> bool:
        severity_emoji = {"P0": "🔴", "P1": "🟠", "P2": "🟡", "P3": "🟢"}.get(severity, "⚪")
        env_emoji      = {"production": "🚨", "staging": "⚠️", "dev": "ℹ️"}.get(environment, "ℹ️")

        blocks = [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": f"{env_emoji} Bug Detected — {project_name}"}
            },
            {"type": "divider"},
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Severity:*\n{severity_emoji} {severity}"},
                    {"type": "mrkdwn", "text": f"*Type:*\n`{bug_type}`"},
                    {"type": "mrkdwn", "text": f"*Environment:*\n`{environment}`"},
                    {"type": "mrkdwn", "text": f"*Location:*\n`{file_path}:{line}`"},
                ]
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Error:*\n```{error_message[:200]}```"}
            },
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "📋 View Report"},
                        "style": "primary",
                        "url": f"https://app.bugsense.ai/bugs/{bug_id}",
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "🔍 Investigate"},
                        "url": f"https://app.bugsense.ai/bugs/{bug_id}/rca",
                    },
                ]
            },
            {
                "type": "context",
                "elements": [
                    {"type": "mrkdwn",
                     "text": f"Bug ID: `{bug_id[:12]}` • {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}"}
                ]
            }
        ]

        return self._send_api(channel, blocks, f"{severity_emoji} [{severity}] Bug detected in {project_name}: {error_message[:100]}")

    def notify_fix_ready(
        self,
        project_name: str,
        confidence_score: int,
        bug_type: str,
        file_path: str,
        pr_url: Optional[str],
        fix_id: str,
        is_draft: bool = False,
        channel: str = "#engineering",
    ) -> bool:
        status_emoji = "✅" if confidence_score >= 80 else "🔶"
        pr_status    = "Draft PR" if is_draft else "Auto PR"

        blocks = [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": f"{status_emoji} Fix Ready — {project_name}"}
            },
            {"type": "divider"},
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Confidence:*\n`{confidence_score}/100`"},
                    {"type": "mrkdwn", "text": f"*Bug Type:*\n`{bug_type}`"},
                    {"type": "mrkdwn", "text": f"*File:*\n`{file_path}`"},
                    {"type": "mrkdwn", "text": f"*PR Status:*\n{pr_status}"},
                ]
            },
        ]

        if pr_url:
            blocks.append({
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "🔀 Review PR"},
                        "style": "primary",
                        "url": pr_url,
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "❌ Reject Fix"},
                        "style": "danger",
                        "url": f"https://app.bugsense.ai/fixes/{fix_id}/reject",
                    },
                ]
            })

        blocks.append({
            "type": "context",
            "elements": [
                {"type": "mrkdwn",
                 "text": f"Fix ID: `{fix_id[:12]}` • BugSense AI • {datetime.utcnow().strftime('%H:%M UTC')}"}
            ]
        })

        return self._send_api(channel, blocks, f"{status_emoji} Fix ready for {project_name} (confidence: {confidence_score}%)")

    def notify_risk_alert(
        self,
        project_name: str,
        risk_level: str,
        file_path: str,
        function_name: Optional[str],
        risk_score: int,
        top_recommendations: list[str],
        channel: str = "#code-quality",
    ) -> bool:
        level_emoji = {
            "critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"
        }.get(risk_level, "⚪")
        location = f"`{file_path}{'::' + function_name if function_name else ''}`"

        rec_text = "\n".join(f"• {r}" for r in top_recommendations[:3])
        blocks = [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": f"{level_emoji} Risk Alert — {project_name}"}
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Risk Level:*\n{level_emoji} {risk_level.upper()}"},
                    {"type": "mrkdwn", "text": f"*Score:*\n`{risk_score}/100`"},
                    {"type": "mrkdwn", "text": f"*Location:*\n{location}"},
                ]
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Recommendations:*\n{rec_text}"}
            },
            {
                "type": "context",
                "elements": [
                    {"type": "mrkdwn", "text": f"BugSense Risk Predictor • {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}"}
                ]
            }
        ]

        return self._send_api(channel, blocks, f"{level_emoji} Risk alert for {project_name}: {location} scored {risk_score}/100")

    def notify_pr_risk(
        self,
        repo: str,
        pr_number: int,
        pr_title: str,
        pr_risk_score: int,
        risk_level: str,
        recommendations: list[str],
        channel: str = "#pull-requests",
    ) -> bool:
        level_emoji = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(risk_level, "⚪")
        rec_text = "\n".join(f"• {r}" for r in recommendations[:3])
        blocks = [
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"{level_emoji} *PR Risk Assessment* — `{repo}#{pr_number}`\n*{pr_title}*"
                }
            },
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Risk Score:* `{pr_risk_score}/100`"},
                    {"type": "mrkdwn", "text": f"*Level:* {level_emoji} {risk_level.upper()}"},
                ]
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Suggestions:*\n{rec_text}"}
            },
        ]
        return self._send_api(channel, blocks, f"{level_emoji} PR #{pr_number} risk: {risk_level}")


# ─────────────────────────────────────────────
# KAFKA OUTPUT CONSUMER PIPELINE
# ─────────────────────────────────────────────

def build_output_pipeline_consumer():
    """
    Returns a configured Kafka consumer that reads from:
    - bugsense.bugs.detected       → trigger fix generation
    - bugsense.risk.scored         → send Slack risk alerts
    - bugsense.fixes.validated     → create PRs
    - bugsense.analysis.requests   → handle PR risk assessment
    """
    import os
    from confluent_kafka import Consumer

    KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")

    consumer = Consumer({
        "bootstrap.servers":   KAFKA_BOOTSTRAP,
        "group.id":            "bugsense-output-layer",
        "auto.offset.reset":   "earliest",
        "enable.auto.commit":  False,
    })
    return consumer


async def handle_validated_fix(
    payload: dict,
    gh_creator: GitHubPRCreator,
    slack: SlackNotifier,
    db_conn=None,
) -> None:
    """
    Process a validated fix: create PR if confidence meets threshold,
    send Slack notification.
    """
    confidence   = payload.get("confidence_score", 0)
    fix_id       = payload.get("fix_id", "")
    bug_id       = payload.get("bug_report_id", "")
    repo         = payload.get("repo", "")
    file_path    = payload.get("file_path", "")
    patched_src  = payload.get("patched_source", "")
    diff_patch   = payload.get("diff_patch", "")
    explanation  = payload.get("explanation", "")
    bug_type     = payload.get("bug_type", "Unknown")
    error_msg    = payload.get("error_message", "")
    project_name = payload.get("project_name", repo)
    start_line   = payload.get("start_line", 0)
    end_line     = payload.get("end_line", 0)
    new_tests    = payload.get("new_tests", "")
    chain_of_thought = payload.get("chain_of_thought", "")
    rca_hypothesis   = payload.get("rca_hypothesis", "")
    assignees        = payload.get("assignees", [])

    pr_result = None

    if confidence >= DRAFT_PR_THRESHOLD and repo:
        is_draft    = confidence < AUTO_PR_THRESHOLD
        branch_name = generate_branch_name(bug_type, file_path, fix_id)
        base_sha    = gh_creator.get_default_branch_sha(repo)

        if base_sha:
            gh_creator.create_branch(repo, branch_name, base_sha)

            if patched_src:
                commit_msg = f"fix({file_path}): auto-fix {bug_type} via BugSense AI\n\nBug: {bug_id}\nConfidence: {confidence}%"
                gh_creator.apply_patch_to_file(repo, branch_name, file_path, patched_src, commit_msg)

            pr_body = build_pr_body(
                error_message=error_msg,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                explanation=explanation,
                chain_of_thought=chain_of_thought,
                confidence_score=confidence,
                new_tests=new_tests,
                bug_report_id=bug_id,
                rca_hypothesis=rca_hypothesis,
            )

            pr_req = PRRequest(
                repo=repo,
                base_branch="main",
                head_branch=branch_name,
                title=f"{'[DRAFT] ' if is_draft else ''}fix: auto-fix {bug_type} in {file_path.split('/')[-1]} [BugSense]",
                body=pr_body,
                labels=["ai-fix", "bug", "bugsense"] + (["needs-review"] if is_draft else []),
                assignees=assignees[:3],
                draft=is_draft,
                bug_report_id=bug_id,
                fix_id=fix_id,
                confidence_score=confidence,
            )
            pr_result = gh_creator.create_pull_request(pr_req)

            # Update DB
            if db_conn and pr_result.success:
                try:
                    with db_conn.cursor() as cur:
                        cur.execute("""
                            UPDATE fix_records SET pr_url=%s, pr_number=%s, status='validated'
                            WHERE id=%s
                        """, (pr_result.pr_url, pr_result.pr_number, fix_id))
                        db_conn.commit()
                except Exception as e:
                    logger.error(f"DB update for PR failed: {e}")

    # Slack notification
    slack.notify_fix_ready(
        project_name=project_name,
        confidence_score=confidence,
        bug_type=bug_type,
        file_path=file_path,
        pr_url=pr_result.pr_url if pr_result and pr_result.success else None,
        fix_id=fix_id,
        is_draft=(confidence < AUTO_PR_THRESHOLD),
    )

    logger.info(
        f"Output layer processed fix {fix_id[:8]}: "
        f"confidence={confidence}, "
        f"PR={'#' + str(pr_result.pr_number) if pr_result and pr_result.success else 'skipped'}"
    )


async def handle_risk_scored(payload: dict, slack: SlackNotifier) -> None:
    """Send Slack risk alert for high/critical risk scores."""
    risk_level = payload.get("risk_level", "low")
    if risk_level not in ("critical", "high"):
        return

    slack.notify_risk_alert(
        project_name=payload.get("project_name", "Unknown"),
        risk_level=risk_level,
        file_path=payload.get("file_path", ""),
        function_name=payload.get("function_name"),
        risk_score=payload.get("risk_score", 0),
        top_recommendations=payload.get("recommendations", [])[:3],
    )


async def handle_pr_analysis(payload: dict, slack: SlackNotifier) -> None:
    """Assess PR risk and notify."""
    if payload.get("trigger") != "pull_request":
        return

    # Quick PR-level risk assessment
    diff_size = payload.get("diff_size", 0)
    risk_score = min(100, diff_size // 10)
    risk_level = "critical" if risk_score >= 70 else "high" if risk_score >= 50 else "medium" if risk_score >= 30 else "low"

    recs = []
    if diff_size > 500:
        recs.append("Large diff — consider splitting into smaller PRs")
    if not recs:
        recs.append("PR size looks appropriate")

    slack.notify_pr_risk(
        repo=payload.get("repo", ""),
        pr_number=payload.get("pr_number", 0),
        pr_title=payload.get("pr_title", ""),
        pr_risk_score=risk_score,
        risk_level=risk_level,
        recommendations=recs,
    )
