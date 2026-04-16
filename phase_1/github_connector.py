"""
BugSense AI — Input Layer: GitHub Connector
Phase 1, Week 3-4

Handles:
- GitHub App webhook events (push, PR, check_run)
- Fetching code content via REST API
- Publishing events to Kafka topics
"""

import hashlib
import hmac
import json
import logging
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional

import httpx
from confluent_kafka import Producer
from fastapi import FastAPI, Request, HTTPException, Header

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("bugsense.github")

GITHUB_APP_ID         = os.getenv("GITHUB_APP_ID", "")
GITHUB_WEBHOOK_SECRET = os.getenv("GITHUB_WEBHOOK_SECRET", "")
GITHUB_TOKEN          = os.getenv("GITHUB_TOKEN", "")
KAFKA_BOOTSTRAP       = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")

SUPPORTED_LANGUAGES = {".py", ".ts", ".js", ".java", ".go", ".rs", ".cpp", ".c", ".rb"}

# ─────────────────────────────────────────────
# KAFKA PRODUCER
# ─────────────────────────────────────────────
kafka_producer = Producer({
    "bootstrap.servers": KAFKA_BOOTSTRAP,
    "client.id": "bugsense-github-connector",
    "acks": "all",
    "retries": 3,
    "compression.type": "lz4",
})

def publish(topic: str, key: str, payload: dict) -> None:
    """Publish a message to a Kafka topic."""
    kafka_producer.produce(
        topic,
        key=key.encode(),
        value=json.dumps(payload, default=str).encode(),
        callback=lambda err, msg: logger.error(f"Kafka error: {err}") if err else None,
    )
    kafka_producer.poll(0)
    logger.info(f"Published → {topic} [key={key}]")

# ─────────────────────────────────────────────
# DATA MODELS
# ─────────────────────────────────────────────
@dataclass
class GitEvent:
    event_type: str          # push | pull_request | check_run
    repo_full_name: str      # org/repo
    repo_url: str
    branch: str
    commit_sha: str
    author: str
    message: str
    changed_files: list[str]
    timestamp: str

@dataclass
class CodeDiff:
    repo_full_name: str
    commit_sha: str
    file_path: str
    language: str
    patch: str               # unified diff
    additions: int
    deletions: int
    timestamp: str

# ─────────────────────────────────────────────
# GITHUB API CLIENT
# ─────────────────────────────────────────────
class GitHubClient:
    BASE_URL = "https://api.github.com"

    def __init__(self, token: str):
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def get_commit(self, repo: str, sha: str) -> dict:
        url = f"{self.BASE_URL}/repos/{repo}/commits/{sha}"
        resp = httpx.get(url, headers=self.headers, timeout=15.0)
        resp.raise_for_status()
        return resp.json()

    def get_file_content(self, repo: str, path: str, ref: str) -> Optional[str]:
        url = f"{self.BASE_URL}/repos/{repo}/contents/{path}"
        resp = httpx.get(url, headers=self.headers, params={"ref": ref}, timeout=15.0)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        import base64
        return base64.b64decode(resp.json()["content"]).decode("utf-8", errors="replace")

    def get_compare(self, repo: str, base: str, head: str) -> dict:
        url = f"{self.BASE_URL}/repos/{repo}/compare/{base}...{head}"
        resp = httpx.get(url, headers=self.headers, timeout=30.0)
        resp.raise_for_status()
        return resp.json()

github_client = GitHubClient(GITHUB_TOKEN)

# ─────────────────────────────────────────────
# WEBHOOK VERIFICATION
# ─────────────────────────────────────────────
def verify_signature(payload_bytes: bytes, signature: str) -> bool:
    """Verify GitHub webhook HMAC-SHA256 signature."""
    if not GITHUB_WEBHOOK_SECRET:
        return True  # Skip in dev mode
    expected = "sha256=" + hmac.new(
        GITHUB_WEBHOOK_SECRET.encode(), payload_bytes, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)

# ─────────────────────────────────────────────
# EVENT HANDLERS
# ─────────────────────────────────────────────
def handle_push(payload: dict) -> None:
    """Process a push event: extract diffs and publish to Kafka."""
    repo = payload["repository"]["full_name"]
    ref  = payload.get("ref", "")
    branch = ref.replace("refs/heads/", "") if ref.startswith("refs/heads/") else ref

    for commit in payload.get("commits", []):
        sha     = commit["id"]
        author  = commit.get("author", {}).get("name", "unknown")
        message = commit.get("message", "")[:200]
        all_changed = commit.get("added", []) + commit.get("modified", []) + commit.get("removed", [])

        # Filter to supported languages only
        code_files = [f for f in all_changed if any(f.endswith(ext) for ext in SUPPORTED_LANGUAGES)]
        if not code_files:
            continue

        # Publish git event
        event = GitEvent(
            event_type="push",
            repo_full_name=repo,
            repo_url=payload["repository"]["html_url"],
            branch=branch,
            commit_sha=sha,
            author=author,
            message=message,
            changed_files=code_files,
            timestamp=datetime.utcnow().isoformat(),
        )
        publish("bugsense.git.events", key=repo, payload=asdict(event))

        # Fetch and publish diffs
        try:
            commit_data = github_client.get_commit(repo, sha)
            for file_info in commit_data.get("files", []):
                file_path = file_info["filename"]
                ext = "." + file_path.rsplit(".", 1)[-1] if "." in file_path else ""
                if ext not in SUPPORTED_LANGUAGES:
                    continue

                diff = CodeDiff(
                    repo_full_name=repo,
                    commit_sha=sha,
                    file_path=file_path,
                    language=ext.lstrip("."),
                    patch=file_info.get("patch", ""),
                    additions=file_info.get("additions", 0),
                    deletions=file_info.get("deletions", 0),
                    timestamp=datetime.utcnow().isoformat(),
                )
                publish("bugsense.git.diffs", key=f"{repo}/{sha}", payload=asdict(diff))

        except Exception as exc:
            logger.warning(f"Could not fetch commit detail for {sha}: {exc}")

def handle_check_run(payload: dict) -> None:
    """Process CI check results (test pass/fail)."""
    check = payload.get("check_run", {})
    status     = check.get("status")        # queued | in_progress | completed
    conclusion = check.get("conclusion")    # success | failure | neutral | cancelled

    if status != "completed":
        return

    repo   = payload["repository"]["full_name"]
    sha    = check.get("head_sha", "")
    name   = check.get("name", "")

    result = {
        "event_type": "check_run",
        "repo":       repo,
        "commit_sha": sha,
        "check_name": name,
        "conclusion": conclusion,
        "started_at": check.get("started_at"),
        "completed_at": check.get("completed_at"),
        "output_title": check.get("output", {}).get("title"),
        "output_summary": check.get("output", {}).get("summary", "")[:500],
        "timestamp": datetime.utcnow().isoformat(),
    }
    publish("bugsense.cicd.results", key=repo, payload=result)

    # If failure, trigger analysis request
    if conclusion in ("failure", "timed_out", "action_required"):
        analysis_request = {
            "trigger": "ci_failure",
            "repo": repo,
            "commit_sha": sha,
            "check_name": name,
            "priority": "high",
            "timestamp": datetime.utcnow().isoformat(),
        }
        publish("bugsense.analysis.requests", key=repo, payload=analysis_request)
        logger.info(f"🔴 CI failure detected on {repo}@{sha} — analysis request sent")

def handle_pull_request(payload: dict) -> None:
    """Process PR events — trigger risk analysis on new PRs."""
    action = payload.get("action")
    if action not in ("opened", "synchronize", "reopened"):
        return

    pr   = payload["pull_request"]
    repo = payload["repository"]["full_name"]

    analysis_request = {
        "trigger":    "pull_request",
        "repo":       repo,
        "pr_number":  pr["number"],
        "pr_title":   pr["title"],
        "base_sha":   pr["base"]["sha"],
        "head_sha":   pr["head"]["sha"],
        "author":     pr["user"]["login"],
        "diff_size":  pr.get("additions", 0) + pr.get("deletions", 0),
        "priority":   "high" if pr.get("additions", 0) + pr.get("deletions", 0) > 500 else "normal",
        "timestamp":  datetime.utcnow().isoformat(),
    }
    publish("bugsense.analysis.requests", key=repo, payload=analysis_request)
    logger.info(f"📬 PR #{pr['number']} on {repo} — analysis request sent")

# ─────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────
app = FastAPI(title="BugSense GitHub Connector", version="1.0.0")

HANDLERS = {
    "push":         handle_push,
    "check_run":    handle_check_run,
    "pull_request": handle_pull_request,
}

@app.post("/webhook/github")
async def github_webhook(
    request: Request,
    x_github_event: str = Header(None),
    x_hub_signature_256: str = Header(None),
):
    payload_bytes = await request.body()

    # Verify signature
    if x_hub_signature_256 and not verify_signature(payload_bytes, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    payload = json.loads(payload_bytes)
    handler = HANDLERS.get(x_github_event)

    if handler:
        try:
            handler(payload)
        except Exception as exc:
            logger.exception(f"Error handling event '{x_github_event}': {exc}")
            raise HTTPException(status_code=500, detail=str(exc))
    else:
        logger.debug(f"Ignoring event type: {x_github_event}")

    return {"status": "ok", "event": x_github_event}

@app.get("/health")
def health():
    return {"status": "healthy", "service": "bugsense-github-connector"}

# ─────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("github_connector:app", host="0.0.0.0", port=8001, reload=True)
