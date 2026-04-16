-- ============================================================
-- BugSense AI — PostgreSQL Schema
-- Phase 1: Foundation
-- ============================================================

-- Enable extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";   -- for fuzzy text search

-- ─────────────────────────────────────────────────────────────
-- PROJECTS
-- ─────────────────────────────────────────────────────────────
CREATE TABLE projects (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name            VARCHAR(255) NOT NULL,
    repo_url        VARCHAR(512),
    platform        VARCHAR(50) NOT NULL DEFAULT 'github',  -- github | gitlab | bitbucket
    default_branch  VARCHAR(100) NOT NULL DEFAULT 'main',
    languages       TEXT[],                                  -- ['python', 'typescript']
    settings        JSONB NOT NULL DEFAULT '{}',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ─────────────────────────────────────────────────────────────
-- BUG REPORTS
-- ─────────────────────────────────────────────────────────────
CREATE TABLE bug_reports (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    project_id      UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    external_id     VARCHAR(255),                            -- Jira/Linear ticket ID
    title           TEXT NOT NULL,
    description     TEXT,
    severity        VARCHAR(20) NOT NULL DEFAULT 'medium',  -- P0 critical | P1 high | P2 medium | P3 low
    status          VARCHAR(30) NOT NULL DEFAULT 'open',    -- open | analyzing | fixed | closed | wont_fix
    file_path       VARCHAR(512),
    line_start      INT,
    line_end        INT,
    stack_trace     TEXT,
    error_type      VARCHAR(100),                           -- RuntimeException | LogicError | NPE etc.
    source          VARCHAR(50),                            -- runtime_log | ci_cd | static_analysis
    raw_data        JSONB NOT NULL DEFAULT '{}',
    detected_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_bug_reports_project ON bug_reports(project_id);
CREATE INDEX idx_bug_reports_status ON bug_reports(status);
CREATE INDEX idx_bug_reports_severity ON bug_reports(severity);
CREATE INDEX idx_bug_reports_file ON bug_reports(file_path);
CREATE INDEX idx_bug_reports_detected ON bug_reports(detected_at DESC);

-- ─────────────────────────────────────────────────────────────
-- FIX RECORDS
-- ─────────────────────────────────────────────────────────────
CREATE TABLE fix_records (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    bug_report_id       UUID NOT NULL REFERENCES bug_reports(id) ON DELETE CASCADE,
    project_id          UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    strategy            VARCHAR(50) NOT NULL,               -- template | llm | search_based
    diff_patch          TEXT,                               -- unified diff
    explanation         TEXT,
    confidence_score    SMALLINT CHECK (confidence_score BETWEEN 0 AND 100),
    test_pass_rate      REAL,
    type_safety_score   REAL,
    static_analysis_ok  BOOLEAN,
    new_tests           TEXT,
    regression_tests    TEXT,
    alternatives        JSONB DEFAULT '[]',
    pr_url              VARCHAR(512),
    pr_number           INT,
    status              VARCHAR(30) NOT NULL DEFAULT 'pending', -- pending | validated | applied | rejected | superseded
    rejection_reason    TEXT,
    applied_at          TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_fix_records_bug ON fix_records(bug_report_id);
CREATE INDEX idx_fix_records_project ON fix_records(project_id);
CREATE INDEX idx_fix_records_status ON fix_records(status);
CREATE INDEX idx_fix_records_confidence ON fix_records(confidence_score DESC);

-- ─────────────────────────────────────────────────────────────
-- DEVELOPER FEEDBACK
-- ─────────────────────────────────────────────────────────────
CREATE TABLE developer_feedback (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    fix_record_id   UUID NOT NULL REFERENCES fix_records(id) ON DELETE CASCADE,
    developer_id    VARCHAR(255) NOT NULL,
    action          VARCHAR(20) NOT NULL,                   -- accepted | rejected | modified
    reason          TEXT,
    modified_diff   TEXT,                                   -- if developer modified the fix
    feedback_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_feedback_fix ON developer_feedback(fix_record_id);
CREATE INDEX idx_feedback_developer ON developer_feedback(developer_id);
CREATE INDEX idx_feedback_action ON developer_feedback(action);

-- ─────────────────────────────────────────────────────────────
-- RISK SCORES (per file/function)
-- ─────────────────────────────────────────────────────────────
CREATE TABLE risk_scores (
    id                      UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    project_id              UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    file_path               VARCHAR(512) NOT NULL,
    function_name           VARCHAR(255),
    risk_score              SMALLINT NOT NULL CHECK (risk_score BETWEEN 0 AND 100),
    risk_level              VARCHAR(20) NOT NULL,           -- critical | high | medium | low
    cyclomatic_complexity   INT,
    cognitive_complexity    INT,
    lines_of_code           INT,
    churn_rate              REAL,                           -- commits per week
    test_coverage           REAL,                           -- 0.0 - 1.0
    details                 JSONB NOT NULL DEFAULT '{}',
    scored_at               TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_risk_scores_project ON risk_scores(project_id);
CREATE INDEX idx_risk_scores_file ON risk_scores(file_path);
CREATE INDEX idx_risk_scores_level ON risk_scores(risk_level);
CREATE INDEX idx_risk_scores_scored ON risk_scores(scored_at DESC);

-- ─────────────────────────────────────────────────────────────
-- ANALYSIS EVENTS (append-only audit log)
-- ─────────────────────────────────────────────────────────────
CREATE TABLE analysis_events (
    id          BIGSERIAL PRIMARY KEY,
    project_id  UUID REFERENCES projects(id),
    event_type  VARCHAR(100) NOT NULL,                      -- bug_detected | fix_generated | risk_scored | pr_created
    entity_id   UUID,                                       -- bug_report_id or fix_record_id
    payload     JSONB NOT NULL DEFAULT '{}',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_events_project ON analysis_events(project_id);
CREATE INDEX idx_events_type ON analysis_events(event_type);
CREATE INDEX idx_events_created ON analysis_events(created_at DESC);

-- ─────────────────────────────────────────────────────────────
-- SEED: Demo project
-- ─────────────────────────────────────────────────────────────
INSERT INTO projects (name, repo_url, platform, languages) VALUES
    ('BugSense Demo', 'https://github.com/bugsense/demo', 'github', ARRAY['python', 'typescript']);

-- ─────────────────────────────────────────────────────────────
-- VIEWS
-- ─────────────────────────────────────────────────────────────
CREATE VIEW v_bug_summary AS
SELECT
    p.name AS project_name,
    br.severity,
    br.status,
    COUNT(*) AS count,
    AVG(fr.confidence_score) AS avg_confidence
FROM bug_reports br
JOIN projects p ON p.id = br.project_id
LEFT JOIN fix_records fr ON fr.bug_report_id = br.id
GROUP BY p.name, br.severity, br.status;

CREATE VIEW v_fix_acceptance_rate AS
SELECT
    p.name AS project_name,
    COUNT(*) FILTER (WHERE df.action = 'accepted') AS accepted,
    COUNT(*) FILTER (WHERE df.action = 'rejected') AS rejected,
    COUNT(*) FILTER (WHERE df.action = 'modified') AS modified,
    ROUND(
        COUNT(*) FILTER (WHERE df.action = 'accepted')::numeric /
        NULLIF(COUNT(*), 0) * 100, 2
    ) AS acceptance_rate_pct
FROM developer_feedback df
JOIN fix_records fr ON fr.id = df.fix_record_id
JOIN projects p ON p.id = fr.project_id
GROUP BY p.name;
