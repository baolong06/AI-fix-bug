# BugSense AI — Phase 1: Foundation

> **28/28 tests passing** | 8 tuần | 4 module cốt lõi

## Cấu trúc thư mục

```
bugsense-phase1/
├── infrastructure/
│   ├── docker-compose.yml          # Kafka, PostgreSQL, Redis, Qdrant, Kafka UI
│   ├── setup-kafka-topics.sh       # Tạo 12 Kafka topics
│   └── postgres/
│       └── init.sql                # Schema: projects, bug_reports, fix_records, feedback, risk_scores
│
├── input-layer/                    # Tuần 3-4
│   ├── github_connector.py         # GitHub App webhook → Kafka
│   └── log_ingestion.py            # Runtime logs / stack traces → Kafka
│
├── context-builder/                # Tuần 5-6
│   ├── ast_parser.py               # AST parsing (Python stdlib + tree-sitter)
│   └── call_graph.py               # Call graph, impact radius, cycle detection
│
├── bug-detector/                   # Tuần 7-8
│   ├── bug_detector.py             # SBFL Ochiai, RCA, bug classification
│   └── detector_consumer.py        # Kafka consumer pipeline
│
└── shared/
    ├── requirements.txt
    └── tests/
        └── test_phase1.py          # 28 unit tests
```

## Khởi động nhanh

### 1. Khởi động infrastructure
```bash
cd infrastructure
docker-compose up -d
# Đợi ~30s cho services healthy
./setup-kafka-topics.sh
```

### 2. Cài dependencies Python
```bash
pip install -r shared/requirements.txt
```

### 3. Khởi động Input Layer
```bash
# Terminal 1: GitHub webhook receiver
cd input-layer
GITHUB_WEBHOOK_SECRET=your_secret KAFKA_BOOTSTRAP=localhost:9092 \
  uvicorn github_connector:app --port 8001

# Terminal 2: Log ingestion endpoint
KAFKA_BOOTSTRAP=localhost:9092 \
  uvicorn log_ingestion:app --port 8002
```

### 4. Khởi động Bug Detector consumer
```bash
cd bug-detector
DATABASE_URL=postgresql://bugsense_user:bugsense_secret_2025@localhost:5432/bugsense \
KAFKA_BOOTSTRAP=localhost:9092 \
  python detector_consumer.py
```

### 5. Chạy tests
```bash
cd bugsense-phase1
PYTHONPATH=bug-detector:context-builder python -m pytest shared/tests/test_phase1.py -v
```

## Các Kafka Topics đã setup

| Topic | Mục đích |
|-------|----------|
| `bugsense.git.events` | Push/PR events từ GitHub |
| `bugsense.git.diffs` | Code diffs từng commit |
| `bugsense.cicd.results` | Kết quả build/test CI/CD |
| `bugsense.runtime.logs` | Runtime logs (high volume) |
| `bugsense.runtime.stacktraces` | Stack traces đã parse |
| `bugsense.analysis.requests` | Trigger phân tích |
| `bugsense.context.built` | Context objects hoàn chỉnh |
| `bugsense.bugs.detected` | Bug reports đã phát hiện |
| `bugsense.risk.scored` | Risk scores (Phase 2) |
| `bugsense.fixes.generated` | Fix packages (Phase 2) |
| `bugsense.fixes.validated` | Fixes đã validated (Phase 2) |
| `bugsense.alerts.risk` | Risk alerts (Phase 2) |

## Luồng dữ liệu Phase 1

```
GitHub Push/PR
      │
      ▼
github_connector.py ──→ bugsense.git.events
                    ──→ bugsense.git.diffs
                    ──→ bugsense.analysis.requests (on CI fail)

Runtime Logs (Datadog/ELK)
      │
      ▼
log_ingestion.py ──→ bugsense.runtime.logs
                 ──→ bugsense.runtime.stacktraces (on ERROR)
                 ──→ bugsense.analysis.requests

bugsense.runtime.stacktraces
      │
      ▼
detector_consumer.py
      │
      ├── ast_parser.py    (parse AST)
      ├── call_graph.py    (impact radius)
      └── bug_detector.py  (SBFL + RCA)
            │
            ▼
      bugsense.bugs.detected ──→ PostgreSQL (bug_reports table)
```

## Schema PostgreSQL

- **projects** — Danh sách project kết nối
- **bug_reports** — Bug reports với severity P0-P3
- **fix_records** — Fix packages (Phase 2)
- **developer_feedback** — Accept/reject tracking (Phase 3)
- **risk_scores** — Risk scores per file/function (Phase 2)
- **analysis_events** — Audit log append-only

## Kết quả đầu ra Phase 1

✅ Cluster Kubernetes + Docker Compose sẵn sàng  
✅ 12 Kafka topics được tạo với partition phù hợp  
✅ PostgreSQL schema đầy đủ (6 tables, indexes, views)  
✅ GitHub App webhook nhận push/PR/CI events  
✅ Log ingestion parse stack traces Python/Java/JS  
✅ AST parser (Python stdlib + tree-sitter fallback)  
✅ Call Graph với impact radius và cycle detection  
✅ Bug Detector: SBFL Ochiai, bug classification, RCA  
✅ Kafka consumer pipeline end-to-end  
✅ 28/28 unit tests passing  

## Tiếp theo: Phase 2 (Tuần 9-18)

- Fix Generator: template-based + LLM (GPT-4o / Claude 3.5 Sonnet)
- Validator: syntax check, type check, test runner, confidence scoring
- Risk Predictor v1: complexity metrics + change velocity
- Auto PR creation + Slack alerts
