# ProspectIQ Backend

FastAPI service powering the autonomous AI Sales Intelligence & Outreach Agent.

---

## Tech Stack

- **Framework:** [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/)
- **LLM Engine:** [Google Gemini](https://aistudio.google.com/) (`gemini-3.1-flash-lite` via OpenAI-compatible endpoint)
- **Validation:** [Pydantic v2](https://docs.pydantic.dev/) & [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/)
- **Logging:** [Loguru](https://github.com/Delgan/loguru) structured logging with request correlation IDs and latency tracking
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)

---

## Getting Started

### 1. Virtual Environment & Dependencies

```bash
# Inside the backend/ directory
uv venv .venv
source .venv/bin/activate

# Install dependencies in editable mode
uv pip install -e ".[dev]"
```

### 2. Environment Configuration

Copy the template and add your free Google Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
DEFAULT_MODEL=gemini-3.1-flash-lite
FAST_MODEL=gemini-3.1-flash-lite
```

### 3. Start the Server

```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- **Swagger UI:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`

Alternatively, press `F5` in VS Code to start via the pre-configured **FastAPI: ProspectIQ** launch configuration.

### 4. Run Tests

```bash
uv run pytest -v
```

---

## API Endpoints

### `GET /health`

Returns service status.

**Response:**

```json
{
  "status": "ok",
  "app": "ProspectIQ"
}
```

---

### `POST /api/chat`

Sends a prompt to the Google Gemini LLM with sales intelligence system prompt and returns structured completion metrics.

**Request Body (`application/json`):**

```json
{
  "prompt": "Analyze Stripe's core business model and primary customer segments.",
  "temperature": 0.7,
  "max_tokens": 1024
}
```

_All fields except `prompt` are optional (`temperature`, `max_tokens`, `top_p`, `model`, `system_prompt`, `request_id`, `timeout_seconds`, `max_retries`, `stream`). Defaults to `stream: false` returning JSON; when `stream: true`, returns Server-Sent Events (`text/event-stream`)._

**Response (`200 OK`):**

```json
{
  "request_id": "req_608cc418",
  "content": "**Stripe — Global Payments Infrastructure**\n\n...",
  "finish_reason": "stop",
  "is_truncated": false,
  "prompt_tokens": 138,
  "completion_tokens": 245,
  "total_tokens": 383,
  "latency_ms": 712.45
}
```

---

### `POST /api/research`

Researches a target company and extracts verifiable citations with evidence insufficiency checks.

**Request Body (`application/json`):**

```json
{
  "company_name": "Stripe",
  "domain": "stripe.com",
  "summary": "Fintech startup providing payments infrastructure"
}
```

_`company_name` is mandatory. `domain` and `summary` (existing CRM notes/context) are optional._

**Response (`200 OK`):**

```json
{
  "request_id": "res_8f1a23c0",
  "company_name": "Stripe",
  "domain": "stripe.com",
  "summary": "Stripe is a financial infrastructure platform for businesses, powering online and in-person payments.",
  "citations": [
    {
      "claim": "Stripe provides global payments infrastructure with developer APIs.",
      "quote": "Millions of companies use Stripe to accept payments, grow revenue, and accelerate new business.",
      "source_url": "https://stripe.com",
      "relevance_score": 0.95,
      "criterion": "B2B SaaS business model"
    }
  ],
  "is_insufficient_evidence": false,
  "insufficient_reasons": [],
  "sources_scraped": ["https://stripe.com"],
  "latency_ms": 520.1
}
```

---

## Production Hardening & Operations (Level 7)

### Health & Readiness Probes

- `GET /health` — Liveness probe returning `200 OK` without DB I/O.
- `GET /ready` — Readiness probe running a 2-second bounded `SELECT 1` DB check (`200 OK` or `503 Service Unavailable`).

### Authentication, 4-Tier RBAC & Multi-Tenant Isolation

Set `AUTH_ENABLED=true` to require either `X-API-Key` (bootstrap JSON keys via `PROSPECTIQ_API_KEYS` or database-managed `piq_*` keys via `/api/auth/keys`) or `Authorization: Bearer <JWT>` (`HS256`/`RS256`).

- **Roles:** `viewer` (read sessions/tasks/approvals) `< operator` (create/run agents/sessions/cancel/resume) `< reviewer` (approve/reject/reconcile) `< admin` (manage keys `/api/auth/keys`, `/api/ops/*`, `/api/workflows/sweep-leases`).
- **Tenant Isolation:** Authenticated queries enforce `tenant_id` scoping (`404` on cross-tenant resource IDs). Human approval actions record the authenticated `principal_id` as `approved_by`.
- **Fail-Closed Validation:** `ENVIRONMENT=staging` or `ENVIRONMENT=production` requires `AUTH_ENABLED=true`, valid JWT/bootstrap verifiers, a real `GEMINI_API_KEY`, and disables Swagger/OpenAPI docs unless `ENABLE_API_DOCS=true`.

### Metrics, Alerting & Periodic Watchdog

- `GET /metrics` — Prometheus exposition endpoint (use `METRICS_TOKEN` Bearer auth to allow DB-free scraping even during Postgres outages).
- `GET /api/ops/status` & `GET /api/ops/alerts` — Admin endpoints exposing HITL backlog, stale approval SLA breaches (`APPROVAL_SLA_SECONDS`), unresolved `UNKNOWN` tools, and deduplicated operational alerts (log + optional `ALERT_WEBHOOK_URL`).
- Background watchdog runs every `OPS_WATCHDOG_INTERVAL_SECONDS` (coordinated via PostgreSQL `pg_try_advisory_xact_lock`).

### Docker Compose Deployment

From the repository root:

```bash
# Start Postgres, run Alembic migrations, and start the non-root API container
docker compose up --build

# Include Prometheus monitoring profile
docker compose --profile monitoring up --build
```

### Verification & Regression Gates

```bash
# Inside backend/
uv run ruff check app tests evals
uv run pytest -q
TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/prospectiq uv run pytest -q tests/test_postgres_integration.py
uv run python -m evals.runner --compare-baseline evals/baselines/v1_baseline.json --fail-on-regression
```

---

## Autonomous Outreach, ICP Profiles, Campaigns & Streaming (Level 8)

### Pluggable Outreach Transports (`OUTREACH_CHANNEL`)

- `simulated` (default) logs dispatches locally without external network calls.
- `resend` dispatches via Resend HTTPS API forwarding `OutreachDispatch.idempotency_key` in `Idempotency-Key`.
- `smtp` dispatches via STARTTLS/authenticated SMTP cleanly off the async event loop.
- Enforce `OUTREACH_ALLOWED_RECIPIENT_DOMAINS` (or explicit `OUTREACH_ALLOW_ALL_DOMAINS=true` in `staging`/`production`) and query sent/failed history via `GET /api/outreach/dispatches`.

### Distributed Rate Limiting (`RATE_LIMIT_BACKEND=redis`)

- Configure `RATE_LIMIT_BACKEND=redis` and `REDIS_URL` for atomic sorted-set sliding-window quotas shared across API workers (`--workers > 1`), with fail-open fallback to the bounded in-memory limiter if Redis is transiently unreachable.

### Async Execution, SSE Telemetry, ICP Profiles, AE Briefs & Campaigns

- `POST /api/agent/run-async` & `POST /api/sessions/{session_id}/agent/run-async` — Enqueue runs (`202 Accepted`) and stream live checkpoints via authenticated DB-tailed SSE on `GET /api/tasks/{task_id}/events`.
- `POST/GET/DELETE /api/icp-profiles` & `GET /api/icp-profiles/defaults` — Manage tenant-scoped qualification criteria, value propositions, and outreach tone.
- `GET /api/sessions/{session_id}/brief` — Synthesize an Account Executive Brief (JSON or `?format=markdown`).
- `POST/GET /api/campaigns`, `GET /api/campaigns/{campaign_id}`, `POST /api/campaigns/{campaign_id}/cancel` — Run bounded concurrent multi-lead Investigate → Qualify → HITL Outreach campaigns.
