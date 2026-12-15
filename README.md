# ProspectIQ

**Autonomous AI Sales Intelligence & Outreach Platform**

ProspectIQ takes target companies or prospective leads, autonomously researches their offerings and market position, qualifies lead fit using concrete supporting evidence, drafts hyper-personalized outreach, pauses for human review and approval, and dispatches messages across selected channels.

## Demo

[Watch the walkthrough video](prospectiq-walkthrough.mp4) (2:24, 1920x1080). It shows the web dashboard running locally against the FastAPI backend:

1. Sign in and review the dashboard: active sessions, pending approvals and campaigns.
2. Create an ICP profile with custom qualification criteria and an outreach tone.
3. Launch a batch campaign and watch the agent research a lead live over SSE: web search, page fetch and ICP fit evaluation.
4. Open a finished lead's session: qualification scorecard, the tool audit for each step, and the cited evidence.
5. Review an outreach draft in the human-in-the-loop approval queue.
6. Check the outreach dispatch log, then the ops page: backlog health, alerts, API keys and users.

Outreach in the demo goes through the simulated channel, so no email is sent.

## Milestones

ProspectIQ was built across 8 production-grade milestones:

- **Level 1: Direct LLM Engine** (Parameters, streaming, timeouts, retries, truncation detection, structured outputs, structured logs)
- **Level 2: Research & Retrieval** (Search, extraction, ranking, verifiable citations, evidence insufficiency handling)
- **Level 3: Tool-Using Agent** (Deterministic schemas, permissions, safety sandboxes, automated tests)
- **Level 4: Stateful Memory** (PostgreSQL task state persistence, restart resilience, multi-turn memory)
- **Level 5: Durable Workflows** (Human-in-the-loop approval pause/resume, failure recovery, idempotent sends)
- **Level 6: Tracing & Evals** (Langfuse tracing, golden evaluation dataset, regression benchmarks)
- **Level 7: Production Hardening** (FastAPI service, AuthN/Z, Docker, CI/CD, operational alerts)
- **Level 8: Capstone ProspectIQ** (Resend/SMTP outreach, Redis rate limiting, ICP profiles, AE briefs, batch campaigns, SSE streaming, React/TypeScript web dashboard)

---

## Monorepo Packages

- [**backend/**](backend/README.md): FastAPI service, Google Gemini LLM integration, autonomous prospecting & outreach engine, Redis rate limiting, and PostgreSQL persistence.
- [**frontend/**](frontend/): React 19 + TypeScript + Vite + Tailwind web dashboard for single/batch prospecting, live SSE timelines, evidence & AE brief inspection, HITL outreach approval/editing, and admin ops.
- [**monitoring/**](monitoring/): Prometheus scrape config and Grafana dashboards, started with the `monitoring` Compose profile.

## Full-Stack Quick Start (Docker Compose)

```bash
# Start PostgreSQL, Redis, Alembic migrations, API (:8000), and Nginx Frontend (:3000)
docker compose up --build

# Include Prometheus (:9090) & Grafana (:3001) monitoring stack
docker compose --profile monitoring up --build
```

## Local Development

**Backend:** virtual environment, environment variables, server start, tests and the API reference are in [backend/README.md](backend/README.md).

**Frontend:** with the API running on `:8000`:

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173, proxies /api, /health and /ready to :8000

npm test           # Vitest
npm run lint
npm run typecheck
```

## Signing In

Docker Compose starts the API with `AUTH_ENABLED=false` by default, so the dashboard opens without a sign-in.

With `AUTH_ENABLED=true` (the default outside Compose), create the first admin once, while no users exist yet. Staging and production also require `AUTH_ENABLED=true` and a `JWT_SECRET_KEY` to sign dashboard sessions.

```bash
curl -X POST http://localhost:8000/api/auth/create-admin \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "<at least 8 characters>"}'
```

After that, sign in on the dashboard with a username and password or an API key. Admins add users and API keys from the **Ops & Keys** page.

---

## Further Reading

- [CLAUDE.md](CLAUDE.md): guidelines AI coding agents follow when changing this repo.
- [RESEARCH_API_REVIEW.md](RESEARCH_API_REVIEW.md): architectural review of the Level 2 research API (search, extraction, ranking, citations).
