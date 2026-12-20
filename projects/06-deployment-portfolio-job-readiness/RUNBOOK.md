
# Operational Runbook — Phase 6

## Deployment Overview

Deployment: Local Docker Desktop with Linux containers.

| Setting | Value |
|---|---|
| Service | api |
| Docker image | phase6-multi-agent-rag-platform:local |
| Host URL | http://localhost:8001 |
| Container port | 8000 |
| Health endpoint | /health |
| API documentation | /docs |
| Ollama URL | host.docker.internal:11434 |

This is a local deployment, not a public cloud deployment.

## Prerequisites

- Docker Desktop with Linux containers.
- Docker Compose.
- Ollama running on the host.
- Required local Ollama models.

Verify:

```powershell
docker info --format '{{.OSType}}'
docker compose version
ollama list
```

## Environment Configuration

Create `.env` when it does not exist:

```powershell
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
}
```

The `.env` file must contain:

```dotenv
OLLAMA_BASE_URL=http://host.docker.internal:11434
```

Do not enter the dotenv assignment directly into PowerShell. Do not commit `.env`.

## Start Deployment

Run from the project root:

```powershell
docker compose config
docker compose up -d --build
docker compose ps
```

## Health Check

```powershell
Invoke-RestMethod -Uri "http://localhost:8001/health"
```

Expected response:

```json
{
  "status": "ok"
}
```

## API Documentation

Swagger UI:

http://localhost:8001/docs

OpenAPI:

http://localhost:8001/openapi.json

Available endpoints:

| Method | Endpoint |
|---|---|
| GET | /health |
| POST | /agents/query-plan |
| POST | /agents/evidence-analysis |
| POST | /agents/evidence-validation |

## Logs and Diagnostics

```powershell
docker compose ps
docker compose logs --tail 100 api
docker compose logs -f api
```

Press Ctrl+C to stop following logs. This does not stop the container.

## Restart and Rebuild

```powershell
docker compose restart api
docker compose up -d --build
```

After environment changes:

```powershell
docker compose up -d --force-recreate
```

## Stop Deployment

```powershell
docker compose down
```

## Automated Quality Checks

```powershell
python -m pytest -v
ruff check .
ruff format --check .
```

GitHub Actions workflow:

`.github/workflows/phase6-ci.yml`

GitHub Actions:

https://github.com/alamgirh-dev/ai-native-engineering/actions

## Operational Limitations

- Deployment runs locally through Docker Desktop.
- Ollama runs as a host service.
- API availability depends on Ollama and required local models.
- Container health does not prove semantic correctness of generated answers.
- Public cloud availability is not claimed.

## Verification Record

Previously verified:

- Docker Compose API container: healthy.
- Health endpoint: successful.
- Query Planner API: response received.
- Evidence Analyzer API: response received.
- Evidence Validator API: HTTP 200.
- Automated tests: 73 passed.
- Ruff lint and formatting: passed.
- GitHub Actions CI: success.
- CI commit: b11173e.
