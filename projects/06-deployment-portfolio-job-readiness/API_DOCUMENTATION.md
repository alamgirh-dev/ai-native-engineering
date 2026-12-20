# API Documentation
## Production-Ready Multi-Agent RAG Platform

Base URL: `http://localhost:8001`

Interactive Swagger documentation: `/docs`

OpenAPI schema: `/openapi.json`

## 1. Health Endpoint

### GET /health

Checks application availability.

Response — 200:

```json
{
  "status": "ok"
}
```

## 2. Query Planning

### POST /agents/query-plan

Request:

```json
{
  "question": "What is the association between sleep duration and diabetes risk?"
}
```

Response — 200:

```json
{
  "query_plan": "Generated research query plan"
}
```

## 3. Evidence Analysis

### POST /agents/evidence-analysis

Request:

```json
{
  "research_question": "What is the association between sleep duration and diabetes risk?",
  "retrieved_evidence": "Study A reports an association between sleep duration and diabetes risk. Source: PMID-TEST-001"
}
```

Response — 200:

```json
{
  "analysis": "Generated evidence analysis"
}
```

## 4. Evidence Validation

### POST /agents/evidence-validation

Request:

```json
{
  "research_question": "What is the association between sleep duration and diabetes risk?",
  "retrieved_evidence": "Study A reports an association between sleep duration and diabetes risk. Source: PMID-TEST-001",
  "generated_analysis": "Study A reports an association between sleep duration and diabetes risk. Source: PMID-TEST-001"
}
```

Response — 200:

```json
{
  "validation_report": "Supported, unsupported and contradictory claim report with deterministic integrity checks"
}
```

## 5. Validation Rules

The request models require non-empty string values.

Invalid request data is rejected by FastAPI request validation.

Expected validation response for invalid request data: HTTP 422.

## 6. Error Handling

The application depends on the locally configured Ollama service.

Model-generation, connection or validation failures may prevent an agent request from completing.

Inspect the application container logs when an endpoint fails:

```powershell
docker compose logs --tail 100 api
```

## 7. Runtime Configuration

The Docker deployment uses:

```dotenv
OLLAMA_BASE_URL=http://host.docker.internal:11434
```

The environment value is loaded through Docker Compose.

## 8. API Testing

Swagger UI:

`http://localhost:8001/docs`

OpenAPI:

`http://localhost:8001/openapi.json`

The endpoint contracts are also covered by the project's automated API tests.