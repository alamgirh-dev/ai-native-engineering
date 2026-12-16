from fastapi import FastAPI

app = FastAPI(
    title="Phase 4 Production AI Engineering",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.get("/health/live", include_in_schema=False)
def health_live() -> dict[str, str]:
    return {"status": "ok"}
