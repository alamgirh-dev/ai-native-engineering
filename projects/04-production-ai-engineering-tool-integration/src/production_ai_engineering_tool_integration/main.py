from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from starlette.routing import Mount

from .approvals import router as approvals_router
from .auth import router as auth_router
from .database import engine
from .documents import router as documents_router
from .mcp_server import create_mcp_http_app, create_mcp_server
from .research_jobs import router as research_jobs_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    mcp_server = create_mcp_server()
    mcp_http_app = create_mcp_http_app(mcp_server)
    mcp_mount = Mount("/mcp", app=mcp_http_app)
    app.router.routes.append(mcp_mount)

    try:
        async with mcp_server.session_manager.run():
            yield
    finally:
        app.router.routes.remove(mcp_mount)


app = FastAPI(
    title="Phase 4 Production AI Engineering",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)

app.include_router(auth_router)
app.include_router(documents_router)
app.include_router(approvals_router)
app.include_router(research_jobs_router)


@app.get("/health/live", include_in_schema=False)
def health_live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready", include_in_schema=False)
def health_ready() -> dict[str, str]:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503,
            detail="database unavailable",
        ) from error

    return {"status": "ok"}
