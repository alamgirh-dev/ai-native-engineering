import json
import logging
from uuid import UUID, uuid4

import httpx
from mcp.server.auth.middleware.auth_context import (
    AuthContextMiddleware,
    get_access_token,
)
from mcp.server.auth.middleware.bearer_auth import (
    AuthenticatedUser,
    BearerAuthBackend,
)
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import selectinload
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .audit import record_audit_event
from .authorization import has_permission
from .crossref import CrossrefAPIError, CrossrefWork, search_works
from .database import SessionLocal
from .mcp_auth import ApplicationTokenVerifier
from .models import Document, Role, User, UserRole

logger = logging.getLogger(__name__)


def _authenticated_user_id() -> UUID:
    access_token = get_access_token()
    if access_token is None or access_token.subject is None:
        raise ToolError("Authentication required")

    try:
        return UUID(access_token.subject)
    except ValueError as error:
        raise ToolError("Invalid authenticated user") from error


def _require_mcp_permission(user_id: UUID, resource: str, action: str) -> None:
    with SessionLocal() as session:
        user = session.scalar(
            select(User)
            .options(
                selectinload(User.role_assignments)
                .selectinload(UserRole.role)
                .selectinload(Role.permissions)
            )
            .where(User.id == user_id)
        )
        permitted = user is not None and has_permission(
            user,
            resource,
            action,
            scope_type="user",
            scope_id=str(user_id),
        )

    if not permitted:
        if user is not None:
            _record_mcp_audit_event(
                user_id,
                uuid4().hex,
                event_type="mcp.authorization.denied",
                outcome="denied",
                resource=resource,
                action=action,
            )
        raise ToolError("Insufficient permissions")


def _list_document_metadata(
    user_id: UUID,
    *,
    event_type: str,
    action: str,
) -> list[dict[str, str | int]]:
    request_id = uuid4().hex
    with SessionLocal.begin() as session:
        documents = session.scalars(
            select(Document)
            .where(Document.owner_id == user_id)
            .order_by(Document.created_at.desc())
        ).all()

        result = [
            {
                "id": str(document.id),
                "filename": document.original_filename,
                "content_type": document.content_type,
                "size_bytes": document.size_bytes,
                "created_at": document.created_at.isoformat(),
            }
            for document in documents
        ]
        record_audit_event(
            session=session,
            actor_user_id=user_id,
            request_id=request_id,
            event_type=event_type,
            outcome="succeeded",
            resource="documents",
            action=action,
        )

    return result


def _record_mcp_audit_event(
    actor_user_id: UUID,
    request_id: str,
    *,
    event_type: str,
    outcome: str,
    resource: str,
    action: str,
) -> None:
    try:
        with SessionLocal.begin() as session:
            record_audit_event(
                session=session,
                actor_user_id=actor_user_id,
                request_id=request_id,
                event_type=event_type,
                outcome=outcome,
                resource=resource,
                action=action,
            )
    except SQLAlchemyError as error:
        logger.exception("Could not record MCP audit event")
        raise ToolError("Audit logging unavailable") from error


def list_my_documents() -> list[dict[str, str | int]]:
    """List metadata for documents owned by the authenticated user."""
    user_id = _authenticated_user_id()
    _require_mcp_permission(user_id, "documents", "read")
    return _list_document_metadata(
        user_id,
        event_type="mcp.tool.documents.list",
        action="list",
    )
    return _list_document_metadata(
        _authenticated_user_id(),
        event_type="mcp.tool.documents.list",
        action="list",
    )


def read_my_documents_resource() -> str:
    """Read metadata for documents owned by the authenticated user."""
    user_id = _authenticated_user_id()
    _require_mcp_permission(user_id, "documents", "read")
    result = _list_document_metadata(
        user_id,
        event_type="mcp.resource.documents.read",
        action="read",
    )
    return json.dumps(result)
    result = _list_document_metadata(
        _authenticated_user_id(),
        event_type="mcp.resource.documents.read",
        action="read",
    )
    return json.dumps(result)


async def search_crossref(
    query: str,
    limit: int = 5,
) -> list[CrossrefWork]:
    """Search Crossref for scholarly works; returns metadata only."""
    user_id = _authenticated_user_id()
    request_id = uuid4().hex

    try:
        results = await search_works(
            query,
            limit=limit,
            user_id=str(user_id),
        )
    except (ValueError, httpx.HTTPError, CrossrefAPIError) as error:
        _record_mcp_audit_event(
            user_id,
            request_id,
            event_type="mcp.tool.crossref.search",
            outcome="failed",
            resource="crossref",
            action="search",
        )
        raise ToolError("Crossref search failed") from error

    _record_mcp_audit_event(
        user_id,
        request_id,
        event_type="mcp.tool.crossref.search",
        outcome="succeeded",
        resource="crossref",
        action="search",
    )
    return results


def create_mcp_server() -> FastMCP:
    server = FastMCP(
        "Phase 4 Document Tools",
        json_response=True,
        stateless_http=True,
        streamable_http_path="/",
    )
    server.tool()(list_my_documents)
    server.tool()(search_crossref)
    server.resource(
        "documents://mine",
        name="my_documents",
        description="Metadata for documents owned by the authenticated user.",
    )(read_my_documents_resource)
    return server


class RequireAuthenticatedMCP:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        if not isinstance(scope.get("user"), AuthenticatedUser):
            response = JSONResponse(
                {"detail": "authentication required"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


def create_mcp_http_app(server: FastMCP) -> ASGIApp:
    app = server.streamable_http_app()
    app = RequireAuthenticatedMCP(app)
    app = AuthContextMiddleware(app)
    return AuthenticationMiddleware(
        app,
        backend=BearerAuthBackend(ApplicationTokenVerifier()),
    )
