import asyncio
import json
from datetime import datetime, timezone

import httpx
import pytest
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from production_ai_engineering_tool_integration import mcp_server
from production_ai_engineering_tool_integration.database import Base
from production_ai_engineering_tool_integration.models import (
    AuditEvent,
    Document,
    Permission,
    Role,
    User,
    UserRole,
)


@pytest.fixture
def mcp_session_factory(monkeypatch):
    test_engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(test_engine)
    test_session_factory = sessionmaker(
        bind=test_engine,
        autoflush=False,
        expire_on_commit=False,
    )
    monkeypatch.setattr(mcp_server, "SessionLocal", test_session_factory)

    yield test_session_factory

    Base.metadata.drop_all(test_engine)
    test_engine.dispose()


def test_list_my_documents_is_owner_scoped_and_audited(mcp_session_factory) -> None:
    with mcp_session_factory() as session:
        owner = User(email="owner@example.com", password_hash="test")
        other_user = User(email="other@example.com", password_hash="test")
        session.add_all([owner, other_user])
        session.flush()

        owner_id = owner.id
        document_reader = Role(
            name="member",
            permissions=[Permission(resource="documents", action="read")],
        )
        owner.role_assignments.append(
            UserRole(
                role=document_reader,
                scope_type="user",
                scope_id=str(owner_id),
            )
        )
        session.add_all(
            [
                Document(
                    owner_id=owner.id,
                    original_filename="owner.txt",
                    content_type="text/plain",
                    size_bytes=5,
                    sha256="a" * 64,
                    created_at=datetime.now(timezone.utc),
                ),
                Document(
                    owner_id=other_user.id,
                    original_filename="other.txt",
                    content_type="text/plain",
                    size_bytes=5,
                    sha256="b" * 64,
                    created_at=datetime.now(timezone.utc),
                ),
            ]
        )
        session.commit()

    access_token = AccessToken(
        token="test-token",
        client_id=str(owner_id),
        scopes=[],
        subject=str(owner_id),
    )
    context_token = auth_context_var.set(AuthenticatedUser(access_token))

    try:
        result = mcp_server.list_my_documents()
        resource_result = mcp_server.read_my_documents_resource()
    finally:
        auth_context_var.reset(context_token)

    assert [document["filename"] for document in result] == ["owner.txt"]
    assert json.loads(resource_result) == result

    with mcp_session_factory() as session:
        events = session.scalars(select(AuditEvent).order_by(AuditEvent.event_type)).all()
        assert [event.event_type for event in events] == [
            "mcp.resource.documents.read",
            "mcp.tool.documents.list",
        ]
        assert all(event.actor_user_id == owner_id for event in events)
        assert all(event.outcome == "succeeded" for event in events)


def test_search_crossref_audits_success(mcp_session_factory, monkeypatch) -> None:
    with mcp_session_factory() as session:
        user = User(email="researcher@example.com", password_hash="test")
        session.add(user)
        session.commit()
        user_id = user.id

    expected = [
        {
            "doi": "10.1234/example",
            "title": "AI Engineering",
            "authors": ["Jane Doe"],
            "year": 2024,
            "url": "https://doi.org/10.1234/example",
        }
    ]
    expected_user_id = str(user_id)

    async def fake_search(query: str, *, limit: int, user_id: str):
        assert query == "AI engineering"
        assert limit == 2
        assert user_id == expected_user_id
        return expected

    monkeypatch.setattr(mcp_server, "search_works", fake_search)
    context_token = auth_context_var.set(
        AuthenticatedUser(
            AccessToken(
                token="test-token",
                client_id=str(user_id),
                scopes=[],
                subject=str(user_id),
            )
        )
    )

    try:
        result = asyncio.run(mcp_server.search_crossref("AI engineering", limit=2))
    finally:
        auth_context_var.reset(context_token)

    assert result == expected

    with mcp_session_factory() as session:
        event = session.scalar(select(AuditEvent))
        assert event is not None
        assert event.actor_user_id == user_id
        assert event.event_type == "mcp.tool.crossref.search"
        assert event.outcome == "succeeded"


def test_search_crossref_audits_failure(mcp_session_factory, monkeypatch) -> None:
    with mcp_session_factory() as session:
        user = User(email="researcher@example.com", password_hash="test")
        session.add(user)
        session.commit()
        user_id = user.id

    async def fail_search(query: str, *, limit: int, user_id: str):
        raise httpx.ReadTimeout("simulated timeout")

    monkeypatch.setattr(mcp_server, "search_works", fail_search)
    context_token = auth_context_var.set(
        AuthenticatedUser(
            AccessToken(
                token="test-token",
                client_id=str(user_id),
                scopes=[],
                subject=str(user_id),
            )
        )
    )

    try:
        with pytest.raises(mcp_server.ToolError, match="Crossref search failed"):
            asyncio.run(mcp_server.search_crossref("AI engineering"))
    finally:
        auth_context_var.reset(context_token)

    with mcp_session_factory() as session:
        event = session.scalar(select(AuditEvent))
        assert event is not None
        assert event.actor_user_id == user_id
        assert event.event_type == "mcp.tool.crossref.search"
        assert event.outcome == "failed"


def test_list_my_documents_denies_missing_permission_and_audits(
    mcp_session_factory,
) -> None:
    with mcp_session_factory() as session:
        user = User(email="no-access@example.com", password_hash="test")
        session.add(user)
        session.commit()
        user_id = user.id

    access_token = AccessToken(
        token="test-token",
        client_id=str(user_id),
        scopes=[],
        subject=str(user_id),
    )
    context_token = auth_context_var.set(AuthenticatedUser(access_token))

    try:
        with pytest.raises(mcp_server.ToolError, match="Insufficient permissions"):
            mcp_server.list_my_documents()
    finally:
        auth_context_var.reset(context_token)

    with mcp_session_factory() as session:
        event = session.scalar(select(AuditEvent))
        assert event is not None
        assert event.actor_user_id == user_id
        assert event.event_type == "mcp.authorization.denied"
        assert event.resource == "documents"
        assert event.action == "read"
        assert event.outcome == "denied"
