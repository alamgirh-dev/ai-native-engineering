from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from production_ai_engineering_tool_integration import approvals, audit, documents
from production_ai_engineering_tool_integration.database import Base, get_db
from production_ai_engineering_tool_integration.main import app
from production_ai_engineering_tool_integration.models import (
    ApprovalRequest,
    AuditEvent,
    Document,
    Role,
)


@pytest.fixture
def document_client(tmp_path, monkeypatch):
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
    monkeypatch.setattr(audit, "SessionLocal", test_session_factory)
    monkeypatch.setattr(
        approvals,
        "get_settings",
        lambda: SimpleNamespace(document_storage_dir=storage_dir),
    )

    with test_session_factory() as session:
        session.add(Role(name="member", description="Test member role"))
        session.commit()

    def override_get_db():
        with test_session_factory() as session:
            yield session

    storage_dir = tmp_path / "private-documents"
    monkeypatch.setattr(
        documents,
        "get_settings",
        lambda: SimpleNamespace(document_storage_dir=storage_dir),
    )

    original_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as client:
            yield client, test_session_factory, storage_dir
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)
        Base.metadata.drop_all(test_engine)
        test_engine.dispose()


def create_user_and_token(client: TestClient) -> tuple[str, UUID]:
    password = "test-password-for-document-upload"
    registration = client.post(
        "/auth/register",
        json={"email": "uploader@example.com", "password": password},
    )
    assert registration.status_code == 201

    login = client.post(
        "/auth/token",
        json={"email": "uploader@example.com", "password": password},
    )
    assert login.status_code == 200

    return login.json()["access_token"], UUID(registration.json()["id"])


def test_document_upload_requires_authentication(document_client) -> None:
    client, _, storage_dir = document_client

    response = client.post(
        "/documents",
        files={"upload": ("sample.md", b"# test\n", "text/markdown")},
    )

    assert response.status_code == 401
    assert not storage_dir.exists() or not any(storage_dir.iterdir())


@pytest.mark.parametrize(
    ("filename", "content", "expected_type"),
    [
        ("sample.pdf", b"%PDF-1.7\nsample", "application/pdf"),
        ("sample.txt", b"plain text\n", "text/plain"),
        ("sample.md", b"# Markdown\n", "text/markdown"),
    ],
)
def test_upload_stores_allowed_file_and_binds_owner(
    document_client,
    filename: str,
    content: bytes,
    expected_type: str,
) -> None:
    client, session_factory, storage_dir = document_client
    token, owner_id = create_user_and_token(client)

    response = client.post(
        "/documents",
        headers={"Authorization": f"Bearer {token}"},
        files={"upload": (filename, content, "application/octet-stream")},
    )

    assert response.status_code == 201
    assert response.json()["original_filename"] == filename
    assert response.json()["content_type"] == expected_type
    assert response.json()["size_bytes"] == len(content)
    assert "storage_key" not in response.json()

    with session_factory() as session:
        document = session.scalar(select(Document))

        assert document is not None
        event = session.scalar(select(AuditEvent))
        assert event is not None
        assert event.actor_user_id == owner_id
        assert event.request_id
        assert event.event_type == "document.upload"
        assert event.outcome == "succeeded"
        assert event.resource_id == str(document.id)
        assert document.owner_id == owner_id
        assert document.sha256 == response.json()["sha256"]
        assert (storage_dir / document.storage_key).read_bytes() == content
        assert list(storage_dir.iterdir()) == [storage_dir / document.storage_key]


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("sample.exe", b"not allowed"),
        ("fake.pdf", b"not a PDF"),
        ("invalid.txt", b"\xff"),
    ],
)
def test_upload_rejects_unsupported_or_invalid_content(
    document_client,
    filename: str,
    content: bytes,
) -> None:
    client, session_factory, storage_dir = document_client
    token, _ = create_user_and_token(client)

    response = client.post(
        "/documents",
        headers={"Authorization": f"Bearer {token}"},
        files={"upload": (filename, content, "application/octet-stream")},
    )

    assert response.status_code == 415
    assert not storage_dir.exists() or not any(storage_dir.iterdir())

    with session_factory() as session:
        event = session.scalar(select(AuditEvent))
        assert event is not None
        assert event.event_type == "document.upload"
        assert event.outcome == "failed"


def test_upload_rejects_file_over_10_mib(document_client) -> None:
    client, _, storage_dir = document_client
    token, _ = create_user_and_token(client)
    content = b"x" * (10 * 1024 * 1024 + 1)

    response = client.post(
        "/documents",
        headers={"Authorization": f"Bearer {token}"},
        files={"upload": ("large.txt", content, "text/plain")},
    )

    assert response.status_code == 413
    assert list(storage_dir.iterdir()) == []


def test_upload_cleans_up_after_storage_failure(
    document_client,
    monkeypatch,
) -> None:
    client, session_factory, storage_dir = document_client
    token, _ = create_user_and_token(client)
    original_open = Path.open

    def fail_document_write(path, *args, **kwargs):
        if path.parent == storage_dir and path.suffix == ".part":
            raise OSError("simulated storage failure")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_document_write)

    response = client.post(
        "/documents",
        headers={"Authorization": f"Bearer {token}"},
        files={"upload": ("sample.txt", b"sample text", "text/plain")},
    )

    assert response.status_code == 503
    assert list(storage_dir.iterdir()) == []

    with session_factory() as session:
        assert session.scalar(select(Document)) is None
        event = session.scalar(select(AuditEvent))
        assert event is not None
        assert event.event_type == "document.upload"
        assert event.outcome == "failed"


def test_upload_cleans_up_after_database_failure(
    document_client,
    monkeypatch,
) -> None:
    client, session_factory, storage_dir = document_client
    token, _ = create_user_and_token(client)
    original_commit = Session.commit

    def fail_document_commit(session: Session) -> None:
        if any(isinstance(item, Document) for item in session.identity_map.values()):
            raise SQLAlchemyError("simulated document commit failure")
        original_commit(session)

    monkeypatch.setattr(Session, "commit", fail_document_commit)

    response = client.post(
        "/documents",
        headers={"Authorization": f"Bearer {token}"},
        files={"upload": ("sample.txt", b"sample text", "text/plain")},
    )

    assert response.status_code == 503
    assert list(storage_dir.iterdir()) == []

    with session_factory() as session:
        assert session.scalar(select(Document)) is None
        event = session.scalar(select(AuditEvent))
        assert event is not None
        assert event.event_type == "document.upload"
        assert event.outcome == "failed"


def test_document_owner_can_download_uploaded_document(document_client) -> None:
    client, _, _ = document_client
    token, _ = create_user_and_token(client)
    content = b"# private test document\n"
    headers = {"Authorization": f"Bearer {token}"}

    uploaded = client.post(
        "/documents",
        headers=headers,
        files={"upload": ("sample.md", content, "text/markdown")},
    )
    assert uploaded.status_code == 201

    downloaded = client.get(
        f"/documents/{uploaded.json()['id']}",
        headers=headers,
    )

    assert downloaded.status_code == 200
    assert downloaded.content == content
    assert downloaded.headers["content-disposition"].startswith("attachment;")
    assert downloaded.headers["x-content-type-options"] == "nosniff"


def test_another_user_cannot_download_document(document_client) -> None:
    client, _, _ = document_client
    owner_token, _ = create_user_and_token(client)

    uploaded = client.post(
        "/documents",
        headers={"Authorization": f"Bearer {owner_token}"},
        files={"upload": ("sample.txt", b"owner document", "text/plain")},
    )
    assert uploaded.status_code == 201

    password = "test-password-for-second-user"
    registration = client.post(
        "/auth/register",
        json={"email": "second@example.com", "password": password},
    )
    assert registration.status_code == 201

    login = client.post(
        "/auth/token",
        json={"email": "second@example.com", "password": password},
    )
    assert login.status_code == 200

    response = client.get(
        f"/documents/{uploaded.json()['id']}",
        headers={"Authorization": f"Bearer {login.json()['access_token']}"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "document not found"}


def test_unknown_document_id_returns_not_found(document_client) -> None:
    client, _, _ = document_client
    token, _ = create_user_and_token(client)

    response = client.get(
        f"/documents/{uuid4()}",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "document not found"}


def test_download_returns_503_when_stored_file_is_missing(document_client) -> None:
    client, session_factory, storage_dir = document_client
    token, _ = create_user_and_token(client)
    headers = {"Authorization": f"Bearer {token}"}

    uploaded = client.post(
        "/documents",
        headers=headers,
        files={"upload": ("sample.txt", b"sample text", "text/plain")},
    )
    assert uploaded.status_code == 201

    document_id = UUID(uploaded.json()["id"])
    with session_factory() as session:
        document = session.scalar(select(Document).where(Document.id == document_id))
        assert document is not None
        storage_key = document.storage_key

    (storage_dir / storage_key).unlink()

    response = client.get(
        f"/documents/{document_id}",
        headers=headers,
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "document storage unavailable"}


def test_document_deletion_requires_owner_confirmation_and_audits(
    document_client,
) -> None:
    client, session_factory, storage_dir = document_client
    token, owner_id = create_user_and_token(client)
    headers = {"Authorization": f"Bearer {token}"}

    uploaded = client.post(
        "/documents",
        headers=headers,
        files={"upload": ("sample.txt", b"private text", "text/plain")},
    )
    assert uploaded.status_code == 201
    document_id = uploaded.json()["id"]

    requested = client.post(
        "/approvals/document-deletions",
        headers=headers,
        json={"document_id": document_id},
    )
    assert requested.status_code == 201
    assert requested.json()["status"] == "pending"
    approval_id = requested.json()["id"]

    with session_factory() as session:
        document = session.scalar(select(Document).where(Document.id == UUID(document_id)))
        assert document is not None
        storage_key = document.storage_key
    assert (storage_dir / storage_key).is_file()

    confirmed = client.post(
        f"/approvals/{approval_id}/confirm",
        headers=headers,
    )
    assert confirmed.status_code == 204
    assert not (storage_dir / storage_key).exists()

    with session_factory() as session:
        assert session.get(Document, UUID(document_id)) is None
        approval = session.get(ApprovalRequest, UUID(approval_id))
        assert approval is not None
        assert approval.requester_user_id == owner_id
        assert approval.approver_user_id == owner_id
        assert approval.status == "consumed"
        assert approval.approved_at is not None

        events = session.scalars(
            select(AuditEvent).where(AuditEvent.resource_id == document_id)
        ).all()
        assert {(event.event_type, event.outcome) for event in events} >= {
            ("document.delete.approval", "started"),
            ("document.delete.approval", "approved"),
            ("document.delete", "succeeded"),
        }


def test_expired_deletion_approval_does_not_delete_document(document_client) -> None:
    client, session_factory, storage_dir = document_client
    token, _ = create_user_and_token(client)
    headers = {"Authorization": f"Bearer {token}"}

    uploaded = client.post(
        "/documents",
        headers=headers,
        files={"upload": ("sample.txt", b"private text", "text/plain")},
    )
    document_id = uploaded.json()["id"]

    requested = client.post(
        "/approvals/document-deletions",
        headers=headers,
        json={"document_id": document_id},
    )
    approval_id = UUID(requested.json()["id"])

    with session_factory() as session:
        approval = session.get(ApprovalRequest, approval_id)
        assert approval is not None
        approval.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        session.commit()
        document = session.scalar(select(Document).where(Document.id == UUID(document_id)))
        assert document is not None
        storage_key = document.storage_key

    response = client.post(
        f"/approvals/{approval_id}/confirm",
        headers=headers,
    )

    assert response.status_code == 410
    assert (storage_dir / storage_key).is_file()

    with session_factory() as session:
        assert session.get(Document, UUID(document_id)) is not None
        approval = session.get(ApprovalRequest, approval_id)
        assert approval is not None
        assert approval.status == "expired"
        event = session.scalar(
            select(AuditEvent).where(
                AuditEvent.event_type == "document.delete.approval",
                AuditEvent.outcome == "denied",
            )
        )
        assert event is not None


def test_another_user_cannot_confirm_deletion_approval(document_client) -> None:
    client, session_factory, storage_dir = document_client
    owner_token, _ = create_user_and_token(client)
    owner_headers = {"Authorization": f"Bearer {owner_token}"}

    uploaded = client.post(
        "/documents",
        headers=owner_headers,
        files={"upload": ("sample.txt", b"private text", "text/plain")},
    )
    document_id = uploaded.json()["id"]

    requested = client.post(
        "/approvals/document-deletions",
        headers=owner_headers,
        json={"document_id": document_id},
    )
    approval_id = requested.json()["id"]

    password = "test-password-for-second-user"
    registration = client.post(
        "/auth/register",
        json={"email": "second@example.com", "password": password},
    )
    assert registration.status_code == 201
    login = client.post(
        "/auth/token",
        json={"email": "second@example.com", "password": password},
    )
    assert login.status_code == 200

    response = client.post(
        f"/approvals/{approval_id}/confirm",
        headers={"Authorization": f"Bearer {login.json()['access_token']}"},
    )

    assert response.status_code == 404

    with session_factory() as session:
        document = session.scalar(select(Document).where(Document.id == UUID(document_id)))
        assert document is not None
        assert (storage_dir / document.storage_key).is_file()


def test_owner_can_deny_deletion_approval_without_deleting_document(
    document_client,
) -> None:
    client, session_factory, storage_dir = document_client
    token, owner_id = create_user_and_token(client)
    headers = {"Authorization": f"Bearer {token}"}

    uploaded = client.post(
        "/documents",
        headers=headers,
        files={"upload": ("sample.txt", b"private text", "text/plain")},
    )
    document_id = uploaded.json()["id"]

    requested = client.post(
        "/approvals/document-deletions",
        headers=headers,
        json={"document_id": document_id},
    )
    approval_id = requested.json()["id"]

    with session_factory() as session:
        document = session.scalar(select(Document).where(Document.id == UUID(document_id)))
        assert document is not None
        storage_key = document.storage_key

    denied = client.post(
        f"/approvals/{approval_id}/deny",
        headers=headers,
    )

    assert denied.status_code == 204
    assert (storage_dir / storage_key).is_file()

    with session_factory() as session:
        assert session.get(Document, UUID(document_id)) is not None
        approval = session.get(ApprovalRequest, UUID(approval_id))
        assert approval is not None
        assert approval.status == "denied"
        assert approval.approver_user_id == owner_id
        event = session.scalar(
            select(AuditEvent).where(
                AuditEvent.event_type == "document.delete.approval",
                AuditEvent.action == "deny",
                AuditEvent.outcome == "denied",
            )
        )
        assert event is not None

    confirm = client.post(
        f"/approvals/{approval_id}/confirm",
        headers=headers,
    )
    assert confirm.status_code == 409
