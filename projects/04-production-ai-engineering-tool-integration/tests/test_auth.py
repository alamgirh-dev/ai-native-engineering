from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from production_ai_engineering_tool_integration.database import Base, get_db
from production_ai_engineering_tool_integration.main import app
from production_ai_engineering_tool_integration.models import Role, User
from production_ai_engineering_tool_integration.security import verify_password


@pytest.fixture
def auth_client():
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

    with test_session_factory() as session:
        session.add(Role(name="member", description="Test member role"))
        session.commit()

    def override_get_db():
        with test_session_factory() as session:
            yield session

    original_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as client:
            yield client, test_session_factory
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)
        Base.metadata.drop_all(test_engine)
        test_engine.dispose()


def test_register_normalizes_email_hashes_password_and_assigns_member(auth_client) -> None:
    client, session_factory = auth_client
    password = "test-password-for-registration"
    response = client.post(
        "/auth/register",
        json={"email": "Person@Example.com", "password": password},
    )

    assert response.status_code == 201
    assert response.json()["email"] == "person@example.com"
    assert "password_hash" not in response.json()

    with session_factory() as session:
        user = session.scalar(select(User).where(User.email == "person@example.com"))

        assert user is not None
        assert user.password_hash != password
        assert verify_password(password, user.password_hash)
        assert len(user.role_assignments) == 1
        assert user.role_assignments[0].role.name == "member"
        assert user.role_assignments[0].scope_type == "user"
        assert user.role_assignments[0].scope_id == str(user.id)


def test_register_rejects_duplicate_email(auth_client) -> None:
    client, _ = auth_client
    payload = {"email": "person@example.com", "password": "test-password-for-registration"}

    assert client.post("/auth/register", json=payload).status_code == 201
    response = client.post("/auth/register", json=payload)

    assert response.status_code == 409


def test_login_returns_token_and_me_returns_current_user(auth_client) -> None:
    client, _ = auth_client
    password = "test-password-for-registration"
    registration = client.post(
        "/auth/register",
        json={"email": "person@example.com", "password": password},
    )
    login = client.post(
        "/auth/token",
        json={"email": "PERSON@example.com", "password": password},
    )

    assert registration.status_code == 201
    assert login.status_code == 200
    assert login.json()["token_type"] == "bearer"

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {login.json()['access_token']}"},
    )

    assert response.status_code == 200
    assert response.json() == registration.json()


def test_login_rejects_wrong_password_and_profile_rejects_bad_tokens(auth_client) -> None:
    client, _ = auth_client
    client.post(
        "/auth/register",
        json={
            "email": "person@example.com",
            "password": "test-password-for-registration",
        },
    )

    wrong_password = client.post(
        "/auth/token",
        json={"email": "person@example.com", "password": "wrong-password"},
    )
    missing_token = client.get("/auth/me")
    malformed_token = client.get(
        "/auth/me",
        headers={"Authorization": "Bearer not-a-token"},
    )

    assert wrong_password.status_code == 401
    assert missing_token.status_code == 401
    assert malformed_token.status_code == 401


def test_inactive_user_cannot_use_access_token(auth_client) -> None:
    client, session_factory = auth_client
    registration = client.post(
        "/auth/register",
        json={
            "email": "person@example.com",
            "password": "test-password-for-registration",
        },
    )
    login = client.post(
        "/auth/token",
        json={
            "email": "person@example.com",
            "password": "test-password-for-registration",
        },
    )

    with session_factory() as session:
        user = session.get(User, UUID(registration.json()["id"]))
        assert user is not None
        user.is_active = False
        session.commit()

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {login.json()['access_token']}"},
    )

    assert response.status_code == 401


def test_registration_rejects_invalid_email_and_short_password(auth_client) -> None:
    client, _ = auth_client
    response = client.post(
        "/auth/register",
        json={"email": "not-an-email", "password": "short"},
    )

    assert response.status_code == 422


def test_registration_fails_closed_when_member_role_is_missing(auth_client) -> None:
    client, session_factory = auth_client

    with session_factory() as session:
        role = session.scalar(select(Role).where(Role.name == "member"))
        assert role is not None
        session.delete(role)
        session.commit()

    response = client.post(
        "/auth/register",
        json={
            "email": "person@example.com",
            "password": "test-password-for-registration",
        },
    )

    assert response.status_code == 503
