from uuid import uuid4

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from production_ai_engineering_tool_integration.auth import get_current_user
from production_ai_engineering_tool_integration.authorization import (
    has_permission,
    require_permission,
)
from production_ai_engineering_tool_integration.models import Permission, Role, User, UserRole


def make_user_with_permission(
    scope_type: str,
    scope_id: str,
    *,
    resource: str = "documents",
    action: str = "read",
) -> User:
    role = Role(name="reader")
    role.permissions.append(Permission(resource=resource, action=action))

    user = User(email="reader@example.com", password_hash="unused-hash")
    user.role_assignments.append(UserRole(role=role, scope_type=scope_type, scope_id=scope_id))
    return user


def make_document_client(user: User) -> TestClient:
    test_app = FastAPI()
    test_app.dependency_overrides[get_current_user] = lambda: user
    permission_check = require_permission(
        "documents",
        "read",
        scope_type="document",
        scope_id_parameter="document_id",
    )

    @test_app.get("/documents/{document_id}")
    def read_document(
        document_id: str,
        current_user: User = Depends(permission_check),
    ) -> dict[str, str]:
        return {"document_id": document_id}

    return TestClient(test_app)


def make_default_scope_client(
    user: User,
    *,
    scope_type: str = "user",
) -> TestClient:
    test_app = FastAPI()
    test_app.dependency_overrides[get_current_user] = lambda: user
    permission_check = require_permission(
        "documents",
        "read",
        scope_type=scope_type,
    )

    @test_app.get("/documents")
    def list_documents(
        current_user: User = Depends(permission_check),
    ) -> dict[str, str]:
        return {"user_id": str(current_user.id)}

    return TestClient(test_app)


def test_global_assignment_grants_permission_for_a_document() -> None:
    user = make_user_with_permission("global", "*")

    assert has_permission(
        user,
        "documents",
        "read",
        scope_type="document",
        scope_id="doc-1",
    )


def test_scoped_assignment_grants_only_its_exact_scope() -> None:
    user = make_user_with_permission("document", "doc-1")

    assert has_permission(
        user,
        "documents",
        "read",
        scope_type="document",
        scope_id="doc-1",
    )
    assert not has_permission(
        user,
        "documents",
        "read",
        scope_type="document",
        scope_id="doc-2",
    )


def test_permission_requires_matching_resource_and_action() -> None:
    user = make_user_with_permission("global", "*")

    assert not has_permission(
        user,
        "documents",
        "delete",
        scope_type="document",
        scope_id="doc-1",
    )
    assert not has_permission(
        user,
        "users",
        "read",
        scope_type="document",
        scope_id="doc-1",
    )


def test_permission_dependency_allows_and_denies_by_path_scope() -> None:
    user = make_user_with_permission("document", "doc-1")

    with make_document_client(user) as client:
        allowed = client.get("/documents/doc-1")
        denied = client.get("/documents/doc-2")

    assert allowed.status_code == 200
    assert denied.status_code == 403
    assert denied.json() == {"detail": "insufficient permissions"}


def test_default_permission_dependency_uses_current_user_scope() -> None:
    user = make_user_with_permission("user", "placeholder")
    user.id = uuid4()
    assignment = user.role_assignments[0]
    assignment.scope_id = str(user.id)

    with make_default_scope_client(user) as client:
        allowed = client.get("/documents")
        assignment.scope_id = str(uuid4())
        denied = client.get("/documents")

    assert allowed.status_code == 200
    assert denied.status_code == 403


def test_permission_dependency_allows_explicit_global_scope() -> None:
    user = make_user_with_permission("global", "*")

    with make_default_scope_client(user, scope_type="global") as client:
        response = client.get("/documents")

    assert response.status_code == 200
