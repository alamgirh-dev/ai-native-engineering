from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from .auth import get_current_user
from .models import User


def has_permission(
    user: User,
    resource: str,
    action: str,
    *,
    scope_type: str,
    scope_id: str,
) -> bool:
    return any(
        permission.resource == resource
        and permission.action == action
        and (
            (assignment.scope_type == "global" and assignment.scope_id == "*")
            or (assignment.scope_type == scope_type and assignment.scope_id == scope_id)
        )
        for assignment in user.role_assignments
        for permission in assignment.role.permissions
    )


def require_permission(
    resource: str,
    action: str,
    *,
    scope_type: str = "user",
    scope_id_parameter: str | None = None,
) -> Callable[..., User]:
    def check_permission(
        request: Request,
        current_user: Annotated[User, Depends(get_current_user)],
    ) -> User:
        if scope_id_parameter is None:
            requested_scope_type = scope_type
            requested_scope_id = str(current_user.id) if scope_type == "user" else "*"
        else:
            path_scope_id = request.path_params.get(scope_id_parameter)
            if path_scope_id is None:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="insufficient permissions",
                )
            requested_scope_type = scope_type
            requested_scope_id = str(path_scope_id)

        if not has_permission(
            current_user,
            resource,
            action,
            scope_type=requested_scope_type,
            scope_id=requested_scope_id,
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="insufficient permissions",
            )

        return current_user

    return check_permission
