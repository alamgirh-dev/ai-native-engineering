"""grant member document read permission

Revision ID: e4b7f36a1c92
Revises: cf00cc5bb674
"""

from typing import Sequence, Union
from uuid import UUID

import sqlalchemy as sa
from alembic import op

revision: str = "e4b7f36a1c92"
down_revision: Union[str, Sequence[str], None] = "cf00cc5bb674"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_MEMBER_ROLE_ID = UUID("8e859601-75c4-5c0e-b3a1-9c54870b502e")
_PERMISSION_ID = UUID("c6de2b50-39c4-4f4e-9f45-e09029a2d603")

_PERMISSIONS = sa.table(
    "permissions",
    sa.column("id", sa.Uuid(as_uuid=True)),
    sa.column("resource", sa.String(length=64)),
    sa.column("action", sa.String(length=64)),
    sa.column("description", sa.String(length=255)),
)
_ROLE_PERMISSIONS = sa.table(
    "role_permissions",
    sa.column("role_id", sa.Uuid(as_uuid=True)),
    sa.column("permission_id", sa.Uuid(as_uuid=True)),
)


def upgrade() -> None:
    op.bulk_insert(
        _PERMISSIONS,
        [
            {
                "id": _PERMISSION_ID,
                "resource": "documents",
                "action": "read",
                "description": "Read metadata for documents in the assigned user scope.",
            }
        ],
    )
    op.bulk_insert(
        _ROLE_PERMISSIONS,
        [{"role_id": _MEMBER_ROLE_ID, "permission_id": _PERMISSION_ID}],
    )


def downgrade() -> None:
    op.execute(
        _ROLE_PERMISSIONS.delete().where(
            _ROLE_PERMISSIONS.c.role_id == _MEMBER_ROLE_ID,
            _ROLE_PERMISSIONS.c.permission_id == _PERMISSION_ID,
        )
    )
    op.execute(_PERMISSIONS.delete().where(_PERMISSIONS.c.id == _PERMISSION_ID))
