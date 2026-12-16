from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from .database import SessionLocal
from .models import AuditEvent


def record_audit_event(
    *,
    event_type: str,
    outcome: str,
    actor_user_id: UUID | None = None,
    request_id: str | None = None,
    resource: str | None = None,
    action: str | None = None,
    resource_id: str | None = None,
    session: Session | None = None,
) -> None:
    event = AuditEvent(
        actor_user_id=actor_user_id,
        request_id=request_id or uuid4().hex,
        event_type=event_type,
        resource=resource,
        action=action,
        resource_id=resource_id,
        outcome=outcome,
    )

    if session is not None:
        session.add(event)
        return

    with SessionLocal.begin() as audit_session:
        audit_session.add(event)
