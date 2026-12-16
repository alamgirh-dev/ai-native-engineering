import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from .audit import record_audit_event
from .auth import get_current_user
from .database import get_db
from .models import ApprovalRequest, Document, User
from .settings import get_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/approvals", tags=["approvals"])


class DocumentDeletionRequest(BaseModel):
    document_id: UUID


class ApprovalResponse(BaseModel):
    id: UUID
    status: str
    expires_at: datetime


def _record_failed_action(
    *,
    actor_user_id: UUID,
    request_id: str,
    event_type: str,
    action: str,
    resource_id: str,
) -> None:
    try:
        record_audit_event(
            actor_user_id=actor_user_id,
            request_id=request_id,
            event_type=event_type,
            outcome="failed",
            resource="documents",
            action=action,
            resource_id=resource_id,
        )
    except SQLAlchemyError as error:
        logger.exception("Could not audit failed document deletion")
        raise HTTPException(
            status_code=503,
            detail="audit service unavailable",
        ) from error


@router.post(
    "/document-deletions",
    response_model=ApprovalResponse,
    status_code=status.HTTP_201_CREATED,
)
def request_document_deletion(
    request: DocumentDeletionRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> ApprovalResponse:
    document = db.scalar(
        select(Document).where(
            Document.id == request.document_id,
            Document.owner_id == current_user.id,
        )
    )
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")

    request_id = uuid4().hex
    approval = ApprovalRequest(
        requester_user_id=current_user.id,
        action="delete",
        resource="documents",
        resource_id=str(document.id),
        status="pending",
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
    )
    db.add(approval)
    record_audit_event(
        session=db,
        actor_user_id=current_user.id,
        request_id=request_id,
        event_type="document.delete.approval",
        outcome="started",
        resource="documents",
        action="request",
        resource_id=str(document.id),
    )

    try:
        db.commit()
        db.refresh(approval)
    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Could not create document deletion approval")
        _record_failed_action(
            actor_user_id=current_user.id,
            request_id=request_id,
            event_type="document.delete.approval",
            action="request",
            resource_id=str(document.id),
        )
        raise HTTPException(
            status_code=503,
            detail="approval service unavailable",
        ) from error

    return ApprovalResponse(
        id=approval.id,
        status=approval.status,
        expires_at=approval.expires_at,
    )


@router.post(
    "/{approval_id}/deny",
    status_code=status.HTTP_204_NO_CONTENT,
)
def deny_document_deletion(
    approval_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> Response:
    approval = db.scalar(
        select(ApprovalRequest).where(
            ApprovalRequest.id == approval_id,
            ApprovalRequest.requester_user_id == current_user.id,
        )
    )
    if approval is None:
        raise HTTPException(status_code=404, detail="approval request not found")
    if (
        approval.action != "delete"
        or approval.resource != "documents"
        or approval.status != "pending"
    ):
        raise HTTPException(status_code=409, detail="approval request is not pending")

    now = datetime.now(timezone.utc)
    expires_at = approval.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)

    expired = expires_at <= now
    approval.status = "expired" if expired else "denied"
    if not expired:
        approval.approver_user_id = current_user.id

    request_id = uuid4().hex
    record_audit_event(
        session=db,
        actor_user_id=current_user.id,
        request_id=request_id,
        event_type="document.delete.approval",
        outcome="denied",
        resource="documents",
        action="expire" if expired else "deny",
        resource_id=approval.resource_id,
    )

    try:
        db.commit()
    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Could not deny document deletion approval")
        _record_failed_action(
            actor_user_id=current_user.id,
            request_id=request_id,
            event_type="document.delete.approval",
            action="deny",
            resource_id=approval.resource_id,
        )
        raise HTTPException(
            status_code=503,
            detail="approval service unavailable",
        ) from error

    if expired:
        raise HTTPException(status_code=410, detail="approval request expired")

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{approval_id}/confirm",
    status_code=status.HTTP_204_NO_CONTENT,
)
def confirm_document_deletion(
    approval_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> Response:
    approval = db.scalar(
        select(ApprovalRequest).where(
            ApprovalRequest.id == approval_id,
            ApprovalRequest.requester_user_id == current_user.id,
        )
    )
    if approval is None:
        raise HTTPException(status_code=404, detail="approval request not found")
    if (
        approval.action != "delete"
        or approval.resource != "documents"
        or approval.status != "pending"
    ):
        raise HTTPException(status_code=409, detail="approval request is not pending")

    now = datetime.now(timezone.utc)
    expires_at = approval.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= now:
        approval.status = "expired"
        record_audit_event(
            session=db,
            actor_user_id=current_user.id,
            request_id=uuid4().hex,
            event_type="document.delete.approval",
            outcome="denied",
            resource="documents",
            action="confirm",
            resource_id=approval.resource_id,
        )
        db.commit()
        raise HTTPException(status_code=410, detail="approval request expired")

    document_id = UUID(approval.resource_id)
    document = db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.owner_id == current_user.id,
        )
    )
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    if re.fullmatch(r"[0-9a-f]{32}", document.storage_key) is None:
        raise HTTPException(status_code=503, detail="document storage unavailable")

    file_path = get_settings().document_storage_dir / document.storage_key
    if not file_path.is_file():
        raise HTTPException(status_code=503, detail="document storage unavailable")

    quarantine_path = file_path.with_name(f".{file_path.name}.{uuid4().hex}.deleting")
    request_id = uuid4().hex

    try:
        file_path.replace(quarantine_path)
    except OSError as error:
        logger.exception("Could not stage document for deletion")
        _record_failed_action(
            actor_user_id=current_user.id,
            request_id=request_id,
            event_type="document.delete",
            action="delete",
            resource_id=str(document.id),
        )
        raise HTTPException(
            status_code=503,
            detail="document storage unavailable",
        ) from error

    try:
        approval.approver_user_id = current_user.id
        approval.approved_at = now
        approval.status = "consumed"
        db.delete(document)
        record_audit_event(
            session=db,
            actor_user_id=current_user.id,
            request_id=request_id,
            event_type="document.delete.approval",
            outcome="approved",
            resource="documents",
            action="confirm",
            resource_id=str(document.id),
        )
        record_audit_event(
            session=db,
            actor_user_id=current_user.id,
            request_id=request_id,
            event_type="document.delete",
            outcome="succeeded",
            resource="documents",
            action="delete",
            resource_id=str(document.id),
        )
        db.commit()
    except SQLAlchemyError as error:
        db.rollback()
        try:
            quarantine_path.replace(file_path)
        except OSError:
            logger.exception("Could not restore document after deletion failure")
        logger.exception("Could not delete approved document")
        _record_failed_action(
            actor_user_id=current_user.id,
            request_id=request_id,
            event_type="document.delete",
            action="delete",
            resource_id=str(document.id),
        )
        raise HTTPException(
            status_code=503,
            detail="document deletion unavailable",
        ) from error

    try:
        quarantine_path.unlink()
    except OSError as error:
        logger.exception("Document was deleted but storage cleanup failed")
        _record_failed_action(
            actor_user_id=current_user.id,
            request_id=request_id,
            event_type="document.delete.cleanup",
            action="cleanup",
            resource_id=str(document.id),
        )
        raise HTTPException(
            status_code=503,
            detail="document deleted but storage cleanup incomplete",
        ) from error

    return Response(status_code=status.HTTP_204_NO_CONTENT)
