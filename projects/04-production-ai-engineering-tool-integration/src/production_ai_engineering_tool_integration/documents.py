import codecs
import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from .audit import record_audit_event
from .auth import get_current_user
from .database import get_db
from .models import Document, User
from .settings import get_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
CHUNK_SIZE = 64 * 1024
ALLOWED_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


class DocumentResponse(BaseModel):
    id: str
    original_filename: str
    content_type: str
    size_bytes: int
    sha256: str
    created_at: datetime


def _remove_files(*paths: Path | None) -> None:
    for path in paths:
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove incomplete document file")


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    upload: Annotated[UploadFile, File()],
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> DocumentResponse:
    temp_path: Path | None = None
    final_path: Path | None = None
    request_id = uuid4().hex
    try:
        filename = (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
        if (
            not filename
            or len(filename) > 255
            or any(ord(character) < 32 for character in filename)
        ):
            raise HTTPException(status_code=400, detail="invalid filename")

        extension = Path(filename).suffix.casefold()
        content_type = ALLOWED_TYPES.get(extension)
        if content_type is None:
            raise HTTPException(status_code=415, detail="unsupported document type")

        settings = get_settings()
        storage_key = uuid4().hex
        temp_path = settings.document_storage_dir / f".{storage_key}.part"
        final_path = settings.document_storage_dir / storage_key

        digest = hashlib.sha256()
        size_bytes = 0
        prefix = bytearray()
        decoder = None if extension == ".pdf" else codecs.getincrementaldecoder("utf-8")()

        settings.document_storage_dir.mkdir(parents=True, exist_ok=True)
        with temp_path.open("xb") as stored_file:
            while True:
                chunk = await upload.read(CHUNK_SIZE)
                if not chunk:
                    break

                size_bytes += len(chunk)
                if size_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="document exceeds 10 MiB")

                digest.update(chunk)
                if len(prefix) < 5:
                    prefix.extend(chunk[: 5 - len(prefix)])

                if decoder is not None:
                    if b"\x00" in chunk:
                        raise HTTPException(status_code=415, detail="invalid text document")
                    try:
                        decoder.decode(chunk, final=False)
                    except UnicodeDecodeError as error:
                        raise HTTPException(
                            status_code=415,
                            detail="text document must be UTF-8",
                        ) from error

                stored_file.write(chunk)

        if size_bytes == 0:
            raise HTTPException(status_code=400, detail="document is empty")

        if extension == ".pdf" and bytes(prefix) != b"%PDF-":
            raise HTTPException(status_code=415, detail="invalid PDF document")

        if decoder is not None:
            try:
                decoder.decode(b"", final=True)
            except UnicodeDecodeError as error:
                raise HTTPException(
                    status_code=415,
                    detail="text document must be UTF-8",
                ) from error

        created_at = datetime.now(timezone.utc)
        document = Document(
            id=uuid4(),
            owner_id=current_user.id,
            storage_key=storage_key,
            original_filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
            sha256=digest.hexdigest(),
            created_at=created_at,
        )
        db.add(document)
        record_audit_event(
            session=db,
            actor_user_id=current_user.id,
            request_id=request_id,
            event_type="document.upload",
            outcome="succeeded",
            resource="documents",
            action="upload",
            resource_id=str(document.id),
        )
        db.flush()

        temp_path.replace(final_path)

        response = DocumentResponse(
            id=str(document.id),
            original_filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
            sha256=digest.hexdigest(),
            created_at=created_at,
        )
        db.commit()
        return response

    except HTTPException:
        db.rollback()
        _remove_files(temp_path, final_path)
        try:
            record_audit_event(
                actor_user_id=current_user.id,
                request_id=request_id,
                event_type="document.upload",
                outcome="failed",
                resource="documents",
                action="upload",
            )
        except SQLAlchemyError as audit_error:
            logger.exception("Could not audit failed document upload")
            raise HTTPException(
                status_code=503,
                detail="audit service unavailable",
            ) from audit_error
        raise
    except SQLAlchemyError as error:
        db.rollback()
        _remove_files(temp_path, final_path)
        logger.exception("Could not save document metadata")
        try:
            record_audit_event(
                actor_user_id=current_user.id,
                request_id=request_id,
                event_type="document.upload",
                outcome="failed",
                resource="documents",
                action="upload",
            )
        except SQLAlchemyError as audit_error:
            logger.exception("Could not audit failed document upload")
            raise HTTPException(
                status_code=503,
                detail="audit service unavailable",
            ) from audit_error
        raise HTTPException(
            status_code=503,
            detail="document metadata unavailable",
        ) from error
    except OSError as error:
        db.rollback()
        _remove_files(temp_path, final_path)
        logger.exception("Document storage operation failed")
        try:
            record_audit_event(
                actor_user_id=current_user.id,
                request_id=request_id,
                event_type="document.upload",
                outcome="failed",
                resource="documents",
                action="upload",
            )
        except SQLAlchemyError:
            logger.exception("Could not audit failed document upload")
        raise HTTPException(
            status_code=503,
            detail="document storage unavailable",
        ) from error


@router.get("/{document_id}")
def download_document(
    document_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> FileResponse:
    document = db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.owner_id == current_user.id,
        )
    )
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")

    if re.fullmatch(r"[0-9a-f]{32}", document.storage_key) is None:
        logger.error("Document has an invalid storage key")
        raise HTTPException(status_code=503, detail="document storage unavailable")

    file_path = get_settings().document_storage_dir / document.storage_key
    if not file_path.is_file():
        logger.error("Stored document file is missing")
        raise HTTPException(status_code=503, detail="document storage unavailable")

    return FileResponse(
        file_path,
        media_type=document.content_type,
        filename=document.original_filename,
        headers={"X-Content-Type-Options": "nosniff"},
    )
