"""Validated data model for an embedded biomedical document chunk."""

from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, field_validator

from biomedical_rag.schemas.chunk import DocumentChunk


class EmbeddedChunk(BaseModel):
    """A biomedical document chunk with its embedding vector."""

    model_config = ConfigDict(extra="forbid")

    chunk: DocumentChunk
    embedding: list[float] = Field(min_length=1)
    model_name: str = Field(min_length=1)

    @field_validator("embedding")
    @classmethod
    def validate_finite_values(cls, values: list[float]) -> list[float]:
        """Reject non-finite embedding values."""

        if any(not isfinite(value) for value in values):
            raise ValueError("Embedding values must be finite.")
        return values
