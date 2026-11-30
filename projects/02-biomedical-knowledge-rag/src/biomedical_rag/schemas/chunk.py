"""Validated data model for a chunk of a biomedical document."""

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class DocumentChunk(BaseModel):
    """A searchable text chunk with its original document metadata."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)

    title: str = Field(min_length=1)
    source: str = Field(min_length=1)
    source_id: str = Field(min_length=1)

    published_date: date | None = None
    url: HttpUrl | None = None

    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
