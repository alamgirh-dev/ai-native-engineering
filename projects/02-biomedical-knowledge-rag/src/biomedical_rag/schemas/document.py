"""Validated data models for biomedical source documents."""

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class BiomedicalDocument(BaseModel):
    """A normalized biomedical document ready for processing."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    document_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    abstract: str = Field(min_length=1)
    source: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    published_date: date | None = None
    authors: list[str] = Field(default_factory=list)
    url: HttpUrl | None = None
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
