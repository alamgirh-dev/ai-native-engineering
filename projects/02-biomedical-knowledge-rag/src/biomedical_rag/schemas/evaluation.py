"""Schemas for biomedical retrieval evaluation datasets."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from biomedical_rag.schemas.document import BiomedicalDocument


class EvaluationQuery(BaseModel):
    """A query used to evaluate biomedical document retrieval."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query_id: str = Field(min_length=1)
    query_text: str = Field(min_length=1)


class RelevanceJudgment(BaseModel):
    """A relevance score assigned to a document for a specific query."""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    relevance: int = Field(ge=0, le=2)


class EvaluationDataset(BaseModel):
    """A collection of documents, queries, and relevance judgments."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    dataset_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    documents: list[BiomedicalDocument] = Field(min_length=1)
    queries: list[EvaluationQuery] = Field(min_length=1)
    judgments: list[RelevanceJudgment] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_judgment_references(self) -> "EvaluationDataset":
        """Ensure every judgment references an existing query and document."""

        document_ids = {document.document_id for document in self.documents}
        query_ids = {query.query_id for query in self.queries}

        for judgment in self.judgments:
            if judgment.document_id not in document_ids:
                raise ValueError(f"Judgment references unknown document: {judgment.document_id}")

            if judgment.query_id not in query_ids:
                raise ValueError(f"Judgment references unknown query: {judgment.query_id}")

        return self
