"""Data contracts for the embedding pipeline.

Input side:  IngestRequest -> Budget -> BudgetComponent
Pipeline:    Chunk -> EmbeddedChunk
Output side: IngestResponse (or DuplicateDocumentResponse on 409)
Search:      SearchRequest -> SearchResponse -> SearchResult
"""

from __future__ import annotations

from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Sector = Literal["ecommerce", "finance", "healthcare", "industrial"]
Complexity = Literal["low", "medium", "high"]

NonEmptyStr = Annotated[str, Field(min_length=1)]
CountryCode = Annotated[str, Field(pattern=r"^[A-Z]{2}$", description="ISO 3166-1 alpha-2")]
MetadataValue = str | int | float | bool | list[str]


def _duplicates(values: list[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if count > 1)


class _InputModel(BaseModel):
    """Base for input payloads: unknown keys are rejected so typos never pass silently."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class BudgetComponent(_InputModel):
    """A single component of a budget."""

    component_id: NonEmptyStr
    name: NonEmptyStr
    description: NonEmptyStr
    tech_stack: list[NonEmptyStr] = Field(min_length=1)
    estimated_hours: int = Field(gt=0)
    complexity: Complexity
    dependencies: list[NonEmptyStr] = Field(default_factory=list)


class ClientMetadata(_InputModel):
    """Client information attached to a budget."""

    name: NonEmptyStr
    sector: Sector
    country: CountryCode


class Budget(_InputModel):
    """A complete budget."""

    budget_id: NonEmptyStr
    client_metadata: ClientMetadata
    project_summary: NonEmptyStr
    main_technology: NonEmptyStr
    year: int = Field(ge=2000, le=2100)
    total_estimated_hours: int = Field(gt=0)
    components: list[BudgetComponent] = Field(min_length=1)

    @model_validator(mode="after")
    def component_references_are_consistent(self) -> Budget:
        ids = [component.component_id for component in self.components]
        if duplicated := _duplicates(ids):
            raise ValueError(f"duplicated component_id: {duplicated}")

        known = set(ids)
        for component in self.components:
            if component.component_id in component.dependencies:
                raise ValueError(f"component {component.component_id} depends on itself")
            if unknown := sorted(set(component.dependencies) - known):
                raise ValueError(
                    f"component {component.component_id} has unknown dependencies: {unknown}"
                )
        return self

    @model_validator(mode="after")
    def total_hours_match_components(self) -> Budget:
        components_hours = sum(component.estimated_hours for component in self.components)
        if components_hours != self.total_estimated_hours:
            raise ValueError(
                f"total_estimated_hours ({self.total_estimated_hours}) does not match "
                f"the sum of component hours ({components_hours})"
            )
        return self


class Chunk(BaseModel):
    """A text fragment ready to be embedded."""

    chunk_id: NonEmptyStr
    text: NonEmptyStr
    metadata: dict[str, MetadataValue] = Field(description="Filterable fields")
    token_count: int = Field(gt=0)


class EmbeddedChunk(Chunk):
    """A chunk together with its embedding vector."""

    embedding: list[Annotated[float, Field(allow_inf_nan=False)]] = Field(min_length=1)


class IngestRequest(_InputModel):
    """Input payload of the ingest endpoint."""

    source_path: NonEmptyStr
    document_type: NonEmptyStr = Field(max_length=50)  # documents.document_type is VARCHAR(50)
    content: Budget


class IngestResponse(BaseModel):
    """Output payload of the ingest endpoint."""

    document_id: int
    chunks_created: int = Field(ge=1)
    embedding_dimension: int = Field(ge=1)
    ingestion_time_ms: int = Field(ge=0)


class DuplicateDocumentResponse(BaseModel):
    """409 body: the ``source_path`` is already ingested."""

    detail: str = "Document already ingested"
    document_id: int


class SearchRequest(_InputModel):
    """Input payload of the search endpoint."""

    # The length cap keeps the query within the embedding model's input limit.
    query: NonEmptyStr = Field(max_length=8000)
    k: int = Field(ge=1, le=100)


class SearchResult(BaseModel):
    """One stored chunk and its cosine distance to the query (0 = same direction)."""

    chunk_id: int
    document_id: int
    chunk_type: str
    content: str
    distance: float
    metadata: dict[str, MetadataValue]


class SearchResponse(BaseModel):
    """Output payload of the search endpoint, nearest result first."""

    query: str
    k: int
    search_time_ms: int = Field(ge=0)
    results: list[SearchResult]
