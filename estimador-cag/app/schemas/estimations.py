from enum import Enum
from fastapi import UploadFile
from pydantic import BaseModel, Field, model_validator

class ProjectType(str, Enum):
    MOBILE_APP = "mobile_app"
    WEB_SAAS = "web_saas"
    INTERNAL_TOOL = "internal_tool"
    DATA_PIPELINE = "data_pipeline"

class DetailLevel(str, Enum):
    SUMMARY = "summary"
    MEDIUM = "medium"
    DETAILED = "detailed"

class OutputFormat(str, Enum):
    PHASES_TABLE = "phases_table"
    LINE_ITEMS = "line_items"
    NARRATIVE = "narrative"

class EstimationRequest(BaseModel):
    description: str = Field(min_length=20, max_length=2000)
    project_type: ProjectType
    detail_level: DetailLevel
    output_format: OutputFormat

class EstimationPhase(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    duration_weeks: int = Field(ge=1, le=52)
    cost_eur: int = Field(ge=0, le=1_000_000)
    summary: str = Field(min_length=10, max_length=600)

class EstimationResult(BaseModel):
    """Structured estimation returned by the LLM."""
    summary: str = Field(min_length=10, max_length=1200)
    total_duration_weeks: int = Field(ge=1, le=104)
    total_cost_eur: int = Field(ge=0, le=2_000_000)
    confidence_pct: int = Field(ge=0, le=100)
    phases: list[EstimationPhase] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def _check_consistency(self) -> "EstimationResult":
        phases_cost = sum(p.cost_eur for p in self.phases)
        if self.total_cost_eur != phases_cost:
            raise ValueError(
                f"total_cost_eur ({self.total_cost_eur}) != sum of phase costs ({phases_cost})"
            )
        if self.confidence_pct < 30 and not self.summary.startswith("Out of scope:"):
            raise ValueError('confidence_pct < 30 requires summary starting with "Out of scope:"')
        return self

class EstimationResponse(BaseModel):
    result: EstimationResult
    prompt_version: str

class MultimodalEstimationRequest(EstimationRequest):
    transcription: str = Field(min_length=20, max_length=2000)
    attachments: list[UploadFile] = Field(default_factory=list)
