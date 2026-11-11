from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import ValidationError

from app.dependencies import get_session_store
from app.schemas.estimations import (
    DetailLevel,
    EstimationRequest,
    EstimationResponse,
    OutputFormat,
    ProjectType,
)
from app.services.attachments import UnsupportedAttachmentError, merge_transcription
from app.services.llm_service import LLMService
from app.sessions.models import ProjectMetadata
from app.sessions.store import SessionNotFoundError

router = APIRouter(prefix="/sessions", tags=["sessions"])

@router.post("/")
def create_session() -> dict:
    """Create a new session and return its ID."""
    session = get_session_store().create()
    return {"session_id": session.session_id}


@router.get("/{session_id}/metadata", response_model=ProjectMetadata)
def get_session_metadata(session_id: str) -> ProjectMetadata:
    """Return the project metadata accumulated in the session."""
    try:
        return get_session_store().get_or_404(session_id).project_metadata
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{session_id}/estimate", response_model=EstimationResponse)
async def estimate_in_session(
    session_id: str,
    transcription: Annotated[str, Form()],
    project_type: Annotated[ProjectType, Form()],
    detail_level: Annotated[DetailLevel, Form()],
    output_format: Annotated[OutputFormat, Form()],
    attachments: Annotated[list[UploadFile], File()] = [],
) -> EstimationResponse:
    """Estimate within a session from a transcription, optional PDF/Word attachments and the form options (multipart/form-data)."""
    try:
        session = get_session_store().get_or_404(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # Validate the form attributes and the raw transcription (same rules as EstimationRequest).
    try:
        form = EstimationRequest(
            description=transcription,
            project_type=project_type,
            detail_level=detail_level,
            output_format=output_format,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_context=False)) from exc

    try:
        enriched = await merge_transcription(form.description, attachments)
    except UnsupportedAttachmentError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    result = await LLMService().conversational_estimate(
        enriched, session, form.project_type, form.detail_level, form.output_format
    )
    return EstimationResponse(**result)
