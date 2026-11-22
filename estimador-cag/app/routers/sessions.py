from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, ValidationError

import structlog

from app.dependencies import get_session_store
from app.guardrails.input import InputGuardrailViolation
from app.schemas.estimations import (
    ACBResponse,
    DetailLevel,
    EstimationRequest,
    EstimationResponse,
    OutputFormat,
    ProjectType,
)
from app.services.attachments import UnsupportedAttachmentError, merge_transcription
from app.services.llm_service import LLMService
from app.sessions.models import ProjectMetadata, Session
from app.sessions.store import SessionNotFoundError
from app.sessions.tier_resolver import Tier

router = APIRouter(prefix="/sessions", tags=["sessions"])

@router.post("/")
def create_session() -> dict:
    """Create a new session and return its ID."""
    session = get_session_store().create()
    return {"session_id": session.session_id}


class SessionInfoResponse(BaseModel):
    """Debug view of a session: memory-compression and tier state."""

    session_id: str
    message_count: int
    max_turns: int
    metadata: ProjectMetadata
    anchors_count: int
    summary_chars: int
    last_resolved_tier: str | None
    last_tier_rule: str | None


@router.get("/{session_id}", response_model=SessionInfoResponse)
def get_session(session_id: str) -> SessionInfoResponse:
    """Expose what the memory and tier machinery did for this session."""
    try:
        session = get_session_store().get_or_404(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    history = session.conversation_history
    return SessionInfoResponse(
        session_id=session.session_id,
        message_count=len(history.messages),
        max_turns=history.max_turns,
        metadata=session.project_metadata,
        anchors_count=len(history.anchors),
        summary_chars=len(history.summary or ""),
        last_resolved_tier=session.last_resolved_tier,
        last_tier_rule=session.last_tier_rule,
    )


@router.get("/{session_id}/metadata", response_model=ProjectMetadata)
def get_session_metadata(session_id: str) -> ProjectMetadata:
    """Return the project metadata accumulated in the session."""
    try:
        return get_session_store().get_or_404(session_id).project_metadata
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


async def _prepare_turn(
    session_id: str,
    transcription: str,
    project_type: ProjectType,
    detail_level: DetailLevel,
    output_format: OutputFormat,
    attachments: list[UploadFile],
) -> tuple[LLMService, Session, EstimationRequest, str]:
    """Shared prelude of /estimate and /estimate-acb.

    Looks the session up, validates the form, runs the input guardrails on the
    typed text and merges the attachments' text. Returns ``(llm, session, form,
    enriched_transcription)`` or raises the matching HTTP error.
    """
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

    # Guardrails run on what the user typed, not on attachment text (a PDF full
    # of phone-like numbers would false-positive the PII heuristics).
    llm = LLMService()
    try:
        await llm.check_input(form.description)
    except InputGuardrailViolation as exc:
        structlog.get_logger().info(
            "estimation_blocked_by_input_guardrail", reason=exc.reason, message=exc.message
        )
        raise HTTPException(
            status_code=400, detail={"reason": exc.reason, "message": exc.message}
        ) from exc

    try:
        enriched = await merge_transcription(form.description, attachments)
    except UnsupportedAttachmentError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    return llm, session, form, enriched


@router.post("/{session_id}/estimate", response_model=EstimationResponse)
async def estimate_in_session(
    session_id: str,
    transcription: Annotated[str, Form()],
    project_type: Annotated[ProjectType, Form()],
    detail_level: Annotated[DetailLevel, Form()],
    output_format: Annotated[OutputFormat, Form()],
    attachments: Annotated[list[UploadFile], File()] = [],
    tier: Annotated[Tier | None, Form()] = None,
) -> EstimationResponse:
    """Estimate within a session from a transcription, optional PDF/Word attachments and the form options (multipart/form-data)."""
    llm, session, form, enriched = await _prepare_turn(
        session_id, transcription, project_type, detail_level, output_format, attachments
    )
    return await llm.conversational_estimate(
        enriched, session, form.project_type, form.detail_level, form.output_format, tier
    )


@router.post("/{session_id}/estimate-acb", response_model=ACBResponse)
async def estimate_in_session_acb(
    session_id: str,
    transcription: Annotated[str, Form()],
    project_type: Annotated[ProjectType, Form()],
    detail_level: Annotated[DetailLevel, Form()],
    output_format: Annotated[OutputFormat, Form()],
    attachments: Annotated[list[UploadFile], File()] = [],
    tier: Annotated[Tier | None, Form()] = None,
) -> ACBResponse:
    """Actor-Critic-Boss variant of ``/estimate``: same multipart contract, but a
    Critic audits each draft and a Boss accepts, iterates or synthesises. The
    response adds ``acb`` with the per-iteration trail."""
    llm, session, form, enriched = await _prepare_turn(
        session_id, transcription, project_type, detail_level, output_format, attachments
    )
    return await llm.estimate_with_acb(
        enriched, session, form.project_type, form.detail_level, form.output_format, tier
    )
