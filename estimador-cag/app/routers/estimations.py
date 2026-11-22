import structlog
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.guardrails.input import InputGuardrailViolation
from app.prompts.loader import render_estimation_prompt
from app.schemas.estimations import EstimationRequest, EstimationResponse
from app.services.llm_service import LLMService

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])


@router.post("/estimate", response_model=EstimationResponse)
async def create_estimation(payload: EstimationRequest) -> EstimationResponse:
    log.info(
        "estimation_request_received",
        project_type=payload.project_type.value,
        detail_level=payload.detail_level.value,
        output_format=payload.output_format.value,
        description_chars=len(payload.description),
    )
    system, user = render_estimation_prompt(payload)

    try:
        return await LLMService().estimate(system, user, payload)
    except InputGuardrailViolation as exc:
        log.info("estimation_blocked_by_input_guardrail", reason=exc.reason, message=exc.message)
        raise HTTPException(
            status_code=400, detail={"reason": exc.reason, "message": exc.message}
        ) from exc
    except Exception as exc:
        log.error(
            "estimation_endpoint_error",
            error=str(exc)[:400],
            error_type=type(exc).__name__,
        )
        raise


@router.post("/estimate/stream")
async def create_estimation_stream(payload: EstimationRequest) -> StreamingResponse:
    system, user = render_estimation_prompt(payload)

    return StreamingResponse(
        LLMService().estimate_stream(system, user),
        media_type="text/plain; charset=utf-8",
    )
