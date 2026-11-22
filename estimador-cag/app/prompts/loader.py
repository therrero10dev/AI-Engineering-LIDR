from pathlib import Path
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.schemas.estimations import (
    DetailLevel,
    EstimationRequest,
    EstimationResult,
    OutputFormat,
    ProjectType,
)
from app.sessions.models import ProjectMetadata
from structlog import get_logger

logger = get_logger()
PROMPTS_DIR = Path(__file__).parent

_env = Environment(
    loader=FileSystemLoader(PROMPTS_DIR),
    trim_blocks=True, # controla los saltos de línea que introducen los bloques
    lstrip_blocks=True, # controla los espacios en blanco que preceden a los bloques
    keep_trailing_newline=False,
    undefined=StrictUndefined, # hace que cualquier variable que el template referencie y no esté en el contexto rompa con un error claro en tiempo de render
)

def render_conversational_prompt(
    description: str,
    project_type: ProjectType,
    detail_level: DetailLevel,
    output_format: OutputFormat,
    metadata: ProjectMetadata,
    version: str = "v2",
    *,
    tier: object | None = None,
    critic_feedback: object | None = None,
) -> tuple[str, str]:
    """Render the session-aware prompt, injecting the session's project metadata.

    v2 carries only ``<project_metadata>``. v3 adds the ``<audience>`` block driven
    by ``tier`` and the optional ``<critic_feedback>`` block consumed by the Boss.
    Both degrade gracefully when their inputs are missing.
    """
    system = _env.get_template(f"estimation/{version}/system.j2")
    user = _env.get_template(f"estimation/{version}/user.j2")

    context = {
        "project_type": project_type.value,
        "detail_level": detail_level.value,
        "output_format": output_format.value,
        "description": description,
        "metadata": metadata,
        "metadata_is_empty": metadata == ProjectMetadata(),
        "tier": tier.value if hasattr(tier, "value") else (tier or "default"),
        "critic_feedback": critic_feedback,
    }

    return system.render(**context), user.render(**context)


def render_estimation_prompt(
    request: EstimationRequest,
    version: str = "v1",
) -> tuple[str, str]:
    system = _env.get_template(f"estimation/{version}/system.j2")
    user = _env.get_template(f"estimation/{version}/user.j2")

    context = {
        "project_type": request.project_type.value,
        "detail_level": request.detail_level.value,
        "output_format": request.output_format.value,
        "description": request.description,
    }

    logger.info(f"Rendering estimation prompt with context: {context}")

    return system.render(**context), user.render(**context)


def render_conversation_summary_prompt(
    *,
    previous_summary: str | None,
    evicted: list,
    version: str = "v1",
) -> tuple[str, str]:
    """Render the prompts used by the ``CumulativeSummarizer``.

    ``evicted`` is a list of ``Message``-like objects (``role``, ``content``).
    """
    context = {"previous_summary": previous_summary or "", "evicted": evicted}
    system = _env.get_template(f"conversation_summary/{version}/system.j2").render(**context)
    user = _env.get_template(f"conversation_summary/{version}/user.j2").render(**context)
    return system, user


def render_critic_prompt(
    *,
    transcript: str,
    metadata: ProjectMetadata,
    tier: object,
    result: EstimationResult,
    version: str = "v1",
) -> tuple[str, str]:
    """Render the Critic prompts. ``tier`` may be a ``Tier`` or its string value."""
    context = {
        "transcript": transcript,
        "metadata": metadata,
        "tier": tier.value if hasattr(tier, "value") else str(tier),
        "result": result,
    }
    system = _env.get_template(f"critic/{version}/system.j2").render(**context)
    user = _env.get_template(f"critic/{version}/user.j2").render(**context)
    return system, user
