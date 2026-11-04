from pathlib import Path
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.schemas.estimations import EstimationRequest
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