import pytest

from app.prompts.loader import render_estimation_prompt
from app.schemas.estimations import (
    DetailLevel,
    EstimationRequest,
    OutputFormat,
    ProjectType,
)

DESCRIPTION = "App móvil de reservas para un gimnasio con pagos Stripe y panel web."
ASSUMPTIONS_INSTRUCTION = "list the assumptions you made"


def make_request(
    output_format: OutputFormat = OutputFormat.PHASES_TABLE,
    detail_level: DetailLevel = DetailLevel.SUMMARY,
    description: str = DESCRIPTION,
) -> EstimationRequest:
    return EstimationRequest(
        description=description,
        project_type=ProjectType.MOBILE_APP,
        detail_level=detail_level,
        output_format=output_format,
    )


def test_user_prompt_includes_description_inside_project_description_block():
    _, user = render_estimation_prompt(make_request())

    assert f"<project_description>\n{DESCRIPTION}\n</project_description>" in user


def test_phases_table_format_adds_table_instructions():
    system, _ = render_estimation_prompt(make_request(output_format=OutputFormat.PHASES_TABLE))

    assert "confidence_pct" in system


def test_narrative_format_has_no_table_instructions():
    system, _ = render_estimation_prompt(make_request(output_format=OutputFormat.NARRATIVE))

    assert "confidence_pct" not in system
    assert "three paragraphs" in system


@pytest.mark.parametrize("detail_level", [DetailLevel.SUMMARY, DetailLevel.MEDIUM])
def test_non_detailed_levels_omit_assumptions_instruction(detail_level):
    system, _ = render_estimation_prompt(make_request(detail_level=detail_level))

    assert ASSUMPTIONS_INSTRUCTION not in system


def test_detailed_level_adds_assumptions_instruction():
    system, _ = render_estimation_prompt(make_request(detail_level=DetailLevel.DETAILED))

    assert ASSUMPTIONS_INSTRUCTION in system
