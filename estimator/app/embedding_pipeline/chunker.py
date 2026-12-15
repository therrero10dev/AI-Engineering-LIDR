import tiktoken
from app.embedding_pipeline.schemas import Budget, Chunk

CHUNK_TEMPLATE = """\
    [Project: {project_summary}]
    [Client sector: {sector} | Year: {year} | Main tech: {main_technology}]

    Component: {component_name}
    Description: {description}
    Tech stack: {tech_stack}
    Complexity: {complexity}
    Estimated hours: {estimated_hours}"""

class JSONStructuralChunker:
    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        """Chunk the budgets into smaller pieces."""
        chunks: list[Chunk] = []
        for budget in budgets:
            for component in budget.components:
                chunk_id = f"{budget.budget_id}::{component.component_id}"
                text = CHUNK_TEMPLATE.format(
                    project_summary=budget.project_summary,
                    sector=budget.client_metadata.sector,
                    year=budget.year,
                    main_technology=budget.main_technology,
                    component_name=component.name,
                    description=component.description,
                    tech_stack=", ".join(component.tech_stack),
                    complexity=component.complexity,
                    estimated_hours=component.estimated_hours,
                )
                metadata = {
                    "budget_id": budget.budget_id,
                    "component_id": component.component_id,
                    "client_sector": budget.client_metadata.sector,
                    "main_technology": budget.main_technology,
                    "year": budget.year,
                    "complexity": component.complexity,
                    "estimated_hours": component.estimated_hours,
                }
                token_count = tiktoken.encoding_for_model("text-embedding-3-small").encode(text)
                chunks.append(Chunk(chunk_id=chunk_id, text=text, metadata=metadata, token_count=len(token_count)))
        return chunks

