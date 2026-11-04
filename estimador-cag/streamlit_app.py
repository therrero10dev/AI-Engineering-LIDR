import httpx
import streamlit as st

from app.schemas.estimations import DetailLevel, EstimationRequest, OutputFormat, ProjectType

API_URL = st.secrets.get("API_URL", "http://localhost:8000")
ESTIMATE_ENDPOINT = f"{API_URL}/api/v1/estimate"
ESTIMATE_STREAM_ENDPOINT = f"{API_URL}/api/v1/estimate/stream"

PROJECT_TYPE_LABELS = {
    ProjectType.MOBILE_APP: "App móvil",
    ProjectType.WEB_SAAS: "Web",
    ProjectType.INTERNAL_TOOL: "Herramienta interna",
    ProjectType.DATA_PIPELINE: "Data pipeline",
}
DETAIL_LEVEL_LABELS = {
    DetailLevel.SUMMARY: "Resumido",
    DetailLevel.MEDIUM: "Medio",
    DetailLevel.DETAILED: "Detallado",
}
OUTPUT_FORMAT_LABELS = {
    OutputFormat.PHASES_TABLE: "Tabla",
    OutputFormat.LINE_ITEMS: "Items",
    OutputFormat.NARRATIVE: "Narrado",
}

def stream_estimation(transcription: str, project_type: ProjectType, detail_level: DetailLevel, output_format: OutputFormat):
    """Llama al endpoint de estimaciones y emite la respuesta como stream."""
    try:
        with httpx.stream(
            "POST",
            ESTIMATE_STREAM_ENDPOINT,
            json=EstimationRequest(
                description=transcription,
                project_type=project_type,
                detail_level=detail_level,
                output_format=output_format,
            ).model_dump(mode="json"),
            timeout=120,
        ) as response:
            response.raise_for_status()
            yield from response.iter_text()
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 422:
            yield "La transcripción debe tener entre 20 y 2000 caracteres."
        else:
            yield f"Error del servidor ({e.response.status_code})."
    except httpx.RequestError as e:
        yield f"No se pudo conectar con {ESTIMATE_STREAM_ENDPOINT}: {e}"

def estimation(transcription: str, project_type: ProjectType, detail_level: DetailLevel, output_format: OutputFormat):
    """Llama al endpoint de estimaciones y emite la respuesta como stream."""
    payload = EstimationRequest(
        description=transcription,
        project_type=project_type,
        detail_level=detail_level,
        output_format=output_format,
    ).model_dump(mode="json")

    with st.spinner("Estimando..."):
        try:
            response = httpx.post(
                ESTIMATE_ENDPOINT,
                json=payload,
                timeout=120,
            )
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 422:
                yield "La transcripción debe tener entre 20 y 2000 caracteres."
            else:
                yield f"Error del servidor ({e.response.status_code})."
        except httpx.RequestError as e:
            yield f"No se pudo conectar con {ESTIMATE_STREAM_ENDPOINT}: {e}"
        else:
            st.markdown(f"**Modelo:** {body.get('model', 'desconocido')}")
            st.markdown(f"**Prompt version:** {body.get('prompt_version', 'desconocido')}")
            st.markdown(body.get("text", ""))

with st.form("project_estimation_form"):
   st.write("Completa los datos para estimar tu proyecto de software")
   description = st.text_area('Descripción', max_chars=2000)
   project_type = st.radio('Tipo de proyecto', list(PROJECT_TYPE_LABELS), format_func=PROJECT_TYPE_LABELS.get)
   detail_level = st.radio('Nivel de detalle', list(DETAIL_LEVEL_LABELS), format_func=DETAIL_LEVEL_LABELS.get)
   output_format = st.radio('Formato de la estimación', list(OUTPUT_FORMAT_LABELS), format_func=OUTPUT_FORMAT_LABELS.get)
   submitted = st.form_submit_button('Estimar')

if submitted:
   st.write(estimation(description, project_type, detail_level, output_format))

# # Inicializar historial en session_state
# if "messages" not in st.session_state:
#     st.session_state.messages = []

# # Renderizar historial existente
# for message in st.session_state.messages:
#     with st.chat_message(message["role"]):
#         st.markdown(message["content"])

# # Aceptar input del usuario
# if prompt := st.chat_input("Escribe tu mensaje"):
#     # Mostrar mensaje del usuario
#     st.session_state.messages.append({"role": "user", "content": prompt})
#     with st.chat_message("user"):
#         st.markdown(prompt)

#     # Llamar al endpoint y mostrar la respuesta en el stream
#     with st.chat_message("assistant"):
#         response = st.write_stream(stream_estimation(prompt))
#     st.session_state.messages.append({"role": "assistant", "content": response})
