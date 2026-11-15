import httpx
import streamlit as st

from app.schemas.estimations import DetailLevel, OutputFormat, ProjectType

API_URL = st.secrets.get("API_URL", "http://localhost:8000")
SESSIONS_ENDPOINT = f"{API_URL}/sessions/"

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
CONTENT_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def create_session() -> str | None:
    """Crea una sesión en el backend y devuelve su session_id."""
    try:
        response = httpx.post(SESSIONS_ENDPOINT, timeout=30)
        response.raise_for_status()
        return response.json()["session_id"]
    except httpx.HTTPError as e:
        st.error(f"No se pudo crear la sesión en {SESSIONS_ENDPOINT}: {e}")
        return None


def reset_conversation() -> None:
    """Crea una sesión nueva y reinicia el estado de la conversación."""
    st.session_state.session_id = create_session()
    st.session_state.messages = []


def fetch_metadata(session_id: str) -> dict | None:
    try:
        response = httpx.get(f"{SESSIONS_ENDPOINT}{session_id}/metadata", timeout=30)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError:
        return None


def estimate(session_id, transcription, files, project_type, detail_level, output_format) -> dict | None:
    """Llama a POST /sessions/{session_id}/estimate (multipart/form-data)."""
    try:
        response = httpx.post(
            f"{SESSIONS_ENDPOINT}{session_id}/estimate",
            data={
                "transcription": transcription,
                "project_type": project_type.value,
                "detail_level": detail_level.value,
                "output_format": output_format.value,
            },
            files=[
                ("attachments", (f.name, f.getvalue(), CONTENT_TYPES[f.name.rsplit(".", 1)[-1].lower()]))
                for f in files
            ],
            timeout=120,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as e:
        status = e.response.status_code
        if status == 422:
            st.error("La transcripción debe tener entre 20 y 2000 caracteres.")
        elif status == 404:
            st.error("La sesión ya no existe. Pulsa «Nueva conversación».")
        elif status == 415:
            st.error("Solo se admiten archivos PDF y Word (.docx).")
        else:
            st.error(f"Error del servidor ({status}).")
    except httpx.RequestError as e:
        st.error(f"No se pudo conectar con {API_URL}: {e}")
    return None


# Sesión nueva al cargar la página (una vez por sesión de Streamlit)
if "session_id" not in st.session_state:
    reset_conversation()

session_id = st.session_state.session_id

st.title("Estimador de proyectos")

with st.form("project_estimation_form"):
    st.write("Completa los datos para estimar tu proyecto de software")
    transcription = st.text_area("Transcripción", max_chars=2000)
    attachments = st.file_uploader(
        "Adjuntos (PDF o Word)", type=list(CONTENT_TYPES), accept_multiple_files=True
    )
    project_type = st.radio("Tipo de proyecto", list(PROJECT_TYPE_LABELS), format_func=PROJECT_TYPE_LABELS.get)
    detail_level = st.radio("Nivel de detalle", list(DETAIL_LEVEL_LABELS), format_func=DETAIL_LEVEL_LABELS.get)
    output_format = st.radio("Formato de la estimación", list(OUTPUT_FORMAT_LABELS), format_func=OUTPUT_FORMAT_LABELS.get)
    submitted = st.form_submit_button("Estimar", disabled=session_id is None)

if submitted and session_id:
    with st.spinner("Estimando..."):
        body = estimate(session_id, transcription, attachments, project_type, detail_level, output_format)
    if body:
        st.session_state.messages.append(
            {"transcription": transcription, "attachments": [f.name for f in attachments], **body}
        )

for message in st.session_state.messages:
    with st.chat_message("user"):
        st.markdown(message["transcription"])
        if message["attachments"]:
            st.caption("Adjuntos: " + ", ".join(message["attachments"]))
    with st.chat_message("assistant"):
        result = message["result"]
        st.caption(f"Prompt: {message['prompt_version']} · Confianza: {result['confidence_pct']}%")
        st.markdown(result["summary"])
        st.markdown(f"**Total:** {result['total_cost_eur']} EUR · {result['total_duration_weeks']} semanas")
        st.table(result["phases"])

# Sidebar al final del script para reflejar el metadata actualizado tras la estimación
with st.sidebar:
    st.header("Metadata del proyecto")
    metadata = fetch_metadata(session_id) if session_id else None
    if metadata:
        st.markdown(f"**Nombre:** {metadata.get('project_name') or 'desconocido'}")
        st.markdown(f"**Tamaño del equipo:** {metadata.get('assumed_team_size') or 'desconocido'}")
        technologies = metadata.get("mentioned_technologies") or []
        st.markdown(f"**Tecnologías:** {', '.join(technologies) if technologies else 'ninguna'}")
        st.markdown(f"**Alcance acordado:** {metadata.get('agreed_scope') or 'sin acordar'}")
    else:
        st.caption("Sin metadata disponible.")
    st.caption(f"Sesión: {session_id}")
    st.button("Nueva conversación", on_click=reset_conversation)
