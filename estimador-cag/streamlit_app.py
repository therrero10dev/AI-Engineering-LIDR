import httpx
import streamlit as st

from app.schemas.estimations import DetailLevel, OutputFormat, ProjectType
from evals.dataset import load_dataset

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
TIER_OPTIONS = ["auto", "executive", "pm", "developer", "default"]
TIER_LABELS = {
    "auto": "Auto (reglas)",
    "executive": "Executive",
    "pm": "PM",
    "developer": "Developer",
    "default": "Default",
}
MODE_ACTOR = "Actor"
MODE_ACB = "Actor-Critic-Boss"
CONTENT_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

# Guion para probar la memoria: el turno 1 es un ancla (NDA); con la ventana por
# defecto (6 turnos) hacen falta más de 6 turnos para que se evicte y se resuma.
MEMORY_SCRIPT = [
    "Booking app for a gym chain, class booking and member profiles. We signed the NDA, keep it confidential.",
    "Add push notifications using Firebase, team of 4 people.",
    "Members should be able to pay memberships with Stripe.",
    "Add an admin dashboard with attendance reports.",
    "Include a waiting list when a class is full.",
    "Support Spanish and English in the app.",
    "Add a referral program with discount codes.",
    "Summarise the full project now, including everything agreed so far.",
]

GOLDEN_CASES = {case.id: case for case in load_dataset()}


# --- Backend -----------------------------------------------------------------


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
    st.session_state.script_step = 0


def fetch_session_info(session_id: str) -> dict | None:
    """GET /sessions/{id}: metadata + estado de memoria y tier."""
    try:
        response = httpx.get(f"{SESSIONS_ENDPOINT}{session_id}", timeout=30)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError:
        return None


def estimate(session_id, transcription, files, project_type, detail_level, output_format, tier, mode) -> dict | None:
    """POST /sessions/{id}/estimate o /estimate-acb (multipart/form-data)."""
    endpoint = "estimate-acb" if mode == MODE_ACB else "estimate"
    data = {
        "transcription": transcription,
        "project_type": project_type.value,
        "detail_level": detail_level.value,
        "output_format": output_format.value,
    }
    if tier != "auto":
        data["tier"] = tier
    try:
        response = httpx.post(
            f"{SESSIONS_ENDPOINT}{session_id}/{endpoint}",
            data=data,
            files=[
                ("attachments", (f.name, f.getvalue(), CONTENT_TYPES[f.name.rsplit(".", 1)[-1].lower()]))
                for f in files
            ],
            timeout=300 if mode == MODE_ACB else 120,  # el Boss puede iterar varias veces
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as e:
        status = e.response.status_code
        detail = e.response.json().get("detail") if e.response.headers.get("content-type", "").startswith("application/json") else None
        if status == 400 and isinstance(detail, dict):
            st.error(f"Bloqueado por guardrail de entrada ({detail.get('reason')}): {detail.get('message')}")
        elif status == 422:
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


# --- Estado del formulario ---------------------------------------------------


def init_form_state() -> None:
    st.session_state.setdefault("f_transcription", "")
    st.session_state.setdefault("f_project_type", ProjectType.WEB_SAAS)
    st.session_state.setdefault("f_detail_level", DetailLevel.MEDIUM)
    st.session_state.setdefault("f_output_format", OutputFormat.PHASES_TABLE)


def load_golden_case() -> None:
    """Rellena el formulario con el caso golden elegido (y opcionalmente abre sesión nueva)."""
    case = GOLDEN_CASES[st.session_state.golden_choice]
    st.session_state.f_transcription = case.transcript
    st.session_state.f_project_type = ProjectType(case.project_type)
    st.session_state.f_detail_level = DetailLevel(case.detail_level)
    st.session_state.f_output_format = OutputFormat(case.output_format)
    st.session_state.tier_choice = case.tier
    if st.session_state.get("new_session_on_load", True):
        reset_conversation()


def record_turn(transcription: str, attachments: list, body: dict, mode: str) -> None:
    """Guarda el turno junto con una foto del estado de la sesión tras él."""
    snapshot = fetch_session_info(st.session_state.session_id) or {}
    st.session_state.messages.append(
        {
            "transcription": transcription,
            "attachments": [f.name for f in attachments],
            "mode": mode,
            "snapshot": snapshot,
            **body,
        }
    )


def send_next_script_turn() -> None:
    step = st.session_state.script_step
    if step >= len(MEMORY_SCRIPT) or not st.session_state.session_id:
        return
    text = MEMORY_SCRIPT[step]
    with st.spinner(f"Turno {step + 1}/{len(MEMORY_SCRIPT)}..."):
        body = estimate(
            st.session_state.session_id,
            text,
            [],
            st.session_state.f_project_type,
            st.session_state.f_detail_level,
            st.session_state.f_output_format,
            st.session_state.get("tier_choice", "auto"),
            st.session_state.get("mode_choice", MODE_ACTOR),
        )
    if body:
        st.session_state.script_step = step + 1
        record_turn(text, [], body, st.session_state.get("mode_choice", MODE_ACTOR))


# --- Render ------------------------------------------------------------------


def render_acb_trace(acb: dict) -> None:
    label = f"Traza Actor-Critic-Boss: {acb['final_decision']} tras {acb['iterations_run']} iteración(es)"
    with st.expander(label):
        for it in acb["iterations"]:
            st.markdown(
                f"**Iteración {it['iteration'] + 1}** · veredicto del Critic: `{it['critic_verdict']}` "
                f"(confianza {it['critic_confidence']}%) · Boss: `{it['decision_after']}`"
            )
            for issue in it["issue_summary"]:
                st.markdown(f"- {issue}")


def render_message(message: dict) -> None:
    with st.chat_message("user"):
        st.markdown(message["transcription"])
        if message["attachments"]:
            st.caption("Adjuntos: " + ", ".join(message["attachments"]))
    with st.chat_message("assistant"):
        result = message["result"]
        snap = message.get("snapshot") or {}
        tier = snap.get("last_resolved_tier")
        tier_text = f" · Tier: {tier} ({snap.get('last_tier_rule')})" if tier else ""
        st.caption(
            f"Modo: {message['mode']} · Prompt: {message['prompt_version']} · "
            f"Confianza: {result['confidence_pct']}%{tier_text}"
        )
        if snap:
            st.caption(
                f"Memoria tras el turno: {snap['message_count']} mensajes en ventana · "
                f"{snap['anchors_count']} ancla(s) · resumen {snap['summary_chars']} car."
            )
        st.markdown(result["summary"])
        st.markdown(f"**Total:** {result['total_cost_eur']} EUR · {result['total_duration_weeks']} semanas")
        st.table(result["phases"])
        if message.get("acb"):
            render_acb_trace(message["acb"])


# --- App ---------------------------------------------------------------------

# Sesión nueva al cargar la página (una vez por sesión de Streamlit)
if "session_id" not in st.session_state:
    reset_conversation()
init_form_state()

session_id = st.session_state.session_id

st.title("Estimador de proyectos")

with st.expander("Casos de prueba", expanded=False):
    st.selectbox(
        "Caso golden (evals/golden_dataset.json)",
        list(GOLDEN_CASES),
        key="golden_choice",
        format_func=lambda cid: f"{cid} · {GOLDEN_CASES[cid].project_type}"
        + (" · fuera de alcance" if GOLDEN_CASES[cid].expected_out_of_scope else "")
        + (f" · tier esperado: {GOLDEN_CASES[cid].expected_tier}" if GOLDEN_CASES[cid].expected_tier else ""),
    )
    st.checkbox("Abrir sesión nueva al cargar", value=True, key="new_session_on_load")
    st.button("Cargar caso en el formulario", on_click=load_golden_case)
    st.divider()
    step = st.session_state.script_step
    st.markdown(
        "**Guion de memoria** (turno 1 = ancla NDA; pasados 6 turnos se evicta y se resume). "
        f"Siguiente turno: {step + 1}/{len(MEMORY_SCRIPT)}"
        if step < len(MEMORY_SCRIPT)
        else "**Guion de memoria** completado. Pulsa «Nueva conversación» para repetirlo."
    )
    if step < len(MEMORY_SCRIPT):
        st.caption(MEMORY_SCRIPT[step])
    st.button("Enviar siguiente turno del guion", on_click=send_next_script_turn,
              disabled=session_id is None or step >= len(MEMORY_SCRIPT))

with st.form("project_estimation_form"):
    st.write("Completa los datos para estimar tu proyecto de software")
    transcription = st.text_area("Transcripción", max_chars=2000, key="f_transcription")
    attachments = st.file_uploader(
        "Adjuntos (PDF o Word)", type=list(CONTENT_TYPES), accept_multiple_files=True
    )
    project_type = st.radio("Tipo de proyecto", list(PROJECT_TYPE_LABELS), format_func=PROJECT_TYPE_LABELS.get, key="f_project_type")
    detail_level = st.radio("Nivel de detalle", list(DETAIL_LEVEL_LABELS), format_func=DETAIL_LEVEL_LABELS.get, key="f_detail_level")
    output_format = st.radio("Formato de la estimación", list(OUTPUT_FORMAT_LABELS), format_func=OUTPUT_FORMAT_LABELS.get, key="f_output_format")
    submitted = st.form_submit_button("Estimar", disabled=session_id is None)

# Modo y tier viven fuera del formulario: se aplican al instante y a los turnos del guion.
with st.sidebar:
    st.header("Opciones")
    mode = st.radio("Modo", [MODE_ACTOR, MODE_ACB], key="mode_choice",
                    help="Actor-Critic-Boss audita cada borrador y puede iterar (más lento y más caro).")
    tier = st.selectbox("Tier (audiencia)", TIER_OPTIONS, key="tier_choice", format_func=TIER_LABELS.get,
                        help="Auto deriva el tier de las reglas; los demás lo fuerzan.")

if submitted and session_id:
    with st.spinner("Estimando..." if mode == MODE_ACTOR else "Estimando y auditando (puede tardar)..."):
        body = estimate(session_id, transcription, attachments, project_type, detail_level, output_format, tier, mode)
    if body:
        record_turn(transcription, attachments, body, mode)

for message in st.session_state.messages:
    render_message(message)

# Sidebar al final del script para reflejar el estado actualizado tras la estimación
with st.sidebar:
    info = fetch_session_info(session_id) if session_id else None
    st.header("Memoria y tier")
    if info:
        col1, col2 = st.columns(2)
        col1.metric("Mensajes en ventana", f"{info['message_count']}/{info['max_turns'] * 2}")
        col2.metric("Anclas", info["anchors_count"])
        col1.metric("Resumen (car.)", info["summary_chars"])
        col2.metric("Tier", info["last_resolved_tier"] or "-")
        st.caption(f"Regla de tier: {info['last_tier_rule'] or '-'}")

        st.header("Metadata del proyecto")
        metadata = info["metadata"]
        st.markdown(f"**Nombre:** {metadata.get('project_name') or 'desconocido'}")
        st.markdown(f"**Tamaño del equipo:** {metadata.get('assumed_team_size') or 'desconocido'}")
        technologies = metadata.get("mentioned_technologies") or []
        st.markdown(f"**Tecnologías:** {', '.join(technologies) if technologies else 'ninguna'}")
        st.markdown(f"**Alcance acordado:** {metadata.get('agreed_scope') or 'sin acordar'}")
    else:
        st.caption("Sin información de sesión disponible.")
    st.caption(f"Sesión: {session_id}")
    st.button("Nueva conversación", on_click=reset_conversation)
