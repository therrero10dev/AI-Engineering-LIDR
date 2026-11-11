# estimador-cag

API FastAPI para estimaciones de proyectos de software con CAG (Cache-Augmented Generation), más una app Streamlit para usarla de forma conversacional.

## Puesta en marcha

Requiere Python 3.11+ y [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # completar OPENAI_API_KEY y ANTHROPIC_API_KEY
```

### Servidor FastAPI

```bash
uv run fastapi dev app/main.py
```

- API: http://127.0.0.1:8000
- Docs interactivas (Swagger): http://127.0.0.1:8000/docs
- Healthcheck: `GET /health`

### App Streamlit

Con el servidor FastAPI ya en marcha, en otra terminal:

```bash
uv run streamlit run streamlit_app.py
```

Se abre en http://localhost:8501. Por defecto la app llama a `http://localhost:8000`; para apuntar a otra URL, crea `.streamlit/secrets.toml` (hay un ejemplo en `.streamlit/secrets.toml.example`) y añade:

```toml
API_URL = "http://mi-servidor:8000"
```

Al cargar la página la app crea una sesión nueva (`POST /sessions/`) y guarda su `session_id` en `st.session_state`. El formulario permite escribir la transcripción, adjuntar PDF o Word (`.docx`) y elegir tipo de proyecto, nivel de detalle y formato de salida. La barra lateral muestra el `project_metadata` actual de la sesión, y el botón **Nueva conversación** crea otra sesión y reinicia el estado.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/sessions/` | Crea una sesión y devuelve su `session_id`. |
| `POST` | `/sessions/{session_id}/estimate` | Estimación conversacional (`multipart/form-data`): `transcription`, `project_type`, `detail_level`, `output_format` y `attachments` opcionales (PDF / `.docx`). Devuelve 404 si la sesión no existe, 415 si un adjunto no es PDF/`.docx` y 422 si el formulario no es válido. |
| `GET` | `/sessions/{session_id}/metadata` | Devuelve el `project_metadata` acumulado en la sesión. |
| `POST` | `/api/v1/estimate` | Estimación sin sesión. |
| `POST` | `/api/v1/estimate/stream` | Estimación sin sesión, con respuesta en streaming. |

## Tests

```bash
uv run pytest
```

- `app/tests/prompts/`: tests de las plantillas de prompt.
- `app/tests/integration/`: tests de integración de las sesiones, con `httpx.AsyncClient` sobre la app real. Sustituyen el LLM por un falso, así que **no necesitan API keys ni red**. Cubren: actualización del `project_metadata` en dos peticiones encadenadas, efecto del contenido de un PDF en la estimación y que el historial enviado al LLM nunca supera `max_turns`.

## Cómo funcionan las sesiones

Cada sesión (en memoria, se pierde al reiniciar el servidor) guarda:

- **Historial de conversación**: pares usuario/asistente, limitado a las últimas `max_turns` interacciones (6 por defecto, es decir, 12 mensajes). Al superar el límite se descartan los turnos más antiguos, manteniendo siempre turnos completos.
- **`project_metadata`**: datos destilados del proyecto (`project_name`, `assumed_team_size`, `mentioned_technologies`, `agreed_scope`) que sobreviven al truncado del historial.

### Adjuntos: se procesan en local

Los PDF y Word **no se envían al LLM como archivos**. El servidor extrae su texto en local:

- PDF con [`pypdf`](https://pypdf.readthedocs.io/).
- Word (`.docx`) con [`python-docx`](https://python-docx.readthedocs.io/).

El texto extraído se añade a la transcripción dentro de bloques `<attachment name="...">…</attachment>`, y esa transcripción enriquecida es lo que recibe el LLM como texto plano. Esto hace que funcione con cualquier modelo, pero tiene límites: solo se lee la capa de texto (un PDF escaneado sin OCR devuelve vacío), y se pierden imágenes, tablas complejas y maquetación. Además, el texto de los adjuntos cuenta para los tokens del prompt y se guarda en el historial de la sesión.

### Cómo se extrae el `project_metadata`

En cada turno de `LLMService.conversational_estimate`:

1. Se renderiza `app/prompts/estimation/v2/system.j2` inyectando el `project_metadata` actual de la sesión. El prompt indica al modelo que ese bloque es la fuente de verdad. El historial vigente se envía como mensajes previos.
2. Se llama al LLM y se devuelve la respuesta; el turno (transcripción enriquecida + respuesta) se añade al historial.
3. Se hace una **segunda llamada al LLM, más corta**, que recibe el metadata actual, el mensaje del usuario y la respuesta del asistente, y devuelve solo un JSON con `project_name`, `assumed_team_size`, `mentioned_technologies` y `agreed_scope`.
4. Ese JSON se fusiona con el metadata de la sesión (`ProjectMetadata.merge`): los valores no vacíos sobrescriben, `null` o vacío no borran lo anterior y las tecnologías se acumulan sin duplicados.

La extracción es de mejor esfuerzo: si la segunda llamada falla o devuelve un JSON inválido, se registra un warning y la estimación se devuelve igualmente, con el metadata sin cambios. Cuesta una llamada extra al modelo por turno.

## Configuración

Gestionada con Pydantic `BaseSettings` en `app/config.py`, leyendo variables de `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `PRIMARY_MODEL`, `FALLBACK_MODEL`, …). Las llamadas al LLM pasan por LiteLLM con un modelo principal y otro de fallback.
