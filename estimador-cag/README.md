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

Al cargar la página la app crea una sesión nueva (`POST /sessions/`) y guarda su `session_id` en `st.session_state`. El formulario permite escribir la transcripción (máx. 2000 caracteres), adjuntar PDF o Word (`.docx`) y elegir tipo de proyecto, nivel de detalle y formato de salida.

**Barra lateral**
- **Opciones**: modo (`Actor` llama a `/estimate`, `Actor-Critic-Boss` a `/estimate-acb`) y tier (`Auto` deja decidir a las reglas, los demás lo fuerzan). Se aplican al instante.
- **Memoria y tier**: mensajes en ventana, anclas, caracteres del resumen, tier resuelto y la regla que lo decidió (datos de `GET /sessions/{id}`).
- **Metadata del proyecto** y el botón **Nueva conversación**.

**Casos de prueba** (desplegable sobre el formulario)
- **Casos golden**: carga cualquiera de los 16 de `evals/golden_dataset.json` en el formulario (con el tier que pida el caso) y abre una sesión nueva, salvo que desmarques la casilla. Después pulsas **Estimar**.
- **Guion de memoria**: envía turnos preescritos uno a uno. El primero lleva un NDA (ancla); tras superar los 6 turnos de la ventana verás subir las anclas y el resumen en la barra lateral.

Cada respuesta muestra el modo, el tier y la regla, y una foto de la memoria tras ese turno. En modo ACB añade un desplegable con la traza del Critic y el Boss por iteración. Un 400 de guardrail se muestra con su motivo.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/sessions/` | Crea una sesión y devuelve su `session_id`. |
| `POST` | `/sessions/{session_id}/estimate` | Estimación conversacional (`multipart/form-data`): `transcription`, `project_type`, `detail_level`, `output_format`, `tier` opcional (`executive|pm|developer|default`) y `attachments` opcionales (PDF / `.docx`). Devuelve 404 si la sesión no existe, 415 si un adjunto no es PDF/`.docx` y 422 si el formulario no es válido. |
| `POST` | `/sessions/{session_id}/estimate-acb` | Igual que `/estimate` pero con Actor-Critic-Boss: un Critic audita cada borrador y un Boss acepta, itera o sintetiza. La respuesta añade `acb` con la traza por iteración. |
| `GET` | `/sessions/{session_id}` | Vista de debug: `message_count`, `max_turns`, `metadata`, `anchors_count`, `summary_chars`, `last_resolved_tier`, `last_tier_rule`. |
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

- **Memoria híbrida** (`app/sessions/compression/`). `to_messages()` compone `[resumen] + anclas + ventana reciente`:
  - **Ventana deslizante**: últimos `MAX_CONVERSATION_TURNS` pares usuario/asistente (6 por defecto).
  - **Anclas**: al salir un turno de la ventana, `AnchorDetector` mira el mensaje del usuario con 8 regex (NDA, contrato firmado, scope congelado, presupuesto fijado, compliance, deadline duro, obligación contractual, compromiso explícito). Si casa, el par se guarda literal en `anchors` y nunca se evicta. `ANCHOR_DETECTION_MODE=llm` usa un clasificador con Instructor.
  - **Resumen acumulativo**: los pares no-ancla evictados se pliegan en un único `summary` (`COMPRESSION_MODEL`). Si el summarizer falla se conserva el resumen anterior.
- **`project_metadata`**: datos destilados del proyecto (`project_name`, `assumed_team_size`, `mentioned_technologies`, `agreed_scope`) que sobreviven al truncado.
- **Tier dinámico** (`app/sessions/tier_resolver.py`): audiencia del prompt v3. Un `tier` explícito gana; si no, la primera regla que case: `nda_detected` y `regulatory_context` → executive, `technical_audience` (2+ keywords técnicas) → developer, `low_budget_pm` (equipo ≤ 2) → pm; si no, default. Se guarda en `last_resolved_tier` / `last_tier_rule`.

### Actor-Critic-Boss

`/estimate-acb` ejecuta el Actor (la estimación normal), el Critic (`CRITIC_MODEL`, devuelve `CriticFeedback` estructurado con veredicto accept/needs_iteration/reject e issues) y el Boss (sin LLM propio). El Boss acepta, itera con el feedback (hasta `BOSS_MAX_ITERATIONS`, 3 por defecto) o sintetiza el último borrador con los caveats y la confianza reducida. Si el Critic falla se acepta el borrador. La sesión solo registra el resultado final.

### Observabilidad del wrapper LLM

Cada llamada del wrapper devuelve `meta` con `latency_ms`, `tokens_in`, `tokens_out`, `cost_usd`, `model` y `provider`, y la registra en el log. La tabla de precios por millón de tokens es `MODEL_COSTS` en `app/services/llm_wrapper.py`; un modelo que no esté ahí cuenta coste 0.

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

## Evals

`evals/` mide la calidad de las estimaciones contra 16 casos golden (`evals/golden_dataset.json`: CRM, fintech móvil, ETL, NDA, HIPAA, GDPR, equipo pequeño, microservicios, plazos ajustados y dos fuera de alcance, uno de ellos un prompt adversarial). Tres métricas binarias deterministas, sin LLM juez:

- `SchemaAdherenceMetric`: la suma de fases coincide con el total, la confianza baja lleva el prefijo `Out of scope:` y el número de fases entra en el rango esperado.
- `CostBoundsMetric`: coste y duración dentro de los rangos del caso; los casos fuera de alcance exigen la envoltura coste 0 / 1 semana.
- `ContentRecallMetric`: el resumen y las fases mencionan los términos y tecnologías esperados.

```bash
uv run python -m evals.run --mode actor                  # /sessions/{id}/estimate
uv run python -m evals.run --mode acb --limit 5          # /sessions/{id}/estimate-acb
uv run python -m evals.run --mode actor --http http://localhost:8000 --output report.json
```

Por defecto corre en proceso con `TestClient` (usa tus API keys y Redis; **llama a LLMs reales**, con coste). Cada caso usa una sesión nueva. Un 400 de guardrail en un caso `expected_out_of_scope` cuenta como resultado fuera de alcance. Sale con código 1 si algún caso falla. Los tests de `app/tests/evals/` no llaman a ningún LLM.

## Configuración

Gestionada con Pydantic `BaseSettings` en `app/config.py`, leyendo variables de `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `PRIMARY_MODEL`, `FALLBACK_MODEL`, …). Las llamadas al LLM pasan por LiteLLM con un modelo principal y otro de fallback.
