# Sample data for manual testing (Streamlit app)

Start the stack from the project root:

```
.venv/bin/uvicorn app.main:app --reload          # backend, :8000
.venv/bin/streamlit run streamlit_app.py         # UI, :8501
```

Regenerate the files with `.venv/bin/python sample_data/generate.py`.

Files: `meeting_transcript.pdf` / `meeting_transcript.docx` (long 6-person discovery call for a fleet-tracking SaaS, ~12k chars, 7 PDF pages), `requirements.pdf`, `requirements.docx` (valid attachments), `unsupported.txt`
(only usable if the browser uploader lets you pick it; the UI accepts PDF/DOCX only).

## Scenarios

| # | What to do | Expected |
|---|-----------|----------|
| 1 | Transcription: `Mobile booking app for a gym chain, with class booking and member profiles.` Type: App móvil, Detail: Medio, Format: Tabla. | Summary, totals, phase table. `total_cost_eur` equals the sum of the phases. Sidebar metadata fills in. |
| 2 | Same session, new turn: `Also add push notifications using Firebase, team of 4 people.` | Updated full estimation. Sidebar: team size 4, technologies include Firebase. |
| 3 | New conversation. Repeat scenario 1 text and attach `requirements.pdf`. | Cost/duration higher than scenario 1 (Salesforce + SSO in scope). |
| 4 | Same as 3 with `requirements.docx`. | Similar result to the PDF. |
| 5 | Transcription: `An app.` (under 20 chars) | Error: transcription must be 20-2000 chars. |
| 6 | Transcription: `Something to do stuff, I am not sure what yet or for whom.` | Low confidence: summary starts with `Out of scope:`, single "Not estimated" phase, cost 0. |
| 7 | Click «Nueva conversación» after a few turns. | History and sidebar metadata reset. |
| 8 | Stop the backend, press Estimar. | Connection error message. |
| 9 | Try each Detail level and Output format with the same text. | Response is always the structured result (the Streamlit view renders it as summary + phase table). |
| 10 | New conversation. Transcription: `Fleet tracking platform for a logistics company, see the attached meeting.` Type: Web, Detail: Detallado, attach `meeting_transcript.pdf` (or `.docx`). | Estimation covers driver app (offline), dispatcher console, tracking link, SAP integration. Metadata picks up team of 4, tech like React Native / SAP / AWS. Phase-two items (route optimisation, SMS, PDF reports) should be excluded or flagged. |
