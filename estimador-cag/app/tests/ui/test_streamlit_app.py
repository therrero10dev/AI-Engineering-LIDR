"""Smoke tests for the Streamlit UI with a fake backend (httpx is patched; no network)."""

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[3] / "streamlit_app.py")

RESULT = {
    "summary": "Fake estimation.",
    "confidence_pct": 80,
    "phases": [{"name": "Build", "duration_weeks": 4, "cost_eur": 10000, "summary": "All the work."}],
    "total_duration_weeks": 4,
    "total_cost_eur": 10000,
}
ACB = {
    "iterations": [
        {"iteration": 0, "decision_after": "iterate", "critic_verdict": "needs_iteration",
         "critic_confidence": 80, "issue_summary": ["[major] math_error @ total_cost_eur"]},
        {"iteration": 1, "decision_after": "accept", "critic_verdict": "accept",
         "critic_confidence": 90, "issue_summary": []},
    ],
    "final_decision": "accept",
    "iterations_run": 2,
}


class FakeBackend:
    def __init__(self) -> None:
        self.posts: list[tuple[str, dict]] = []

    def post(self, url, data=None, files=None, timeout=None):
        self.posts.append((url, data or {}))
        request = httpx.Request("POST", url)
        if url.endswith("/sessions/"):
            return httpx.Response(200, json={"session_id": "s1"}, request=request)
        if "blocked" in (data or {}).get("transcription", ""):
            return httpx.Response(
                400, json={"detail": {"reason": "prompt_injection", "message": "nope"}}, request=request
            )
        body = {"result": RESULT, "prompt_version": "v3", "cached": False}
        if url.endswith("/estimate-acb"):
            body["acb"] = ACB
        return httpx.Response(200, json=body, request=request)

    def get(self, url, timeout=None):
        request = httpx.Request("GET", url)
        return httpx.Response(
            200,
            json={
                "session_id": "s1", "message_count": 2, "max_turns": 6,
                "metadata": {"project_name": "Nimbus", "assumed_team_size": 3,
                             "mentioned_technologies": ["React"], "agreed_scope": None},
                "anchors_count": 1, "summary_chars": 42,
                "last_resolved_tier": "executive", "last_tier_rule": "nda_detected",
            },
            request=request,
        )


@pytest.fixture
def backend(monkeypatch) -> FakeBackend:
    fake = FakeBackend()
    monkeypatch.setattr(httpx, "post", fake.post)
    monkeypatch.setattr(httpx, "get", fake.get)
    return fake


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=30).run()


def _submit(at: AppTest) -> AppTest:
    form_button = next(b for b in at.button if b.label == "Estimar")
    return form_button.click().run()


def test_actor_mode_posts_to_estimate_and_shows_debug_panel(backend):
    at = run_app()
    assert not at.exception
    at.text_area(key="f_transcription").set_value("Booking app under NDA for a gym chain.")
    at = _submit(at)
    assert not at.exception
    url, data = backend.posts[-1]
    assert url.endswith("/sessions/s1/estimate") and "tier" not in data
    assert any("Tier: executive (nda_detected)" in c.value for c in at.caption)
    assert any("1 ancla(s)" in c.value for c in at.caption)
    assert {m.label for m in at.sidebar.metric} == {"Mensajes en ventana", "Anclas", "Resumen (car.)", "Tier"}


def test_acb_mode_and_forced_tier_are_sent_and_trace_is_rendered(backend):
    at = run_app()
    at.sidebar.radio(key="mode_choice").set_value("Actor-Critic-Boss")
    at.sidebar.selectbox(key="tier_choice").set_value("pm")
    at.text_area(key="f_transcription").set_value("Booking app for a gym chain.")
    at = _submit(at)
    assert not at.exception
    url, data = backend.posts[-1]
    assert url.endswith("/sessions/s1/estimate-acb") and data["tier"] == "pm"
    assert any("accept tras 2 iteración(es)" in e.label for e in at.expander)


def test_guardrail_block_is_shown_as_error(backend):
    at = run_app()
    at.text_area(key="f_transcription").set_value("blocked text that looks like an injection")
    at = _submit(at)
    assert any("prompt_injection" in e.value for e in at.error)


def test_golden_case_loads_into_form_and_opens_new_session(backend):
    at = run_app()
    at.selectbox(key="golden_choice").set_value("case-007-nda-executive")
    next(b for b in at.button if b.label == "Cargar caso en el formulario").click().run()
    assert not at.exception
    assert "NDA" in at.text_area(key="f_transcription").value or "nda" in at.text_area(key="f_transcription").value.lower()
    assert sum(url.endswith("/sessions/") for url, _ in backend.posts) == 2  # initial + on load


def test_memory_script_sends_turns_in_order(backend):
    at = run_app()
    for _ in range(2):
        at = next(b for b in at.button if b.label == "Enviar siguiente turno del guion").click().run()
    assert not at.exception
    sent = [d["transcription"] for u, d in backend.posts if u.endswith("/estimate")]
    assert "NDA" in sent[0] and "Firebase" in sent[1]
    assert at.session_state.script_step == 2
