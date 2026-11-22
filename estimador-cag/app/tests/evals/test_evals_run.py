"""Runner and dataset checks. The LLM is never called."""

import json
from pathlib import Path

from evals import run
from evals.dataset import load_dataset


def good_payload(cost: int = 30_000) -> dict:
    return {
        "result": {
            "summary": "CRM with React and Postgres, mobile loyalty, HR tool, ETL pipeline.",
            "confidence_pct": 80,
            "phases": [{"name": "Build", "duration_weeks": 8, "cost_eur": cost, "summary": "All the work in one phase."}],
            "total_duration_weeks": 8,
            "total_cost_eur": cost,
        },
        "prompt_version": "v3",
    }


def test_golden_dataset_has_16_cases_with_out_of_scope_mix():
    cases = load_dataset()
    assert len(cases) == 16
    assert len({c.id for c in cases}) == 16
    assert any(c.expected_out_of_scope for c in cases)


def test_form_body_uses_the_session_endpoint_field_names():
    case = load_dataset()[0]
    body = run._form_body(case)
    assert body["transcription"] == case.transcript
    assert "tier" not in body  # "auto" is not sent


def test_main_runs_every_case_and_writes_report(monkeypatch, tmp_path: Path):
    seen_modes = []

    def fake_run(case, mode):
        seen_modes.append(mode)
        return good_payload(), 5

    monkeypatch.setattr(run, "_run_case_in_process", fake_run)
    out = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", ["run", "--mode", "acb", "--limit", "3", "--output", str(out)])
    run.main()

    report = json.loads(out.read_text())
    assert report["mode"] == "acb" and report["cases_total"] == 3
    assert seen_modes == ["acb"] * 3
    for row in report["rows"]:
        assert {m["name"] for m in row["metrics"]} == {"schema_adherence", "cost_bounds", "content_recall"}


def test_main_reports_errors_per_case_without_aborting(monkeypatch, tmp_path: Path):
    def boom(case, mode):
        raise RuntimeError("llm down")

    monkeypatch.setattr(run, "_run_case_in_process", boom)
    out = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", ["run", "--limit", "2", "--output", str(out)])
    assert run.main() == 1
    rows = json.loads(out.read_text())["rows"]
    assert len(rows) == 2 and all("llm down" in r["error"] for r in rows)
