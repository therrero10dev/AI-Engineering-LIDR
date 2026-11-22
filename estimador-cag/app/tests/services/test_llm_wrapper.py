"""LLMWrapper observability: every call reports latency, tokens, cost, model and provider."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from app.services.llm_wrapper import (
    MODEL_COSTS,
    LLMWrapper,
    estimate_cost,
    provider_from_model,
)


class Answer(BaseModel):
    text: str


class FakeCompletions:
    def __init__(self, fail_models: set[str] | None = None) -> None:
        self.fail_models = fail_models or set()
        self.models_called: list[str] = []

    def create_with_completion(self, *, model, **kwargs):
        self.models_called.append(model)
        if model in self.fail_models:
            raise RuntimeError("provider down")
        completion = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500))
        return Answer(text="ok"), completion


def make_wrapper(completions: FakeCompletions) -> LLMWrapper:
    wrapper = LLMWrapper("gpt-4o-mini", "claude-haiku-4-5-20251001", "k1", "k2")
    wrapper._instructor = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return wrapper


def test_estimate_cost_uses_model_costs_table():
    prices = MODEL_COSTS["gpt-4o-mini"]
    expected = (1000 * prices["input"] + 500 * prices["output"]) / 1_000_000
    assert estimate_cost("gpt-4o-mini", 1000, 500) == pytest.approx(expected)
    assert estimate_cost("openai/gpt-4o-mini", 1000, 500) == pytest.approx(expected)
    assert estimate_cost("unknown-model", 1000, 500) == 0.0


def test_provider_from_model():
    assert provider_from_model("gpt-4o-mini") == "openai"
    assert provider_from_model("anthropic/claude-haiku-4-5") == "anthropic"
    assert provider_from_model("llama") == "unknown"


def test_complete_structured_returns_full_meta():
    wrapper = make_wrapper(FakeCompletions())
    result, meta = wrapper.complete_structured([{"role": "user", "content": "hi"}], 100, Answer)
    assert result.text == "ok"
    assert set(meta) == {"model", "provider", "latency_ms", "tokens_in", "tokens_out", "cost_usd"}
    assert meta["model"] == "gpt-4o-mini" and meta["provider"] == "openai"
    assert meta["tokens_in"] == 1000 and meta["tokens_out"] == 500
    assert meta["cost_usd"] == estimate_cost("gpt-4o-mini", 1000, 500)
    assert meta["latency_ms"] >= 0


def test_complete_structured_falls_back_and_reports_fallback_model():
    completions = FakeCompletions(fail_models={"gpt-4o-mini"})
    _, meta = make_wrapper(completions).complete_structured(
        [{"role": "user", "content": "hi"}], 100, Answer
    )
    assert completions.models_called == ["gpt-4o-mini", "claude-haiku-4-5-20251001"]
    assert meta["provider"] == "anthropic"


def test_complete_structured_chat_pins_model_without_fallback():
    completions = FakeCompletions(fail_models={"gpt-4o"})
    wrapper = make_wrapper(completions)
    _, meta = wrapper.complete_structured_chat(
        messages=[{"role": "user", "content": "hi"}], response_model=Answer, model_override="gpt-4o-mini"
    )
    assert meta["model"] == "gpt-4o-mini"
    with pytest.raises(RuntimeError):
        wrapper.complete_structured_chat(
            messages=[{"role": "user", "content": "hi"}], response_model=Answer, model_override="gpt-4o"
        )
    assert completions.models_called == ["gpt-4o-mini", "gpt-4o"]
