"""Cache regression tests: one negotiation must not reuse another's advice."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

import game.deliberation as deliberation
import llm.client as llm_client
from game.persona import HRPersona
from models.schemas import (
    AgentAction,
    CandidatePrivateType,
    GameState,
    HRPrivateType,
    InterviewerPrivateType,
    MarketPrivateType,
    StructuredJob,
    StructuredResume,
)


def _result(label="LLM advice"):
    return deliberation.DeliberationResult(
        situation_assessment=label,
        evaluated_options=[deliberation.EvaluatedOption(
            option=deliberation.DeliberationOption(
                "counter_offer", {"salary_offer": 50, "evidence": {"facts": ["original"]}}, label
            )
        )],
    )


@pytest.fixture
def state():
    return GameState(
        game_id="session-a",
        resume=StructuredResume(resume_id="resume-a", name="Alice", skills=["Python"]),
        job=StructuredJob(job_id="job-a", title="Engineer", company="TestCo", salary_range=(40, 80)),
        candidate_type=CandidatePrivateType(true_ability=0.5, reservation_wage=40),
        hr_type=HRPrivateType(true_budget=60),
        interviewer_type=InterviewerPrivateType(),
        market_type=MarketPrivateType(),
        public_offer=45,
    )


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch):
    deliberation._deliberation_cache.clear()
    monkeypatch.setattr(llm_client, "is_llm_available", lambda: True)
    monkeypatch.setattr(llm_client, "_chat_callable", None)
    monkeypatch.delenv("LLM_MODEL_DELIBERATION", raising=False)
    yield
    deliberation._deliberation_cache.clear()


@pytest.fixture
def model(monkeypatch):
    fake = AsyncMock(side_effect=lambda *args, **kwargs: _result())
    monkeypatch.setattr(deliberation, "_deliberate_llm", fake)
    return fake


async def test_identical_model_inputs_reuse_one_successful_result(state, model):
    first = await deliberation.deliberate("hr", state, {})
    second = await deliberation.deliberate("hr", state, {})
    assert model.await_count == 1
    assert first == second
    assert first is not second


async def test_distinct_sessions_do_not_share_advice(state, model):
    await deliberation.deliberate("hr", state, {})
    other = state.model_copy(deep=True, update={"game_id": "session-b"})
    await deliberation.deliberate("hr", other, {})
    assert model.await_count == 2


async def test_changed_candidate_in_same_session_invalidates_cache(state, model):
    await deliberation.deliberate("hr", state, {})
    state.resume.name = "Bob"
    state.resume.skills = ["Java"]
    await deliberation.deliberate("hr", state, {})
    assert model.await_count == 2


async def test_changed_beliefs_invalidate_cache(state, model):
    view = {"beliefs": {"candidate": {"belief_distribution": {"strong_candidate": 0.1}}}}
    await deliberation.deliberate("hr", state, view)
    view["beliefs"]["candidate"]["belief_distribution"]["strong_candidate"] = 0.9
    await deliberation.deliberate("hr", state, view)
    assert model.await_count == 2


async def test_changed_history_invalidates_cache(state, model):
    await deliberation.deliberate("hr", state, {})
    state.action_history.append(AgentAction(
        player="candidate", action_type="counter_offer", params={"salary_ask": 70},
        reasoning="I have a competing offer", round=state.round,
    ))
    await deliberation.deliberate("hr", state, {})
    assert model.await_count == 2


async def test_same_archetype_with_different_persona_prompt_invalidates_cache(state, model):
    persona = HRPersona("persona", "professional", "Lee", "Careful", tone_style="formal")
    await deliberation.deliberate("hr", state, {}, persona)
    persona.name = "Chen"
    persona.concession_rate = 0.2
    await deliberation.deliberate("hr", state, {}, persona)
    assert model.await_count == 2


async def test_resolved_model_changes_invalidate_cache(state, model, monkeypatch):
    monkeypatch.setenv("LLM_MODEL_DELIBERATION", "model-a")
    await deliberation.deliberate("hr", state, {})
    monkeypatch.setenv("LLM_MODEL_DELIBERATION", "model-b")
    await deliberation.deliberate("hr", state, {})
    assert model.await_count == 2
    assert [call.kwargs["model"] for call in model.await_args_list] == ["model-a", "model-b"]


async def test_unused_private_metadata_does_not_invalidate_identical_prompt(state, model):
    await deliberation.deliberate("hr", state, {"ui_metadata": "first"})
    await deliberation.deliberate("hr", state, {"ui_metadata": "second"})
    assert model.await_count == 1


async def test_prompt_is_built_once_and_the_same_messages_are_sent(state, model, monkeypatch):
    original = deliberation._build_deliberation_prompt
    prompts = []

    def build(*args):
        result = original(*args)
        prompts.append(result)
        return result

    monkeypatch.setattr(deliberation, "_build_deliberation_prompt", build)
    await deliberation.deliberate("hr", state, {})
    assert len(prompts) == 1
    assert model.await_args.kwargs["messages"] is prompts[0]


async def test_provider_reregistration_invalidates_cache(state, model):
    llm_client.register_chat_llm(lambda *args: "old provider")
    await deliberation.deliberate("hr", state, {})
    llm_client.register_chat_llm(lambda *args: "new provider")
    await deliberation.deliberate("hr", state, {})
    assert model.await_count == 2


async def test_provider_replacement_during_call_is_not_reused(state, monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()
    expected = _result("in-flight provider response")

    async def fake_llm(*args, **kwargs):
        entered.set()
        await release.wait()
        return expected

    fake = AsyncMock(side_effect=fake_llm)
    monkeypatch.setattr(deliberation, "_deliberate_llm", fake)
    first_request = asyncio.create_task(deliberation.deliberate("hr", state, {}))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        llm_client.register_chat_llm(lambda *args: "new provider")
        release.set()
        first = await asyncio.wait_for(first_request, timeout=1)
        assert not deliberation._deliberation_cache
        second = await deliberation.deliberate("hr", state, {})
    finally:
        release.set()
        if not first_request.done():
            first_request.cancel()
        await asyncio.gather(first_request, return_exceptions=True)

    assert first == second == expected
    assert fake.await_count == 2


async def test_registered_provider_round_trip_uses_cache_without_skipping_input_changes(state, monkeypatch):
    requests = []

    def provider(messages, temperature, model):
        requests.append((messages, model))
        options = [{"action": "counter_offer", "salary_amount": 50, "label": "Offer 50K"}]
        return "Fresh advice\n\n<OPTIONS>" + json.dumps(options) + "</OPTIONS>"

    llm_client.register_chat_llm(provider)
    monkeypatch.setenv("LLM_MODEL_DELIBERATION", "offline-test-model")
    first = await deliberation.deliberate("hr", state, {})
    second = await deliberation.deliberate("hr", state, {})
    assert first == second
    assert first.evaluated_options[0].option.params["salary_amount"] == 50
    assert len(requests) == 1
    assert requests[0][1] == "offline-test-model"
    state.resume.skills.append("Rust")
    await deliberation.deliberate("hr", state, {})
    assert len(requests) == 2
    assert "Rust" in requests[-1][0][1]["content"]


async def test_nested_return_mutations_do_not_poison_cache(state, model):
    first = await deliberation.deliberate("hr", state, {})
    first.evaluated_options[0].option.params["evidence"]["facts"].append("tampered")
    second = await deliberation.deliberate("hr", state, {})
    assert second.evaluated_options[0].option.params["evidence"]["facts"] == ["original"]
    second.evaluated_options.clear()
    third = await deliberation.deliberate("hr", state, {})
    assert len(third.evaluated_options) == 1
    assert model.await_count == 1


async def test_provider_result_mutation_cannot_change_stored_value(state, monkeypatch):
    original = _result()
    monkeypatch.setattr(deliberation, "_deliberate_llm", AsyncMock(return_value=original))
    await deliberation.deliberate("hr", state, {})
    original.evaluated_options.clear()
    assert (await deliberation.deliberate("hr", state, {})).evaluated_options


async def test_transient_failure_is_not_cached_and_next_call_recovers(state, monkeypatch):
    fake = AsyncMock(side_effect=[ConnectionError("temporary"), _result("recovered")])
    monkeypatch.setattr(deliberation, "_deliberate_llm", fake)
    fallback = await deliberation.deliberate("hr", state, {})
    assert fallback.confidence == 0.4
    recovered = await deliberation.deliberate("hr", state, {})
    assert recovered.situation_assessment == "recovered"
    assert fake.await_count == 2


async def test_empty_llm_options_are_not_cached(state, monkeypatch):
    fake = AsyncMock(side_effect=[deliberation.DeliberationResult(), _result("recovered")])
    monkeypatch.setattr(deliberation, "_deliberate_llm", fake)
    await deliberation.deliberate("hr", state, {})
    assert (await deliberation.deliberate("hr", state, {})).situation_assessment == "recovered"


async def test_disabled_provider_uses_rules_instead_of_old_llm_cache(state, model, monkeypatch):
    await deliberation.deliberate("hr", state, {})
    monkeypatch.setattr(llm_client, "is_llm_available", lambda: False)
    fallback = await deliberation.deliberate("hr", state, {})
    assert fallback.confidence == 0.4
    assert model.await_count == 1


async def test_cancelled_request_propagates_without_caching_fallback(state, monkeypatch):
    fake = AsyncMock(side_effect=[asyncio.CancelledError(), _result("recovered")])
    monkeypatch.setattr(deliberation, "_deliberate_llm", fake)
    with pytest.raises(asyncio.CancelledError):
        await deliberation.deliberate("hr", state, {})
    assert not deliberation._deliberation_cache
    assert (await deliberation.deliberate("hr", state, {})).situation_assessment == "recovered"


async def test_cache_key_does_not_retain_candidate_prompt_text(state, model):
    await deliberation.deliberate("hr", state, {})
    keys = list(deliberation._deliberation_cache)
    assert len(keys) == 1
    assert isinstance(keys[0], str) and len(keys[0]) == 64
    assert "Alice" not in keys[0]


def test_cache_is_bounded_and_evicted_results_are_not_shared():
    for index in range(deliberation._MAX_CACHE_SIZE + 10):
        deliberation._set_cached(str(index), _result(str(index)))
    assert len(deliberation._deliberation_cache) <= deliberation._MAX_CACHE_SIZE
    assert deliberation._get_cached("0") is None


def test_replacing_an_entry_in_a_full_cache_does_not_evict_other_advice():
    for index in range(deliberation._MAX_CACHE_SIZE):
        deliberation._set_cached(str(index), _result(str(index)))
    deliberation._set_cached("0", _result("updated"))
    assert len(deliberation._deliberation_cache) == deliberation._MAX_CACHE_SIZE
    assert deliberation._get_cached("0").situation_assessment == "updated"
    assert deliberation._get_cached("1").situation_assessment == "1"
