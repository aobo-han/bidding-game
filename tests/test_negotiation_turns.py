"""Compare both interactive transports with identical state and offline replies."""

import json

import httpx
import pytest
from fastapi import FastAPI

from api import session_store
from api.routes import game
from data.demo_profiles import JOBS, RESUMES
from game import deliberation
from llm import client as llm


@pytest.fixture
async def client(monkeypatch):
    store = session_store._InMemoryStore()
    monkeypatch.setattr(game, "_store", store)
    monkeypatch.setattr(deliberation, "_deliberation_cache", {})
    for name in ("_llm_callable", "_chat_callable", "_chat_stream_callable"):
        monkeypatch.setattr(llm, name, None)

    app = FastAPI()
    app.include_router(game.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
        response = await api.post("/game/init", json={
            "resume": RESUMES["res-diana-zhao"].model_dump(mode="json"),
            "job": JOBS["job-bytedance-backend"].model_dump(mode="json"),
        })
        initial = store.get(response.json()["session_id"])
        for sid in ("rest", "stream"):
            store.set(sid, initial)
        yield api


async def stream_events(client, **move):
    response = await client.post("/game/act/stream", json={"session_id": "stream", **move})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]


async def test_stream_rejection_with_dated_resume_survives_reload(client):
    events = await stream_events(client, action_type="reject")
    assert [event["type"] for event in events] == ["done", "game_over"]
    terminal = events[-1]
    assert terminal["outcome"] == "rejected"
    saved = (await client.get("/game/state?session_id=stream")).json()
    assert saved["phase"] == "finished"
    assert saved["final_result"] == terminal["final_result"]
    assert saved["equilibrium"] == terminal["equilibrium"]
    retry = await client.post("/game/act", json={"session_id": "stream", "action_type": "reject"})
    assert retry.status_code == 409
    assert (await client.get("/game/state?session_id=stream")).json() == saved


@pytest.mark.parametrize(("hr_offer", "status", "price", "event_type"), [
    (730, "accepted", 745, "game_over"),
    (600, "negotiating", 600, "round_complete"),
])
async def test_same_negotiation_over_http_and_sse(client, hr_offer, status, price, event_type):
    def provider(messages, temperature, model):
        offer = {"action": "counter_offer", "salary_amount": hr_offer, "label": "Offer"}
        # The final decision picks the second option, not the nearby, higher-ranked one.
        other = {**offer, "salary_amount": hr_offer - 5, "expected_utility": 0.9}
        return "Advice\n\n<OPTIONS>" + json.dumps([other, offer]) + "</OPTIONS>\n\n" + json.dumps(offer)

    llm.register_chat_llm(provider)
    move = {"action_type": "counter_offer", "salary_amount": 760}
    rest = (await client.post("/game/act", json={"session_id": "rest", **move})).json()
    events = await stream_events(client, **move)
    assert events[-1]["type"] == event_type
    assert "chunk" in [event["type"] for event in events]
    assert rest["game_state"]["public_status"] == status
    assert rest["game_state"]["public_offer"] == price
    assert rest["round_insight"]["situation_delta"]["offer_delta"] == hr_offer - 760
    for key in ("game_state", "round_insight", "trust_state", "info_cards"):
        assert events[-1][key] == rest[key]
    for sid in ("rest", "stream"):
        saved = (await client.get("/game/state", params={"session_id": sid})).json()
        assert saved["game_state"] == rest["game_state"]
        assert saved["phase"] == rest["phase"]
        if status == "accepted":
            assert saved["final_result"]["final_salary"] == price
            for key in ("candidate_payoff", "hr_payoff", "parallel_universes"):
                assert saved["final_result"][key] == rest["final_result"][key]
        else:
            assert saved["round"] == rest["round"] == 1
            assert saved["hr_patience"] == events[-1]["hr_patience"] == rest["hr_patience"]


async def test_failed_terminal_encoding_does_not_commit_a_turn(client, monkeypatch):
    monkeypatch.setattr(game, "_outcome_message", lambda *args: object())
    before = game._store.get("stream")
    events = await stream_events(client, action_type="reject")
    assert events[-1]["type"] == "error"
    assert game._store.get("stream") == before


async def test_invalid_bid_falls_back_to_the_same_rule_action(client):
    llm.register_chat_llm(lambda *_: '<OPTIONS>[{"action":"counter_offer","salary_amount":"many"}]</OPTIONS>')
    move = {"action_type": "counter_offer", "salary_amount": 760}
    rest = (await client.post("/game/act", json={"session_id": "rest", **move})).json()
    events = await stream_events(client, **move)
    assert events[-1]["type"] in ("round_complete", "game_over")
    assert rest["game_state"] == events[-1]["game_state"]
    for sid in ("rest", "stream"):
        hr = next(a for a in reversed(game._store.get(sid)["actions"]) if a["player"] == "hr")
        assert "_deliberation" not in hr["params"]
