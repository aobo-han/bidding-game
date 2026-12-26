"""The rule engine can replay decisions without reseeding unrelated games."""

import asyncio
import random

from data.demo_profiles import JOBS, RESUMES
from game.engine import BiddingGameEngine


async def play(engine):
    return await engine.run(
        RESUMES["res-diana-zhao"], JOBS["job-bytedance-backend"], use_llm=False,
    )


def trajectory(result):
    # Game and card IDs, plus wall-clock timestamps, identify an individual run.
    state = result.final_state
    return (
        result.hr_persona, state.interviewer_type,
        [{k: v for k, v in row.items() if k != "timestamp"} for row in state.round_snapshots],
        [(a.player, a.action_type, a.params, a.reasoning, a.round) for a in state.action_history],
        state.hr_probe_count, state.hr_patience, state.candidate_patience, state.trust_state,
        result.outcome, result.final_salary, result.parallel_universes,
    )


async def test_one_seed_replays_even_when_other_engines_run_in_parallel():
    engine = BiddingGameEngine(seed=42)
    first, other = await asyncio.gather(play(engine), play(BiddingGameEngine(seed=77)))
    replay = await play(engine)
    fresh = await play(BiddingGameEngine(seed=42))
    assert first.game_id != replay.game_id
    assert first.parallel_universes is not None
    assert trajectory(first) == trajectory(replay) == trajectory(fresh)
    assert first.final_state.interviewer_type != other.final_state.interviewer_type


async def test_seeded_simulation_does_not_touch_process_random_state():
    original = random.getstate()
    try:
        await play(BiddingGameEngine(seed=0))
        assert random.getstate() == original
    finally:
        random.setstate(original)
