"""Tests for Limbic Critic (`critic.py`), Motor Cortex (`policy.py`), and action targets."""

import copy

import pytest
import torch

from conftest import REPLAY_ROOT, read_index
from critic import Critic, critic_loss
from functions.fastsim import FastGame
from functions.precompute import resolve_game_targets
from functions.replay import Replay
from planner_approach.encoder import StateEncoder
from policy import ActionProposer, ReactiveAgent, policy_loss


def _fake_batch(B=4):
    pmask = torch.zeros(B, 44, dtype=torch.bool)
    pmask[:, :20] = True
    owned = torch.zeros(B, 44, dtype=torch.bool)
    owned[:, :5] = True
    launched = torch.zeros(B, 44)
    launched[:, 0] = 1.0
    target_slot = torch.full((B, 44), -1, dtype=torch.long)
    target_slot[:, 0] = 7
    launch_frac = torch.zeros(B, 44)
    launch_frac[:, 0] = 0.5
    return {
        "planets": torch.randn(B, 44, 146) * pmask.unsqueeze(-1),
        "pmask": pmask,
        "global": torch.randn(B, 20),
        "win": torch.randint(0, 2, (B,), dtype=torch.float32),
        "future_share": torch.rand(B),
        "dt": torch.full((B,), 10.0),
        "done": torch.zeros(B),
        "owned_mask": owned,
        "launched": launched,
        "launch_frac": launch_frac,
        "target_slot": target_slot,
    }


def test_critic_forward_and_td_loss():
    torch.manual_seed(0)
    critic = Critic(d=64, hidden=64)
    target_critic = copy.deepcopy(critic).eval()
    batch = _fake_batch(4)
    z_t = torch.randn(4, 64)
    z_next = torch.randn(4, 64)

    loss, parts = critic_loss(critic, target_critic, z_t, z_next, batch)
    assert torch.isfinite(loss)
    assert set(parts) == {"win", "val", "share"}
    scores = critic.score(z_t)
    assert scores.shape == (4,) and (scores.abs() <= 1.0).all()


def test_policy_forward_loss_and_candidate_proposal():
    torch.manual_seed(0)
    policy = ActionProposer(d=64)
    batch = _fake_batch(4)
    z_local = torch.randn(4, 44, 64) * batch["pmask"].unsqueeze(-1)
    z_global = torch.randn(4, 64)

    loss, parts = policy_loss(policy, z_local, z_global, batch)
    assert torch.isfinite(loss)
    assert set(parts) == {"gate", "ptr", "frac", "ptr_acc", "frac_acc"}

    cands = policy.propose(z_local[:1], z_global[:1], batch["pmask"][:1], batch["owned_mask"][:1], k=6)
    assert len(cands) == 6
    assert cands[1] == []  # candidate 1 is always hold-all
    for plan in cands:
        for src, tgt, frac in plan:
            assert batch["owned_mask"][0, src] and batch["pmask"][0, tgt] and src != tgt
            assert 0.0 < frac <= 1.0


def test_reactive_agent_plays_live_turns():
    """Verify full live inference loop: obs_to_tokens -> StateEncoder -> ActionProposer -> targeting.py."""
    encoder = StateEncoder(d=64, n_layers=2, n_heads=4).eval()
    policy = ActionProposer(d=64).eval()
    agent = ReactiveAgent(encoder, policy, n_players=2, device="cpu", gate_threshold=0.0)

    game = FastGame(n_players=2, seed=42)
    for _ in range(5):
        moves = agent(game.observation(0))
        assert isinstance(moves, list)
        game.step([moves, []])


@pytest.mark.replays
def test_action_target_resolution_on_real_game():
    row = read_index()[0]
    game = Replay(REPLAY_ROOT / row["file"])
    res = resolve_game_targets(game)
    assert res["target_planet"].shape == (len(game.arrays["action_step"]),)
    assert res["target_eta"].shape == (len(game.arrays["action_step"]),)
    valid = game.arrays["action_valid"]
    # Invalid orders must never be given a target planet
    assert (res["target_planet"][~valid] == -1).all()
    # Most valid orders in a standard game should hit a planet with eta >= 1
    hits = res["target_planet"][valid] >= 0
    assert hits.mean() > 0.5
    assert (res["target_eta"][valid][hits] >= 1).all()
