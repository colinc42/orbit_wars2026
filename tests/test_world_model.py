"""Tests for the Prefrontal World Model (`world_model.py`) and Lookahead Agent (`agent.py`)."""

import torch

from critic import Critic
from functions.fastsim import FastGame
from planner_approach.agent import LatentPlannerAgent
from planner_approach.encoder import StateEncoder
from planner_approach.world_model import WorldModel, world_model_loss
from policy import ActionProposer


def test_world_model_rollout_and_action_conditioning():
    torch.manual_seed(0)
    B, d = 4, 64
    wm = WorldModel(d=d, hidden=64, n_layers=2)
    critic = Critic(d=d, hidden=64).eval()
    for p in critic.parameters():
        p.requires_grad_(False)

    z_local = torch.randn(B, 44, d)
    z_t = torch.randn(B, d)
    z_true = torch.randn(B, len(wm.horizons), d)

    owned = torch.zeros(B, 44, dtype=torch.bool)
    owned[:, :4] = True
    tgt = torch.full((B, 44), -1, dtype=torch.long)
    tgt[:, 0] = 5
    frac = torch.zeros(B, 44)
    frac[:, 0] = 0.5

    batch = {
        "owned_mask": owned,
        "target_slot": tgt,
        "launch_frac": frac,
        "fut_valid": torch.ones(B, len(wm.horizons), dtype=torch.bool),
    }
    loss, parts = world_model_loss(wm, critic, z_local, z_t, z_true, batch)
    assert torch.isfinite(loss)
    assert set(parts) == {"mse", "dcos", "val", "share"}
    loss.backward()

    # Different actions must produce different imagined futures.
    with torch.no_grad():
        z_act = wm(z_local, z_t, owned & (tgt >= 0), tgt, frac)
        z_hold = wm(z_local, z_t, torch.zeros_like(owned), tgt, frac)
    assert z_act.shape == (B, len(wm.horizons), d)
    assert not torch.allclose(z_act, z_hold)


def test_latent_planner_agent_plays_live_turns():
    d = 64
    agent = LatentPlannerAgent(
        encoder=StateEncoder(d=d, n_layers=2, n_heads=4),
        policy=ActionProposer(d=d),
        world_model=WorldModel(d=d, hidden=64, n_layers=2),
        critic=Critic(d=d, hidden=64),
        n_players=2,
        n_candidates=6,
        device="cpu",
    )
    game = FastGame(n_players=2, seed=7)
    for _ in range(5):
        moves = agent(game.observation(0))
        assert isinstance(moves, list)
        game.step([moves, []])
