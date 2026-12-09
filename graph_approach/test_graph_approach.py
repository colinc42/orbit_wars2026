"""Unit and integration tests for the LGN-V1 spatial-graph architecture (`graph_approach/`)."""

import copy
import sys
from pathlib import Path

import pytest
import torch

_GRAPH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _GRAPH_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from critic import Critic, critic_loss
from functions.dataset import split_games
from functions.fastsim import FastGame
from functions.features import COL_FORECAST_START, COL_SHIPS, GLOBAL_FEATS, N_SLOTS, PLANET_FEATS
from graph_approach.agent import GraphAgent
from graph_approach.graph_encoder import (
    LGNV1GraphEncoder,
    LGNV1Pretrainer,
    build_spatial_graph,
    load_graph_encoder,
)
from graph_approach.seq_dataset import TrajectoryDataset, collate_windows
from graph_approach.world_model import (
    LatentWorldModel,
    load_world_model,
    plans_to_action_tensors,
    world_model_loss,
)
from policy import ActionProposer, policy_loss

REPLAY_ROOT = _REPO_ROOT / "replay_memory"


def _fake_window_batch(B=4, T=4, n_real=20):
    pmask = torch.zeros(B, T, N_SLOTS, dtype=torch.bool)
    pmask[:, :, :n_real] = True
    pids = torch.full((B, T, N_SLOTS), -1, dtype=torch.int32)
    pids[:, :, :n_real] = torch.arange(n_real, dtype=torch.int32).view(1, 1, n_real)

    planets = torch.rand(B, T, N_SLOTS, PLANET_FEATS) * 0.3          # non-negative realistic features
    planets[:, :, :, :2] = torch.rand(B, T, N_SLOTS, 2) * 1.8 - 0.9  # coords in [-0.9, 0.9]
    planets[:, :, :, 2:4] = torch.randn(B, T, N_SLOTS, 2) * 0.1      # velocities
    planets[:, :, :, 7] = 0.5                                        # radius = 1.5
    planets[:, :, :, 11:16] = 0.0                                    # valid owner one-hot
    owners = torch.randint(0, 5, (B, T, N_SLOTS, 1))
    planets[:, :, :, 11:16].scatter_(-1, owners, 1.0)
    planets = planets * pmask.unsqueeze(-1)

    owned = torch.zeros(B, T, N_SLOTS, dtype=torch.bool)
    owned[:, :, :5] = True
    launched = torch.zeros(B, T, N_SLOTS)
    launched[:, :, 0] = 1.0
    launched[:, :, 2] = 1.0
    target_slot = torch.full((B, T, N_SLOTS), -1, dtype=torch.long)
    target_slot[:, :, 0] = 7
    target_slot[:, :, 2] = 7  # two sources targeting same planet tests scatter_add_
    launch_frac = torch.zeros(B, T, N_SLOTS)
    launch_frac[:, :, 0] = 0.5
    launch_frac[:, :, 2] = 0.3

    return {
        "planets": planets,
        "pmask": pmask,
        "pids": pids,
        "global": torch.randn(B, T, GLOBAL_FEATS) * 0.2,
        "win": torch.randint(0, 2, (B, T), dtype=torch.float32),
        "future_share": torch.rand(B, T),
        "owned_mask": owned,
        "launched": launched,
        "launch_frac": launch_frac,
        "target_slot": target_slot,
    }


def test_spatial_graph_properties():
    """Verify flight-time neighborhood, TRN surround normalization, sun clearance, and edge cases."""
    planets = torch.zeros(2, N_SLOTS, PLANET_FEATS)
    pmask = torch.zeros(2, N_SLOTS, dtype=torch.bool)

    # Batch 0: 3 planets. 0 at (-0.5, 0), 1 at (-0.3, 0) [close], 2 at (+0.6, 0) [far & across sun].
    pmask[0, :3] = True
    planets[0, 0, :2] = torch.tensor([-0.5, 0.0])
    planets[0, 1, :2] = torch.tensor([-0.3, 0.0])
    planets[0, 2, :2] = torch.tensor([0.6, 0.0])
    planets[0, :3, 7] = 0.5  # radius = 1.5

    # Batch 1: isolated single planet (must produce zero TRN weights with no NaNs)
    pmask[1, 0] = True
    planets[1, 0, :2] = torch.tensor([0.4, 0.4])

    edge_feats, local_mask, w_trn = build_spatial_graph(planets, pmask, local_turns=5.0, trn_sigma=5.0)
    assert edge_feats.shape == (2, N_SLOTS, N_SLOTS, 5)
    assert local_mask.shape == (2, N_SLOTS, N_SLOTS)
    assert w_trn.shape == (2, N_SLOTS, N_SLOTS)
    assert torch.isfinite(edge_feats).all() and torch.isfinite(w_trn).all()

    # Planet 0 -> 1 is ~7 board units (~2 turns) -> inside local_turns=5.0; 0 -> 2 is ~52 units (~15 turns) -> outside
    assert local_mask[0, 0, 1].item() is True
    assert local_mask[0, 0, 2].item() is False
    assert local_mask[0, 0, 0].item() is True
    assert not local_mask[0, 0, 3:].any().item()

    # Segment 0 -> 2 passes directly through the sun at (0, 0) -> negative sun_clearance
    assert edge_feats[0, 0, 2, 3].item() < 0.0
    assert edge_feats[0, 0, 1, 3].item() > 0.0

    # TRN surround weights: zero diagonal, row-sum == 1.0 on real planets with neighbors, closer > farther
    assert (torch.diagonal(w_trn, dim1=1, dim2=2) == 0).all()
    assert torch.allclose(w_trn[0, :3].sum(dim=-1), torch.ones(3), atol=1e-5)
    assert w_trn[0, 0, 1].item() > w_trn[0, 0, 2].item()
    assert (w_trn[0, 3:] == 0).all()
    assert (w_trn[1] == 0).all()


def test_tonic_passthrough_at_initialization():
    """Thalamic gate must initialize cleanly at gain == 1.0 (tonic passthrough) on turns 0 and 1."""
    torch.manual_seed(0)
    encoder = LGNV1GraphEncoder(d=64, n_m_layers=1, n_p_layers=2, n_heads=4).eval()
    seq = _fake_window_batch(B=2, T=2, n_real=18)

    _, _, _, aux_list = encoder.forward_sequence(seq)
    for t in range(2):
        pm = seq["pmask"][:, t]
        gain = aux_list[t]["gain"]
        mod = aux_list[t]["mod"]
        assert torch.allclose(mod[pm], torch.zeros_like(mod[pm]), atol=1e-5)
        assert torch.allclose(gain[pm], torch.ones_like(gain[pm]), atol=1e-4)
        assert (gain[~pm] == 0).all()


def test_padding_invariance_single_and_streaming():
    """Garbage in padded slots must not affect real outputs on single frames or multi-turn streams."""
    torch.manual_seed(0)
    encoder = LGNV1GraphEncoder(d=64, n_m_layers=2, n_p_layers=2, n_heads=4).eval()
    # Perturb zero-init gate weights so TRN, Layer-6, M-feedback, and Brainstem are all active!
    with torch.no_grad():
        for p in encoder.thalamic_gate.parameters():
            p.add_(0.05 * torch.randn_like(p))

    seq1 = _fake_window_batch(B=2, T=3, n_real=15)
    seq2 = {k: v.clone() for k, v in seq1.items()}
    seq2["planets"][:, :, 15:] = torch.randn(2, 3, N_SLOTS - 15, PLANET_FEATS) * 100.0
    seq2["pids"][:, :, 15:] = 999

    zl1, zg1, _, _ = encoder.forward_sequence(seq1)
    zl2, zg2, _, _ = encoder.forward_sequence(seq2)

    assert torch.allclose(zl1, zl2, atol=1e-5)
    assert torch.allclose(zg1, zg2, atol=1e-5)
    assert (zl2[~seq2["pmask"]] == 0).all()

    # Single-planet edge case must stay finite
    tiny = _fake_window_batch(B=1, T=2, n_real=1)
    zl_t, zg_t, _, _ = encoder.forward_sequence(tiny)
    assert torch.isfinite(zl_t).all() and torch.isfinite(zg_t).all()


def test_multistep_permutation_equivariance_and_comet_alignment():
    """Independently shuffling planet slots every turn must stay equivariant via `pids`,
    and newly spawned comets in an expired comet's slot must not inherit stale state.
    """
    torch.manual_seed(1)
    encoder = LGNV1GraphEncoder(d=64, n_m_layers=1, n_p_layers=2, n_heads=4).eval()
    with torch.no_grad():
        for p in encoder.thalamic_gate.parameters():
            p.add_(0.05 * torch.randn_like(p))

    seq = _fake_window_batch(B=1, T=3, n_real=16)
    # Turn 0: base planets 0..15
    # Turn 1: comet pid=40 spawns in slot 16
    seq["pmask"][0, 1, 16] = True
    seq["pids"][0, 1, 16] = 40
    seq["planets"][0, 1, 16] = torch.randn(PLANET_FEATS) * 0.2
    seq["planets"][0, 1, 16, :2] = torch.tensor([0.3, -0.2])
    # Turn 2: comet 40 expired, brand-new comet pid=44 occupies the SAME slot 16
    seq["pmask"][0, 2, 16] = True
    seq["pids"][0, 2, 16] = 44
    seq["planets"][0, 2, 16] = torch.randn(PLANET_FEATS) * 0.2
    seq["planets"][0, 2, 16, :2] = torch.tensor([-0.4, 0.5])

    zl_orig, zg_orig, _, aux_orig = encoder.forward_sequence(seq)

    # New comet 44 at slot 16 on turn 2 must NOT inherit expired comet 40's state
    assert aux_orig[2]["has_prev"][0, 16].item() is False
    assert aux_orig[2]["has_prev"][0, :16].all().item() is True

    # Independently permute slots on every single turn
    perms = [torch.randperm(N_SLOTS) for _ in range(3)]
    seq_p = {
        "planets": torch.stack([seq["planets"][:, t, perms[t]] for t in range(3)], dim=1),
        "pmask": torch.stack([seq["pmask"][:, t, perms[t]] for t in range(3)], dim=1),
        "pids": torch.stack([seq["pids"][:, t, perms[t]] for t in range(3)], dim=1),
        "global": seq["global"],
    }
    zl_perm, zg_perm, _, _ = encoder.forward_sequence(seq_p)

    for t in range(3):
        assert torch.allclose(zl_perm[:, t], zl_orig[:, t, perms[t]], atol=1e-4)
        assert torch.allclose(zg_perm[:, t], zg_orig[:, t], atol=1e-4)


def test_temporal_feedback_and_surprise_burst():
    """Active temporal feedback must change outputs vs cold start and raise surprise on sudden events."""
    torch.manual_seed(2)
    encoder = LGNV1GraphEncoder(d=64, n_m_layers=1, n_p_layers=2, n_heads=4).eval()
    with torch.no_grad():
        for p in encoder.thalamic_gate.parameters():
            p.add_(0.08 * torch.randn_like(p))

    seq_calm = _fake_window_batch(B=1, T=2, n_real=12)
    # Turn 1 matches turn 0 closely (predictable calm evolution)
    seq_calm["planets"][:, 1] = seq_calm["planets"][:, 0]

    # Turn 1 with a surprise spike on planet 0 (ships dropped + sudden incoming enemy fleet)
    seq_surp = {k: v.clone() for k, v in seq_calm.items()}
    seq_surp["planets"][0, 1, 0, COL_SHIPS] += 0.8
    seq_surp["planets"][0, 1, 0, COL_FORECAST_START : COL_FORECAST_START + 12] += 1.5

    zl_calm, zg_calm, _, aux_calm = encoder.forward_sequence(seq_calm)
    zl_surp, zg_surp, _, aux_surp = encoder.forward_sequence(seq_surp)

    # Surprise magnitude on planet 0 must jump sharply on the unexpected event
    assert aux_surp[1]["surprise"][0, 0].item() > aux_calm[1]["surprise"][0, 0].item() + 0.05

    # Compare closed-loop step 1 vs cold single-frame step 1 (no prev_state)
    frame1 = {
        "planets": seq_calm["planets"][:, 1],
        "pmask": seq_calm["pmask"][:, 1],
        "pids": seq_calm["pids"][:, 1],
        "global": seq_calm["global"][:, 1],
    }
    zl_cold, zg_cold = encoder(frame1)
    assert not torch.allclose(zl_calm[:, 1], zl_cold, atol=1e-4)
    assert not torch.allclose(zg_calm[:, 1], zg_cold, atol=1e-4)


def test_pretrainer_backward_and_checkpoint_roundtrip(tmp_path):
    """Verify all pretraining losses are finite, grads flow to every stream, and checkpoint reloads."""
    torch.manual_seed(3)
    encoder = LGNV1GraphEncoder(d=64, n_m_layers=1, n_p_layers=2, n_heads=4)
    pretrainer = LGNV1Pretrainer(encoder)
    seq = _fake_window_batch(B=4, T=3, n_real=18)

    loss, parts = pretrainer(seq)
    assert torch.isfinite(loss)
    expected_keys = {
        "owner", "ships", "fc", "fid", "glob", "map", "reg",
        "win", "share", "bc_gate", "bc_frac", "l6", "mod_l1", "g_mean", "g_std", "surp",
    }
    assert set(parts) == expected_keys

    loss.backward()
    # Every biological component must receive non-None finite gradients
    for name in (
        "drive_m.0.weight",
        "drive_p.weight",
        "drive_k.weight",
        "m_blocks.0.qkv.weight",
        "p_blocks.0.qkv.weight",
        "thalamic_gate.tonic_bias",
        "thalamic_gate.layer6_pred.0.weight",
        "thalamic_gate.m_to_gate.2.weight",
        "thalamic_gate.v1_to_gate.2.weight",
        "thalamic_gate.err_to_gate.2.weight",
        "thalamic_gate.brainstem_to_gate.weight",
    ):
        param = dict(encoder.named_parameters())[name]
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"bad grad for {name}"

    # Checkpoint round-trip
    ckpt_path = tmp_path / "graph_encoder.pt"
    torch.save({"config": encoder.config, "encoder": encoder.state_dict()}, ckpt_path)
    reloaded = load_graph_encoder(ckpt_path)
    frame = {k: v[:, 0] for k, v in seq.items() if k in ("planets", "pmask", "pids", "global")}
    encoder.eval()
    with torch.no_grad():
        zl1, zg1 = encoder(frame)
        zl2, zg2 = reloaded(frame)
    assert torch.allclose(zl1, zl2, atol=1e-6)
    assert torch.allclose(zg1, zg2, atol=1e-6)


def test_downstream_critic_policy_and_world_model(tmp_path):
    """Verify compatibility with reused Critic & ActionProposer plus action-conditioned LatentWorldModel."""
    torch.manual_seed(4)
    d = 64
    encoder = LGNV1GraphEncoder(d=d, n_m_layers=1, n_p_layers=2, n_heads=4).eval()
    seq = _fake_window_batch(B=4, T=5, n_real=18)

    with torch.no_grad():
        z_ls, z_gs, _, _ = encoder.forward_sequence(seq)  # (4, 5, 44, 64), (4, 5, 64)

    # 1. Reused Critic + TD loss
    critic = Critic(d=d, hidden=64)
    target_critic = copy.deepcopy(critic).eval()
    td_batch = {
        "win": seq["win"][:, -1],
        "future_share": seq["future_share"][:, -1],
        "dt": torch.full((4,), 10.0),
        "done": torch.zeros(4),
    }
    c_loss, c_parts = critic_loss(critic, target_critic, z_gs[:, 1], z_gs[:, -1], td_batch)
    assert torch.isfinite(c_loss) and set(c_parts) == {"win", "val", "share"}

    # 2. Reused ActionProposer + policy_loss
    policy = ActionProposer(d=d)
    p_batch = {k: v[:, -1] for k, v in seq.items()}
    p_loss, p_parts = policy_loss(policy, z_ls[:, -1], z_gs[:, -1], p_batch)
    assert torch.isfinite(p_loss) and set(p_parts) == {"gate", "ptr", "frac", "ptr_acc", "frac_acc"}

    # 3. Action-Conditioned LatentWorldModel: training loss + gradients + action sensitivity
    wm = LatentWorldModel(d=d, n_heads=4)
    wm_loss, wm_parts = world_model_loss(wm, z_ls, z_gs, seq, warmup_steps=2)
    assert torch.isfinite(wm_loss)
    assert set(wm_parts) == {"z_glob", "z_delta", "z_loc", "share", "cos"}
    wm_loss.backward()
    assert wm.action_encoder.send_mlp[0].weight.grad is not None
    assert wm.global_lstm.weight_ih.grad is not None

    # Action conditioning must actually differentiate a launch plan from holding all
    wm.eval()
    plans = [
        [(0, 7, 0.7), (2, 7, 0.5)],
        [],
        [(1, 10, 0.3)],
    ]
    act = plans_to_action_tensors(plans)
    assert act["launched"].shape == (3, N_SLOTS)
    zg_traj, zl_traj = wm.imagine(z_ls[:1, 1], z_gs[:1, 1], seq["pmask"][:1, 1], plans, horizon=3)
    assert zg_traj.shape == (3, 3, d)
    assert zl_traj.shape == (3, 3, N_SLOTS, d)
    assert not torch.allclose(zg_traj[0, 0], zg_traj[1, 0], atol=1e-5)

    # Also test greedy-policy continuation during imagination
    zg_traj_pol, _ = wm.imagine(
        z_ls[:1, 1],
        z_gs[:1, 1],
        seq["pmask"][:1, 1],
        plans,
        horizon=3,
        continuation_policy=policy.eval(),
        owned_mask=seq["owned_mask"][:1, 1],
    )
    assert zg_traj_pol.shape == (3, 3, d) and torch.isfinite(zg_traj_pol).all()

    # World-model checkpoint round-trip
    wm_path = tmp_path / "world_model.pt"
    torch.save({"config": wm.config, "world_model": wm.state_dict()}, wm_path)
    wm_reloaded = load_world_model(wm_path)
    zg_traj_2, _ = wm_reloaded.imagine(z_ls[:1, 1], z_gs[:1, 1], seq["pmask"][:1, 1], plans, horizon=3)
    assert torch.allclose(zg_traj, zg_traj_2, atol=1e-6)


def test_graph_agent_live_reactive_and_lookahead():
    """Verify full streaming live gameplay in both reactive and lookahead modes via `FastGame`."""
    torch.manual_seed(5)
    d = 64
    encoder = LGNV1GraphEncoder(d=d, n_m_layers=1, n_p_layers=2, n_heads=4).eval()
    policy = ActionProposer(d=d).eval()
    wm = LatentWorldModel(d=d, n_heads=4).eval()
    critic = Critic(d=d, hidden=64).eval()

    # Reactive streaming mode
    reactive_agent = GraphAgent(encoder, policy, n_players=2, device="cpu", gate_threshold=0.0, sample_gate=False)
    assert not reactive_agent.uses_lookahead
    game = FastGame(n_players=2, seed=42)
    for _ in range(5):
        moves = reactive_agent(game.observation(0))
        assert isinstance(moves, list)
        assert reactive_agent.prev_state is not None
        assert reactive_agent.last_aux is not None
        game.step([moves, []])
    reactive_agent.reset()
    assert reactive_agent.prev_state is None

    # Full latent-space lookahead mode (K=6 candidates, H=3 steps)
    lookahead_agent = GraphAgent(
        encoder,
        policy,
        world_model=wm,
        critic=critic,
        n_players=2,
        device="cpu",
        num_candidates=6,
        plan_horizon=3,
        gate_threshold=0.0,
    )
    assert lookahead_agent.uses_lookahead
    game2 = FastGame(n_players=2, seed=43)
    for _ in range(5):
        moves = lookahead_agent(game2.observation(0))
        assert isinstance(moves, list)
        assert lookahead_agent.prev_state is not None
        game2.step([moves, []])


def test_cuda_bf16_forward_and_backward():
    """Verify full LGN-V1 pretrainer and LatentWorldModel run cleanly under CUDA bf16 autocast."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float32
    seq = {k: v.to(device) for k, v in _fake_window_batch(B=4, T=5, n_real=18).items()}

    encoder = LGNV1GraphEncoder().to(device)
    pretrainer = LGNV1Pretrainer(encoder).to(device)
    wm = LatentWorldModel(d=encoder.d, n_heads=encoder.n_heads).to(device)

    with torch.autocast("cuda", dtype=dtype):
        loss, parts = pretrainer(seq)
    loss.backward()
    assert torch.isfinite(loss) and 0.9 <= parts["g_mean"] <= 1.1

    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        z_ls, z_gs, _, _ = encoder.forward_sequence(seq)
    wm_loss, _ = world_model_loss(wm, z_ls.float(), z_gs.float(), seq, warmup_steps=2)
    wm_loss.backward()
    assert torch.isfinite(wm_loss)


@pytest.mark.replays
def test_trajectory_dataset_and_real_pretraining_step():
    """Stream real multi-turn windows from `replay_memory/` and run one LGN-V1 training step."""
    if not split_games(REPLAY_ROOT, "train"):
        pytest.skip("no forecast files yet: run python precompute.py --games 20")

    stream = iter(TrajectoryDataset(REPLAY_ROOT, "train", window=4, pool_size=4, samples_per_game=4))
    batch = collate_windows([next(stream) for _ in range(8)])
    assert batch["planets"].shape == (8, 4, N_SLOTS, PLANET_FEATS)
    assert batch["pmask"].shape == (8, 4, N_SLOTS)
    assert batch["pids"].shape == (8, 4, N_SLOTS)
    assert batch["global"].shape == (8, 4, GLOBAL_FEATS)

    encoder = LGNV1GraphEncoder()
    pretrainer = LGNV1Pretrainer(encoder)
    optimizer = torch.optim.AdamW(pretrainer.parameters(), lr=1e-3)
    loss, parts = pretrainer(batch)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert 0.8 <= parts["g_mean"] <= 1.2  # starts near tonic passthrough 1.0

    # Also verify TD window mode (`td_horizons=(10,)`)
    td_stream = iter(
        TrajectoryDataset(REPLAY_ROOT, "train", window=3, td_horizons=(10,), pool_size=4, samples_per_game=4)
    )
    td_batch = collate_windows([next(td_stream) for _ in range(4)])
    assert td_batch["planets"].shape == (4, 3, N_SLOTS, PLANET_FEATS)
    assert td_batch["next_planets"].shape == (4, 3, N_SLOTS, PLANET_FEATS)
    assert td_batch["dt"].shape == (4,)
    assert td_batch["done"].shape == (4,)
