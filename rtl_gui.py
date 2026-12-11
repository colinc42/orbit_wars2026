"""Game-Like Visual Lab & Live Arena for the Real-Time Learning (RTL) Orbit Wars Agent.

Features:
  - Main Menu & Agent Roster:
      * Continue any previously lived agent (`checkpoints/rtl_agent.pt` or named lives
        under `checkpoints/lives/<name>/`) with age, win-rate form, and memory stats.
      * Birth a brand-new named agent from `checkpoints/rtl_bootstrap.pt` (or clone a
        saved life) with customizable live LR, training cadence, and sleep settings.
  - Three Interactive Experience / Curriculum Planners:
      1. Random Pool (Checkboxes): tick any mix of Scripted, Kaggle Competitor, and
         Neural opponents (including `rtl_bootstrap` self-play) and generate a randomized
         match sequence.
      2. 3-Choice Challenger Draft: after every match + 4-stage sleep cycle, pick your
         agent's next opponent from 3 Elo-stratified challenger cards (Warm-Up / Peer /
         Boss) showing Elo ratings and your agent's lifetime W-L record against each!
      3. Custom Match Queue: build, reorder, add, or remove opponents in any exact order
         — even live while a match is running!
  - Live Dark-Space Orbital Arena & Brain Telemetry:
      * Real-time orbital simulation, glowing gold `MemoryCompressor` 6-query attention
        halos, Dual Sequence Critics (`Power`, `50t Ship Share`, `Dream Confidence`),
        4 Linear Concept Axes, Action Mode Badge (`HOLD`, `ACTIVE`, `CARRIED a_hat_1`,
        `REFLEX APPROVED`), live Win-Rate Sparkline, and 4-Stage Sleep Log.

Zero extra dependencies (uses Python stdlib `tkinter`).

Usage:
    .venv\\Scripts\\python rtl_gui.py
"""

import json
import math
import queue
import random
import re
import shutil
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functions.competitors import list_competitors, load_elo_ladder
from functions.dataset import _load_game_bundle
from functions.fastsim import FastGame, as_callable
from functions.features import start_turns
from functions.generate_custom_replays import (
    CKPT_DIR as PLANNER_CKPT_DIR,
    GRAPH_CKPT_DIR,
    build_agent,
)
from functions.replay import (
    Recorder,
    Replay,
    append_replay,
    next_replay_index,
    save_replay,
    scramble_start,
)
from functions.sim import (
    BOARD_SIZE,
    CENTER,
    F_ANGLE,
    F_OWNER,
    F_SHIPS,
    F_X,
    F_Y,
    P_ID,
    P_OWNER,
    P_PROD,
    P_RADIUS,
    P_SHIPS,
    P_X,
    P_Y,
    SUN_RADIUS,
)
from realtime import (
    DEFAULT_BOOTSTRAP_CKPT,
    DEFAULT_LIFE_CKPT,
    DEFAULT_MEMORY_INDEX,
    DEFAULT_REPLAYS,
    _build_game_meta,
    encode_live_state,
    init_agent_and_optimizer,
    init_memory_index,
    load_life_checkpoint,
    obs_to_tensors,
    pack_checkpoint_state,
    parse_args,
    realtime_train_step,
    reflect_on_game,
    reset_agent_for_new_game,
    save_life_checkpoint,
    select_live_moves,
)

LIVES_DIR = ROOT / "checkpoints" / "lives"

# Dark-space visual palette
BG_DARK = "#0b1020"
BG_PANEL = "#111827"
BG_CARD = "#1a2235"
BG_CARD_HI = "#23304a"
FG_TEXT = "#e5e7eb"
FG_MUTED = "#94a3b8"
COL_HERO = "#38bdf8"        # cyan = RTL agent
COL_ENEMIES = ("#f87171", "#fbbf24", "#a78bfa")
COL_NEUTRAL = "#64748b"
COL_SUN = "#f59e0b"
COL_SUN_GLOW = "#78350f"
COL_SPOTLIGHT = "#facc15"   # gold = MemoryCompressor attention spotlight
COL_COMET = "#67e8f9"
COL_GREEN = "#34d399"
COL_PURPLE = "#c084fc"
COL_RED = "#f87171"

# Competitors whose external pack files might not be present on every machine
_PACK_REQUIREMENTS = {
    "luca": ("functions/competitors/_packs/luca",),
    "ender": ("functions/competitors/_packs/ender",),
    "mors_v45": ("functions/competitors/_packs/mors_v45/main.py",),
    "jacklvd_v2": ("functions/competitors/_packs/jacklvd_v2/main.py",),
}

SCRIPTED_CATALOG = ("starter", "turtle", "economist", "hunter", "lead-sniper", "comet-chaser")
NEURAL_CATALOG = ("planner", "graph_planner", "rtl_bootstrap")


# =============================================================================
# 1. Opponent Catalog & Named Saved-Life Helpers
# =============================================================================

def _competitor_runnable(name):
    reqs = _PACK_REQUIREMENTS.get(name)
    if not reqs:
        return True
    return all((ROOT / r).exists() for r in reqs)


def load_opponent_catalog():
    """Return `(tiers_dict, elo_map)` of verified runnable opponents grouped by tier."""
    elos, _, _ = load_elo_ladder()
    elo_map = {k: int(round(v)) for k, v in elos.items()}
    # Approximate Elos for neural rivals so Challenger Cards can stratify them cleanly
    elo_map.setdefault("planner", 660)
    elo_map.setdefault("graph_planner", 743)
    elo_map.setdefault("rtl_bootstrap", 530)

    scripted = [b for b in SCRIPTED_CATALOG]
    raw_comps = [c for c in list_competitors() if c not in SCRIPTED_CATALOG and _competitor_runnable(c)]
    # Drop ultra-weak broken/trivial bots only if desired; keep all working calibrated ones sorted by Elo
    competitors = sorted(raw_comps, key=lambda n: elo_map.get(n, 500))
    neural = []
    if (PLANNER_CKPT_DIR / "encoder.pt").exists():
        neural.append("planner")
    if (GRAPH_CKPT_DIR / "graph_encoder.pt").exists():
        neural.append("graph_planner")
    if DEFAULT_BOOTSTRAP_CKPT.exists():
        neural.append("rtl_bootstrap")

    tiers = {
        "Scripted": scripted,
        "Kaggle Competitors": competitors,
        "Neural Rivals": neural,
    }
    return tiers, elo_map


def resolve_opponent_callable(spec, n_players, device, cache):
    """Build a callable opponent for any scripted bot, competitor, or neural rival."""
    if spec == "rtl_bootstrap":
        return build_agent(
            "rtl",
            n_players=n_players,
            device=device,
            candidates=18,
            rtl_ckpt=DEFAULT_BOOTSTRAP_CKPT,
            cache=cache,
        )
    if spec in ("planner", "1step", "reactive", "graph_planner", "graph_1step", "graph_reactive"):
        return build_agent(
            spec,
            n_players=n_players,
            device=device,
            candidates=16,
            ckpt_dir=PLANNER_CKPT_DIR,
            graph_ckpt_dir=GRAPH_CKPT_DIR,
            horizon=3,
            cache=cache,
        )
    return as_callable(spec)


def _safe_life_slug(name):
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return slug or f"agent_{int(time.time())}"


def _read_life_summary(name, ckpt_path, mem_path, is_default=False):
    """Inspect a saved life checkpoint + sidecar metadata without loading GPU tensors."""
    meta_path = ckpt_path.parent / (f"{ckpt_path.stem}_meta.json" if is_default else "meta.json")
    opp_record = {}
    display_name = name
    if meta_path.exists():
        try:
            meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
            opp_record = meta_json.get("opp_record", {})
            if meta_json.get("name"):
                display_name = str(meta_json["name"])
        except Exception:
            opp_record = {}

    info = {
        "name": display_name,
        "ckpt_path": Path(ckpt_path),
        "mem_path": Path(mem_path),
        "meta_path": meta_path,
        "is_default": is_default,
        "games_played": 0,
        "total_turns": 0,
        "total_updates": 0,
        "win_history": [],
        "opp_record": opp_record,
        "bank_size": 0,
        "mtime": ckpt_path.stat().st_mtime if ckpt_path.exists() else 0.0,
    }
    if ckpt_path.exists():
        try:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            info["games_played"] = int(ck.get("games_played", 0))
            info["total_turns"] = int(ck.get("total_turns", 0))
            info["total_updates"] = int(ck.get("total_updates", 0))
            info["win_history"] = list(ck.get("win_history", []))
        except Exception:
            pass
    if mem_path.exists():
        try:
            md = torch.load(mem_path, map_location="cpu", weights_only=False)
            info["bank_size"] = len(md.get("pointers", []))
        except Exception:
            pass
    return info


def discover_saved_lives():
    """Return list of saved living agents (default `rtl_agent.pt` + named `checkpoints/lives/*`)."""
    lives = []
    if DEFAULT_LIFE_CKPT.exists():
        lives.append(_read_life_summary("Voyager One", DEFAULT_LIFE_CKPT, DEFAULT_MEMORY_INDEX, is_default=True))
    if LIVES_DIR.exists():
        for d in sorted(LIVES_DIR.iterdir()):
            if d.is_dir() and (d / "agent.pt").exists():
                lives.append(_read_life_summary(d.name, d / "agent.pt", d / "memory_index.pt", is_default=False))
    lives.sort(key=lambda x: -x["mtime"])
    return lives


def save_life_meta(meta_path, opp_record, name):
    meta_path = Path(meta_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"name": name, "opp_record": opp_record}, indent=2), encoding="utf-8")
    tmp.replace(meta_path)


def pick_three_challengers(pool, elo_map, rng):
    """Select 3 distinct Elo-stratified challenger cards: (Warm-Up, Peer Rival, Boss Fight)."""
    unique = list(dict.fromkeys(pool))
    if len(unique) <= 3:
        return [(o, ("Warm-Up", "Peer Rival", "Boss Fight")[i % 3]) for i, o in enumerate(unique)]

    ordered = sorted(unique, key=lambda o: elo_map.get(o, 520))
    n = len(ordered)
    lo_band = ordered[: max(1, n // 3)]
    mid_band = ordered[max(1, n // 3) : max(2, (2 * n) // 3)]
    hi_band = ordered[max(2, (2 * n) // 3) :]

    chosen = []
    used = set()
    for band, label in ((lo_band, "Warm-Up"), (mid_band, "Peer Rival"), (hi_band, "Boss Fight")):
        avail = [o for o in band if o not in used] or [o for o in ordered if o not in used]
        if avail:
            pick = avail[int(rng.integers(0, len(avail)))]
            chosen.append((pick, label))
            used.add(pick)
    return chosen


# =============================================================================
# 2. Main Application (`RTLLifeGUI`)
# =============================================================================

class RTLLifeGUI:
    """Two-screen game-like Tkinter dashboard driving `realtime.py` in a background thread."""

    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.root.title("Orbit Wars — RTL Neural Life Lab")
        self.root.configure(bg=BG_DARK)
        self.root.geometry("1320x800")
        self.root.minsize(1140, 700)

        self.tiers, self.elo_map = load_opponent_catalog()
        self.all_opponents = [o for grp in self.tiers.values() for o in grp]
        self.saved_lives = []
        self.selected_life = None
        self.active_life = None
        self.opp_record = {}

        # Worker & synchronization primitives
        self.ui_queue = queue.Queue(maxsize=6)
        self.log_queue = queue.Queue()
        self.running_ev = threading.Event()
        self.stop_ev = threading.Event()
        self.step_once_ev = threading.Event()
        self.skip_game_ev = threading.Event()
        self.draft_ev = threading.Event()
        self.draft_choice = None
        self.queue_lock = threading.Lock()
        self.match_queue = []
        self.worker_thread = None
        self.ui_rng = np.random.default_rng(int(time.time()) % 100000)

        # Shared Tk variables
        self.planner_mode_var = tk.StringVar(value="pool")   # "pool" | "draft" | "queue"
        self.pool_vars = {}
        default_pool = set(s.strip() for s in args.opponents.split(",") if s.strip())
        for opp in self.all_opponents:
            self.pool_vars[opp] = tk.BooleanVar(value=(opp in default_pool))

        self.pool_games_var = tk.IntVar(value=max(1, int(args.games)))
        self.draft_endless_var = tk.BooleanVar(value=True)
        self.draft_games_var = tk.IntVar(value=10)
        self.custom_add_var = tk.StringVar(value=self.all_opponents[0] if self.all_opponents else "economist")

        self.lr_var = tk.DoubleVar(value=float(args.lr))
        self.train_every_var = tk.IntVar(value=int(args.train_every))
        self.refl_steps_var = tk.IntVar(value=int(args.reflection_steps))
        self.cands_var = tk.IntVar(value=int(args.candidates))
        self.delay_ms_var = tk.IntVar(value=55)
        self.show_spotlight_var = tk.BooleanVar(value=True)
        self.save_replays_var = tk.BooleanVar(value=not args.no_save_replays)
        self.status_var = tk.StringVar(value="IDLE — Plan matches & press Start")

        # Main Menu variables
        self.new_name_var = tk.StringVar(value="Voyager Two")
        self.new_source_var = tk.StringVar(value="Pre-Life Bootstrap (rtl_bootstrap.pt)")

        self.latest_frame = None
        self.draft_overlay = None

        # Root container that swaps cleanly between Main Menu and Arena View
        self.container = tk.Frame(self.root, bg=BG_DARK)
        self.container.pack(fill=tk.BOTH, expand=True)

        self.menu_frame = tk.Frame(self.container, bg=BG_DARK)
        self.arena_frame = tk.Frame(self.container, bg=BG_DARK)

        self._build_main_menu()
        self._build_arena_view()
        self._show_main_menu()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(25, self._poll_queues)

    # -------------------------------------------------------------------------
    # VIEW 1: Main Menu & Saved Agent Roster
    # -------------------------------------------------------------------------

    def _build_main_menu(self):
        # Header Banner
        hdr = tk.Frame(self.menu_frame, bg=BG_PANEL, padx=24, pady=18)
        hdr.pack(fill=tk.X)
        tk.Label(
            hdr, text="ORBIT WARS  //  RTL NEURAL LIFE LAB",
            bg=BG_PANEL, fg=COL_HERO, font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w")
        tk.Label(
            hdr,
            text="Birth a new brain, continue a veteran life, and curate every match & sleep cycle in real time.",
            bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(3, 0))

        body = tk.Frame(self.menu_frame, bg=BG_DARK, padx=24, pady=20)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # Left Column: Saved Lives Roster + Inspector Card
        left = tk.Frame(body, bg=BG_PANEL, padx=16, pady=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        ltop = tk.Frame(left, bg=BG_PANEL)
        ltop.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            ltop, text="CONTINUE A LIVING AGENT", bg=BG_PANEL, fg=COL_GREEN,
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT)
        tk.Button(
            ltop, text="↻ Refresh", command=self._refresh_roster,
            bg="#1e293b", fg=FG_TEXT, font=("Segoe UI", 8), relief=tk.FLAT, padx=8, pady=2,
        ).pack(side=tk.RIGHT)

        self.roster_list = tk.Listbox(
            left, bg=BG_CARD, fg=FG_TEXT, selectbackground="#0369a1", selectforeground="white",
            font=("Consolas", 10), relief=tk.FLAT, highlightthickness=0, height=9, activestyle="none",
        )
        self.roster_list.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self.roster_list.bind("<<ListboxSelect>>", self._on_roster_select)
        self.roster_list.bind("<Double-Button-1>", lambda _e: self._continue_selected_life())

        # Inspector Card for selected life
        self.inspector_card = tk.Frame(left, bg=BG_CARD, padx=14, pady=12)
        self.inspector_card.pack(fill=tk.X, pady=(0, 12))
        self.insp_title = tk.Label(
            self.inspector_card, text="Select a saved life above", bg=BG_CARD, fg="white",
            font=("Segoe UI", 12, "bold"), anchor="w",
        )
        self.insp_title.pack(fill=tk.X)
        self.insp_stats = tk.Label(
            self.inspector_card, text="—", bg=BG_CARD, fg=FG_MUTED,
            font=("Consolas", 9), justify=tk.LEFT, anchor="w",
        )
        self.insp_stats.pack(fill=tk.X, pady=(4, 6))
        self.insp_form_canvas = tk.Canvas(self.inspector_card, height=24, bg="#0f172a", highlightthickness=0)
        self.insp_form_canvas.pack(fill=tk.X)

        lbtns = tk.Frame(left, bg=BG_PANEL)
        lbtns.pack(fill=tk.X)
        self.continue_btn = tk.Button(
            lbtns, text="▶ Continue Selected Life", command=self._continue_selected_life,
            bg="#0284c7", fg="white", font=("Segoe UI", 11, "bold"), relief=tk.FLAT, padx=16, pady=8,
        )
        self.continue_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.delete_btn = tk.Button(
            lbtns, text="Delete", command=self._delete_selected_life,
            bg="#7f1d1d", fg="#fecaca", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=12, pady=8,
        )
        self.delete_btn.pack(side=tk.RIGHT)

        # Right Column: Birth Brand-New Agent
        right = tk.Frame(body, bg=BG_PANEL, padx=16, pady=14)
        right.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right, text="BIRTH A BRAND-NEW AGENT", bg=BG_PANEL, fg=COL_SPOTLIGHT,
            font=("Segoe UI", 11, "bold"), anchor="w",
        ).pack(fill=tk.X, pady=(0, 10))

        form = tk.Frame(right, bg=BG_CARD, padx=14, pady=12)
        form.pack(fill=tk.BOTH, expand=True, pady=(0, 12))

        def _row(label, widget_fn):
            tk.Label(form, text=label, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9), anchor="w").pack(fill=tk.X, pady=(6, 2))
            w = widget_fn(form)
            w.pack(fill=tk.X)
            return w

        _row("Agent Name (saved in checkpoints/lives/<name>/):", lambda p: tk.Entry(
            p, textvariable=self.new_name_var, bg="#0f172a", fg="white",
            insertbackground="white", font=("Consolas", 11), relief=tk.FLAT,
        ))

        self.source_combo = _row("Starting Weights:", lambda p: ttk.Combobox(
            p, textvariable=self.new_source_var, state="readonly", font=("Segoe UI", 9),
        ))

        grid_p = tk.Frame(form, bg=BG_CARD)
        grid_p.pack(fill=tk.X, pady=(12, 4))
        for col_i, (lbl, var) in enumerate((
            ("Live LR", self.lr_var),
            ("Train / N turns", self.train_every_var),
            ("Sleep Steps", self.refl_steps_var),
            ("Candidates K", self.cands_var),
        )):
            f = tk.Frame(grid_p, bg=BG_CARD)
            f.grid(row=col_i // 2, column=col_i % 2, sticky="ew", padx=4, pady=4)
            grid_p.columnconfigure(col_i % 2, weight=1)
            tk.Label(f, text=lbl, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8), anchor="w").pack(fill=tk.X)
            tk.Entry(
                f, textvariable=var, bg="#0f172a", fg="white", insertbackground="white",
                font=("Consolas", 10), relief=tk.FLAT,
            ).pack(fill=tk.X)

        tk.Checkbutton(
            form, text="Save live games into replay_memory/ & persist episodic bank",
            variable=self.save_replays_var, bg=BG_CARD, fg=FG_TEXT, selectcolor="#0f172a",
            activebackground=BG_CARD, font=("Segoe UI", 9), anchor="w",
        ).pack(fill=tk.X, pady=(10, 0))

        tk.Label(
            form,
            text="\nTip: Every new life seeds a fresh 50/50 balanced\n"
                 "episodic memory bank (12,000 anchors) on birth\n"
                 "and evolves independently inside its own folder.",
            bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8), justify=tk.LEFT, anchor="w",
        ).pack(fill=tk.X)

        tk.Button(
            right, text="✦ Birth New Agent & Enter Arena", command=self._birth_new_life,
            bg="#059669", fg="white", font=("Segoe UI", 11, "bold"), relief=tk.FLAT, padx=16, pady=10,
        ).pack(fill=tk.X)

    def _show_main_menu(self):
        self._stop_worker_sync()
        self.arena_frame.pack_forget()
        self.menu_frame.pack(fill=tk.BOTH, expand=True)
        self._refresh_roster()

    def _refresh_roster(self):
        self.saved_lives = discover_saved_lives()
        self.roster_list.delete(0, tk.END)
        sources = ["Pre-Life Bootstrap (rtl_bootstrap.pt)"]
        for life in self.saved_lives:
            wh = life["win_history"]
            wr = f"{100.0 * sum(wh) / len(wh):4.0f}%" if wh else "  — "
            tag = "★" if life["is_default"] else "•"
            line = f" {tag} {life['name']:<26s} | {life['games_played']:3d}g | WR {wr} | mem {life['bank_size']:,}"
            self.roster_list.insert(tk.END, line)
            sources.append(f"Clone: {life['name']}")

        self.source_combo["values"] = sources
        if self.new_source_var.get() not in sources:
            self.new_source_var.set(sources[0])

        if self.saved_lives:
            self.roster_list.selection_set(0)
            self._select_life_index(0)
            self.continue_btn.config(state=tk.NORMAL)
        else:
            self.selected_life = None
            self.insp_title.config(text="No living agents yet — birth one on the right!")
            self.insp_stats.config(text="Starting checkpoint: checkpoints/rtl_bootstrap.pt")
            self.insp_form_canvas.delete("all")
            self.continue_btn.config(state=tk.DISABLED)
            self.delete_btn.config(state=tk.DISABLED)

    def _on_roster_select(self, _event=None):
        sel = self.roster_list.curselection()
        if sel:
            self._select_life_index(int(sel[0]))

    def _select_life_index(self, idx):
        if idx < 0 or idx >= len(self.saved_lives):
            return
        life = self.saved_lives[idx]
        self.selected_life = life
        wh = life["win_history"]
        wr_all = f"{sum(wh)}/{len(wh)} ({100.0 * sum(wh) / len(wh):.1f}%)" if wh else "0/0 (—)"
        recent = wh[-20:]
        wr_20 = f"{100.0 * sum(recent) / len(recent):.0f}%" if recent else "—"
        self.insp_title.config(text=life["name"])
        self.insp_stats.config(
            text=(
                f"Age: {life['games_played']} games  |  {life['total_turns']:,} turns  |  {life['total_updates']:,} updates\n"
                f"Career WR: {wr_all}  |  Last-20: {wr_20}  |  Memories: {life['bank_size']:,}\n"
                f"File: {life['ckpt_path'].relative_to(ROOT)}"
            )
        )
        self.delete_btn.config(state=tk.DISABLED if life["is_default"] else tk.NORMAL)

        # Draw mini W/L form strip (last 30 games)
        c = self.insp_form_canvas
        c.delete("all")
        c.update_idletasks()
        w = max(c.winfo_width(), 320)
        tail = wh[-30:]
        if not tail:
            c.create_text(w / 2, 12, text="No games played yet", fill=FG_MUTED, font=("Consolas", 8))
            return
        gap = 2
        bw = max(4.0, (w - 8 - gap * (len(tail) - 1)) / len(tail))
        x = 4.0
        for res in tail:
            col = COL_GREEN if res else COL_RED
            c.create_rectangle(x, 4, x + bw, 20, fill=col, width=0)
            x += bw + gap

    def _delete_selected_life(self):
        if not self.selected_life or self.selected_life["is_default"]:
            return
        name = self.selected_life["name"]
        if not messagebox.askyesno("Delete Saved Life", f"Permanently delete saved agent '{name}' and its memory bank?"):
            return
        folder = self.selected_life["ckpt_path"].parent
        if folder.parent == LIVES_DIR:
            shutil.rmtree(folder, ignore_errors=True)
        self._refresh_roster()

    def _continue_selected_life(self):
        if not self.selected_life:
            return
        self._enter_arena(self.selected_life)

    def _birth_new_life(self):
        slug = _safe_life_slug(self.new_name_var.get())
        folder = LIVES_DIR / slug
        ckpt_path = folder / "agent.pt"
        mem_path = folder / "memory_index.pt"
        meta_path = folder / "meta.json"

        if ckpt_path.exists():
            if not messagebox.askyesno("Overwrite Existing Life", f"Agent '{slug}' already exists. Overwrite and birth fresh?"):
                return
            shutil.rmtree(folder, ignore_errors=True)

        folder.mkdir(parents=True, exist_ok=True)
        src_choice = self.new_source_var.get()
        bootstrap_src = DEFAULT_BOOTSTRAP_CKPT
        if src_choice.startswith("Clone: "):
            target_name = src_choice[len("Clone: "):]
            for lf in self.saved_lives:
                if lf["name"] == target_name and lf["ckpt_path"].exists():
                    shutil.copy2(lf["ckpt_path"], ckpt_path)
                    if lf["mem_path"].exists():
                        shutil.copy2(lf["mem_path"], mem_path)
                    if lf["meta_path"].exists():
                        shutil.copy2(lf["meta_path"], meta_path)
                    break

        life = _read_life_summary(slug, ckpt_path, mem_path, is_default=False)
        life["bootstrap_src"] = bootstrap_src
        self._enter_arena(life)

    # -------------------------------------------------------------------------
    # VIEW 2: Arena, 3-Tab Experience Planner, & Brain Telemetry
    # -------------------------------------------------------------------------

    def _build_arena_view(self):
        # Top Game Control Bar
        top = tk.Frame(self.arena_frame, bg=BG_PANEL, padx=10, pady=7)
        top.pack(fill=tk.X)

        tk.Button(
            top, text="← Main Menu", command=self._show_main_menu,
            bg="#1e293b", fg=FG_TEXT, font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=4,
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.start_btn = tk.Button(
            top, text="▶ Start Session", command=self._toggle_start_pause,
            bg="#0284c7", fg="white", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=12, pady=4,
        )
        self.start_btn.pack(side=tk.LEFT, padx=(0, 5))

        tk.Button(
            top, text="Step 1 Turn", command=self._step_once,
            bg="#334155", fg="white", font=("Segoe UI", 9), relief=tk.FLAT, padx=8, pady=4,
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(
            top, text="⏭ Fast-Forward", command=self._skip_game,
            bg="#334155", fg="white", font=("Segoe UI", 9), relief=tk.FLAT, padx=8, pady=4,
        ).pack(side=tk.LEFT, padx=3)

        tk.Label(top, text="Speed:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(10, 2))
        tk.Scale(
            top, from_=0, to=250, orient=tk.HORIZONTAL, variable=self.delay_ms_var,
            bg=BG_PANEL, fg=FG_TEXT, troughcolor="#334155", highlightthickness=0, length=100, showvalue=False,
        ).pack(side=tk.LEFT)

        tk.Checkbutton(
            top, text="Spotlight", variable=self.show_spotlight_var,
            bg=BG_PANEL, fg=COL_SPOTLIGHT, selectcolor=BG_CARD, activebackground=BG_PANEL, font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=6)

        tk.Checkbutton(
            top, text="Save Replays", variable=self.save_replays_var,
            bg=BG_PANEL, fg=FG_TEXT, selectcolor=BG_CARD, activebackground=BG_PANEL, font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=4)

        tk.Label(top, textvariable=self.status_var, bg=BG_PANEL, fg=COL_HERO, font=("Segoe UI", 9, "bold")).pack(side=tk.RIGHT, padx=6)

        # 3-Column Body: Left Planner | Center Arena | Right Telemetry
        body = tk.Frame(self.arena_frame, bg=BG_DARK)
        body.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # --- LEFT COLUMN: Experience / Curriculum Planner ---
        left = tk.Frame(body, bg=BG_PANEL, width=295, padx=8, pady=8)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left.pack_propagate(False)

        self.agent_banner = tk.Label(
            left, text="AGENT: —", bg=BG_CARD, fg=COL_HERO,
            font=("Segoe UI", 10, "bold"), anchor="w", padx=8, pady=6,
        )
        self.agent_banner.pack(fill=tk.X, pady=(0, 6))

        # Mode Selector Tabs (Custom styled buttons for crisp dark theme!)
        tab_bar = tk.Frame(left, bg=BG_PANEL)
        tab_bar.pack(fill=tk.X, pady=(0, 6))
        self.tab_btns = {}
        for mode_key, lbl in (("pool", "🎲 Pool"), ("draft", "🃏 3-Draft"), ("queue", "📋 Queue")):
            b = tk.Button(
                tab_bar, text=lbl, command=lambda m=mode_key: self._switch_planner_tab(m),
                bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9, "bold"), relief=tk.FLAT, pady=5,
            )
            b.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            self.tab_btns[mode_key] = b

        self.planner_body = tk.Frame(left, bg=BG_PANEL)
        self.planner_body.pack(fill=tk.BOTH, expand=True)

        self.pool_tab = tk.Frame(self.planner_body, bg=BG_PANEL)
        self.draft_tab = tk.Frame(self.planner_body, bg=BG_PANEL)
        self.queue_tab = tk.Frame(self.planner_body, bg=BG_PANEL)

        self._build_pool_tab()
        self._build_draft_tab()
        self._build_queue_tab()
        self._switch_planner_tab("pool")

        # Live Queue Preview Footer (shared across Pool & Queue modes)
        tk.Label(left, text="UPCOMING SCHEDULE", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 8, "bold"), anchor="w").pack(fill=tk.X, pady=(6, 2))
        self.queue_preview = tk.Listbox(
            left, height=6, bg="#090d18", fg=FG_TEXT, selectbackground="#0369a1",
            font=("Consolas", 8), relief=tk.FLAT, highlightthickness=0,
        )
        self.queue_preview.pack(fill=tk.X)

        # --- CENTER COLUMN: Orbital Arena Canvas (+ In-Canvas Draft Overlay) ---
        self.center_frame = tk.Frame(body, bg=BG_DARK)
        self.center_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(
            self.center_frame, width=600, height=600,
            bg=BG_DARK, highlightthickness=1, highlightbackground="#1e293b",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._redraw_arena())

        # --- RIGHT COLUMN: Live Brain Telemetry & Sleep Log ---
        right = tk.Frame(body, bg=BG_PANEL, width=355, padx=10, pady=8)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        right.pack_propagate(False)

        self.match_lbl = tk.Label(right, text="Game — | Turn 0 / 500", bg=BG_PANEL, fg="white", font=("Segoe UI", 11, "bold"), anchor="w")
        self.match_lbl.pack(fill=tk.X)
        self.opp_lbl = tk.Label(right, text="Plan matches on the left & press Start", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 9), anchor="w")
        self.opp_lbl.pack(fill=tk.X, pady=(0, 5))

        self.ship_bar = tk.Canvas(right, height=18, bg=BG_CARD, highlightthickness=0)
        self.ship_bar.pack(fill=tk.X, pady=(0, 3))
        self.ship_lbl = tk.Label(right, text="RTL: 0  vs  Enemy: 0", bg=BG_PANEL, fg=FG_TEXT, font=("Consolas", 9))
        self.ship_lbl.pack(fill=tk.X, pady=(0, 6))

        self.action_badge = tk.Label(
            right, text="ACTION: —", bg=BG_CARD, fg=FG_TEXT,
            font=("Consolas", 9, "bold"), pady=4,
        )
        self.action_badge.pack(fill=tk.X, pady=(0, 6))

        tk.Label(right, text="DUAL SEQUENCE CRITICS", bg=BG_PANEL, fg=COL_HERO, font=("Segoe UI", 8, "bold"), anchor="w").pack(fill=tk.X)
        self.critic_bars = {}
        for key, label, col in (
            ("power", "Power Balance", "#38bdf8"),
            ("share", "50t Ship Share", "#34d399"),
            ("conf", "Dream Confidence", "#facc15"),
        ):
            self.critic_bars[key] = self._make_gauge(right, label, col)

        tk.Label(right, text="LINEAR CONCEPT AXES (z_dream)", bg=BG_PANEL, fg=COL_PURPLE, font=("Segoe UI", 8, "bold"), anchor="w").pack(fill=tk.X, pady=(6, 0))
        self.concept_bars = {}
        for key, label, col in (
            ("game_phase", "Game Phase", "#818cf8"),
            ("ship_advantage", "Ship Advantage", "#34d399"),
            ("action_tempo", "Action Tempo", "#38bdf8"),
            ("imminent_danger", "Imminent Danger", "#f87171"),
        ):
            self.concept_bars[key] = self._make_gauge(right, label, col)

        tk.Label(right, text="LIFE PROGRESS & MEMORY BANK", bg=BG_PANEL, fg=COL_GREEN, font=("Segoe UI", 8, "bold"), anchor="w").pack(fill=tk.X, pady=(6, 2))
        self.mem_lbl = tk.Label(
            right, text="Bank: — | Updates: 0 | Last-20 WR: —",
            bg=BG_CARD, fg=FG_TEXT, font=("Consolas", 8), anchor="w", padx=6, pady=4, justify=tk.LEFT,
        )
        self.mem_lbl.pack(fill=tk.X, pady=(0, 4))

        self.spark_canvas = tk.Canvas(right, height=44, bg="#090d18", highlightthickness=0)
        self.spark_canvas.pack(fill=tk.X, pady=(0, 6))

        tk.Label(right, text="LIFE & SLEEP CONSOLIDATION LOG", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 8, "bold"), anchor="w").pack(fill=tk.X)
        self.log_box = tk.Text(
            right, height=9, bg="#090d18", fg=FG_TEXT, font=("Consolas", 8),
            relief=tk.FLAT, wrap=tk.WORD, state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, pady=(2, 0))

    def _build_pool_tab(self):
        p = self.pool_tab
        # Quick selection presets
        qbar = tk.Frame(p, bg=BG_PANEL)
        qbar.pack(fill=tk.X, pady=(0, 4))
        for lbl, fn in (
            ("Mid-Tier", lambda: self._set_pool_preset({"economist", "lead-sniper", "subham_v14", "subham_v16", "ow_proto"})),
            ("Bosses", lambda: self._set_pool_preset({"subham_v16", "subham_v18", "ow_proto", "erdem_cmaes", "planner", "graph_planner"})),
            ("All", lambda: self._set_pool_preset(set(self.all_opponents))),
            ("Clear", lambda: self._set_pool_preset(set())),
        ):
            tk.Button(
                qbar, text=lbl, command=fn, bg="#1e293b", fg=FG_TEXT,
                font=("Segoe UI", 8), relief=tk.FLAT, padx=6, pady=2,
            ).pack(side=tk.LEFT, padx=2)

        # Scrollable checkbox list of verified opponents
        wrap = tk.Frame(p, bg=BG_CARD)
        wrap.pack(fill=tk.BOTH, expand=True, pady=4)
        sc = tk.Canvas(wrap, bg=BG_CARD, highlightthickness=0)
        sb = ttk.Scrollbar(wrap, orient=tk.VERTICAL, command=sc.yview)
        inner = tk.Frame(sc, bg=BG_CARD)
        inner.bind("<Configure>", lambda _e: sc.configure(scrollregion=sc.bbox("all")))
        sc.create_window((0, 0), window=inner, anchor="nw")
        sc.configure(yscrollcommand=sb.set)
        sc.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        for tier_name, bots in self.tiers.items():
            if not bots:
                continue
            tk.Label(
                inner, text=tier_name.upper(), bg=BG_CARD, fg=COL_HERO,
                font=("Segoe UI", 8, "bold"), anchor="w", padx=6, pady=3,
            ).pack(fill=tk.X)
            for opp in bots:
                elo = self.elo_map.get(opp)
                label = f"{opp}  ({elo})" if elo else opp
                tk.Checkbutton(
                    inner, text=label, variable=self.pool_vars[opp],
                    bg=BG_CARD, fg=FG_TEXT, selectcolor="#0f172a", activebackground=BG_CARD,
                    font=("Consolas", 8), anchor="w", padx=8,
                ).pack(fill=tk.X)

        # Generate Random Sequence footer
        foot = tk.Frame(p, bg=BG_PANEL)
        foot.pack(fill=tk.X, pady=(4, 0))
        tk.Label(foot, text="# Games:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        tk.Spinbox(
            foot, from_=1, to=200, textvariable=self.pool_games_var, width=5,
            bg=BG_CARD, fg="white", buttonbackground="#334155", relief=tk.FLAT, font=("Consolas", 9),
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            foot, text="🎲 Generate Sequence", command=self._generate_random_pool_queue,
            bg="#0284c7", fg="white", font=("Segoe UI", 8, "bold"), relief=tk.FLAT, padx=8, pady=4,
        ).pack(side=tk.RIGHT)

    def _build_draft_tab(self):
        p = self.draft_tab
        card = tk.Frame(p, bg=BG_CARD, padx=10, pady=10)
        card.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            card, text="3-CHOICE CHALLENGER DRAFT", bg=BG_CARD, fg=COL_SPOTLIGHT,
            font=("Segoe UI", 9, "bold"), anchor="w",
        ).pack(fill=tk.X)
        tk.Label(
            card,
            text="After every match & sleep cycle, the arena\n"
                 "pauses and deals 3 opponent cards:\n"
                 "  • Warm-Up (confidence builder)\n"
                 "  • Peer Rival (matched Elo)\n"
                 "  • Boss Fight (stretch challenge)\n\n"
                 "Draft draws from your ticked Pool boxes\n"
                 "(or the full ladder if < 3 are ticked).",
            bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8), justify=tk.LEFT, anchor="w",
        ).pack(fill=tk.X, pady=(6, 10))

        tk.Checkbutton(
            card, text="Endless Draft Session (keep drafting until stopped)",
            variable=self.draft_endless_var, bg=BG_CARD, fg=COL_GREEN, selectcolor="#0f172a",
            activebackground=BG_CARD, font=("Segoe UI", 8, "bold"), anchor="w",
        ).pack(fill=tk.X, pady=(0, 6))

        row = tk.Frame(card, bg=BG_CARD)
        row.pack(fill=tk.X)
        tk.Label(row, text="Fixed # Draft Matches:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        tk.Spinbox(
            row, from_=1, to=100, textvariable=self.draft_games_var, width=5,
            bg="#0f172a", fg="white", buttonbackground="#334155", relief=tk.FLAT, font=("Consolas", 9),
        ).pack(side=tk.LEFT, padx=6)

        tk.Label(
            card,
            text="\nPress  ▶ Start Session  above to draw your\nfirst 3 Challenger Cards right on the arena!",
            bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "italic"), justify=tk.LEFT, anchor="w",
        ).pack(fill=tk.X, pady=(10, 0))

    def _build_queue_tab(self):
        p = self.queue_tab
        add_row = tk.Frame(p, bg=BG_PANEL)
        add_row.pack(fill=tk.X, pady=(0, 4))
        opp_labels = [f"{o} ({self.elo_map[o]})" if o in self.elo_map else o for o in self.all_opponents]
        self._label_to_opp = dict(zip(opp_labels, self.all_opponents))
        self.custom_add_var.set(opp_labels[0] if opp_labels else "economist")
        ttk.Combobox(
            add_row, textvariable=self.custom_add_var, values=opp_labels,
            state="readonly", width=20, font=("Consolas", 8),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            add_row, text="+ Add", command=self._queue_add_selected,
            bg="#059669", fg="white", font=("Segoe UI", 8, "bold"), relief=tk.FLAT, padx=8, pady=2,
        ).pack(side=tk.RIGHT)

        # 1-Click Presets
        pre = tk.Frame(p, bg=BG_PANEL)
        pre.pack(fill=tk.X, pady=(0, 4))
        for lbl, seq in (
            ("Elo Climb", ["starter", "economist", "lead-sniper", "ykhnkf", "subham_v14", "subham_v16", "ow_proto", "erdem_cmaes"]),
            ("Neural Derby", ["rtl_bootstrap", "planner", "graph_planner", "rtl_bootstrap", "planner", "graph_planner"]),
            ("Boss Rush", ["subham_v16", "ow_proto", "graph_planner", "erdem_cmaes"]),
        ):
            tk.Button(
                pre, text=lbl, command=lambda s=seq: self._queue_append_preset(s),
                bg="#1e293b", fg=FG_TEXT, font=("Segoe UI", 8), relief=tk.FLAT, padx=6, pady=2,
            ).pack(side=tk.LEFT, padx=2)

        # Editable Queue Listbox
        self.custom_listbox = tk.Listbox(
            p, bg=BG_CARD, fg=FG_TEXT, selectbackground="#0369a1", selectforeground="white",
            font=("Consolas", 9), relief=tk.FLAT, highlightthickness=0, activestyle="none",
        )
        self.custom_listbox.pack(fill=tk.BOTH, expand=True, pady=4)

        ctl = tk.Frame(p, bg=BG_PANEL)
        ctl.pack(fill=tk.X)
        for lbl, cmd, bg in (
            ("▲ Up", lambda: self._queue_move(-1), "#334155"),
            ("▼ Down", lambda: self._queue_move(1), "#334155"),
            ("✕ Remove", self._queue_remove_selected, "#7f1d1d"),
            ("Clear", self._queue_clear, "#1e293b"),
        ):
            tk.Button(
                ctl, text=lbl, command=cmd, bg=bg, fg="white",
                font=("Segoe UI", 8), relief=tk.FLAT, padx=7, pady=3,
            ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

    def _switch_planner_tab(self, mode):
        self.planner_mode_var.set(mode)
        for k, frame in (("pool", self.pool_tab), ("draft", self.draft_tab), ("queue", self.queue_tab)):
            frame.pack_forget()
            self.tab_btns[k].config(
                bg="#0284c7" if k == mode else BG_CARD,
                fg="white" if k == mode else FG_MUTED,
            )
        {"pool": self.pool_tab, "draft": self.draft_tab, "queue": self.queue_tab}[mode].pack(fill=tk.BOTH, expand=True)

    def _set_pool_preset(self, names_set):
        for opp, var in self.pool_vars.items():
            var.set(opp in names_set)

    def _get_ticked_pool(self):
        return [o for o in self.all_opponents if self.pool_vars[o].get()]

    def _generate_random_pool_queue(self):
        pool = self._get_ticked_pool()
        if not pool:
            messagebox.showwarning("Empty Opponent Pool", "Tick at least one opponent checkbox first!")
            return
        n = max(1, int(self.pool_games_var.get()))
        seq = [pool[int(self.ui_rng.integers(0, len(pool)))] for _ in range(n)]
        with self.queue_lock:
            self.match_queue = seq
        self._sync_queue_views()
        self._push_log(f"Generated random {n}-match sequence from {len(pool)} ticked opponents.")

    def _queue_add_selected(self):
        lbl = self.custom_add_var.get()
        opp = self._label_to_opp.get(lbl, lbl.split()[0])
        with self.queue_lock:
            self.match_queue.append(opp)
        self._sync_queue_views()

    def _queue_append_preset(self, seq):
        valid = [o for o in seq if o in self.all_opponents]
        with self.queue_lock:
            self.match_queue.extend(valid)
        self._sync_queue_views()

    def _queue_move(self, delta):
        sel = self.custom_listbox.curselection()
        if not sel:
            return
        i = int(sel[0])
        j = i + delta
        with self.queue_lock:
            if 0 <= j < len(self.match_queue):
                self.match_queue[i], self.match_queue[j] = self.match_queue[j], self.match_queue[i]
                new_sel = j
            else:
                new_sel = i
        self._sync_queue_views()
        self.custom_listbox.selection_set(new_sel)

    def _queue_remove_selected(self):
        sel = self.custom_listbox.curselection()
        if not sel:
            return
        i = int(sel[0])
        with self.queue_lock:
            if 0 <= i < len(self.match_queue):
                self.match_queue.pop(i)
        self._sync_queue_views()

    def _queue_clear(self):
        with self.queue_lock:
            self.match_queue.clear()
        self._sync_queue_views()

    def _sync_queue_views(self):
        with self.queue_lock:
            snap = list(self.match_queue)
        for lb in (self.custom_listbox, self.queue_preview):
            lb.delete(0, tk.END)
            for idx, opp in enumerate(snap, 1):
                elo = self.elo_map.get(opp)
                txt = f" #{idx:2d}  {opp} ({elo})" if elo else f" #{idx:2d}  {opp}"
                lb.insert(tk.END, txt)

    def _enter_arena(self, life):
        self.active_life = life
        self.opp_record = dict(life.get("opp_record", {}))
        self.latest_frame = None
        self._hide_draft_overlay()

        self.menu_frame.pack_forget()
        self.arena_frame.pack(fill=tk.BOTH, expand=True)
        self.agent_banner.config(text=f"AGENT: {life['name']}  ({life['games_played']}g)")
        self.status_var.set("READY — Press ▶ Start Session")
        self.start_btn.config(text="▶ Start Session", bg="#0284c7")
        self.log_box.config(state=tk.NORMAL)
        self.log_box.delete("1.0", tk.END)
        self.log_box.config(state=tk.DISABLED)

        # Pre-populate a helpful initial queue if empty and in pool mode
        with self.queue_lock:
            empty = len(self.match_queue) == 0
        if empty and self._get_ticked_pool():
            self._generate_random_pool_queue()
        else:
            self._sync_queue_views()

        self._draw_sparkline(life.get("win_history", []))
        self._redraw_arena()
        self._push_log(f"Loaded agent '{life['name']}' -> {life['ckpt_path'].name} (age={life['games_played']}g, mem={life['bank_size']:,}).")

    def _make_gauge(self, parent, label, color):
        row = tk.Frame(parent, bg=BG_PANEL)
        row.pack(fill=tk.X, pady=1)
        tk.Label(row, text=label, bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 8), width=15, anchor="w").pack(side=tk.LEFT)
        bar = tk.Canvas(row, height=11, bg=BG_CARD, highlightthickness=0)
        bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        val_lbl = tk.Label(row, text="0.00", bg=BG_PANEL, fg=FG_TEXT, font=("Consolas", 8), width=6, anchor="e")
        val_lbl.pack(side=tk.RIGHT)
        return (bar, val_lbl, color)

    def _update_gauge(self, gauge, frac, text, color_override=None):
        bar, val_lbl, color = gauge
        c = color_override or color
        w = max(bar.winfo_width(), 110)
        f = max(0.0, min(1.0, float(frac)))
        bar.delete("all")
        bar.create_rectangle(0, 0, int(w * f), 11, fill=c, width=0)
        val_lbl.config(text=text)

    # -------------------------------------------------------------------------
    # In-Canvas 3-Challenger Draft Overlay
    # -------------------------------------------------------------------------

    def _show_draft_overlay(self, options, game_num):
        self._hide_draft_overlay()
        ov = tk.Frame(self.center_frame, bg="#0f172a", highlightbackground=COL_HERO, highlightthickness=2, padx=18, pady=16)
        ov.place(relx=0.5, rely=0.5, anchor="center")
        self.draft_overlay = ov

        tk.Label(
            ov, text=f"CHOOSE CHALLENGER  —  GAME #{game_num}",
            bg="#0f172a", fg=COL_SPOTLIGHT, font=("Segoe UI", 13, "bold"),
        ).pack(pady=(0, 4))
        tk.Label(
            ov, text="Select who your agent should learn from next:",
            bg="#0f172a", fg=FG_MUTED, font=("Segoe UI", 9),
        ).pack(pady=(0, 12))

        cards = tk.Frame(ov, bg="#0f172a")
        cards.pack()

        tier_colors = {"Warm-Up": COL_GREEN, "Peer Rival": COL_HERO, "Boss Fight": COL_RED}
        for opp, tier_lbl in options:
            accent = tier_colors.get(tier_lbl, COL_HERO)
            card = tk.Frame(cards, bg=BG_CARD, highlightbackground=accent, highlightthickness=2, padx=14, pady=12, width=165)
            card.pack(side=tk.LEFT, padx=8, fill=tk.Y)

            tk.Label(card, text=tier_lbl.upper(), bg=BG_CARD, fg=accent, font=("Segoe UI", 8, "bold")).pack()
            tk.Label(card, text=opp, bg=BG_CARD, fg="white", font=("Segoe UI", 11, "bold")).pack(pady=(6, 2))
            elo = self.elo_map.get(opp)
            tk.Label(card, text=f"Elo: {elo}" if elo else "Elo: —", bg=BG_CARD, fg=COL_SPOTLIGHT, font=("Consolas", 9, "bold")).pack()

            rec = self.opp_record.get(opp, [0, 0])
            tk.Label(card, text=f"Record: {rec[0]}W - {rec[1]}L", bg=BG_CARD, fg=FG_MUTED, font=("Consolas", 8)).pack(pady=(4, 10))
            tk.Button(
                card, text="⚔ Fight Next", command=lambda o=opp: self._pick_draft_challenger(o),
                bg=accent, fg="#090d18", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=5,
            ).pack(fill=tk.X)

        bot = tk.Frame(ov, bg="#0f172a")
        bot.pack(pady=(12, 0))
        tk.Button(
            bot, text="🎲 Re-roll 3 Challengers", command=lambda: self._reroll_draft(game_num),
            bg="#334155", fg="white", font=("Segoe UI", 9), relief=tk.FLAT, padx=10, pady=4,
        ).pack(side=tk.LEFT, padx=6)
        tk.Button(
            bot, text="Stop Session", command=self._stop_from_draft,
            bg="#7f1d1d", fg="#fecaca", font=("Segoe UI", 9), relief=tk.FLAT, padx=10, pady=4,
        ).pack(side=tk.LEFT, padx=6)

    def _reroll_draft(self, game_num):
        pool = self._get_ticked_pool()
        if len(pool) < 3:
            pool = list(self.all_opponents)
        opts = pick_three_challengers(pool, self.elo_map, self.ui_rng)
        self._show_draft_overlay(opts, game_num)

    def _pick_draft_challenger(self, opp):
        self.draft_choice = opp
        self._hide_draft_overlay()
        self.draft_ev.set()

    def _stop_from_draft(self):
        self.stop_ev.set()
        self._hide_draft_overlay()
        self.draft_ev.set()

    def _hide_draft_overlay(self):
        if self.draft_overlay is not None:
            self.draft_overlay.destroy()
            self.draft_overlay = None

    # -------------------------------------------------------------------------
    # Playback Controls
    # -------------------------------------------------------------------------

    def _toggle_start_pause(self):
        if self.worker_thread is None or not self.worker_thread.is_alive():
            if self.active_life is None:
                return
            mode = self.planner_mode_var.get()
            if mode in ("pool", "queue"):
                with self.queue_lock:
                    q_empty = len(self.match_queue) == 0
                if q_empty:
                    if mode == "pool":
                        self._generate_random_pool_queue()
                        with self.queue_lock:
                            if not self.match_queue:
                                return
                    else:
                        messagebox.showwarning("Empty Queue", "Add at least one opponent to your Custom Queue first!")
                        return
            self.stop_ev.clear()
            self.running_ev.set()
            self.skip_game_ev.clear()
            self.draft_ev.clear()
            self.start_btn.config(text="⏸ Pause", bg="#b45309")
            self.worker_thread = threading.Thread(target=self._life_worker, daemon=True)
            self.worker_thread.start()
        elif self.running_ev.is_set():
            self.running_ev.clear()
            self.start_btn.config(text="▶ Resume", bg="#0284c7")
            self.status_var.set("PAUSED")
        else:
            self.running_ev.set()
            self.start_btn.config(text="⏸ Pause", bg="#b45309")

    def _step_once(self):
        if self.worker_thread is None or not self.worker_thread.is_alive():
            return
        self.running_ev.clear()
        self.start_btn.config(text="▶ Resume", bg="#0284c7")
        self.step_once_ev.set()

    def _skip_game(self):
        self.skip_game_ev.set()
        self.running_ev.set()

    def _stop_worker_sync(self):
        self.stop_ev.set()
        self.running_ev.set()
        self.step_once_ev.set()
        self.draft_ev.set()
        self._hide_draft_overlay()
        if self.worker_thread is not None and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.5)
        self.worker_thread = None

    def _on_close(self):
        self._stop_worker_sync()
        self.root.destroy()

    def _push_log(self, msg):
        self.log_queue.put(msg)

    def _push_frame(self, frame):
        while self.ui_queue.full():
            try:
                self.ui_queue.get_nowait()
            except queue.Empty:
                break
        self.ui_queue.put_nowait(frame)

    def _wait_if_paused(self):
        while not self.running_ev.is_set() and not self.stop_ev.is_set():
            if self.step_once_ev.is_set():
                self.step_once_ev.clear()
                return True
            time.sleep(0.03)
        return not self.stop_ev.is_set()

    # -------------------------------------------------------------------------
    # Background Live Learning + 4-Stage Sleep Worker
    # -------------------------------------------------------------------------

    def _next_opponent_from_planner(self, life_game_num, draft_played):
        """Pull next opponent from Queue/Pool OR trigger interactive 3-Choice Challenger Draft."""
        mode = self.planner_mode_var.get()
        if mode == "draft":
            if (not self.draft_endless_var.get()) and draft_played >= max(1, int(self.draft_games_var.get())):
                return None
            pool = self._get_ticked_pool()
            if len(pool) < 3:
                pool = list(self.all_opponents)
            options = pick_three_challengers(pool, self.elo_map, self.ui_rng)
            self.draft_choice = None
            self.draft_ev.clear()
            self._push_frame({"phase": "DRAFT", "options": options, "game_num": life_game_num})
            while not self.draft_ev.is_set() and not self.stop_ev.is_set():
                time.sleep(0.04)
            if self.stop_ev.is_set() or not self.draft_choice:
                return None
            return self.draft_choice

        with self.queue_lock:
            if not self.match_queue:
                return None
            opp = self.match_queue.pop(0)
        self._push_frame({"phase": "QUEUE_SYNC"})
        return opp

    def _life_worker(self):
        try:
            life = self.active_life
            args = parse_args() if self.args is None else self.args
            args.lr = max(1e-6, float(self.lr_var.get()))
            args.train_every = max(0, int(self.train_every_var.get()))
            args.reflection_steps = max(0, int(self.refl_steps_var.get()))
            args.candidates = max(4, int(self.cands_var.get()))
            args.checkpoint = str(life["ckpt_path"])
            args.memory_index = str(life["mem_path"])
            args.bootstrap = str(life.get("bootstrap_src", DEFAULT_BOOTSTRAP_CKPT))
            save_replays = bool(self.save_replays_var.get())

            replay_root = Path(args.replays)
            ckpt_path = Path(args.checkpoint)
            ckpt = load_life_checkpoint(ckpt_path, args.device)
            ctx = init_agent_and_optimizer(args, checkpoint=ckpt)
            self._push_log(
                f"Brain online on {args.device}: '{life['name']}' "
                f"({'resumed' if ckpt else 'fresh birth'}, age={ctx['games_played']}g, lr={args.lr:.1e})."
            )

            self._push_log("Loading / seeding 50/50 balanced EpisodicMemoryBank…")
            bank = init_memory_index(ctx["brain"], args, replay_root)
            self._push_log(f"EpisodicMemoryBank ready: {len(bank):,} anchors (win_frac={bank.wins.mean():.3f}).")

            next_idx = next_replay_index(replay_root) if save_replays else -1
            opp_cache = {}
            session_games = 0
            session_wins = 0

            while not self.stop_ev.is_set():
                life_game_num = ctx["games_played"] + 1
                opp_name = self._next_opponent_from_planner(life_game_num, session_games)
                if opp_name is None or self.stop_ev.is_set():
                    break

                session_games += 1
                self.skip_game_ev.clear()
                hero_seat = (life_game_num - 1) % 2
                game_seed = args.seed + life_game_num * 97 + int(self.ui_rng.integers(0, 500))
                opp_fn = resolve_opponent_callable(opp_name, 2, args.device, opp_cache)

                agent_names = [None, None]
                agent_names[hero_seat] = life["name"]
                agent_names[1 - hero_seat] = opp_name

                reset_agent_for_new_game(ctx["agent"], seed=game_seed)
                if hasattr(opp_fn, "reset"):
                    opp_fn.reset(seed=game_seed)

                game = FastGame(n_players=2, seed=game_seed)
                start_mode = "standard"
                if args.scrambled_prob > 0.0 and ctx["rng"].random() < args.scrambled_prob:
                    scramble_start(game, seed=game_seed + 10000)
                    start_mode = "scrambled"

                recorder = Recorder(game)
                turns = start_turns(game.planets, 2)
                losses = []
                last_pids = None

                self._push_log(f"— Game #{life_game_num}: {life['name']} (Seat {hero_seat}) vs {opp_name} (Elo {self.elo_map.get(opp_name, '—')}) —")

                while not game.done and not self.stop_ev.is_set():
                    if not self._wait_if_paused():
                        break

                    actions = [None, None]
                    for seat in range(2):
                        obs = game.observation(seat)
                        if seat != hero_seat:
                            actions[seat] = opp_fn(obs, None)
                            continue
                        live_obs = obs_to_tensors(obs, 2, turns, args.device)
                        last_pids = live_obs["pids_np"]
                        z_local, z_dream, attn = encode_live_state(ctx, live_obs)
                        if args.train_every > 0 and game.step_count > 0 and (game.step_count % args.train_every == 0):
                            lv = realtime_train_step(ctx, bank, z_dream, args)
                            if lv is not None:
                                losses.append(lv)
                            z_local, z_dream, attn = encode_live_state(ctx, live_obs)
                        actions[seat] = select_live_moves(ctx, obs, live_obs, z_local, z_dream, step=game.step_count, attn=attn)
                        ctx["total_turns"] += 1

                    if not self.skip_game_ev.is_set() or (game.step_count % 15 == 0):
                        scores = game.scores()
                        comet_ids = set()
                        for grp in game.shared.comets:
                            comet_ids.update(grp["planet_ids"])
                        self._push_frame(
                            {
                                "phase": "LIVE",
                                "agent_name": life["name"],
                                "game_num": life_game_num,
                                "hero_seat": hero_seat,
                                "opp_name": opp_name,
                                "step": game.step_count,
                                "planets": [list(p) for p in game.planets],
                                "fleets": [list(f) for f in game.fleets],
                                "comet_ids": comet_ids,
                                "scores": scores,
                                "pids": last_pids.copy() if last_pids is not None else None,
                                "diag": dict(ctx["agent"].last_diag),
                                "bank_size": len(bank),
                                "max_mem": args.max_memories,
                                "updates": ctx["total_updates"],
                                "live_loss": float(losses[-1]) if losses else None,
                                "win_history": list(ctx["win_history"]),
                                "n_orders": len(actions[hero_seat] or []),
                            }
                        )

                    recorder.record_actions(actions)
                    game.step(actions)
                    recorder.check()

                    if not self.skip_game_ev.is_set():
                        delay = self.delay_ms_var.get() / 1000.0
                        if delay > 0.0:
                            time.sleep(delay)

                if self.stop_ev.is_set():
                    break

                # Game finished -> record + 4-Stage Sleep Consolidation
                meta = _build_game_meta(game, recorder, agent_names, game_seed, start_mode, args.source)
                arrays = recorder.arrays(meta)
                hero_reward = int(meta["rewards"][hero_seat])
                won = hero_reward == 1

                self._push_frame({"phase": "SLEEP", "game_num": life_game_num, "step": game.step_count})
                if save_replays:
                    row = append_replay(replay_root, arrays, index=next_idx, precompute_now=True)
                    next_idx += 1
                    game_file = row["file"]
                    new_bundle = _load_game_bundle(replay_root, game_file, include_targets=True)
                else:
                    from functions.precompute import forecast_game, resolve_game_targets

                    with tempfile.TemporaryDirectory() as td:
                        tmp_npz = Path(td) / "dry.npz"
                        save_replay(tmp_npz, arrays)
                        mem_game = Replay(tmp_npz)
                    new_bundle = (mem_game, forecast_game(mem_game), resolve_game_targets(mem_game))
                    game_file = None
                    row = {
                        "index": -1, "file": None, "agents": meta["agents"],
                        "rewards": meta["rewards"], "winner": meta["winner"],
                        "n_states": meta["n_states"], "source": args.source,
                    }

                sleep = reflect_on_game(ctx, bank, new_bundle, game_file, hero_seat, row, args)
                ctx["games_played"] = life_game_num
                ctx["win_history"].append(1 if won else 0)
                if won:
                    session_wins += 1

                rec = list(self.opp_record.get(opp_name, [0, 0]))
                rec[0 if won else 1] += 1
                self.opp_record[opp_name] = rec

                save_life_checkpoint(ckpt_path, pack_checkpoint_state(ctx))
                save_life_meta(life["meta_path"], self.opp_record, life["name"])
                if save_replays and args.memory_index:
                    bank.save(args.memory_index)

                life["games_played"] = ctx["games_played"]
                life["win_history"] = list(ctx["win_history"])
                life["bank_size"] = len(bank)

                wr20 = 100.0 * sum(ctx["win_history"][-20:]) / len(ctx["win_history"][-20:])
                tag = "WIN " if won else ("TIE " if hero_reward == 0 else "LOSS")
                self._push_log(
                    f"  Result: {tag} ({game.step_count}t, {game.scores()[hero_seat]} vs {game.scores()[1 - hero_seat]}) | "
                    f"Sleep: +{sleep['added']}/m{sleep['merged']}/r{sleep['refreshed']} (bank {len(bank):,}) | Last-20: {wr20:.0f}%"
                )
                self._push_frame(
                    {
                        "phase": "POST_GAME",
                        "agent_name": life["name"],
                        "games_played": life_game_num,
                        "win_history": list(ctx["win_history"]),
                    }
                )

            self._push_log(f"Session complete: {session_wins}/{session_games} wins. Saved -> {ckpt_path.name}")
            self._push_frame({"phase": "DONE"})
        except Exception as e:
            import traceback
            self._push_log(f"ERROR: {e}\n{traceback.format_exc()}")
            self._push_frame({"phase": "DONE"})

    # -------------------------------------------------------------------------
    # UI Polling, Telemetry, Sparkline & Dark-Space Arena Rendering
    # -------------------------------------------------------------------------

    def _poll_queues(self):
        while not self.log_queue.empty():
            msg = self.log_queue.get_nowait()
            self.log_box.config(state=tk.NORMAL)
            self.log_box.insert(tk.END, msg + "\n")
            self.log_box.see(tk.END)
            self.log_box.config(state=tk.DISABLED)

        while not self.ui_queue.empty():
            frame = self.ui_queue.get_nowait()
            phase = frame.get("phase")
            if phase == "QUEUE_SYNC":
                self._sync_queue_views()
            elif phase == "DRAFT":
                self.status_var.set(f"CHOOSE CHALLENGER — Game #{frame['game_num']}")
                self._show_draft_overlay(frame["options"], frame["game_num"])
            elif phase == "SLEEP":
                self.status_var.set(f"SLEEPING (Game #{frame['game_num']} — NREM / REM / Reconsolidating…)")
            elif phase == "POST_GAME":
                self.agent_banner.config(text=f"AGENT: {frame['agent_name']}  ({frame['games_played']}g)")
                self._draw_sparkline(frame["win_history"])
            elif phase == "DONE":
                self._hide_draft_overlay()
                self.status_var.set("SESSION COMPLETE — Queue more matches or switch to 3-Draft!")
                self.start_btn.config(text="▶ Start Session", bg="#0284c7")
                self.running_ev.clear()
            elif phase == "LIVE":
                self.latest_frame = frame
                self._update_telemetry(frame)
                self._redraw_arena()

        self.root.after(25, self._poll_queues)

    def _update_telemetry(self, f):
        self.status_var.set(f"LIVE — Game #{f['game_num']} vs {f['opp_name']}")
        self.match_lbl.config(text=f"Game #{f['game_num']}  |  Turn {f['step']} / 500")
        elo = self.elo_map.get(f["opp_name"])
        elo_s = f" (Elo {elo})" if elo else ""
        self.opp_lbl.config(text=f"{f['agent_name']} (S{f['hero_seat']}) vs {f['opp_name']}{elo_s}")

        scores = f["scores"]
        hero_s = scores[f["hero_seat"]]
        enemy_s = sum(s for i, s in enumerate(scores) if i != f["hero_seat"])
        tot = max(hero_s + enemy_s, 1)
        bw = max(self.ship_bar.winfo_width(), 200)
        hx = int(bw * (hero_s / tot))
        self.ship_bar.delete("all")
        self.ship_bar.create_rectangle(0, 0, hx, 18, fill=COL_HERO, width=0)
        self.ship_bar.create_rectangle(hx, 0, bw, 18, fill=COL_ENEMIES[0], width=0)
        self.ship_lbl.config(text=f"RTL: {hero_s:,} ({100*hero_s/tot:.1f}%)  vs  Enemy: {enemy_s:,}")

        d = f["diag"]
        if d:
            if d.get("is_hold"):
                self.action_badge.config(text="ACTION: HOLD (0 launches)", bg="#1e293b", fg=FG_MUTED)
            elif d.get("used_reflex"):
                self.action_badge.config(text=f"ACTION: REFLEX APPROVED ({f['n_orders']} launches)", bg="#78350f", fg="#fef08a")
            elif d.get("used_carried"):
                self.action_badge.config(text=f"ACTION: CARRIED a_hat_1 ({f['n_orders']} launches)", bg="#4c1d95", fg="#e9d5ff")
            else:
                self.action_badge.config(text=f"ACTION: ACTIVE PLAN ({f['n_orders']} launches)", bg="#0c4a6e", fg="#bae6fd")

            self._update_gauge(self.critic_bars["power"], (d.get("power", 0.0) + 1.0) * 0.5, f"{d.get('power', 0.0):+.2f}")
            self._update_gauge(self.critic_bars["share"], d.get("share", 0.5), f"{100*d.get('share', 0.5):4.1f}%")
            cf = d.get("conf", 0.5)
            cf_col = COL_GREEN if cf >= 0.75 else ("#facc15" if cf >= 0.45 else "#f87171")
            self._update_gauge(self.critic_bars["conf"], cf, f"{100*cf:4.1f}%", color_override=cf_col)

            concepts = d.get("concepts")
            if concepts is not None and len(concepts) >= 4:
                self._update_gauge(self.concept_bars["game_phase"], concepts[0], f"{concepts[0]:.2f}")
                self._update_gauge(self.concept_bars["ship_advantage"], (concepts[1] + 1.0) * 0.5, f"{concepts[1]:+.2f}")
                self._update_gauge(self.concept_bars["action_tempo"], concepts[2], f"{concepts[2]:.2f}")
                self._update_gauge(self.concept_bars["imminent_danger"], concepts[3], f"{concepts[3]:.2f}")

        wh = f["win_history"]
        wr_str = f"{100*sum(wh[-20:])/len(wh[-20:]):.0f}%" if wh else "—"
        ll_str = f"{f['live_loss']:.3f}" if f["live_loss"] is not None else "—"
        self.mem_lbl.config(
            text=f"Bank: {f['bank_size']:,}/{f['max_mem']:,}  |  Updates: {f['updates']:,}\n"
                 f"Live Loss: {ll_str}  |  Last-20 WR: {wr_str} ({len(wh)}g)"
        )

    def _draw_sparkline(self, win_history):
        c = self.spark_canvas
        c.delete("all")
        w = max(c.winfo_width(), 300)
        h = 44
        # 50% reference line
        c.create_line(0, h / 2, w, h / 2, fill="#1e293b", dash=(3, 3))
        if not win_history:
            c.create_text(w / 2, h / 2, text="Win-Rate History Sparkline (0 games)", fill=FG_MUTED, font=("Consolas", 8))
            return

        # Bottom pips for last 30 individual games
        tail = win_history[-30:]
        pw = max(4.0, (w - 8) / max(len(tail), 1))
        for i, res in enumerate(tail):
            x0 = 4 + i * pw
            c.create_rectangle(x0, h - 7, x0 + max(2.0, pw - 2), h - 2, fill=COL_GREEN if res else COL_RED, width=0)

        # Rolling 8-game win-rate curve
        pts = []
        for i in range(len(win_history)):
            lo = max(0, i - 7)
            wr = sum(win_history[lo : i + 1]) / (i - lo + 1)
            x = 6 + (w - 12) * (i / max(len(win_history) - 1, 1))
            y = (h - 12) - wr * (h - 18)
            pts.extend([x, y])
        if len(pts) >= 4:
            c.create_line(*pts, fill=COL_HERO, width=2, smooth=True)
        elif len(pts) == 2:
            c.create_oval(pts[0] - 3, pts[1] - 3, pts[0] + 3, pts[1] + 3, fill=COL_HERO, outline="")

    def _seat_color(self, owner, hero_seat):
        if owner < 0:
            return COL_NEUTRAL
        if owner == hero_seat:
            return COL_HERO
        en_idx = sum(1 for s in range(owner) if s != hero_seat)
        return COL_ENEMIES[en_idx % len(COL_ENEMIES)]

    def _redraw_arena(self):
        c = self.canvas
        c.delete("all")
        W, H = max(c.winfo_width(), 200), max(c.winfo_height(), 200)
        pad = 24
        side = min(W, H) - 2 * pad
        ox = (W - side) / 2.0
        oy = (H - side) / 2.0
        scale = side / BOARD_SIZE

        def to_px(x, y):
            return ox + x * scale, oy + (BOARD_SIZE - y) * scale

        c.create_rectangle(ox, oy, ox + side, oy + side, outline="#1e293b", width=1)
        sx, sy = to_px(CENTER, CENTER)
        for rr in (20, 35, 50):
            pr = rr * scale
            c.create_oval(sx - pr, sy - pr, sx + pr, sy + pr, outline="#172033", dash=(3, 5))

        sr = SUN_RADIUS * scale
        c.create_oval(sx - sr * 1.18, sy - sr * 1.18, sx + sr * 1.18, sy + sr * 1.18, fill=COL_SUN_GLOW, outline="")
        c.create_oval(sx - sr, sy - sr, sx + sr, sy + sr, fill=COL_SUN, outline="#fde68a", width=1)

        f = self.latest_frame
        if not f:
            c.create_text(
                W / 2, H / 2 + sr + 28,
                text="Configure your match planner on the left & press  ▶ Start Session",
                fill=FG_MUTED, font=("Segoe UI", 10),
            )
            return

        hero_seat = f["hero_seat"]
        comet_ids = f["comet_ids"]

        spotlight = {}
        attn = f["diag"].get("attn")
        pids = f.get("pids")
        if self.show_spotlight_var.get() and attn is not None and pids is not None:
            sal = attn.max(axis=0)                                                 # (44,)
            for slot in np.argsort(sal)[::-1][:6]:
                pid = int(pids[slot])
                if pid >= 0 and sal[slot] > 0.08:
                    spotlight[pid] = float(sal[slot])

        for p in f["planets"]:
            pid, owner, x, y, rad, ships, prod = int(p[P_ID]), int(p[P_OWNER]), p[P_X], p[P_Y], p[P_RADIUS], int(p[P_SHIPS]), int(p[P_PROD])
            px, py = to_px(x, y)
            pr = max(5.0, rad * scale)
            col = self._seat_color(owner, hero_seat)

            if pid in spotlight:
                hr = pr + 5.5
                c.create_oval(px - hr, py - hr, px + hr, py + hr, outline=COL_SPOTLIGHT, width=2, dash=(4, 2))

            outline = COL_COMET if pid in comet_ids else "#0f172a"
            ow = 2 if pid in comet_ids else 1
            c.create_oval(px - pr, py - pr, px + pr, py + pr, fill=col, outline=outline, width=ow)
            c.create_text(px, py, text=str(ships), fill="#090d18" if owner == hero_seat else "white", font=("Segoe UI", 8, "bold"))
            if pr >= 8.0:
                c.create_text(px, py + pr + 7, text=f"+{prod}", fill="#64748b", font=("Consolas", 7))

        for fl in f["fleets"]:
            owner, x, y, ang, ships = int(fl[F_OWNER]), fl[F_X], fl[F_Y], float(fl[F_ANGLE]), int(fl[F_SHIPS])
            px, py = to_px(x, y)
            col = self._seat_color(owner, hero_seat)
            sz = min(8.0, 3.0 + math.log1p(max(ships, 1)) * 0.9)
            dx, dy = math.cos(ang), -math.sin(ang)
            nx, ny = -dy, dx
            pts = [
                px + dx * sz * 1.4, py + dy * sz * 1.4,
                px - dx * sz + nx * sz * 0.65, py - dy * sz + ny * sz * 0.65,
                px - dx * sz - nx * sz * 0.65, py - dy * sz - ny * sz * 0.65,
            ]
            c.create_polygon(pts, fill=col, outline="#0b1020", width=1)
            if ships >= 20:
                c.create_text(px, py - sz - 5, text=str(ships), fill=col, font=("Consolas", 7, "bold"))


def main():
    args = parse_args()
    root = tk.Tk()
    RTLLifeGUI(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
