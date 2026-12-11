"""Render saved Orbit Wars `.npz` replays into crisp, fast-paced presentation GIFs.

Outputs both individual per-game GIFs and a synchronized 2x2 comparison grid
(default: Early Life vs. Late Life of Voyager One against the exact same two
Kaggle opponents, `subham_v14` and `subham_v16`).

Usage:
    # Default Voyager One early-vs-late showcase (4 individual GIFs + 2x2 grid):
    .venv\\Scripts\\python functions\\export_replay_gif.py

    # Tweak playback speed (e.g. faster: --step 3 --fps 20, slower: --step 2 --fps 16):
    .venv\\Scripts\\python functions\\export_replay_gif.py --step 2 --fps 20 --end-hold 2.0

    # Export any custom 4 replay indices (e.g. Game 1/16 economist & Game 2/12 lead-sniper):
    .venv\\Scripts\\python functions\\export_replay_gif.py --indices 16793,16794,16808,16804
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functions.competitors import load_elo_ladder
from functions.replay import Replay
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
    P_RADIUS,
    P_SHIPS,
    P_X,
    P_Y,
    SUN_RADIUS,
)

# Dark-space presentation palette (matches rtl_gui.py)
BG_DARK = (11, 16, 32)
BG_PANEL = (17, 24, 39)
BG_CARD = (26, 34, 53)
BORDER = (38, 52, 78)
FG_WHITE = (241, 245, 249)
FG_MUTED = (148, 163, 184)
COL_HERO = (56, 189, 248)        # cyan = Voyager One
COL_HERO_DARK = (9, 13, 24)
COL_ENEMY = (248, 113, 113)      # coral-red = Opponent
COL_NEUTRAL = (100, 116, 139)
COL_SUN = (245, 158, 11)
COL_SUN_GLOW = (120, 53, 15)
COL_SUN_RING = (253, 230, 138)
COL_COMET = (103, 232, 249)
COL_GREEN = (52, 211, 153)
COL_AMBER = (251, 191, 36)
COL_ORBIT = (28, 40, 64)

# Default Voyager One showcase:
#   Top Row    = Early Life (Games 3 & 4 — passive losses)
#   Bottom Row = Late Life  (Games 18 & 14 — aggressive total wipeouts vs exact same opponents!)
DEFAULT_SHOWCASE = [
    {"index": 16795, "game_num": 3,  "phase": "EARLY LIFE", "slug": "01_early_G03_vs_subham_v14_loss"},
    {"index": 16796, "game_num": 4,  "phase": "EARLY LIFE", "slug": "02_early_G04_vs_subham_v16_loss"},
    {"index": 16810, "game_num": 18, "phase": "LATE LIFE",  "slug": "03_late_G18_vs_subham_v14_win"},
    {"index": 16806, "game_num": 14, "phase": "LATE LIFE",  "slug": "04_late_G14_vs_subham_v16_win"},
]

_FONT_CACHE = {}


def _font(size, bold=False, mono=False):
    key = (int(size), bool(bold), bool(mono))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    if mono:
        candidates = ("C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf") if bold else ("C:/Windows/Fonts/consola.ttf",)
    else:
        candidates = ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf") if bold else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf")
    loaded = None
    for path in candidates:
        if Path(path).exists():
            try:
                loaded = ImageFont.truetype(path, int(size))
                break
            except Exception:
                pass
    if loaded is None:
        loaded = ImageFont.load_default()
    _FONT_CACHE[key] = loaded
    return loaded


def _load_replay_entry(replay_root, index, elo_map, game_num=None, phase=None):
    rows = [json.loads(line) for line in (Path(replay_root) / "index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    match = next((r for r in rows if int(r["index"]) == int(index)), None)
    if match is None:
        raise KeyError(f"Replay index {index} not found in {replay_root}/index.jsonl")

    game = Replay(Path(replay_root) / match["file"])
    agents = match["agents"]
    rewards = match["rewards"]
    hero_seat = 0 if ("voyager" in agents[0].lower() or "rtl" in agents[0].lower()) else 1
    opp_name = agents[1 - hero_seat]
    won = int(rewards[hero_seat]) == 1

    # Compute summary stats (active turn % & max single-planet stack) for crisp end-of-game callout
    n_turns = len(game) - 1
    active = sum(1 for t in range(n_turns) if len(game.moves(t, hero_seat)) > 0)
    active_pct = 100.0 * active / max(n_turns, 1)
    max_stack = 0
    for t in range(n_turns):
        ps = game.planets(t)
        hp = ps[ps[:, P_OWNER] == hero_seat]
        if len(hp):
            max_stack = max(max_stack, int(hp[:, P_SHIPS].max()))

    # Identify comet planet IDs once
    comet_ids = set(int(pid) for pid in game.arrays["planet_id"][game.arrays["planet_is_comet"]])

    elo = elo_map.get(opp_name)
    g_lbl = f"Game {game_num}" if game_num is not None else f"Replay #{index}"
    elo_lbl = f" ({elo})" if elo else ""
    return {
        "index": int(index),
        "game": game,
        "hero_seat": hero_seat,
        "opp_name": opp_name,
        "opp_elo": elo,
        "won": won,
        "n_turns": n_turns,
        "active_pct": active_pct,
        "max_stack": max_stack,
        "comet_ids": comet_ids,
        "title": f"{g_lbl}  vs  {opp_name}{elo_lbl}",
        "phase": phase or ("LATE LIFE" if won else "EARLY LIFE"),
    }


def _draw_dashed_circle(draw, cx, cy, r, color, width=2, segments=48):
    step = 2.0 * math.pi / segments
    for i in range(0, segments, 2):
        a0 = i * step
        a1 = (i + 1) * step
        draw.line(
            (cx + r * math.cos(a0), cy + r * math.sin(a0), cx + r * math.cos(a1), cy + r * math.sin(a1)),
            fill=color,
            width=width,
        )


def render_game_frame(info, t, arena_size=440, show_banner=False, ss=2):
    """Render one anti-aliased RGB frame (header + dark-space orbital arena + ship-share footer)."""
    header_h = 38
    footer_h = 30
    W = arena_size
    H = header_h + arena_size + footer_h

    # Render at `ss`x resolution then LANCZOS-downsample for razor-sharp vectors & text
    img = Image.new("RGB", (W * ss, H * ss), BG_DARK)
    draw = ImageDraw.Draw(img, "RGBA")

    game = info["game"]
    hero_seat = info["hero_seat"]
    t_clamped = min(max(int(t), 0), info["n_turns"])
    scores = game.arrays["score"][t_clamped]
    hero_s = int(scores[hero_seat])
    enemy_s = int(scores[1 - hero_seat])
    tot_s = max(hero_s + enemy_s, 1)

    # --- Header Bar ---
    draw.rectangle((0, 0, W * ss, header_h * ss), fill=BG_PANEL)
    draw.line((0, header_h * ss - 1, W * ss, header_h * ss - 1), fill=BORDER, width=ss)

    is_early = "EARLY" in info["phase"].upper()
    badge_bg = (127, 29, 29) if is_early else (6, 95, 70)
    badge_fg = (254, 202, 202) if is_early else (167, 243, 208)
    badge_txt = info["phase"]
    bf = _font(10 * ss, bold=True)
    bbox = draw.textbbox((0, 0), badge_txt, font=bf)
    bw = (bbox[2] - bbox[0]) + 14 * ss
    bh = 20 * ss
    bx0, by0 = 10 * ss, (header_h * ss - bh) // 2
    draw.rounded_rectangle((bx0, by0, bx0 + bw, by0 + bh), radius=5 * ss, fill=badge_bg)
    draw.text((bx0 + bw / 2, by0 + bh / 2), badge_txt, fill=badge_fg, font=bf, anchor="mm")

    tf = _font(12 * ss, bold=True)
    draw.text((bx0 + bw + 9 * ss, header_h * ss / 2), info["title"], fill=FG_WHITE, font=tf, anchor="lm")

    turn_txt = f"t {t_clamped:3d}/{info['n_turns']}"
    draw.text((W * ss - 10 * ss, header_h * ss / 2), turn_txt, fill=FG_MUTED, font=_font(11 * ss, mono=True), anchor="rm")

    # --- Orbital Arena ---
    pad = 12 * ss
    side = arena_size * ss - 2 * pad
    ox = pad
    oy = header_h * ss + pad
    scale = side / BOARD_SIZE

    def to_px(x, y):
        return ox + float(x) * scale, oy + (BOARD_SIZE - float(y)) * scale

    draw.rectangle((ox, oy, ox + side, oy + side), outline=BORDER, width=ss)

    # Orbital reference rings & glowing Sun
    sx, sy = to_px(CENTER, CENTER)
    for rr in (20.0, 35.0, 48.0):
        _draw_dashed_circle(draw, sx, sy, rr * scale, COL_ORBIT, width=ss)

    sr = SUN_RADIUS * scale
    draw.ellipse((sx - sr * 1.25, sy - sr * 1.25, sx + sr * 1.25, sy + sr * 1.25), fill=COL_SUN_GLOW)
    draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=COL_SUN, outline=COL_SUN_RING, width=ss)

    # Draw planets
    comet_ids = info["comet_ids"]
    planets = game.planets(t_clamped)
    for p in planets:
        pid = int(p[P_ID])
        owner = int(p[P_OWNER])
        px, py = to_px(p[P_X], p[P_Y])
        pr = max(6.2 * ss, float(p[P_RADIUS]) * scale)
        ships = int(p[P_SHIPS])

        if owner < 0:
            col = COL_NEUTRAL
            txt_col = FG_WHITE
        elif owner == hero_seat:
            col = COL_HERO
            txt_col = COL_HERO_DARK
        else:
            col = COL_ENEMY
            txt_col = FG_WHITE

        outline = COL_COMET if pid in comet_ids else (15, 23, 42)
        ow = 2 * ss if pid in comet_ids else ss
        draw.ellipse((px - pr, py - pr, px + pr, py + pr), fill=col, outline=outline, width=ow)

        # Ship count label inside planet (auto-fit font size)
        s_txt = str(ships)
        fsize = max(7, min(11, int((pr / ss) * (0.95 if len(s_txt) <= 2 else 0.72))))
        draw.text((px, py), s_txt, fill=txt_col, font=_font(fsize * ss, bold=True), anchor="mm")

    # Draw in-flight fleets (directional triangles + subtle motion trail)
    fleets = game.fleets(t_clamped)
    for fl in fleets:
        owner = int(fl[F_OWNER])
        px, py = to_px(fl[F_X], fl[F_Y])
        ang = float(fl[F_ANGLE])
        ships = int(fl[F_SHIPS])
        col = COL_HERO if owner == hero_seat else COL_ENEMY
        trail_col = (*col, 105)

        sz = min(7.5, 3.0 + math.log1p(max(ships, 1)) * 0.85) * ss
        dx, dy = math.cos(ang), -math.sin(ang)
        nx, ny = -dy, dx

        # Subtle engine wake behind fleet so flight direction pops at high speed
        draw.line((px - dx * sz * 0.8, py - dy * sz * 0.8, px - dx * sz * 2.1, py - dy * sz * 2.1), fill=trail_col, width=max(1, int(1.4 * ss)))

        pts = [
            (px + dx * sz * 1.45, py + dy * sz * 1.45),
            (px - dx * sz + nx * sz * 0.65, py - dy * sz + ny * sz * 0.65),
            (px - dx * sz - nx * sz * 0.65, py - dy * sz - ny * sz * 0.65),
        ]
        draw.polygon(pts, fill=col, outline=BG_DARK)

    # --- Optional End-of-Game Outcome Overlay Banner ---
    if show_banner:
        bh_ov = 78 * ss
        cy_ov = header_h * ss + (arena_size * ss) / 2
        y0_ov = cy_ov - bh_ov / 2
        y1_ov = cy_ov + bh_ov / 2
        accent = COL_GREEN if info["won"] else COL_ENEMY
        draw.rectangle((ox, y0_ov, ox + side, y1_ov), fill=(9, 13, 24, 215))
        draw.line((ox, y0_ov, ox + side, y0_ov), fill=accent, width=2 * ss)
        draw.line((ox, y1_ov, ox + side, y1_ov), fill=accent, width=2 * ss)

        verdict = "VOYAGER ONE WINS  (WIPEOUT)" if info["won"] else f"{info['opp_name'].upper()} WINS"
        draw.text((W * ss / 2, cy_ov - 15 * ss), verdict, fill=accent, font=_font(16 * ss, bold=True), anchor="mm")
        stat_line = f"Active turns: {info['active_pct']:.0f}%  |  Max stack: {info['max_stack']:,}  |  Final: {hero_s:,} vs {enemy_s:,}"
        draw.text((W * ss / 2, cy_ov + 14 * ss), stat_line, fill=FG_WHITE, font=_font(10 * ss, mono=True), anchor="mm")

    # --- Footer Bar: Live Cyan-vs-Red Ship-Share Bar ---
    fy0 = (header_h + arena_size) * ss
    draw.rectangle((0, fy0, W * ss, H * ss), fill=BG_PANEL)
    draw.line((0, fy0, W * ss, fy0), fill=BORDER, width=ss)

    bar_x0, bar_x1 = 10 * ss, W * ss - 10 * ss
    bar_y0, bar_y1 = fy0 + 4 * ss, fy0 + 11 * ss
    hx = bar_x0 + int((bar_x1 - bar_x0) * (hero_s / tot_s))
    draw.rectangle((bar_x0, bar_y0, hx, bar_y1), fill=COL_HERO)
    draw.rectangle((hx, bar_y0, bar_x1, bar_y1), fill=COL_ENEMY)

    share_pct = 100.0 * hero_s / tot_s
    draw.text((bar_x0, fy0 + 20 * ss), f"Voyager One: {hero_s:,} ({share_pct:.1f}%)", fill=COL_HERO, font=_font(10 * ss, bold=True), anchor="lm")
    draw.text((bar_x1, fy0 + 20 * ss), f"{info['opp_name']}: {enemy_s:,}", fill=COL_ENEMY, font=_font(10 * ss, bold=True), anchor="rm")

    return img.resize((W, H), Image.Resampling.LANCZOS)


def _quantize_consistent(frames, n_colors=128):
    """Quantize all frames against one shared palette to eliminate flicker & shrink GIF size."""
    # Sample up to 6 spread-out frames into a small collage to build a rich shared palette
    idxs = sorted(set(np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int).tolist()))
    w, h = frames[0].size
    strip = Image.new("RGB", (w * len(idxs), h))
    for k, i in enumerate(idxs):
        strip.paste(frames[i], (k * w, 0))
    pal_img = strip.quantize(colors=n_colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    return [fr.quantize(palette=pal_img, dither=Image.Dither.NONE) for fr in frames]


def save_gif(frames, out_path, fps=20, end_hold_s=2.0, n_colors=128):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame_ms = max(20, int(round(1000.0 / fps)))
    durations = [frame_ms] * len(frames)
    durations[-1] = max(frame_ms, int(round(end_hold_s * 1000.0)))

    q_frames = _quantize_consistent(frames, n_colors=n_colors)
    q_frames[0].save(
        out_path,
        save_all=True,
        append_images=q_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    return mb, len(frames), sum(durations) / 1000.0


def render_single_sequence(info, step=2, arena_size=440):
    turns = list(range(0, info["n_turns"], step))
    if not turns or turns[-1] != info["n_turns"]:
        turns.append(info["n_turns"])
    frames = [render_game_frame(info, t, arena_size=arena_size, show_banner=False) for t in turns]
    # Add final outcome banner frame (held for end_hold_s)
    frames.append(render_game_frame(info, info["n_turns"], arena_size=arena_size, show_banner=True))
    return frames


def compose_2x2_grid(panel_seqs, row_titles=("EARLY LIFE  —  Passive Losses (Games 3 & 4)", "LATE LIFE  —  Active Real-Time Adaptation & Total Wipeouts (Games 18 & 14)")):
    """Synchronize 4 panel sequences into one crisp 2x2 presentation GIF."""
    pw, ph = panel_seqs[0][0].size
    pad = 12
    row_hdr = 34
    W = pw * 2 + pad * 3
    H = row_hdr * 2 + ph * 2 + pad * 4

    max_len = max(len(seq) for seq in panel_seqs)
    grid_frames = []
    f_hdr = _font(15, bold=True)

    for k in range(max_len):
        canvas = Image.new("RGB", (W, H), (7, 10, 20))
        draw = ImageDraw.Draw(canvas)

        # Row 1 Header (Early Life)
        y_r1 = pad
        draw.rounded_rectangle((pad, y_r1, W - pad, y_r1 + row_hdr - 4), radius=6, fill=(45, 16, 24), outline=(153, 27, 27), width=1)
        draw.text((W / 2, y_r1 + (row_hdr - 4) / 2), row_titles[0], fill=(254, 202, 202), font=f_hdr, anchor="mm")

        # Row 2 Header (Late Life)
        y_r2 = pad * 2 + row_hdr + ph
        draw.rounded_rectangle((pad, y_r2, W - pad, y_r2 + row_hdr - 4), radius=6, fill=(10, 42, 36), outline=(5, 150, 105), width=1)
        draw.text((W / 2, y_r2 + (row_hdr - 4) / 2), row_titles[1], fill=(167, 243, 208), font=f_hdr, anchor="mm")

        coords = [
            (pad, y_r1 + row_hdr),
            (pad * 2 + pw, y_r1 + row_hdr),
            (pad, y_r2 + row_hdr),
            (pad * 2 + pw, y_r2 + row_hdr),
        ]
        for seq, (x0, y0) in zip(panel_seqs, coords):
            fr = seq[min(k, len(seq) - 1)]
            canvas.paste(fr, (x0, y0))

        grid_frames.append(canvas)

    return grid_frames


def main():
    p = argparse.ArgumentParser(description="Export Orbit Wars replays as fast, crisp presentation GIFs.")
    p.add_argument("--replays", default=str(ROOT / "replay_memory"))
    p.add_argument("--out-dir", default=str(ROOT / "presentation_gifs"))
    p.add_argument("--indices", default="", help="Optional comma-separated 4 replay indices to override default Voyager One showcase")
    p.add_argument("--step", type=int, default=2, help="Game turns skipped per GIF frame (default: 2 -> ~40 turns/sec at 20 FPS)")
    p.add_argument("--fps", type=int, default=20, help="GIF frame rate (default: 20 -> 50ms/frame)")
    p.add_argument("--size", type=int, default=440, help="Square arena width in pixels for individual GIFs (default: 440)")
    p.add_argument("--grid-size", type=int, default=380, help="Square arena width per panel in the 2x2 composite GIF (default: 380)")
    p.add_argument("--end-hold", type=float, default=2.2, help="Seconds to pause on the final outcome banner before looping")
    p.add_argument("--no-grid", action="store_true", help="Skip generating the 2x2 composite GIF")
    args = p.parse_args()

    elos, _, _ = load_elo_ladder()
    elo_map = {k: int(round(v)) for k, v in elos.items()}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.indices.strip():
        idxs = [int(x.strip()) for x in args.indices.split(",") if x.strip()]
        specs = [{"index": idx, "game_num": None, "phase": "EARLY LIFE" if i < 2 else "LATE LIFE", "slug": f"replay_{idx}"} for i, idx in enumerate(idxs)]
    else:
        specs = DEFAULT_SHOWCASE

    infos = []
    for sp in specs:
        info = _load_replay_entry(args.replays, sp["index"], elo_map, game_num=sp["game_num"], phase=sp["phase"])
        infos.append(info)
        seq = render_single_sequence(info, step=args.step, arena_size=args.size)
        gif_path = out_dir / f"{sp['slug']}.gif"
        mb, n_fr, dur_s = save_gif(seq, gif_path, fps=args.fps, end_hold_s=args.end_hold)
        print(f"Saved {gif_path.name:<40s} | {n_fr:3d} frames | {dur_s:4.1f}s | {mb:4.2f} MB | {info['title']}", flush=True)

    if not args.no_grid and len(infos) == 4:
        grid_seqs = [render_single_sequence(info, step=args.step, arena_size=args.grid_size) for info in infos]
        row_titles = (
            f"EARLY LIFE  —  Passive Losses ({infos[0]['title'].split('  vs  ')[0]} & {infos[1]['title'].split('  vs  ')[0]})",
            f"LATE LIFE  —  Real-Time Adaptation & Total Wipeouts ({infos[2]['title'].split('  vs  ')[0]} & {infos[3]['title'].split('  vs  ')[0]})",
        )
        grid_frames = compose_2x2_grid(grid_seqs, row_titles=row_titles)
        grid_path = out_dir / "voyager_one_2x2_learning.gif"
        mb, n_fr, dur_s = save_gif(grid_frames, grid_path, fps=args.fps, end_hold_s=args.end_hold + 0.3)
        print(f"Saved {grid_path.name:<40s} | {n_fr:3d} frames | {dur_s:4.1f}s | {mb:4.2f} MB | 2x2 Synchronized Grid", flush=True)


if __name__ == "__main__":
    main()
