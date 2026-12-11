"""One-command installer for high-Elo Kaggle Orbit Wars competitor packs.

Downloads open-source Gold/Silver/Bronze medalist competitor code & model weights
into `functions/competitors/_packs/` (which is `.gitignore`d to keep the repo small).

Included packs (official Kaggle Final LB scores out of 4,729 teams):
  - `hober_malloc`  (#2   Gold,   1800.1)  SimJeg/orbit-wars (ModernBERT + 1D-CNN, JAX)
  - `ender`         (#8   Gold,   1701.0)  sinking-point/ender (PyTorch PPO + tangent geometry)
  - `cjboey`        (#9   Gold,   1687.1)  CJBoey/kaggle-orbit-wars (2P+4P JAX PPO ensemble)
  - `luca`          (#13  Gold,   1640.0)  yijieyuan/kaggle-orbitwar (NumPy PPO OrbitNet19)
  - `mors_v45`      (#203 Silver, 1152.3)  MorS1337/orbit-wars (SPSA flow planner)
  - `jacklvd_v2`    (Bronze,      ~1106)   jacklvd/orbit_war_2026 (vectorized flow planner)

Usage:
    # Install all 6 packs (skips any already installed):
    .venv\\Scripts\\python functions\\fetch_competitors.py

    # Install specific pack(s) or force re-download:
    .venv\\Scripts\\python functions\\fetch_competitors.py --only hober_malloc,ender,cjboey
    .venv\\Scripts\\python functions\\fetch_competitors.py --force
"""

import argparse
import io
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKS_DIR = ROOT / "functions" / "competitors" / "_packs"
UA = {"User-Agent": "orbit-wars-competitor-fetcher"}


def _download_bytes(url, label):
    print(f"  Downloading {label} ...", flush=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    print(f"    -> {len(data) / (1024 * 1024):.2f} MB", flush=True)
    return data


def _download_github_zip(owner_repo, label):
    """Download a GitHub repo zipball, trying `main` then `master`."""
    for branch in ("main", "master"):
        url = f"https://codeload.github.com/{owner_repo}/zip/refs/heads/{branch}"
        try:
            return _download_bytes(url, f"{label} ({branch})")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
    raise RuntimeError(f"Could not download {owner_repo} from main or master branch")


def _extract_zip_subtree(zip_bytes, dst_dir, keep_prefixes, strip_root_prefix=True):
    """Extract only files matching `keep_prefixes` (after stripping GitHub top-level dir)."""
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename
            if strip_root_prefix:
                parts = rel.split("/", 1)
                if len(parts) < 2:
                    continue
                rel = parts[1]
            matched_rel = None
            for src_pref, dst_pref in keep_prefixes:
                if src_pref == rel:
                    matched_rel = dst_pref
                    break
                if src_pref.endswith("/") and rel.startswith(src_pref):
                    matched_rel = dst_pref + rel[len(src_pref) :]
                    break
            if matched_rel is None:
                continue
            out = dst_dir / matched_rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(zf.read(info))


def install_ender(force=False):
    dst = PACKS_DIR / "ender"
    if not force and (dst / "checkpoint_2p.pt").exists() and (dst / "orbit_wars_pt").exists():
        print("[ender] Already installed.")
        return
    print("[ender] #8 Gold Medal (1701.0 LB) — sinking-point/ender")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    url = "https://github.com/sinking-point/ender/releases/download/submission/launch-halt-search.tar.gz"
    raw = _download_bytes(url, "ender submission bundle")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            # Normalize leading ./ or single top-level folder if present
            name = member.name.lstrip("./")
            if not name or ".." in Path(name).parts:
                continue
            out = dst / name
            out.parent.mkdir(parents=True, exist_ok=True)
            f = tf.extractfile(member)
            if f is not None:
                out.write_bytes(f.read())

    # If the tarball nested everything under one wrapper folder, hoist it up cleanly
    if not (dst / "checkpoint_2p.pt").exists():
        hits = list(dst.rglob("checkpoint_2p.pt"))
        if hits:
            nested = hits[0].parent
            for item in list(nested.iterdir()):
                target = dst / item.name
                if target.exists():
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
                shutil.move(str(item), str(target))
    print(f"[ender] Installed -> {dst}")


def install_luca(force=False):
    dst = PACKS_DIR / "luca"
    if not force and (dst / "2p" / "inference" / "weights" / "weights_2p_u55000.npz").exists():
        print("[luca] Already installed.")
        return
    print("[luca] #13 Gold Medal (1640.0 LB) — yijieyuan/kaggle-orbitwar")
    if dst.exists():
        shutil.rmtree(dst)
    raw = _download_github_zip("yijieyuan/kaggle-orbitwar", "luca repo")
    _extract_zip_subtree(
        raw,
        dst,
        keep_prefixes=[
            ("2p/inference/", "2p/inference/"),
            ("4p/inference/", "4p/inference/"),
        ],
    )
    print(f"[luca] Installed -> {dst}")


def install_mors_v45(force=False):
    dst = PACKS_DIR / "mors_v45"
    if not force and (dst / "main.py").exists() and (dst / "orbit_lite").exists():
        print("[mors_v45] Already installed.")
        return
    print("[mors_v45] #203 Silver Medal (1152.3 LB) — MorS1337/orbit-wars")
    if dst.exists():
        shutil.rmtree(dst)
    raw = _download_github_zip("MorS1337/orbit-wars", "mors_v45 repo")
    _extract_zip_subtree(
        raw,
        dst,
        keep_prefixes=[
            ("main.py", "main.py"),
            ("orbit_lite/", "orbit_lite/"),
        ],
    )
    print(f"[mors_v45] Installed -> {dst}")


def install_jacklvd_v2(force=False):
    dst = PACKS_DIR / "jacklvd_v2"
    if not force and (dst / "main.py").exists() and (dst / "jacklvd_lite").exists():
        print("[jacklvd_v2] Already installed.")
        return
    print("[jacklvd_v2] Bronze Flow Planner (~1106 Elo) — jacklvd/orbit_war_2026")
    if dst.exists():
        shutil.rmtree(dst)
    raw = _download_github_zip("jacklvd/orbit_war_2026", "jacklvd_v2 repo")
    _extract_zip_subtree(
        raw,
        dst,
        keep_prefixes=[
            ("orbit_v2/main.py", "main.py"),
            ("orbit_v2/orbit_lite/", "jacklvd_lite/"),
        ],
    )
    # Namespace `orbit_lite` -> `jacklvd_lite` so `mors_v45` and `jacklvd_v2` coexist cleanly in one process
    for pyf in dst.rglob("*.py"):
        txt = pyf.read_text(encoding="utf-8", errors="replace")
        if "orbit_lite" in txt:
            pyf.write_text(txt.replace("orbit_lite", "jacklvd_lite"), encoding="utf-8")
    print(f"[jacklvd_v2] Installed -> {dst}")


def install_cjboey(force=False):
    dst = PACKS_DIR / "cjboey"
    if not force and (dst / "main.py").exists():
        print("[cjboey] Already installed.")
        return
    print("[cjboey] #9 Gold Medal (1687.1 LB) — CJBoey/kaggle-orbit-wars")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    url = (
        "https://github.com/CJBoey/kaggle-orbit-wars/raw/main/submission/"
        "orbit_wars_submission_strong_2026-06-24_maskv2_ns16_refine3_2pbigfast23100_4p37000.zip"
    )
    raw = _download_bytes(url, "cjboey final Kaggle submission zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for info in zf.infolist():
            if info.is_dir() or ".." in Path(info.filename).parts:
                continue
            out = dst / info.filename
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(zf.read(info))
    # Hoist if zip had a single top-level wrapper folder
    if not (dst / "main.py").exists():
        hits = list(dst.rglob("main.py"))
        if hits:
            nested = hits[0].parent
            for item in list(nested.iterdir()):
                target = dst / item.name
                if target.exists():
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
                shutil.move(str(item), str(target))
    print(f"[cjboey] Installed -> {dst}")


def install_hober_malloc(force=False):
    dst = PACKS_DIR / "hober_malloc"
    if not force and (dst / "checkpoint" / "weight.npz").exists() and (dst / "ow_runtime" / "model.py").exists():
        print("[hober_malloc] Already installed.")
        return
    print("[hober_malloc] #2 Gold Medal (1800.1 LB) — SimJeg/orbit-wars (Hober Malloc)")
    if dst.exists():
        shutil.rmtree(dst)
    base = "https://raw.githubusercontent.com/SimJeg/orbit-wars/main/"
    files = (
        "ow_runtime/__init__.py",
        "ow_runtime/features.py",
        "ow_runtime/model.py",
        "ow_runtime/policy_server.py",
        "checkpoint/weight.npz",
    )
    for rel in files:
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(_download_bytes(base + rel, f"hober_malloc/{rel}"))
    print(f"[hober_malloc] Installed -> {dst}")


INSTALLERS = {
    "hober_malloc": install_hober_malloc,
    "ender": install_ender,
    "cjboey": install_cjboey,
    "luca": install_luca,
    "mors_v45": install_mors_v45,
    "jacklvd_v2": install_jacklvd_v2,
}


def main():
    p = argparse.ArgumentParser(description="Download open-source Kaggle Orbit Wars high-Elo competitor packs.")
    p.add_argument(
        "--only",
        default="",
        help=f"Comma-separated subset of packs to install (choices: {','.join(INSTALLERS)})",
    )
    p.add_argument("--force", action="store_true", help="Re-download even if already installed")
    args = p.parse_args()

    PACKS_DIR.mkdir(parents=True, exist_ok=True)
    targets = [x.strip() for x in args.only.split(",") if x.strip()] if args.only.strip() else list(INSTALLERS.keys())
    for name in targets:
        if name not in INSTALLERS:
            print(f"Unknown pack '{name}'. Available: {', '.join(INSTALLERS)}", file=sys.stderr)
            sys.exit(1)
        INSTALLERS[name](force=args.force)
    print("\nAll requested competitor packs are ready!")


if __name__ == "__main__":
    main()
