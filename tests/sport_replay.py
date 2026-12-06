"""Golden replay for the registry sports (NFL, NHL, CFB): proves a change leaves a
sport's output byte-identical to a baseline commit.

    python -B -I tests/sport_replay.py run --sport NFL --code-root <root> --out <dir>
    python -B -I tests/sport_replay.py run --sport NFL --code-root . --out <dir> \\
        --registry-overlay tests/fixtures/sports/legacy_overlay_46b8231.json
    python -B -I tests/sport_replay.py run --sport NFL --code-root <root> --out <dir> \\
        --real-dk <dir with sal_21_157066.csv, sal_96_157076.csv> --nflverse <dir with nflverse CSVs>
    python tests/sport_replay.py diff A B [--self A2]

Synthetic mode drives the sport's runner on its fixture league (fake lobby, fake
DK salary files, fixed clock): lobby, salaries, project, opt for every slate,
then a fast and an exact owner sim for every slate. Real-slate mode (NFL) does the
same on public DK salary files with history built from nflverse files.

The overlay (`--registry-overlay`) is applied through SIGMA_REGISTRY_OVERLAY, which
the registry loader merges in at import. Code roots older than the overlay
mechanism ignore it, which is the point: the overlay pins today's code to their
behaviour. Only APIs present at 46b8231 are used for NFL.

The diff rules are tests/nba_replay.py's (JSON canonicalised with the timestamp
keys ignored, CSV/other bytes exact, .npy array_equal, main-vs-main noise excluded).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOW = datetime(2026, 11, 26, 15, 0, tzinfo=timezone.utc)


def _prepare(code_root: Path, out: Path, overlay: str | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k, sub in (("SIGMA_DATA_DIR", "data"), ("SIGMA_PRIVATE_DIR", "_private"),
                   ("SIGMA_CONTEST_IMPORT", "_import"), ("SIGMA_CACHE_DIR", "_cache")):
        (out / sub).mkdir(parents=True, exist_ok=True)
        os.environ[k] = str(out / sub)
    for k in ("CONTROL_TOPIC", "NTFY_TOPIC", "NTFY_TOKEN", "NTFY_SERVER", "X_BEARER_TOKEN", "ODDS_API_KEY",
              "SIGMA_DK_USERNAME", "SITE_URL"):
        os.environ.pop(k, None)
    if overlay:
        os.environ["SIGMA_REGISTRY_OVERLAY"] = str(Path(overlay).resolve())
    else:
        os.environ.pop("SIGMA_REGISTRY_OVERLAY", None)
    sys.path.insert(0, str(code_root.resolve()))


def _sizes():
    from pipeline.config import SIM
    SIM.update({"lineups": 200, "sims": 20000, "field_lineups": 300, "portfolio_sims": 5000})


def run_nfl_synthetic(code_root: Path, out: Path, overlay: str | None) -> None:
    _prepare(code_root, out, overlay)
    sys.path.insert(0, str(code_root.resolve() / "tests" / "fixtures" / "nfl"))
    from pipeline.sports.nfl import data as D
    from pipeline.sports.nfl import runner as R
    import synthetic_nfl as N
    _sizes()
    D.save_history(N.history())

    def gj(url):
        if "lobby" in url:
            return N.lobby()
        return {"events": [], "injuries": []}
    r = R.NFLRunner(get_json=gj, get_text=N.fake_dk_text)
    r.lobby(N.NOW)
    r.salaries(N.NOW)
    r.ctx = N.context()
    _drive_with_ctx(r, N.NOW, [900001, 900002], N.context())


def _drive_with_ctx(runner, now, slates, ctx) -> None:
    runner.project(now)
    if ctx is not None:
        runner.ctx = ctx
    runner.project(now)
    for dg in slates:
        if dg in runner.rows:
            runner.opt(now, dg)
    runner.project(now)
    for dg in slates:
        for phase in ("fast", "exact"):
            runner.sim(now, {"slate_id": dg, "phase": phase, "req": f"r{dg}{phase}"})


def run_nfl_real(code_root: Path, out: Path, overlay: str | None, dk_dir: Path, nflverse: Path) -> None:
    _prepare(code_root, out, overlay)
    import pandas as pd

    from pipeline.sports.nfl import data as D
    from pipeline.sports.nfl import runner as R
    _sizes()
    cache = Path(os.environ["SIGMA_CACHE_DIR"]) / "nfl"
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copy(nflverse / "games.csv", cache / "games.csv")
    pw = pd.concat([pd.read_csv(nflverse / f"stats_player_week_{y}.csv", low_memory=False) for y in (2025, 2026)])
    tw = pd.concat([pd.read_csv(nflverse / f"stats_team_week_{y}.csv", low_memory=False) for y in (2025, 2026)])
    D.save_history(D.build_history(pw, tw, pd.read_csv(nflverse / "games.csv")))
    files = {157066: (dk_dir / "sal_21_157066.csv").read_text(encoding="utf-8-sig"),
             157076: (dk_dir / "sal_96_157076.csv").read_text(encoding="utf-8-sig")}
    lobby = {"DraftGroups": [
        {"DraftGroupId": 157066, "ContestTypeId": 21, "GameTypeId": 1, "DraftGroupTag": "Featured",
         "StartDate": "2026-11-29T18:00:00Z", "GameCount": 9, "ContestStartTimeSuffix": None},
        {"DraftGroupId": 157076, "ContestTypeId": 96, "GameTypeId": 96, "DraftGroupTag": "",
         "StartDate": "2026-11-27T20:00:00Z", "GameCount": 1, "ContestStartTimeSuffix": " (DEN @ PIT)"}]}

    def gt(url):
        return next(v for k, v in files.items() if f"draftGroupId={k}" in url)
    r = R.NFLRunner(get_json=lambda url: lobby if "lobby" in url else {"events": [], "injuries": []}, get_text=gt)
    r.lobby(NOW)
    r.salaries(NOW)
    _drive_with_ctx(r, NOW, [157066, 157076], {})


def run_nhl_synthetic(code_root: Path, out: Path, overlay: str | None) -> None:
    _prepare(code_root, out, overlay)
    sys.path.insert(0, str(code_root.resolve() / "tests" / "fixtures" / "nhl"))
    from pipeline.sports.nhl import runner as R
    import synthetic_nhl as H
    _sizes()
    H.seed_history()
    r = R.NHLRunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)
    r.lobby(H.NOW)
    r.salaries(H.NOW)
    _drive_with_ctx(r, H.NOW, [H.CLASSIC_DG, H.SHOWDOWN_DG], H.context())


def run_cfb_synthetic(code_root: Path, out: Path, overlay: str | None) -> None:
    _prepare(code_root, out, overlay)
    sys.path.insert(0, str(code_root.resolve() / "tests" / "fixtures" / "cfb"))
    from pipeline.sports.cfb import runner as R
    import synthetic_cfb as C
    _sizes()
    C.seed_history()
    r = R.CFBRunner(get_json=C.fake_get_json, get_text=C.fake_dk_text)
    r.lobby(C.NOW)
    r.salaries(C.NOW)
    r.context(C.NOW)                     # ESPN scoreboard fixture: lines and the DK -> ESPN team join
    _drive_with_ctx(r, C.NOW, [C.CLASSIC_DG, C.SHOWDOWN_DG], None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--sport", required=True, choices=["NFL", "NHL", "CFB"])
    r.add_argument("--code-root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--registry-overlay")
    r.add_argument("--real-dk", help="folder with public DK salary files (NFL real-slate mode)")
    r.add_argument("--nflverse", help="folder with nflverse CSVs (NFL real-slate mode)")
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--self", dest="a2")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        out = Path(a.out)
        if out.exists():
            shutil.rmtree(out)
        root = Path(a.code_root)
        if a.sport == "NFL" and a.real_dk:
            run_nfl_real(root, out, a.registry_overlay, Path(a.real_dk), Path(a.nflverse))
        elif a.sport == "NFL":
            run_nfl_synthetic(root, out, a.registry_overlay)
        elif a.sport == "NHL":
            run_nhl_synthetic(root, out, a.registry_overlay)
        else:
            run_cfb_synthetic(root, out, a.registry_overlay)
        print(f"replay written to {out}")
        return 0
    sys.path.insert(0, str(HERE))
    import nba_replay as NR
    # generate_seconds is a wall-clock timing (main-vs-main noise in Wave 1); always excluded
    noise = (NR.self_noise(Path(a.a), Path(a.a2)) if a.a2 else set()) | {"key:generate_seconds"}
    for n in sorted(noise):
        print("  ~", n)
    probs = NR.compare(Path(a.a), Path(a.b), noise)
    for p in probs:
        print("  DIFF", p)
    print("PASS: zero diffs" if not probs else f"FAIL: {len(probs)} diffs")
    return 0 if not probs else 1


if __name__ == "__main__":
    raise SystemExit(main())
