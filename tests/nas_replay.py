"""Golden replay for NAS (W4.11 item 4), same CLI and diff semantics as
tests/individual_replay.py.

    python -B -I tests/nas_replay.py run --code-root <root> --out <dir>
    python -B -I tests/nas_replay.py run --code-root <root> --out <dir> --real-dk <csv> --history <dir> --feeds <cache>
    python tests/nas_replay.py diff A B [--self A2] [--allow-new PATTERN ...]

Synthetic mode drives the NAS runner on its fixture league (fake lobby, fake DK
salary file, NASCAR-shaped race list and weekend feed with the grid set, fixed
clock): lobby, salaries, context, project, opt, then a fast and an exact owner sim.
Real-slate mode uses the owner's 2025 Sonoma DK salary CSV (data/.devcache/dk/nas,
never committed), the real history built from the dev feed cache (`--history`) and
the cached 2025 race list and Sonoma weekend feed (`--feeds`; finishing data
stripped, so the grid is set and the race is upcoming): it exercises DK's real
`Game Info` / "Nasca" TeamAbbrev, the Cup join and lineup legality.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAS_ALLOW = ["*/state/salaries_prelock/*.csv", "*/reconcile.json", "*/banks/*.json"]
SONOMA = {"season": 2025, "race_id": 5565, "dg": 900173, "now": datetime(2025, 7, 12, 16, 0, tzinfo=timezone.utc)}


def _drive(r, now, dgs) -> None:
    for job in ("lobby", "salaries", "context"):
        getattr(r, job)(now)
    r.project(now)
    for dg in dgs:
        if dg in r.rows:
            r.opt(now, dg)
    r.project(now)
    for dg in dgs:
        for phase in ("fast", "exact"):
            r.sim(now, {"slate_id": dg, "phase": phase, "req": f"r{dg}{phase}"})


def run_synthetic(code_root: Path, out: Path, overlay: str | None) -> None:
    sys.path.insert(0, str(HERE))
    import individual_replay as IR
    IR._prepare(code_root, out, overlay)
    sys.path.insert(0, str(code_root.resolve() / "tests" / "fixtures" / "nas"))
    import synthetic_nas as H
    from pipeline.sports.nas import runner as R
    IR._sizes()
    from pipeline.sports import get
    get("NAS")["projection"]["S"] = 5000            # replay size (registry default 20000)
    H.seed_history()
    f = H.Feed(grid=True)
    r = R.NASRunner(get_json=f.get_json, get_text=f.get_text)
    _drive(r, H.NOW, [H.DG])


def sonoma_feed(feeds: Path, csv_text: str):
    """Fake network for the Sonoma real-CSV mode (lobby row, race list, weekend
    feed with finishing data removed)."""
    s, rid = SONOMA["season"], SONOMA["race_id"]
    races = json.loads((feeds / "race_list" / f"{s}.json").read_text())
    wk = copy.deepcopy(json.loads((feeds / "weekend" / f"{s}_{rid}.json").read_text()))
    for x in wk["weekend_race"][0]["results"]:
        x.update(finishing_position=0, laps_completed=0, laps_led=0, finishing_status="")
    race = next(r for r in races if r["race_id"] == rid)
    start = "2025-07-13T19:30:00Z"

    def get_json(url: str):
        if "lobby" in url:
            return {"DraftGroups": [{"DraftGroupId": SONOMA["dg"], "ContestTypeId": 173, "GameTypeId": 173,
                                     "DraftGroupTag": "Featured", "StartDate": start, "GameCount": 1}]}
        if "race_list_basic" in url:
            return [race]
        if "weekend-feed" in url:
            return wk
        if "open-meteo" in url:
            return {"hourly": {"time": [], "precipitation": []}}
        raise ValueError(url)
    return get_json, (lambda url: csv_text)


def run_real(code_root: Path, out: Path, overlay: str | None, real_csv: Path, history: Path, feeds: Path) -> None:
    sys.path.insert(0, str(HERE))
    import individual_replay as IR
    IR._prepare(code_root, out, overlay)
    from pipeline.sports.nas import data as D
    from pipeline.sports.nas import runner as R
    IR._sizes()
    from pipeline.sports import get
    get("NAS")["projection"]["S"] = 5000
    hist, races = D.load_history(history)
    D.save_history(hist, races)
    gj, gt = sonoma_feed(feeds, real_csv.read_text(encoding="utf-8-sig"))
    r = R.NASRunner(get_json=gj, get_text=gt)
    _drive(r, SONOMA["now"], [SONOMA["dg"]])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--code-root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--registry-overlay")
    r.add_argument("--real-dk", help="the owner's Sonoma DK NAS salary CSV (real-slate mode)")
    r.add_argument("--history", help="real NAS history dir (races.csv.gz), real-slate mode")
    r.add_argument("--feeds", help="dev NASCAR feed cache (race_list/, weekend/), real-slate mode")
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--self", dest="a2")
    d.add_argument("--allow-new", nargs="*", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        out = Path(a.out)
        if out.exists():
            shutil.rmtree(out)
        if a.real_dk:
            run_real(Path(a.code_root), out, a.registry_overlay, Path(a.real_dk), Path(a.history), Path(a.feeds))
        else:
            run_synthetic(Path(a.code_root), out, a.registry_overlay)
        print(f"replay written to {out}")
        return 0
    sys.path.insert(0, str(HERE))
    import individual_replay as IR
    import nba_replay as NR
    noise = (NR.self_noise(Path(a.a), Path(a.a2)) if a.a2 else set()) | {"key:generate_seconds"}
    for n in sorted(noise):
        print("  ~", n)
    probs = IR.compare_allow(Path(a.a), Path(a.b), noise, NAS_ALLOW if a.allow_new is None else a.allow_new)
    for p in probs:
        print("  DIFF", p)
    print("PASS: zero diffs" if not probs else f"FAIL: {len(probs)} diffs")
    return 0 if not probs else 1


if __name__ == "__main__":
    raise SystemExit(main())
