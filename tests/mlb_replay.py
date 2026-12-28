"""Golden replay for MLB (W4b B11), same CLI and diff semantics as tests/individual_replay.py.

    python -B -I tests/mlb_replay.py run --code-root <root> --out <dir>
    python -B -I tests/mlb_replay.py run --code-root <root> --out <dir> --real-dk <csv> --history <dir> --cache <dir>
    python tests/mlb_replay.py diff A B [--self A2] [--allow-new PATTERN ...]

Synthetic mode drives the MLB runner on its fixture league (fake lobby with a classic
main, a classic late subset and two non-classic groups; fake DK salary files; a hydrated
StatsAPI schedule with probables and one confirmed lineup; an Open-Meteo forecast; fixed
clock): lobby, salaries, context, project, opt, then a fast and an exact owner sim.
Real-slate mode uses the owner's 2025-07-07 DK main CSV (data/.devcache/dk/mlb, never
committed), the local history (`--history`) and the cached 2025-07 schedule with the
boxscore starters as the probables (`--cache`): it exercises DK's real `Game Info`, the
gamePk mapping, the 5-hitter rule and lineup legality. No network in either mode.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
MLB_ALLOW = ["*/state/salaries_prelock/*.csv", "*/reconcile.json", "*/banks/*.json"]
REAL = {"dg": 130001, "now": datetime(2025, 7, 7, 16, 0, tzinfo=timezone.utc),
        "start": datetime(2025, 7, 7, 22, 40, tzinfo=timezone.utc)}


def _size():
    from pipeline.sports import get
    get("MLB")["projection"]["S"] = 1500              # replay size (registry default 10000)


def run_synthetic(code_root: Path, out: Path, overlay: str | None) -> None:
    sys.path.insert(0, str(HERE))
    import individual_replay as IR
    IR._prepare(code_root, out, overlay)
    sys.path.insert(0, str(code_root.resolve() / "tests" / "fixtures" / "mlb"))
    import pandas as pd
    import synthetic_mlb as S
    from pipeline.sports.mlb import data as D
    from pipeline.sports.mlb import runner as R
    IR._sizes()
    _size()
    t1 = datetime(2027, 7, 7, 23, 5, tzinfo=timezone.utc)
    t2 = datetime(2027, 7, 8, 2, 10, tzinfo=timezone.utc)
    games = [("NYY", "BOS", t1), ("HOU", "SEA", t1 + timedelta(minutes=15)), ("CHC", "STL", t2),
             ("LAD", "SF", t2)]
    sched = [{"pk": 1001 + k, "away": a, "home": h, "start_utc": t,
              "probable": {a: next(x["name"] for x in S.roster(a) if x["sp"]),
                           h: next(x["name"] for x in S.roster(h) if x["sp"])},
              "lineups": ({a: [x["name"] for x in S.roster(a) if x["hitter"]][:9]} if k == 0 else {})}
             for k, (a, h, t) in enumerate(games)]
    lobby = S.lobby_doc([{"dg": 501, "gt": 2, "start_utc": t1, "count": 4, "tag": "Featured"},
                         {"dg": 502, "gt": 2, "start_utc": t2, "count": 2, "suffix": " (Late)"},
                         {"dg": 503, "gt": 96, "start_utc": t1, "count": 1},
                         {"dg": 504, "gt": 135, "start_utc": t1, "count": 4}])
    net = S.FakeNet(lobby=lobby, csvs={501: S.salary_csv(games), 502: S.salary_csv(games[2:])},
                    schedules={"2027-07-07": S.schedule_doc(sched)}, forecast=S.forecast_doc(t1, precip=1.5))
    r = S.history_ready(R.MLBRunner(get_json=net.get_json, get_text=net.get_text))   # W4b-6: injected history (C4B-1 gate open)
    r.hist = S.history(teams=tuple(S.TEAMS[:8]))
    r.hands = D.handedness(S.people_doc())
    r.schedule_hist = pd.DataFrame()
    IR._drive(r, S.NOW, [501, 502])


def _real_schedule(cache: Path, day: str) -> dict:
    doc = json.loads((cache / "schedule" / "2025-07-01_2025-07-31_R.json").read_text())
    keep = {"dates": [d for d in doc["dates"] if d["date"] == day]}
    for d in keep["dates"]:
        for g in d["games"]:
            box = cache / "boxscore" / f"{g['gamePk']}.json"
            if box.exists():
                b = json.loads(box.read_text())
                for side in ("away", "home"):
                    pit = b["teams"][side].get("pitchers") or []
                    if pit:
                        pl = b["teams"][side]["players"][f"ID{pit[0]}"]["person"]
                        g["teams"][side]["probablePitcher"] = {"id": pl["id"], "fullName": pl["fullName"]}
    return keep


def run_real(code_root: Path, out: Path, overlay: str | None, real_csv: Path, history: Path, cache: Path) -> None:
    sys.path.insert(0, str(HERE))
    import individual_replay as IR
    IR._prepare(code_root, out, overlay)
    import pandas as pd
    from pipeline.sports.mlb import data as D
    from pipeline.sports.mlb import model as M
    from pipeline.sports.mlb import runner as R
    IR._sizes()
    _size()
    text = real_csv.read_text(encoding="utf-8-sig")
    sched = _real_schedule(cache, "2025-07-07")
    start = REAL["start"].strftime("%Y-%m-%dT%H:%M:%S.0000000Z")
    lobby = {"DraftGroups": [{"DraftGroupId": REAL["dg"], "ContestTypeId": 2, "GameTypeId": 2, "StartDate": start,
                              "DraftGroupTag": "Featured", "GameCount": 9, "ContestStartTimeSuffix": "", "Sport": "MLB"}],
             "GameTypes": [{"GameTypeId": 2, "Name": "Classic"}]}

    def get_json(url: str):
        if "draftkings" in url:
            return lobby
        if "statsapi" in url and "schedule" in url:
            return sched
        if "open-meteo" in url:
            return {"hourly": {"time": [], "precipitation": [], "temperature_2m": [], "wind_speed_10m": [],
                               "wind_direction_10m": []}}
        raise ValueError(url)
    pg, _ = D.load_history(history)
    r = R.MLBRunner(get_json=get_json, get_text=lambda url: text)
    sys.path.insert(0, str(HERE / "fixtures" / "mlb"))
    import synthetic_mlb as S
    S.history_ready(r)                                  # W4b-6: injected history (C4B-1 gate open)
    r.hist = pg
    r.hands = M.load_hands(cache)
    r.schedule_hist = pd.read_csv(history / "schedule.csv.gz")
    IR._drive(r, REAL["now"], [REAL["dg"]])


# ── W4c.4: the shape diff (C3/C5 re-pins): values may change, the shape may not ──
SHAPE_SKIP = ("state/salaries_prelock/", "reconcile.json")


def _key_paths(x, p="") -> set:
    out = {p}
    if isinstance(x, dict):
        for k, v in x.items():
            out |= _key_paths(v, f"{p}.{k}")
    elif isinstance(x, list):
        for v in x:
            out |= _key_paths(v, f"{p}[]")
    return out


def _csv(path: Path):
    import csv
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    return (rows[0] if rows else []), rows[1:]


def _legal(lineups: list, slate: Path) -> list[str]:
    """DK MLB classic: 10 distinct players, salary <= 50,000, <= 5 hitters per team, >= 2 games."""
    head, rows = _csv(slate)
    ix = {c: i for i, c in enumerate(head)}
    by = {r[ix["DKID"]]: r for r in rows}
    bad = []
    for lu in lineups:
        ids = [str(i) for i in lu.get("ids", [])]
        ps = [by.get(i) for i in ids]
        if len(ids) != 10 or len(set(ids)) != 10 or any(p is None for p in ps):
            bad.append(f"rank {lu.get('rank')}: ids")
            continue
        sal = sum(int(float(p[ix["Salary"]])) for p in ps)
        teams = {}
        for p in ps:
            if p[ix["Position"]].split("/")[0] != "P":
                teams[p[ix["Team"]]] = teams.get(p[ix["Team"]], 0) + 1
        games = {p[ix["CorrGame"]] for p in ps}
        if sal > 50000 or max(teams.values(), default=0) > 5 or len(games) < 2:
            bad.append(f"rank {lu.get('rank')}: salary {sal}, hitters/team {max(teams.values(), default=0)}, games {len(games)}")
    return bad


def shape_diff(a: Path, b: Path) -> list[str]:
    fa = {str(p.relative_to(a)) for p in a.rglob("*") if p.is_file()}
    fb = {str(p.relative_to(b)) for p in b.rglob("*") if p.is_file()}
    probs = [f"file set: only in A {sorted(fa - fb)}, only in B {sorted(fb - fa)}"] if fa != fb else []
    for rel in sorted(fa & fb):
        if any(s in rel for s in SHAPE_SKIP):
            continue
        pa, pb = a / rel, b / rel
        if rel.endswith(".json"):
            ja, jb = json.loads(pa.read_text()), json.loads(pb.read_text())
            ka, kb = _key_paths(ja), _key_paths(jb)
            if rel.endswith("audit.json"):        # W4c.4 C5: audit.json may gain the pinned `reference` / `window` blocks
                ka, kb = ({k for k in x if not k.startswith((".reference", ".window"))} for x in (ka, kb))
            if ka != kb:
                probs.append(f"{rel}: key paths differ (A-B {sorted(ka - kb)[:5]}, B-A {sorted(kb - ka)[:5]})")
            if rel.endswith("meta.json") and set((ja.get("sources") or {})) != set((jb.get("sources") or {})):
                probs.append(f"{rel}: health keys differ")
            if "/lineups/" in f"/{rel}":
                if len(ja.get("lineups", [])) != len(jb.get("lineups", [])):
                    probs.append(f"{rel}: lineup count {len(ja.get('lineups', []))} -> {len(jb.get('lineups', []))}")
                slate = b / f"/{rel}".replace("/lineups/", "/slates/")[1:].replace(".json", ".csv")
                if slate.exists():
                    probs += [f"{rel}: illegal {x}" for x in _legal(jb.get("lineups", []), slate)]
        elif rel.endswith(".csv"):
            ha, ra = _csv(pa)
            hb, rb = _csv(pb)
            if ha != hb:
                probs.append(f"{rel}: header differs")
                continue
            if len(ra) != len(rb):
                probs.append(f"{rel}: rows {len(ra)} -> {len(rb)}")
            idc = next((c for c in ("DKID", "dk_player_id", "ID", "player_id") if c in ha), None)
            if idc:
                i = ha.index(idc)
                if sorted(r[i] for r in ra) != sorted(r[i] for r in rb):
                    probs.append(f"{rel}: player ids differ")
    return probs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--code-root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--registry-overlay")
    r.add_argument("--real-dk", help="the owner's 2025-07-07 DK MLB main CSV (real-slate mode)")
    r.add_argument("--history", help="real MLB history dir (player_games/games/schedule .csv.gz)")
    r.add_argument("--cache", help="dev StatsAPI cache (schedule/, boxscore/, people/)")
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--self", dest="a2")
    d.add_argument("--allow-new", nargs="*", default=None)
    d.add_argument("--shape", action="store_true", help="W4c.4: values may change, the shape may not (C3/C5 re-pins)")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        out = Path(a.out)
        if out.exists():
            shutil.rmtree(out)
        if a.real_dk:
            run_real(Path(a.code_root), out, a.registry_overlay, Path(a.real_dk), Path(a.history), Path(a.cache))
        else:
            run_synthetic(Path(a.code_root), out, a.registry_overlay)
        print(f"replay written to {out}")
        return 0
    if a.shape:
        probs = shape_diff(Path(a.a), Path(a.b))
        for p in probs:
            print("  SHAPE", p)
        print("PASS: shape holds" if not probs else f"FAIL: {len(probs)} shape problems")
        return 0 if not probs else 1
    sys.path.insert(0, str(HERE))
    import individual_replay as IR
    import nba_replay as NR
    noise = (NR.self_noise(Path(a.a), Path(a.a2)) if a.a2 else set()) | {"key:generate_seconds"}
    for n in sorted(noise):
        print("  ~", n)
    probs = IR.compare_allow(Path(a.a), Path(a.b), noise, MLB_ALLOW if a.allow_new is None else a.allow_new)
    for p in probs:
        print("  DIFF", p)
    print("PASS: zero diffs" if not probs else f"FAIL: {len(probs)} diffs")
    return 0 if not probs else 1


if __name__ == "__main__":
    raise SystemExit(main())
