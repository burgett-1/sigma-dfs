"""NAS (NASCAR Cup) data from NASCAR's public cf.nascar.com feeds (W4.2).

- `cacher/{yr}/1/race_list_basic.json`: schedule (race id, name, track, date,
  scheduled/actual laps, cautions, caution laps, lead changes, race_type_id:
  1 = points race, 2 = exhibition).
- `cacher/{yr}/1/{race}/weekend-feed.json`: `weekend_race[0].results` (finish,
  start, laps led, laps completed, finishing status, team, make), caution
  segments, race leaders; `weekend_runs` (run_type 1 practice, 2 qualifying;
  best lap speed per driver). Field names verified 2026-12-12 (race 5617).
- `cacher/{yr}/1/{race}/lap-times.json`: per-driver lap times + per-lap
  `flags` (FlagState 1 = green) -> fastest laps.
- `loopstats/prod/{yr}/1/{race}.json`: average running position, rating,
  `fast_laps` (NASCAR's official fastest-lap count; used to check our lap-time
  derivation).

Field names are read through FIELDS, so a renamed field fails closed (a health
note, no history rows) rather than silently producing zeros.

    python -m pipeline.sports.nas.data backfill --cache DIR --seasons 2022 ... 2026 --max-calls 575
    python -m pipeline.sports.nas.data build --cache DIR --seasons 2022 ... 2026 --out DIR
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ...config import ET
from ...names import norm_name
from ..base import CachedClient, TooManyRequests  # noqa: F401
from ..paths import paths

log = logging.getLogger(__name__)
RACE_LIST_URL = "https://cf.nascar.com/cacher/{yr}/1/race_list_basic.json"
WEEKEND_URL = "https://cf.nascar.com/cacher/{yr}/1/{race}/weekend-feed.json"
LAPS_URL = "https://cf.nascar.com/cacher/{yr}/1/{race}/lap-times.json"
LOOP_URL = "https://cf.nascar.com/loopstats/prod/{yr}/1/{race}.json"
ATTRIBUTION = "NASCAR (cf.nascar.com results, lap times and loop data)"
FIRST_SEASON = 2022          # the Next Gen car era
GREEN = (1,)                 # lap-times FlagState values that count as green-flag laps

# feed field -> our name (W4.2: one table, so a rename fails closed)
FIELDS = {"finishing_position": "finish", "starting_position": "start", "laps_led": "laps_led",
          "laps_completed": "laps_completed", "finishing_status": "status", "driver_id": "driver_id",
          "driver_fullname": "name", "car_number": "car", "team_id": "team_id", "team_name": "team_name",
          "owner_id": "owner_id", "car_make": "make", "disqualified": "dq", "qualifying_speed": "qual_speed"}

HISTORY_COLUMNS = ["season", "race_id", "date", "race_name", "track_id", "track_name", "driver_id", "name", "car",
                   "team_id", "team_name", "owner_id", "make", "start", "finish", "status", "laps_completed",
                   "laps_led", "fastest_laps", "fast_laps_loop", "fast_laps_green", "finish_track", "practice_rank", "practice_speed", "qual_rank",
                   "qual_speed", "avg_ps", "rating", "dq", "dnf", "n_cars", "dk_fp"]
RACE_COLUMNS = ["season", "race_id", "date", "race_name", "track_id", "track_name", "scheduled_laps", "laps_run",
                "cautions", "caution_laps", "green_laps", "lead_changes", "n_cars", "leaders"]


class FeedChanged(ValueError):
    pass


class Client(CachedClient):
    def __init__(self, cache: Path | None = None, get_json=None, pace: float = 0.0, max_calls: int | None = None,
                 **kw):
        super().__init__(Path(cache) if cache else paths("NAS").cache, get_json, pace, max_calls, **kw)


def _valid_list(d) -> bool:
    return isinstance(d, list) and bool(d) and "race_id" in d[0]


def _valid_weekend(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("weekend_race"), list)


def _valid_laps(d) -> bool:
    return isinstance(d, dict) and "laps" in d


def _valid_loop(d) -> bool:
    return isinstance(d, list)


def race_list(client: Client, season: int) -> list[dict]:
    return client.fetch("race_list", season, RACE_LIST_URL.format(yr=season), _valid_list) or []


def points_races(races: list[dict], before: datetime | None = None) -> list[dict]:
    out = []
    for r in races:
        if int(r.get("race_type_id") or 0) != 1:
            continue
        d = _dt(r.get("race_date"))
        if before is not None and (d is None or d >= before):
            continue
        out.append(r)
    return sorted(out, key=lambda r: r.get("race_date") or "")


def _dt(raw) -> datetime | None:
    """A feed time as an aware datetime: a naive time is Eastern (the feeds' local
    convention); an explicit `Z` or offset is respected (Critic follow-up 6)."""
    try:
        d = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=ET)


def backfill(client: Client, seasons: list[int], now: datetime | None = None, loopstats: bool = True) -> dict:
    """Race lists, then weekend feed + lap times (+ loopstats) for every finished
    points race. Resumable: cached files cost nothing."""
    now = now or datetime.now(timezone.utc)
    total = done = 0
    for s in sorted(seasons):
        if not client.budget_left() and client.cached("race_list", s) is None:
            continue
        for r in points_races(race_list(client, s), before=now):
            total += 1
            rid = r["race_id"]
            ok = True
            for kind, url, valid in (("weekend", WEEKEND_URL, _valid_weekend), ("laps", LAPS_URL, _valid_laps),
                                     ("loopstats", LOOP_URL, _valid_loop) if loopstats else (None, None, None)):
                if kind is None:
                    continue
                if client.cached(kind, f"{s}_{rid}") is None:
                    if not client.budget_left():
                        ok = False
                        continue
                    ok &= client.fetch(kind, f"{s}_{rid}", url.format(yr=s, race=rid), valid) is not None
            done += ok
    return {"races": total, "complete": done, "calls": client.calls, "by_host": client.counts,
            "errors": client.errors[:20]}


# ── parsing ─────────────────────────────────────────────────────────────────
def _field(row: dict, feed_key: str):
    if feed_key not in row:
        raise FeedChanged(f"weekend feed result has no {feed_key!r}")
    return row[feed_key]


def green_laps(laps_doc: dict | None, caution_segments: list | None, laps_run: int) -> list[int]:
    """Lap numbers (1..laps_run) run under green. Lap-times `flags` first; else the
    weekend feed's caution segments (a lap in [start_lap, end_lap] is a caution lap)."""
    flags = (laps_doc or {}).get("flags") or []
    by = {int(f.get("LapsCompleted") or 0): int(f.get("FlagState") or 0) for f in flags}
    if by and max(by) >= laps_run:
        return [lap for lap in range(1, laps_run + 1) if by.get(lap) in GREEN]
    caut = set()
    for c in caution_segments or []:
        caut.update(range(int(c.get("start_lap") or 0), int(c.get("end_lap") or 0) + 1))
    return [lap for lap in range(1, laps_run + 1) if lap not in caut]


def fastest_laps(laps_doc: dict | None, green: list[int]) -> dict[int, int]:
    """driver_id -> number of green-flag laps on which he set the fastest lap time
    (one driver per lap; an exact tie goes to the driver running ahead)."""
    best: dict[int, tuple] = {}
    for d in (laps_doc or {}).get("laps") or []:
        did = int(d.get("NASCARDriverID") or 0)
        for lp in d.get("Laps") or []:
            t, n = lp.get("LapTime"), int(lp.get("Lap") or 0)
            if t is None or n <= 0:
                continue
            key = (float(t), int(lp.get("RunningPos") or 99))
            if n not in best or key < best[n][0]:
                best[n] = (key, did)
    out: dict[int, int] = {}
    for lap in green:
        if lap in best:
            out[best[lap][1]] = out.get(best[lap][1], 0) + 1
    return out


def _session_ranks(runs: list, run_type: int) -> dict[int, tuple[int, float]]:
    """driver_id -> (rank by best lap speed, speed) for the last session of a type
    (practice 1, qualifying 2; qualifying groups are pooled by speed)."""
    sel = [r for r in runs or [] if int(r.get("run_type") or 0) == run_type]
    if not sel:
        return {}
    if run_type == 1:
        sel = [sorted(sel, key=lambda r: r.get("run_date") or "")[-1]]
    speeds = {}
    for r in sel:
        for x in r.get("results") or []:
            sp = float(x.get("best_lap_speed") or 0)
            did = int(x.get("driver_id") or 0)
            if sp > 0 and did and sp > speeds.get(did, 0):
                speeds[did] = sp
    order = sorted(speeds, key=lambda d: -speeds[d])
    return {d: (i + 1, speeds[d]) for i, d in enumerate(order)}


def is_dnf(status: str) -> bool:
    return str(status or "").strip().lower() not in ("running", "")


def race_rows(season: int, weekend: dict, laps_doc: dict | None, loop: list | None,
              table: dict | None = None) -> tuple[list[dict], dict]:
    wr = (weekend.get("weekend_race") or [None])[0]
    if not wr or not wr.get("results"):
        return [], {}
    # the winner's laps completed (the race list's actual_laps is off by one in a few races, e.g. 2024 Daytona 500)
    laps_run = max(int(r.get("laps_completed") or 0) for r in wr["results"]) or int(wr.get("actual_laps") or 0)
    green = green_laps(laps_doc, wr.get("caution_segments"), laps_run)
    fast = fastest_laps(laps_doc, green) if laps_doc else {}
    # on-track finishing order (lap-times RunningPos at the flag): DK settles before post-race DQs
    track = {int(d.get("NASCARDriverID") or 0): int(d.get("RunningPos") or ((d.get("Laps") or [{}])[-1] or {}).get("RunningPos") or 0)
             for d in (laps_doc or {}).get("laps") or []}
    last = max((int(lp.get("Lap") or 0) for d in (laps_doc or {}).get("laps") or [] for lp in d.get("Laps") or []), default=0)
    if last < laps_run:      # truncated lap-times file: not the order at the flag, so a DQ keeps the official finish
        track = {}
    loopd = {int(d.get("driver_id") or 0): d for d in ((loop or [{}])[0] or {}).get("drivers", [])} if loop else {}
    prac = _session_ranks(weekend.get("weekend_runs"), 1)
    qual = _session_ranks(weekend.get("weekend_runs"), 2)
    n = len(wr["results"])
    rows = []
    for x in wr["results"]:
        r = {ours: _field(x, k) for k, ours in FIELDS.items()}
        did = int(r["driver_id"])
        lo = loopd.get(did) or {}
        r.update({"season": season, "race_id": int(wr["race_id"]), "date": str(wr.get("race_date") or "")[:10],
                  "race_name": wr.get("race_name", ""), "track_id": int(wr.get("track_id") or 0),
                  "track_name": wr.get("track_name", ""),
                  "fast_laps_green": int(fast.get(did, 0)) if laps_doc else np.nan,
                  "fast_laps_loop": lo.get("fast_laps", np.nan), "finish_track": track.get(did, 0), "practice_rank": (prac.get(did) or (np.nan,))[0],
                  "practice_speed": (prac.get(did) or (0, np.nan))[1], "qual_rank": (qual.get(did) or (np.nan,))[0],
                  "avg_ps": lo.get("avg_ps", np.nan), "rating": lo.get("rating", np.nan),
                  "dnf": int(is_dnf(r["status"])), "n_cars": n, "dq": int(bool(r["dq"]))})
        # DK's fastest-lap count is NASCAR's loop-data "fast laps" (green laps minus about one
        # restart lap per caution); the green lap-times derivation is the fallback (W4a round 2, AC22)
        fl = r["fast_laps_loop"]
        r["fastest_laps"] = fl if fl is not None and not (isinstance(fl, float) and np.isnan(fl)) else r["fast_laps_green"]
        rows.append(r)
    if table is not None:
        for r in rows:
            r["dk_fp"] = dk_points(r, table)
    leaders = wr.get("race_leaders") or []
    race = {"season": season, "race_id": int(wr["race_id"]), "date": str(wr.get("race_date") or "")[:10],
            "race_name": wr.get("race_name", ""), "track_id": int(wr.get("track_id") or 0),
            "track_name": wr.get("track_name", ""), "scheduled_laps": int(wr.get("scheduled_laps") or 0),
            "laps_run": laps_run, "cautions": int(wr.get("number_of_cautions") or 0),
            "caution_laps": laps_run - len(green), "green_laps": len(green),
            "lead_changes": int(wr.get("number_of_lead_changes") or 0), "n_cars": n,
            "leaders": int(wr.get("number_of_leaders") or len({l.get("car_number") for l in leaders}))}
    return rows, race


def dk_points(r: dict, table: dict) -> float:
    """DK points from a result row (nas-v1: finish table + place differential +
    laps led + fastest laps). A disqualified driver is scored on his on-track finish
    (DK settles before post-race inspection; W4a round 2, AC22)."""
    from .. import scoring
    fl = r.get("fastest_laps")
    if fl is None or (isinstance(fl, float) and np.isnan(fl)):
        fl = r.get("fast_laps_green")
        fl = 0 if fl is None or (isinstance(fl, float) and np.isnan(fl)) else fl
    fin = int(r["finish"])
    ft = r.get("finish_track")
    if r.get("dq") and ft is not None and not (isinstance(ft, float) and np.isnan(ft)) and int(ft) > 0:
        fin = int(ft)
    return scoring.score({"finish_pos": fin, "start_pos": int(r["start"]),
                          "laps_led": int(r.get("laps_led") or 0), "fastest_laps": float(fl or 0)}, table)


def build_history(client: Client, seasons: list[int], table: dict | None = None,
                  now: datetime | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, races = [], []
    for s in seasons:
        for r in points_races(client.cached("race_list", s) or [], before=now):
            w = client.cached("weekend", f"{s}_{r['race_id']}")
            if not w:
                continue
            rr, race = race_rows(s, w, client.cached("laps", f"{s}_{r['race_id']}"),
                                 client.cached("loopstats", f"{s}_{r['race_id']}"), table)
            rows += rr
            if race:
                races.append(race)
    df = pd.DataFrame(rows)
    if len(df):          # non-starters (DNQ, replaced driver: finish 0) are not race rows (W4a-B3)
        df = df[pd.to_numeric(df["finish"], errors="coerce").fillna(0) > 0].reset_index(drop=True)
    for c in HISTORY_COLUMNS:
        if c not in df:
            df[c] = []
    rc = pd.DataFrame(races)
    for c in RACE_COLUMNS:
        if c not in rc:
            rc[c] = []
    return df[HISTORY_COLUMNS], rc[RACE_COLUMNS]


def save_history(df: pd.DataFrame, races: pd.DataFrame, root: Path | None = None) -> list[Path]:
    root = Path(root or paths("NAS").history)
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for name, d, keys in (("races.csv.gz", df, ["date", "race_id", "finish"]),
                          ("race_table.csv.gz", races, ["date", "race_id"])):
        p = root / name
        tmp = p.with_name(p.name + ".tmp")
        d.sort_values(keys).to_csv(tmp, index=False, compression="gzip")   # full precision (W4a-B4)
        tmp.replace(p)
        out.append(p)
    return out


def load_history(root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root or paths("NAS").history)
    h, r = root / "races.csv.gz", root / "race_table.csv.gz"
    if not h.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS), pd.DataFrame(columns=RACE_COLUMNS)
    df = pd.read_csv(h)
    for c in ("status", "name", "team_name", "make", "car", "track_name", "race_name"):
        df[c] = df[c].fillna("").astype(str)
    return df, (pd.read_csv(r) if r.exists() else pd.DataFrame(columns=RACE_COLUMNS))


# ── joins (W4.2, the N4 rule) ───────────────────────────────────────────────
def load_aliases() -> dict:
    p = Path(__file__).with_name("aliases.json")
    raw = json.loads(p.read_text()) if p.exists() else {}
    return {norm_name(k): norm_name(v) for k, v in (raw.get("aliases") or {}).items()}


def join_names(dk_names: list[str], entry: dict[str, list]) -> dict[str, object]:
    """DK name -> entry-list driver id, by norm_name + aliases. `entry` maps
    norm_name -> [driver ids]. A name that maps to more than one id is not joined
    (collision guard, N4 rule); unmatched names are absent from the result."""
    al = load_aliases()
    out = {}
    for n in dk_names:
        k = norm_name(n)
        k = al.get(k, k)
        ids = entry.get(k) or []
        if len(set(ids)) == 1:
            out[n] = ids[0]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NAS data: NASCAR Cup feed backfill and history build")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("backfill", "build"):
        x = sub.add_parser(name)
        x.add_argument("--cache", required=True)
        x.add_argument("--seasons", type=int, nargs="+", required=True)
        if name == "backfill":
            x.add_argument("--pace", type=float, default=1.0)
            x.add_argument("--max-calls", type=int, default=575)
            x.add_argument("--manifest")
        else:
            x.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if a.cmd == "backfill":
        client = Client(Path(a.cache), pace=a.pace, max_calls=a.max_calls, manifest=a.manifest)
        try:
            res = backfill(client, a.seasons)
        except TooManyRequests as e:
            print(json.dumps({"stopped": "3 consecutive 429s", "at": str(e), "calls": client.calls}))
            return 2
        print(json.dumps(res, default=str))
        return 0
    from .. import scoring
    df, rc = build_history(Client(Path(a.cache), max_calls=0), a.seasons, scoring.table_for("NAS"))
    save_history(df, rc, Path(a.out))
    print(json.dumps({"rows": int(len(df)), "races": int(len(rc))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
