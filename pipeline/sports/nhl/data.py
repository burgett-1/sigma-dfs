"""NHL data: the public NHL web API (schedule, boxscore, play-by-play, shift
charts) and ESPN (scoreboard lines, injuries).

Raw responses are cached one file per request under <cache>/{schedule,box,pbp,
shifts}/ (SIGMA_CACHE_DIR/nhl by default; never published), so every backfill
is resumable: a cached file is never fetched again. The derived player-game
history (DK points plus components) is data/nhl/history/{season}.csv.gz, where
season is the starting year (2025 = 2025-26).

    python -m pipeline.sports.nhl.data backfill --cache DIR --from 2025-10-01 --to 2026-11-26
    python -m pipeline.sports.nhl.data build --cache DIR --out DIR

Backfill pacing: sequential, >= 1 s between requests, exponential backoff on 429
and 5xx; three 429s in a row stop the run (TooManyRequests).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ... import health
from .. import scoring
from ..base import CachedClient, TooManyRequests  # noqa: F401  (re-exported for callers)
from ..paths import paths
from . import teams as T

log = logging.getLogger(__name__)

API = "https://api-web.nhle.com/v1"
SCHEDULE_URL = API + "/schedule/{day}"
BOX_URL = API + "/gamecenter/{gid}/boxscore"
PBP_URL = API + "/gamecenter/{gid}/play-by-play"
SHIFTS_URL = "https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={gid}"
ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={ymd}"
ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"
ATTRIBUTION = "NHL web API (api-web.nhle.com), ESPN"
REGULAR = 2
FINAL_STATES = {"OFF", "FINAL"}
REG_GAME_SECONDS = 3600

HISTORY_COLUMNS = [
    "season", "date", "game_id", "team", "opp", "home", "player_id", "name", "position", "toi_s", "pp_toi_s",
    "g", "a", "pts", "sog", "blk", "sh_pts", "so_g", "pp_g",
    "starter", "sa", "sv", "ga", "decision", "win", "otl", "shutout", "full_game",
    "team_goals", "opp_goals", "team_sog", "opp_sog", "line", "pp_unit", "dk_fp",
]


class Client(CachedClient):
    """CachedClient whose default cache is SIGMA_CACHE_DIR/nhl."""

    def __init__(self, cache: Path | None = None, get_json=None, pace: float = 0.0, max_calls: int | None = None,
                 **kw):
        super().__init__(Path(cache) if cache else paths("NHL").cache, get_json, pace, max_calls, **kw)


def _valid_box(d) -> bool:
    return isinstance(d, dict) and "playerByGameStats" in d and "homeTeam" in d


def _valid_pbp(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("plays"), list) and "rosterSpots" in d


def _valid_shifts(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("data"), list)


def _valid_schedule(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("gameWeek"), list)


# ── schedule ────────────────────────────────────────────────────────────────
def schedule_games(client: Client, start: date, end: date) -> list[dict]:
    """Every regular-season game between start and end (inclusive), by walking the
    weekly schedule pages (one request per week, cached)."""
    games, day = {}, start
    while day <= end:
        doc = client.fetch("schedule", day.isoformat(), SCHEDULE_URL.format(day=day.isoformat()), _valid_schedule)
        if doc is None:
            break
        for wk in doc.get("gameWeek") or []:
            for g in wk.get("games") or []:
                d = wk.get("date") or (g.get("startTimeUTC") or "")[:10]
                if g.get("gameType") != REGULAR or not (start.isoformat() <= d <= end.isoformat()):
                    continue
                games[g["id"]] = {"id": g["id"], "date": d, "season": int(str(g.get("season", "0"))[:4]),
                                  "state": g.get("gameState"), "start_utc": g.get("startTimeUTC"),
                                  "away": T.dk((g.get("awayTeam") or {}).get("abbrev")),
                                  "home": T.dk((g.get("homeTeam") or {}).get("abbrev"))}
        nxt = doc.get("nextStartDate")
        if not nxt:
            break
        nd = date.fromisoformat(nxt)
        day = nd if nd > day else day + timedelta(days=7)
    return sorted(games.values(), key=lambda g: (g["date"], g["id"]))


# ── parsing ─────────────────────────────────────────────────────────────────
def _secs(mmss) -> int:
    try:
        m, s = str(mmss).split(":")
        return int(m) * 60 + int(s)
    except (ValueError, AttributeError):
        return 0


def _pos(code: str) -> str:
    c = (code or "").upper()
    return {"L": "W", "R": "W", "LW": "W", "RW": "W"}.get(c, c)


def pbp_extras(pbp: dict | None) -> dict:
    """{player_id: {"sh_pts", "so_g"}} from play-by-play goal events. situationCode
    digits: away goalie, away skaters, home skaters, home goalie. A goal is short-
    handed when the scoring side's penalty strength (skaters minus a pulled
    goalie's extra attacker) is below the other side's."""
    out: dict[int, dict] = {}
    if not pbp:
        return out
    home_id = (pbp.get("homeTeam") or {}).get("id")
    for e in pbp.get("plays") or []:
        if e.get("typeDescKey") != "goal":
            continue
        det = e.get("details") or {}
        ptype = (e.get("periodDescriptor") or {}).get("periodType")
        if ptype == "SO":
            pid = det.get("scoringPlayerId")
            if pid:
                out.setdefault(pid, {"sh_pts": 0, "so_g": 0})["so_g"] += 1
            continue
        sc = str(e.get("situationCode") or "")
        if len(sc) != 4 or not sc.isdigit():
            continue
        # penalty strength: skaters on the ice minus the extra attacker of a pulled
        # goalie, so empty-net goals at even strength are not short-handed
        away_g, away_sk, home_sk, home_g = (int(c) for c in sc)
        away_str, home_str = away_sk - (away_g == 0), home_sk - (home_g == 0)
        scorer_home = det.get("eventOwnerTeamId") == home_id
        own, other = (home_str, away_str) if scorer_home else (away_str, home_str)
        if own < other:
            for k in ("scoringPlayerId", "assist1PlayerId", "assist2PlayerId"):
                pid = det.get(k)
                if pid:
                    out.setdefault(pid, {"sh_pts": 0, "so_g": 0})["sh_pts"] += 1
    return out


def game_rows(box: dict, pbp: dict | None) -> list[dict]:
    """One row per player who dressed, from a boxscore (+ play-by-play extras)."""
    names = {}
    for r in (pbp or {}).get("rosterSpots") or []:
        fn = (r.get("firstName") or {}).get("default", "")
        ln = (r.get("lastName") or {}).get("default", "")
        names[r.get("playerId")] = f"{fn} {ln}".strip()
    extras = pbp_extras(pbp)
    season = int(str(box.get("season", "0"))[:4])
    day = box.get("gameDate") or (box.get("startTimeUTC") or "")[:10]
    sides = {"homeTeam": box.get("homeTeam") or {}, "awayTeam": box.get("awayTeam") or {}}
    rows = []
    for side, other in (("homeTeam", "awayTeam"), ("awayTeam", "homeTeam")):
        team, opp = T.dk(sides[side].get("abbrev")), T.dk(sides[other].get("abbrev"))
        ctx = {"season": season, "date": day, "game_id": box.get("id"), "team": team, "opp": opp,
               "home": side == "homeTeam", "team_goals": sides[side].get("score"), "opp_goals": sides[other].get("score"),
               "team_sog": sides[side].get("sog"), "opp_sog": sides[other].get("sog")}
        st = (box.get("playerByGameStats") or {}).get(side) or {}
        for grp in ("forwards", "defense"):
            for p in st.get(grp) or []:
                pid = p.get("playerId")
                ex = extras.get(pid, {})
                g, a = int(p.get("goals") or 0), int(p.get("assists") or 0)
                rows.append({**ctx, "player_id": pid, "name": names.get(pid) or (p.get("name") or {}).get("default", ""),
                             "position": _pos(p.get("position")), "toi_s": _secs(p.get("toi")), "pp_toi_s": 0,
                             "g": g, "a": a, "pts": g + a, "sog": int(p.get("sog") or 0),
                             "blk": int(p.get("blockedShots") or 0), "sh_pts": ex.get("sh_pts", 0),
                             "so_g": ex.get("so_g", 0), "pp_g": int(p.get("powerPlayGoals") or 0)})
        goalies = st.get("goalies") or []
        played = [p for p in goalies if _secs(p.get("toi")) > 0]
        for p in goalies:
            pid = p.get("playerId")
            toi = _secs(p.get("toi"))
            dec = (p.get("decision") or "").upper()
            ga = int(p.get("goalsAgainst") or 0)
            full = toi > 0 and len(played) == 1
            rows.append({**ctx, "player_id": pid, "name": names.get(pid) or (p.get("name") or {}).get("default", ""),
                         "position": "G", "toi_s": toi, "starter": bool(p.get("starter")),
                         "sa": int(p.get("shotsAgainst") or 0), "sv": int(p.get("saves") or 0), "ga": ga,
                         "decision": dec, "win": int(dec == "W"), "otl": int(dec == "O"),
                         "shutout": int(full and ga == 0), "full_game": full})
    return rows


def dk_points(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(0.0, index=df.index)
    g = df["position"] == "G"
    if g.any():
        out.loc[g] = scoring.score(df[g], scoring.table_for("NHL", "G"))
    if (~g).any():
        out.loc[~g] = scoring.score(df[~g], scoring.table_for("NHL", "C"))
    return out.round(2)


def frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in HISTORY_COLUMNS:
        if c not in df:
            df[c] = "" if c in ("line", "pp_unit", "decision", "name") else 0
    num = [c for c in HISTORY_COLUMNS if c not in ("date", "team", "opp", "name", "position", "line", "pp_unit",
                                                     "decision", "home", "starter", "full_game")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce").fillna(0)
    for c in ("home", "starter", "full_game"):
        df[c] = df[c].fillna(False).astype(bool)
    df["dk_fp"] = dk_points(df) if len(df) else []
    return df[HISTORY_COLUMNS]


# ── shift charts ────────────────────────────────────────────────────────────
def shifts_by_player(doc: dict | None) -> dict[int, dict]:
    """{player_id: {"team", "shifts": [[start_s, end_s], ...]}} in absolute game
    seconds (regulation periods of 20 minutes, OT appended)."""
    out: dict[int, dict] = {}
    for s in (doc or {}).get("data") or []:
        if s.get("typeCode") not in (517, None) or not s.get("duration"):
            continue
        per = int(s.get("period") or 1)
        a = (per - 1) * 1200 + _secs(s.get("startTime"))
        b = (per - 1) * 1200 + _secs(s.get("endTime"))
        if b <= a:
            continue
        rec = out.setdefault(int(s["playerId"]), {"team": T.dk(s.get("teamAbbrev")), "shifts": []})
        rec["shifts"].append([a, b])
    return out


def pp_windows(pbp: dict | None) -> dict[str, list[list[int]]]:
    """{team: [[start, end], ...]} seconds when that team was on the power play
    (from penalty events; a minor ends at its full length)."""
    out: dict[str, list[list[int]]] = {}
    if not pbp:
        return out
    ids = {(pbp.get("homeTeam") or {}).get("id"): T.dk((pbp.get("homeTeam") or {}).get("abbrev")),
           (pbp.get("awayTeam") or {}).get("id"): T.dk((pbp.get("awayTeam") or {}).get("abbrev"))}
    for e in pbp.get("plays") or []:
        if e.get("typeDescKey") != "penalty":
            continue
        det = e.get("details") or {}
        dur = int(det.get("duration") or 0)
        if dur <= 0 or dur >= 10:          # misconducts don't create a power play
            continue
        pen = ids.get(det.get("eventOwnerTeamId"))
        other = next((v for k, v in ids.items() if v != pen), None)
        per = int((e.get("periodDescriptor") or {}).get("number") or 1)
        t0 = (per - 1) * 1200 + _secs(e.get("timeInPeriod"))
        if other:
            out.setdefault(other, []).append([t0, t0 + dur * 60])
    return out


# ── history files ───────────────────────────────────────────────────────────
def build_history(client: Client, games: list[dict]) -> pd.DataFrame:
    rows = []
    for g in games:
        box = client.cached("box", g["id"])
        if box is None:
            continue
        rows += game_rows(box, client.cached("pbp", g["id"]))
    return frame(rows) if rows else pd.DataFrame(columns=HISTORY_COLUMNS)


def history_path(season: int, root: Path | None = None) -> Path:
    return (root or paths("NHL").history) / f"{season}.csv.gz"


def save_history(df: pd.DataFrame, root: Path | None = None) -> list[Path]:
    out = []
    for season, part in df.groupby("season"):
        p = history_path(int(season), root)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        part.sort_values(["date", "game_id", "team", "position", "player_id"]).to_csv(tmp, index=False, compression="gzip")
        tmp.replace(p)
        out.append(p)
    return out


def load_history(root: Path | None = None) -> pd.DataFrame:
    root = root or paths("NHL").history
    files = sorted(root.glob("*.csv.gz")) if root.exists() else []
    if not files:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    df = pd.concat([pd.read_csv(f, dtype={"line": str, "pp_unit": str, "decision": str}) for f in files],
                   ignore_index=True)
    for c in ("line", "pp_unit", "decision"):
        df[c] = df[c].fillna("")
    return df


def backfill(client: Client, start: date, end: date, shifts_recent: int = 3) -> dict:
    """Fetch (or reuse) boxscore + play-by-play for every regular-season game in
    [start, end], plus shift charts for each team's last `shifts_recent` games.
    Stops early when the client's call budget runs out (chunked jobs)."""
    t0 = time.time()
    games = [g for g in schedule_games(client, start, end) if g["state"] in FINAL_STATES]
    done = 0
    for g in games:
        if not client.budget_left():
            break
        box = client.fetch("box", g["id"], BOX_URL.format(gid=g["id"]), _valid_box)
        pbp = client.fetch("pbp", g["id"], PBP_URL.format(gid=g["id"]), _valid_pbp)
        done += box is not None and pbp is not None
    recent: dict[str, list[int]] = {}
    for g in reversed(games):
        for t in (g["home"], g["away"]):
            recent.setdefault(t, [])
            if len(recent[t]) < shifts_recent:
                recent[t].append(g["id"])
    for gid in sorted({x for v in recent.values() for x in v}):
        if not client.budget_left():
            break
        client.fetch("shifts", gid, SHIFTS_URL.format(gid=gid), _valid_shifts)
    pending = sum(1 for g in games if client.cached("box", g["id"]) is None or client.cached("pbp", g["id"]) is None)
    return {"games": len(games), "complete": len(games) - pending, "pending": pending, "calls": client.calls,
            "by_host": dict(client.counts), "errors": client.errors[:50], "seconds": round(time.time() - t0, 1),
            "games_list": games}


# ── ESPN: lines and injuries ─────────────────────────────────────────────────
def _american(odds) -> float | None:
    try:
        o = float(str(odds).replace("+", ""))
    except (TypeError, ValueError):
        return None
    return 100.0 / (o + 100.0) if o > 0 else -o / (-o + 100.0)


def scoreboard(dates: list, get_json=None) -> dict[str, dict]:
    """{team: {opp, total, p_win (no-vig, incl. OT), start_utc, game_id}}."""
    if get_json is None:
        from ...http import get_json
    out: dict[str, dict] = {}
    for d in dates:
        ymd = d.strftime("%Y%m%d") if hasattr(d, "strftime") else str(d)
        data = get_json(ESPN_SCOREBOARD_URL.format(ymd=ymd))
        for ev in data.get("events") or []:
            comp = (ev.get("competitions") or [{}])[0]
            sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
            if "home" not in sides or "away" not in sides:
                continue
            home = T.dk((sides["home"].get("team") or {}).get("abbreviation"), "espn")
            away = T.dk((sides["away"].get("team") or {}).get("abbreviation"), "espn")
            if not home or not away:
                continue
            odds = (comp.get("odds") or [None])[0] or {}
            total = odds.get("overUnder")
            ml = odds.get("moneyline") or {}
            ph = _american(((ml.get("home") or {}).get("close") or {}).get("odds"))
            pa = _american(((ml.get("away") or {}).get("close") or {}).get("odds"))
            p_home = ph / (ph + pa) if ph and pa else None
            for team, opp, pw in ((home, away, p_home), (away, home, None if p_home is None else 1 - p_home)):
                out[team] = {"opp": opp, "total": float(total) if total is not None else None, "p_win": pw,
                             "start_utc": ev.get("date"), "game_id": ev.get("id"), "home": team == home}
    return out


ESPN_STATUS = {"OUT": "OUT", "INJURED RESERVE": "OUT", "DAY-TO-DAY": "QUESTIONABLE", "QUESTIONABLE": "QUESTIONABLE",
               "SUSPENSION": "OUT", "LONG TERM INJURED RESERVE": "OUT"}


def injuries(get_json=None) -> list[dict]:
    if get_json is None:
        from ...http import get_json
    data = get_json(ESPN_INJURIES_URL)
    out = []
    for team in data.get("injuries") or []:
        code = T.from_name(team.get("displayName", ""))
        for inj in team.get("injuries") or []:
            st = ESPN_STATUS.get(str(inj.get("status") or "").upper(), "")
            nm = (inj.get("athlete") or {}).get("displayName")
            if nm and st:
                out.append({"name": nm, "team": code, "status": st})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NHL API backfill (resumable cache) and history build")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill")
    b.add_argument("--cache", required=True)
    b.add_argument("--from", dest="start", required=True)
    b.add_argument("--to", dest="end", required=True)
    b.add_argument("--pace", type=float, default=1.0)
    b.add_argument("--shifts-recent", type=int, default=3)
    h = sub.add_parser("build")
    h.add_argument("--cache", required=True)
    h.add_argument("--from", dest="start", required=True)
    h.add_argument("--to", dest="end", required=True)
    h.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    client = Client(Path(a.cache), pace=a.pace if a.cmd == "backfill" else 0.0, max_calls=None if a.cmd == "backfill" else 0)
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    if a.cmd == "backfill":
        try:
            res = backfill(client, start, end, a.shifts_recent)
        except TooManyRequests as e:
            print(json.dumps({"stopped": "3 consecutive 429s", "at": str(e), "calls": client.calls,
                              "by_host": client.counts}))
            return 2
        res.pop("games_list")
        print(json.dumps(res, indent=1))
        return 0
    games = schedule_games(client, start, end)
    hist = build_history(client, games)
    save_history(hist, Path(a.out))
    print(json.dumps({"games": len(games), "rows": len(hist)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
