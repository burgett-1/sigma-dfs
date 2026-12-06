"""College football data from ESPN (free, no key): weekly FBS scoreboards
(events, lines, weather) and game summaries (box scores), parsed into the NFL
history column set (pipeline/sports/nfl/data.HISTORY_COLUMNS; no DST rows).

ESPN college box scores have no player positions and no targets: positions are
inferred from usage (passing attempts -> QB, carries >= receptions -> RB, else
WR; kickers from the kicking table), and receptions stand in for targets (the
model's catch rate is then 1 by construction). 2-point conversions are not in
the box score and count as 0 (flagged). Kicker field goals have no distances:
all made field goals score as 0-39 yards (3 points, flagged).

Raw responses are cached one file per request under <cache>/{scoreboard,
summary}/ (resumable). The history is data/cfb/history/{season}.csv.gz.

    python -m pipeline.sports.cfb.data backfill --cache DIR --season 2026 --weeks 1-13
    python -m pipeline.sports.cfb.data build --cache DIR --season 2026 --weeks 1-13 --out DIR
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ... import health
from ...config import ET
from .. import scoring
from ..base import CachedClient, TooManyRequests
from ..nfl.data import HISTORY_COLUMNS
from ..paths import paths

log = logging.getLogger(__name__)
ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/college-football"
SCOREBOARD_URL = ESPN + "/scoreboard?groups=80&seasontype={stype}&week={week}&dates={season}"
SCOREBOARD_DATE_URL = ESPN + "/scoreboard?groups=80&dates={ymd}"
SUMMARY_URL = ESPN + "/summary?event={eid}"
INJURIES_URL = ESPN + "/injuries"
ATTRIBUTION = "ESPN (college football scoreboards and game summaries)"
GAPS = ["two_point_conversions", "kicker_fg_distance", "targets (receptions used)"]


class Client(CachedClient):
    def __init__(self, cache: Path | None = None, get_json=None, pace: float = 0.0, max_calls: int | None = None,
                 **kw):
        super().__init__(Path(cache) if cache else paths("CFB").cache, get_json, pace, max_calls, **kw)


def _valid_board(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("events"), list)


def _valid_summary(d) -> bool:
    return isinstance(d, dict) and "boxscore" in d and "header" in d


def _et(iso: str) -> tuple[str, str]:
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00")).astimezone(ET)
    except ValueError:
        return "", ""
    return dt.date().isoformat(), dt.strftime("%H:%M")


def events(board: dict) -> list[dict]:
    """Scoreboard -> [{id, date, time (ET), completed, away, home (team dicts), spread (home view), total}]."""
    out = []
    for ev in (board or {}).get("events") or []:
        comp = (ev.get("competitions") or [{}])[0]
        sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
        if "home" not in sides or "away" not in sides:
            continue
        odds = (comp.get("odds") or [None])[0] or {}
        d, t = _et(ev.get("date"))
        out.append({"id": str(ev.get("id")), "date": d, "time": t, "start_utc": ev.get("date"),
                    "completed": bool(((ev.get("status") or {}).get("type") or {}).get("completed")),
                    "week": ((board.get("week") or {}).get("number")),
                    "away": sides["away"].get("team") or {}, "home": sides["home"].get("team") or {},
                    "spread": odds.get("spread"), "total": odds.get("overUnder"),
                    "weather": ev.get("weather") or comp.get("weather") or {},
                    "indoor": bool((comp.get("venue") or {}).get("indoor"))})
    return out


def _num(v) -> float:
    try:
        return float(str(v).replace("--", "0"))
    except (TypeError, ValueError):
        return 0.0


def _split(v) -> tuple[float, float]:
    a, _, b = str(v or "0/0").partition("/")
    return _num(a), _num(b)


def summary_rows(doc: dict, season: int, week: int) -> list[dict]:
    """One row per offensive player (and kicker) per team from an ESPN summary."""
    comp = ((doc.get("header") or {}).get("competitions") or [{}])[0]
    teams = {c.get("id"): c for c in comp.get("competitors") or []}
    by_id = {c["team"]["id"]: c for c in teams.values() if c.get("team")}
    pc = (doc.get("pickcenter") or [None])[0] or {}
    spread_home, total = pc.get("spread"), pc.get("overUnder")
    rows = []
    for t in (doc.get("boxscore") or {}).get("players") or []:
        tid = (t.get("team") or {}).get("id")
        me = by_id.get(tid) or {}
        other = next((c for k, c in by_id.items() if k != tid), {})
        code = (t.get("team") or {}).get("abbreviation", "")
        opp = (other.get("team") or {}).get("abbreviation", "")
        home = me.get("homeAway") == "home"
        players: dict[str, dict] = {}
        for st in t.get("statistics") or []:
            keys = st.get("keys") or []
            for a in st.get("athletes") or []:
                ath = a.get("athlete") or {}
                pid = str(ath.get("id"))
                p = players.setdefault(pid, {"player_id": pid, "name": ath.get("displayName", "")})
                vals = dict(zip(keys, a.get("stats") or []))
                nm = st.get("name")
                if nm == "passing":
                    c, att = _split(vals.get("completions/passingAttempts"))
                    p.update(completions=c, attempts=att, pass_yds=_num(vals.get("passingYards")),
                             pass_td=_num(vals.get("passingTouchdowns")), int=_num(vals.get("interceptions")))
                elif nm == "rushing":
                    p.update(carries=_num(vals.get("rushingAttempts")), rush_yds=_num(vals.get("rushingYards")),
                             rush_td=_num(vals.get("rushingTouchdowns")))
                elif nm == "receiving":
                    r = _num(vals.get("receptions"))
                    p.update(rec=r, targets=r, rec_yds=_num(vals.get("receivingYards")),
                             rec_td=_num(vals.get("receivingTouchdowns")))
                elif nm == "fumbles":
                    p["fum_lost"] = _num(vals.get("fumblesLost"))
                elif nm in ("kickReturns", "puntReturns"):
                    p["ret_td"] = p.get("ret_td", 0.0) + _num(vals.get("kickReturnTouchdowns", vals.get("puntReturnTouchdowns")))
                elif nm == "kicking":
                    fg, _ = _split(vals.get("fieldGoalsMade/fieldGoalAttempts"))
                    xp, _ = _split(vals.get("extraPointsMade/extraPointAttempts"))
                    p.update(kicker=True, fg_0_39=fg, xp=xp)
        if not players:
            continue
        team_pass = sum(p.get("attempts", 0.0) for p in players.values())
        team_rush = sum(p.get("carries", 0.0) for p in players.values())
        team_tgt = sum(p.get("targets", 0.0) for p in players.values())
        pts, opp_pts = _num(me.get("score")), _num(other.get("score"))
        spread = None if spread_home is None else (float(spread_home) if home else -float(spread_home))
        for p in players.values():
            if p.get("kicker"):
                pos = "K"
            elif p.get("attempts", 0) >= 5:
                pos = "QB"
            elif p.get("carries", 0) >= max(1.0, p.get("rec", 0)):
                pos = "RB"
            elif p.get("rec", 0) > 0 or p.get("rec_yds", 0) > 0:
                pos = "WR"
            elif p.get("carries", 0) > 0 or p.get("attempts", 0) > 0:
                pos = "RB" if p.get("carries", 0) else "QB"
            else:
                continue                                   # defence / returners only
            rows.append({**p, "season": season, "week": week, "game_id": str((doc.get("header") or {}).get("id")),
                         "team": code, "opp": opp, "home": home, "position": pos, "team_pass_att": team_pass,
                         "team_rush_att": team_rush, "team_targets": team_tgt, "team_points": pts,
                         "opp_points": opp_pts, "spread": spread, "total": total, "roof": "", "wind": None})
    return rows


def frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in HISTORY_COLUMNS:
        if c not in df:
            df[c] = "" if c == "roof" else 0.0
    num = [c for c in HISTORY_COLUMNS if c not in ("game_id", "team", "opp", "home", "player_id", "name", "position",
                                                     "roof")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    stats = [c for c in num if c not in ("team_points", "opp_points", "spread", "total", "wind", "points_allowed")]
    df[stats] = df[stats].fillna(0.0)
    df["dk_fp"] = dk_points(df) if len(df) else []
    return df[HISTORY_COLUMNS]


def dk_points(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(0.0, index=df.index)
    k = df["position"] == "K"
    if k.any():
        out.loc[k] = scoring.score(df[k], scoring.table_for("CFB", "K"))
    if (~k).any():
        out.loc[~k] = scoring.score(df[~k], scoring.table_for("CFB", "QB"))
    return out.round(2)


def season_events(client: CachedClient, season: int, weeks: list[int], stype: int = 2) -> list[dict]:
    evs = []
    for w in weeks:
        board = client.fetch("scoreboard", f"{season}-{stype}-{w}",
                             SCOREBOARD_URL.format(stype=stype, week=w, season=season), _valid_board)
        for e in events(board or {}):
            e["week"] = w
            evs.append(e)
    return evs


def backfill(client: CachedClient, season: int, weeks: list[int]) -> dict:
    t0 = time.time()
    evs = [e for e in season_events(client, season, weeks) if e["completed"]]
    for e in evs:
        if not client.budget_left():
            break
        client.fetch("summary", e["id"], SUMMARY_URL.format(eid=e["id"]), _valid_summary)
    pending = sum(1 for e in evs if client.cached("summary", e["id"]) is None)
    return {"events": len(evs), "complete": len(evs) - pending, "pending": pending, "calls": client.calls,
            "by_host": dict(client.counts), "errors": client.errors[:50], "seconds": round(time.time() - t0, 1),
            "events_list": evs}


def build_history(client: CachedClient, season: int, evs: list[dict]) -> pd.DataFrame:
    rows = []
    for e in evs:
        doc = client.cached("summary", e["id"])
        if doc:
            rows += summary_rows(doc, season, int(e["week"]))
    return frame(rows) if rows else pd.DataFrame(columns=HISTORY_COLUMNS)


def save_history(df: pd.DataFrame, root: Path | None = None) -> None:
    root = root or paths("CFB").history
    for season, part in df.groupby("season"):
        p = root / f"{int(season)}.csv.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        part.sort_values(["week", "game_id", "team", "player_id"]).to_csv(tmp, index=False, compression="gzip")
        tmp.replace(p)


def load_history(root: Path | None = None) -> pd.DataFrame:
    from ..nfl import data as ND
    return ND.load_history(root or paths("CFB").history)


ESPN_STATUS = {"OUT": "OUT", "QUESTIONABLE": "QUESTIONABLE", "DOUBTFUL": "DOUBTFUL", "INJURED RESERVE": "OUT",
               "DAY-TO-DAY": "QUESTIONABLE"}


def injuries(get_json=None) -> list[dict]:
    """ESPN CFB injuries (sparse; verified 200 with 3 teams on 2026-11-27)."""
    if get_json is None:
        from ...http import get_json
    data = get_json(INJURIES_URL)
    out = []
    for team in data.get("injuries") or []:
        for inj in team.get("injuries") or []:
            st = ESPN_STATUS.get(str(inj.get("status") or "").upper(), "")
            nm = (inj.get("athlete") or {}).get("displayName")
            if nm and st:
                out.append({"name": nm, "team": team.get("abbreviation") or "", "status": st})
    return out


def _weeks(spec: str) -> list[int]:
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ESPN college football backfill (resumable cache) and history build")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("backfill", "build"):
        x = sub.add_parser(name)
        x.add_argument("--cache", required=True)
        x.add_argument("--season", type=int, required=True)
        x.add_argument("--weeks", default="1-13")
        x.add_argument("--pace", type=float, default=1.0)
        if name == "build":
            x.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    weeks = _weeks(a.weeks)
    if a.cmd == "backfill":
        client = Client(Path(a.cache), pace=a.pace)
        try:
            res = backfill(client, a.season, weeks)
        except TooManyRequests as e:
            print(json.dumps({"stopped": "3 consecutive 429s", "at": str(e), "calls": client.calls}))
            return 2
        res.pop("events_list")
        print(json.dumps(res, indent=1))
        return 0
    client = Client(Path(a.cache), max_calls=0)
    evs = [e for e in season_events(client, a.season, weeks) if e["completed"]]
    hist = build_history(client, a.season, evs)
    save_history(hist, Path(a.out))
    print(json.dumps({"events": len(evs), "rows": len(hist)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
