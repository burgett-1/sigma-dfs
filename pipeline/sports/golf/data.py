"""GOLF (PGA TOUR) data from ESPN's public APIs.

- Scoreboard (`/golf/pga/scoreboard?dates=YYYYMMDD`): the current event and the
  season calendar (event ids, names, dates).
- Leaderboard (`site.web.api.espn.com/.../golf/leaderboard?league=pga&event=ID`):
  the field, round scores with tee times, positions (with ties), status (finished,
  missed cut, WD), the cut score and count, and the course hole pars. **No per-hole
  scores** (verified 2026-12-06), so the hole model uses default outcome rates and
  history carries round strokes, not hole sequences.

Raw responses are cached one file per request under <cache>/{scoreboard,
leaderboard}/ (SIGMA_CACHE_DIR/golf). History: data/golf/history/{season}.csv.gz,
one row per golfer-round.

    python -m pipeline.sports.golf.data backfill --cache DIR --seasons 2025 2026 --max-calls 180
    python -m pipeline.sports.golf.data build --cache DIR --seasons 2025 2026 --out DIR
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..base import CachedClient, TooManyRequests  # noqa: F401
from ..paths import paths

log = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")
SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/golf/pga/scoreboard?dates={ymd}"
LEADERBOARD_URL = "https://site.web.api.espn.com/apis/site/v2/sports/golf/leaderboard?league=pga&event={event}"
ATTRIBUTION = "ESPN (PGA TOUR leaderboards)"
HISTORY_COLUMNS = ["season", "event_id", "event", "date", "course", "par", "round", "strokes", "to_par", "tee_time",
                   "wave", "golfer_id", "name", "status", "made_cut", "wd", "finish_pos", "finish_ties",
                   "n_field", "cut_score", "cut_count", "major", "rounds_played"]
TEAM_EVENT = re.compile(r"(Zurich|team|Shootout|Grant Thornton|Cup$|Presidents|Ryder)", re.I)


class Client(CachedClient):
    def __init__(self, cache: Path | None = None, get_json=None, pace: float = 0.0, max_calls: int | None = None,
                 **kw):
        super().__init__(Path(cache) if cache else paths("GOLF").cache, get_json, pace, max_calls, **kw)


def _valid_board(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("events"), list)


def _valid_leaderboard(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("events"), list) and bool(d["events"])


def calendar(board: dict) -> list[dict]:
    out = []
    for c in ((board.get("leagues") or [{}])[0].get("calendar") or []):
        try:
            st = datetime.fromisoformat(c["startDate"].replace("Z", "+00:00"))
            en = datetime.fromisoformat(c["endDate"].replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        out.append({"event_id": str(c.get("id")), "label": c.get("label", ""), "start": st, "end": en})
    return out


def _pos(disp: str) -> tuple[int, int]:
    """'T5' -> (5, tied?) ; numbers only; '-' / CUT / WD -> (0, 0)."""
    m = re.match(r"T?(\d+)", disp or "")
    return (int(m.group(1)), int((disp or "").startswith("T"))) if m else (0, 0)


def courses(lb: dict) -> list[dict]:
    ev = (lb.get("events") or [{}])[0]
    return ev.get("courses") or []


def hole_pars(lb: dict) -> list[int] | None:
    for c in courses(lb):
        holes = c.get("holes") or []
        if c.get("host", True) and len(holes) == 18:
            return [int(h.get("shotsToPar") or 4) for h in sorted(holes, key=lambda h: h.get("number", 0))]
    return None


def event_rows(lb: dict, season: int) -> list[dict]:
    """One row per golfer-round from a finished (or in-progress) leaderboard."""
    ev = (lb.get("events") or [{}])[0]
    comp = (ev.get("competitions") or [{}])[0]
    t = ev.get("tournament") or {}
    cs = courses(lb)
    host = next((c for c in cs if c.get("host")), cs[0] if cs else {})
    par = int(host.get("shotsToPar") or 72)
    golfers = comp.get("competitors") or []
    n = len(golfers)
    pos_counts: dict[int, int] = {}
    for g in golfers:
        p, _ = _pos(((g.get("status") or {}).get("position") or {}).get("displayName", ""))
        if p:
            pos_counts[p] = pos_counts.get(p, 0) + 1
    rows = []
    for g in golfers:
        st = g.get("status") or {}
        tname = ((st.get("type") or {}).get("name") or "")
        pos, _ = _pos(((st.get("position") or {}).get("displayName") or ""))
        rounds = [l for l in g.get("linescores") or [] if l.get("value") is not None and l.get("period")]
        rounds = [l for l in rounds if not l.get("isPlayoff")]
        wd = "WD" in tname or "WITHDR" in tname.upper() or "DQ" in tname.upper()
        cut = tname == "STATUS_CUT"
        for l in rounds:
            strokes = float(l["value"])
            if strokes < 55 or strokes > 95:            # incomplete round (WD mid-round) or bad value
                continue
            rows.append({"season": season, "event_id": str(ev.get("id")), "event": ev.get("name", ""),
                         "date": (ev.get("date") or "")[:10], "course": host.get("name", ""), "par": par,
                         "round": int(l["period"]), "strokes": strokes, "to_par": strokes - par,
                         "tee_time": l.get("teeTime") or "", "wave": "", "golfer_id": str(g.get("id")),
                         "name": (g.get("athlete") or {}).get("displayName", ""), "status": tname,
                         "made_cut": int(not cut and not wd and len(rounds) >= 3), "wd": int(wd),
                         "finish_pos": pos if tname == "STATUS_FINISH" else 0,
                         "finish_ties": pos_counts.get(pos, 1) if pos else 0, "n_field": n,
                         "cut_score": t.get("cutScore"), "cut_count": t.get("cutCount"),
                         "major": int(bool(t.get("major"))), "rounds_played": len(rounds)})
    return _waves(rows)


def _waves(rows: list[dict]) -> list[dict]:
    """AM / PM wave per event round from tee times (split at the median ET hour)."""
    by = {}
    for r in rows:
        if r["tee_time"]:
            by.setdefault((r["event_id"], r["round"]), []).append(r)
    for rs in by.values():
        hrs = []
        for r in rs:
            try:
                hrs.append(datetime.fromisoformat(r["tee_time"].replace("Z", "+00:00")).timestamp())
            except ValueError:
                hrs.append(np.nan)
        cut = np.nanmedian(hrs) if len(hrs) else np.nan
        for r, h in zip(rs, hrs):
            r["wave"] = "" if np.isnan(h) else ("AM" if h <= cut else "PM")
    return rows


def season_events(client: Client, season: int) -> list[dict]:
    key = f"{season}0701"
    board = client.fetch("scoreboard", key, SCOREBOARD_URL.format(ymd=key), _valid_board)
    return [e for e in calendar(board or {}) if not TEAM_EVENT.search(e["label"])]


def backfill(client: Client, seasons: list[int], now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    done = total = 0
    for s in sorted(seasons, reverse=True):
        evs = [e for e in season_events(client, s) if e["end"] < now]
        for e in sorted(evs, key=lambda e: e["start"], reverse=True):
            total += 1
            if not client.budget_left():
                continue
            done += client.fetch("leaderboard", e["event_id"], LEADERBOARD_URL.format(event=e["event_id"]),
                                 _valid_leaderboard) is not None
    return {"events": total, "complete": done, "calls": client.calls, "by_host": client.counts, "errors": client.errors[:20]}


def build_history(client: Client, seasons: list[int]) -> pd.DataFrame:
    rows = []
    for s in seasons:
        for e in season_events(client, s):
            lb = client.cached("leaderboard", e["event_id"])
            if lb:
                rows += event_rows(lb, s)
    df = pd.DataFrame(rows)
    for c in HISTORY_COLUMNS:
        if c not in df:
            df[c] = []
    return df[HISTORY_COLUMNS]


def history_path(season: int, root: Path | None = None) -> Path:
    return (root or paths("GOLF").history) / f"{season}.csv.gz"


def save_history(df: pd.DataFrame, root: Path | None = None) -> list[Path]:
    out = []
    for s, g in df.groupby("season"):
        p = history_path(int(s), root)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        g.sort_values(["date", "event_id", "golfer_id", "round"]).to_csv(tmp, index=False, compression="gzip")
        tmp.replace(p)
        out.append(p)
    return out


def load_history(root: Path | None = None) -> pd.DataFrame:
    d = root or paths("GOLF").history
    fs = sorted(Path(d).glob("*.csv.gz")) if Path(d).exists() else []
    if not fs:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    df = pd.concat([pd.read_csv(f, dtype={"event_id": str, "golfer_id": str}) for f in fs], ignore_index=True)
    for c in ("tee_time", "wave", "status", "course", "event", "name"):
        df[c] = df[c].fillna("")
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GOLF data: ESPN PGA TOUR backfill and history build")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("backfill", "build"):
        x = sub.add_parser(name)
        x.add_argument("--cache", required=True)
        x.add_argument("--seasons", type=int, nargs="+", required=True)
        if name == "backfill":
            x.add_argument("--pace", type=float, default=1.0)
            x.add_argument("--max-calls", type=int, default=180)
            x.add_argument("--manifest")
        else:
            x.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if a.cmd == "backfill":
        client = Client(Path(a.cache), pace=a.pace, max_calls=a.max_calls, manifest=a.manifest)
        t0 = datetime.now(timezone.utc)
        try:
            res = backfill(client, a.seasons)
        except TooManyRequests as e:
            print(json.dumps({"stopped": "3 consecutive 429s", "at": str(e), "calls": client.calls}))
            return 2
        res["window"] = [t0.isoformat(timespec="seconds"), datetime.now(timezone.utc).isoformat(timespec="seconds")]
        print(json.dumps(res, default=str))
        return 0
    df = build_history(Client(Path(a.cache), max_calls=0), a.seasons)
    save_history(df, Path(a.out))
    print(json.dumps({"rows": int(len(df)), "events": int(df["event_id"].nunique()) if len(df) else 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
