"""MLB data from public feeds (W4.14.1, W4b.1): fetch + cache + parse.

- StatsAPI `schedule?sportId=1&startDate=..&endDate=..`: games, gamePk, gameType
  (R = regular season), status (codedGameState F/O = played to a result, D postponed,
  C cancelled, T/U suspended), doubleheaders (`doubleHeader`, `gameNumber`), venue,
  `gameDate` (UTC; a rain delay moves it, so it is used for matching only).
- StatsAPI `game/{pk}/boxscore`: per-player batting and pitching lines, batting order
  (`battingOrder` "300" = slot-3 starter, "301" his substitute), appearance order of
  pitchers, and `info` (Weather / Wind / First pitch / Venue text).
- StatsAPI `people?personIds=..`: bats / throws.
- Baseball Savant season leaderboards (CSV): expected stats, as talent priors. The
  first GET of the backfill is the shape check; a wrong shape fails closed (no priors).
- Open-Meteo archive (backtest) / forecast (production): hourly temperature (F), wind
  (mph, direction), precipitation (mm). W4b.1 #5: precipitation in mm, never a probability.

Field names are read through FIELDS tables, so a renamed field fails closed.

    python -m pipeline.sports.mlb.data build --cache DIR --seasons 2025 2026 --out DIR
(the network backfill runs from the dev tool data/.devcache/tools/mlb_backfill.py)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from ..base import CachedClient, TooManyRequests  # noqa: F401
from ..paths import paths
from . import teams as T

log = logging.getLogger(__name__)
API = "https://statsapi.mlb.com/api/v1"
SCHEDULE_URL = API + "/schedule?sportId=1&startDate={start}&endDate={end}&gameType={gt}"
LIVE_SCHEDULE_URL = API + "/schedule?sportId=1&date={day}&hydrate=probablePitcher,lineups"
BOXSCORE_URL = API + "/game/{pk}/boxscore"
PEOPLE_URL = API + "/people?personIds={ids}"
SAVANT_URL = "https://baseballsavant.mlb.com/leaderboard/{board}?type={who}&year={year}&position=&team=&min=1&csv=true"
SAVANT_BOARDS = (("expected_statistics", "batter"), ("expected_statistics", "pitcher"),
                 ("statcast", "batter"), ("statcast", "pitcher"))
METEO_ARCHIVE_URL = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
                     "&start_date={start}&end_date={end}"
                     "&hourly=temperature_2m,wind_speed_10m,wind_direction_10m,precipitation"
                     "&wind_speed_unit=mph&temperature_unit=fahrenheit&timezone=UTC")
METEO_FORECAST_URL = ("https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                      "&hourly=temperature_2m,wind_speed_10m,wind_direction_10m,precipitation"
                      "&wind_speed_unit=mph&temperature_unit=fahrenheit&timezone=UTC&forecast_days=3")
ATTRIBUTION = "MLB Advanced Media (StatsAPI), Baseball Savant, Open-Meteo"
PEOPLE_BATCH = 250              # ids per people call (StatsAPI accepts long lists; keeps the W4.8 row small)
PLAYED = ("F", "O")              # codedGameState: Final / Game Over (includes "Completed Early")
POSTPONED, CANCELLED, SUSPENDED = ("D",), ("C",), ("T", "U")

# StatsAPI field -> our name (a rename fails closed: the stat is missing and the row is flagged)
BAT_FIELDS = {"plateAppearances": "pa", "atBats": "ab", "hits": "h", "doubles": "2b", "triples": "3b",
              "homeRuns": "hr", "runs": "r", "rbi": "rbi", "baseOnBalls": "bb", "intentionalWalks": "ibb",
              "hitByPitch": "hbp", "stolenBases": "sb", "caughtStealing": "cs", "strikeOuts": "so"}
PIT_FIELDS = {"outs": "outs", "hits": "h_allowed", "earnedRuns": "er", "runs": "r_allowed",
              "baseOnBalls": "bb_allowed", "hitBatsmen": "hbp_allowed", "strikeOuts": "k", "wins": "w",
              "losses": "l", "completeGames": "cg", "shutouts": "sho", "gamesStarted": "gs",
              "battersFaced": "bf", "numberOfPitches": "pitches", "homeRuns": "hr_allowed", "saves": "sv"}
HISTORY_COLUMNS = ["season", "date", "game_pk", "game_number", "double_header", "game_type", "status_code",
                   "venue_id", "venue", "park", "team", "opp", "home", "player_id", "name", "role", "position",
                   "order", "sub", "starter", "pa", "ab", "h", "1b", "2b", "3b", "hr", "r", "rbi", "bb", "ibb", "hbp",
                   "sb", "cs", "so", "outs", "h_allowed", "er", "r_allowed", "bb_allowed", "hbp_allowed", "k", "w",
                   "l", "cg", "sho", "nh", "gs", "bf", "pitches", "hr_allowed", "pitch_seq", "team_runs",
                   "opp_runs", "innings", "weather", "temp_f_text", "wind_text", "roof_text", "first_pitch_text",
                   "dk_fp"]
GAME_COLUMNS = ["season", "date", "game_pk", "game_number", "double_header", "game_type", "status_code",
                "status", "game_date_utc", "venue_id", "venue", "park", "away", "home", "away_runs", "home_runs",
                "innings", "weather", "wind_text", "roof_text", "temp_f", "wind_mph", "wind_dir", "precip_mm"]
SCHEDULE_COLUMNS = ["season", "date", "game_pk", "game_number", "double_header", "game_type", "status_code", "status",
                    "status_reason", "game_date_utc", "venue_id", "venue", "park", "roof", "away", "home", "postponed",
                    "temp_f", "wind_mph", "wind_dir", "precip_mm"]


class FeedChanged(ValueError):
    pass


class Client(CachedClient):
    def __init__(self, cache: Path | None = None, get_json=None, pace: float = 0.0, max_calls: int | None = None,
                 **kw):
        super().__init__(Path(cache) if cache else paths("MLB").cache, get_json, pace, max_calls, **kw)


# ── validators (a wrong shape is an invalid response: not cached, counted as an error) ──
def valid_schedule(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("dates"), list)


def valid_boxscore(d) -> bool:
    return isinstance(d, dict) and all(isinstance(((d.get("teams") or {}).get(s) or {}).get("players"), dict)
                                       for s in ("away", "home"))


def valid_people(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("people"), list)


def valid_meteo(d) -> bool:
    h = (d or {}).get("hourly") if isinstance(d, dict) else None
    return isinstance(h, dict) and isinstance(h.get("time"), list) and "precipitation" in h


SAVANT_NEED = {"expected_statistics": {"player_id", "pa", "est_woba"}, "statcast": {"player_id", "brl_percent"}}


def valid_savant(board: str):
    def ok(d) -> bool:
        if not isinstance(d, dict) or not isinstance(d.get("csv"), str):
            return False
        head = next(csv.reader(io.StringIO(d["csv"])), [])
        cols = {c.strip().strip('"').lower() for c in head}
        if not any(c.endswith("player_id") for c in cols):
            return False
        need = {c for c in SAVANT_NEED.get(board, set()) if c != "player_id"}
        return need <= cols
    return ok


# ── fetchers (cached; a re-run skips cached files) ───────────────────────────
def month_ranges(season: int, end_day: date | None = None) -> list[tuple[str, str]]:
    """Monthly windows covering a regular season (Mar 1 -> Oct 5; Tokyo/Seoul openers fall in March)."""
    out = []
    for m in range(3, 10):
        a = date(season, m, 1)
        b = (date(season, m + 1, 1) - timedelta(days=1)) if m < 9 else date(season, 10, 5)
        out.append((a.isoformat(), b.isoformat()))
    return out


def schedule(client: Client, start: str, end: str, game_type: str = "R") -> dict | None:
    key = f"{start}_{end}_{game_type}"
    return client.fetch("schedule", key, SCHEDULE_URL.format(start=start, end=end, gt=game_type), valid_schedule)


def boxscore(client: Client, pk: int) -> dict | None:
    return client.fetch("boxscore", int(pk), BOXSCORE_URL.format(pk=int(pk)), valid_boxscore)


def people(client: Client, ids: list[int], key: str) -> dict | None:
    url = PEOPLE_URL.format(ids=",".join(str(int(i)) for i in ids))
    return client.fetch("people", key, url, valid_people)


def savant(client: Client, board: str, who: str, year: int) -> dict | None:
    return client.fetch("savant", f"{board}_{who}_{year}", SAVANT_URL.format(board=board, who=who, year=year),
                        valid_savant(board))


def meteo_archive(client: Client, park_key: str, lat: float, lon: float, start: str, end: str) -> dict | None:
    return client.fetch("meteo", f"{park_key}_{start}_{end}",
                        METEO_ARCHIVE_URL.format(lat=lat, lon=lon, start=start, end=end), valid_meteo)


# ── parsing: schedule ────────────────────────────────────────────────────────
def parse_dt(raw) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def schedule_games(doc: dict | None) -> list[dict]:
    """Flatten a schedule document. A gamePk can appear on two dates (suspended and
    resumed, or postponed and made up); the caller dedupes with `final_games`."""
    out = []
    for d in (doc or {}).get("dates") or []:
        for g in d.get("games") or []:
            st = g.get("status") or {}
            tm = g.get("teams") or {}
            away = T.from_statsapi_id(((tm.get("away") or {}).get("team") or {}).get("id"))
            home = T.from_statsapi_id(((tm.get("home") or {}).get("team") or {}).get("id"))
            v = g.get("venue") or {}
            out.append({
                "game_pk": int(g["gamePk"]), "game_type": g.get("gameType", ""), "season": int(g.get("season") or 0),
                "date": g.get("officialDate") or d.get("date"), "schedule_date": d.get("date"),
                "game_date_utc": parse_dt(g.get("gameDate")), "status_code": st.get("codedGameState", ""),
                "status": st.get("detailedState", ""), "status_reason": st.get("reason", ""),
                "away": away, "home": home,
                "away_score": (tm.get("away") or {}).get("score"), "home_score": (tm.get("home") or {}).get("score"),
                "venue_id": v.get("id"), "venue": v.get("name", ""),
                "double_header": g.get("doubleHeader", "N"), "game_number": int(g.get("gameNumber") or 1),
                "rescheduled_from": g.get("rescheduledFrom"), "resumed_from": g.get("resumedFrom"),
            })
    return out


def final_games(games: list[dict], game_type: str = "R") -> list[dict]:
    """One row per gamePk that was played to a result (the occurrence with a played status wins)."""
    best: dict[int, dict] = {}
    for g in games:
        if g["game_type"] != game_type or g["status_code"] not in PLAYED:
            continue
        cur = best.get(g["game_pk"])
        if cur is None or (g["date"] or "") > (cur["date"] or ""):
            best[g["game_pk"]] = g
    return sorted(best.values(), key=lambda g: (g["date"] or "", g["game_pk"]))


def postponement_rows(games: list[dict], game_type: str = "R") -> list[dict]:
    """Every scheduled occurrence with its outcome (p_ppd training labels; W4.14.3):
    postponed = 1 for a D/C status at that occurrence."""
    out = []
    for g in games:
        if g["game_type"] != game_type:
            continue
        out.append({**g, "postponed": int(g["status_code"] in POSTPONED + CANCELLED)})
    return out


# ── parsing: parks and weather text ──────────────────────────────────────────
_PARKS = None


def parks() -> dict:
    global _PARKS
    if _PARKS is None:
        _PARKS = json.loads((Path(__file__).parent / "parks.json").read_text())
    return _PARKS


def park_for(venue: str, home: str | None, season: int | None = None) -> str | None:
    """parks.json key for a StatsAPI venue name (aliases for renames); None for neutral sites."""
    doc = parks()
    v = (venue or "").strip().lower()
    for key, p in doc.get("temporary", {}).items():
        if v == p["venue"].lower() or v in (a.lower() for a in p.get("aliases", [])):
            return key
    for key, p in doc["parks"].items():
        if v == p["venue"].lower() or v in (a.lower() for a in p.get("aliases", [])):
            return key
    return None


def park_info(key: str | None) -> dict | None:
    if not key:
        return None
    doc = parks()
    return doc["parks"].get(key) or doc.get("temporary", {}).get(key)


_TEMP = re.compile(r"(-?\d+)\s*degrees", re.I)


def weather_text(info: list[dict]) -> dict:
    """The boxscore `info` block: Weather ("68 degrees, Partly Cloudy."), Wind ("8 mph, L To R."),
    First pitch, Venue. roof_text = the realised roof state ("Roof Closed", "Dome") when stated."""
    kv = {str(x.get("label", "")).strip(): str(x.get("value", "")).strip() for x in info or [] if isinstance(x, dict)}
    w = kv.get("Weather", "")
    m = _TEMP.search(w)
    low = w.lower()
    roof = "dome" if "dome" in low else "closed" if "roof closed" in low else "open" if w else ""
    return {"weather": w, "temp_f_text": int(m.group(1)) if m else None, "wind_text": kv.get("Wind", ""),
            "roof_text": roof, "first_pitch_text": kv.get("First pitch", ""), "venue_text": kv.get("Venue", "")}


# ── parsing: boxscore -> player-game rows ────────────────────────────────────
def _int(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def boxscore_rows(doc: dict, game: dict) -> list[dict]:
    """Player-game rows (one per role: role H = batting line, role P = pitching line).
    Derived: 1B = H - 2B - 3B - HR; no-hitter = an individual CG with 0 hits allowed;
    starter = battingOrder sub index 0 (hitters) / first pitcher listed (pitchers)."""
    if not valid_boxscore(doc):
        raise FeedChanged(f"boxscore {game.get('game_pk')}: no teams.*.players")
    wx = weather_text(doc.get("info") or [])
    runs = {s: _int((((doc["teams"][s].get("teamStats") or {}).get("batting") or {}).get("runs"))) for s in ("away", "home")}
    rows = []
    for side, opp_side in (("away", "home"), ("home", "away")):
        t = doc["teams"][side]
        team = T.from_statsapi_id((t.get("team") or {}).get("id"))
        opp = T.from_statsapi_id((doc["teams"][opp_side].get("team") or {}).get("id"))
        pitchers = [int(x) for x in t.get("pitchers") or []]
        innings = None
        for key, pl in (t.get("players") or {}).items():
            pid = _int((pl.get("person") or {}).get("id"))
            name = (pl.get("person") or {}).get("fullName", "")
            st = pl.get("stats") or {}
            bo = str(pl.get("battingOrder") or "")
            order, sub = (int(bo) // 100, int(bo) % 100) if bo.isdigit() else (0, 0)
            base = {"season": game.get("season"), "date": game.get("date"), "game_pk": game.get("game_pk"),
                    "game_number": game.get("game_number", 1), "double_header": game.get("double_header", "N"),
                    "game_type": game.get("game_type", "R"), "status_code": game.get("status_code", ""),
                    "venue_id": game.get("venue_id"), "venue": game.get("venue", ""),
                    "park": park_for(game.get("venue", ""), game.get("home"), game.get("season")),
                    "team": team, "opp": opp, "home": side == "home", "player_id": pid, "name": name,
                    "position": (pl.get("position") or {}).get("abbreviation", ""),
                    "team_runs": runs[side], "opp_runs": runs[opp_side], **{k: wx[k] for k in
                    ("weather", "temp_f_text", "wind_text", "roof_text", "first_pitch_text")}}
            bat = st.get("batting") or {}
            if order or _int(bat.get("plateAppearances")):
                r = {**base, "role": "H", "order": order, "sub": sub, "starter": int(order > 0 and sub == 0)}
                for f, k in BAT_FIELDS.items():
                    r[k] = _int(bat.get(f))
                r["1b"] = r["h"] - r["2b"] - r["3b"] - r["hr"]
                rows.append(r)
            pit = st.get("pitching") or {}
            if pid in pitchers and pit:
                r = {**base, "role": "P", "order": 0, "sub": 0, "starter": int(bool(pitchers) and pitchers[0] == pid),
                     "pitch_seq": pitchers.index(pid) + 1}
                for f, k in PIT_FIELDS.items():
                    r[k] = _int(pit.get(f))
                r["nh"] = int(r["cg"] > 0 and r["h_allowed"] == 0)
                rows.append(r)
                innings = max(innings or 0, 0)
    tot_outs = {}
    for r in rows:
        if r["role"] == "P":
            tot_outs[r["team"]] = tot_outs.get(r["team"], 0) + r["outs"]
    for r in rows:
        r["innings"] = round(tot_outs.get(r["opp"], 0) / 3.0, 2)          # innings this team batted
    return rows


def dk_points(rows: pd.DataFrame, hitter_table: dict, pitcher_table: dict) -> pd.Series:
    """DK points per row by role (two-way players: each role scores only its own line)."""
    from .. import scoring
    out = pd.Series(0.0, index=rows.index)
    h = rows["role"] == "H"
    if h.any():
        out[h] = scoring.score(rows[h], hitter_table)
    p = rows["role"] == "P"
    if p.any():
        out[p] = scoring.score(rows[p], pitcher_table)
    return out.round(2)


# ── parsing: people, Savant, Open-Meteo ──────────────────────────────────────
def handedness(doc: dict | None) -> dict[int, dict]:
    out = {}
    for p in (doc or {}).get("people") or []:
        out[int(p["id"])] = {"bats": (p.get("batSide") or {}).get("code", ""),
                             "throws": (p.get("pitchHand") or {}).get("code", ""),
                             "primary": (p.get("primaryPosition") or {}).get("abbreviation", ""),
                             "name": p.get("fullName", "")}
    return out


def savant_frame(doc: dict | None) -> pd.DataFrame:
    if not doc or not isinstance(doc.get("csv"), str):
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO(doc["csv"]))
    df.columns = [c.strip().strip('"').lower() for c in df.columns]
    pid = next((c for c in df.columns if c.endswith("player_id")), None)
    if pid and pid != "player_id":
        df = df.rename(columns={pid: "player_id"})
    return df


def meteo_frame(doc: dict | None) -> pd.DataFrame:
    if not valid_meteo(doc):
        return pd.DataFrame(columns=["time", "temp_f", "wind_mph", "wind_dir", "precip_mm"])
    h = doc["hourly"]
    df = pd.DataFrame({"time": pd.to_datetime(h["time"], utc=True), "temp_f": h.get("temperature_2m"),
                       "wind_mph": h.get("wind_speed_10m"), "wind_dir": h.get("wind_direction_10m"),
                       "precip_mm": h.get("precipitation")})
    return df


def weather_at(frame: pd.DataFrame, first_pitch_utc: datetime | None) -> dict:
    """Features at first pitch: temperature and wind at the nearest hour; precipitation
    summed over [first pitch - 1 h, first pitch + 3 h] (mm; the p_ppd feature, W4b.1 #5)."""
    if frame is None or frame.empty or first_pitch_utc is None:
        return {"temp_f": None, "wind_mph": None, "wind_dir": None, "precip_mm": None}
    t = pd.Timestamp(first_pitch_utc).tz_convert("UTC") if pd.Timestamp(first_pitch_utc).tzinfo else \
        pd.Timestamp(first_pitch_utc).tz_localize("UTC")
    i = (frame["time"] - t).abs().idxmin()
    win = frame[(frame["time"] >= t - pd.Timedelta(hours=1)) & (frame["time"] <= t + pd.Timedelta(hours=3))]
    return {"temp_f": float(frame.at[i, "temp_f"]) if pd.notna(frame.at[i, "temp_f"]) else None,
            "wind_mph": float(frame.at[i, "wind_mph"]) if pd.notna(frame.at[i, "wind_mph"]) else None,
            "wind_dir": float(frame.at[i, "wind_dir"]) if pd.notna(frame.at[i, "wind_dir"]) else None,
            "precip_mm": float(win["precip_mm"].fillna(0).sum()) if len(win) else None}


# ── history build (offline, from the cache) ──────────────────────────────────
def season_games(client: Client, season: int) -> list[dict]:
    games = []
    for a, b in month_ranges(season):
        games += schedule_games(client.cached("schedule", f"{a}_{b}_R"))
    return games


def _meteo_frames(client: Client, season: int) -> dict[str, pd.DataFrame]:
    """Cached Open-Meteo archive frames for a season, by park key (meteo/<park>_<start>_<end>.json)."""
    out = {}
    d = client.cache / "meteo"
    for f in sorted(d.glob(f"*_{season}-*.json")) if d.exists() else []:
        park = f.name.split(f"_{season}-")[0]
        try:
            out[park] = meteo_frame(json.loads(f.read_text()))
        except ValueError:
            continue
    return out


def schedule_rows(client: Client, seasons: list[int]) -> pd.DataFrame:
    """Every regular-season occurrence (postponed ones included) with the realised
    precipitation feature: the p_ppd training table (W4.14.3, W4b.1 #5)."""
    out = []
    for s in seasons:
        wx = _meteo_frames(client, s)
        for g in postponement_rows(season_games(client, s)):
            park = park_for(g["venue"], g["home"], s)
            info = park_info(park) or {}
            out.append({**g, "park": park, "roof": info.get("roof", ""),
                        **weather_at(wx.get(park), g["game_date_utc"])})
    return pd.DataFrame(out).reindex(columns=SCHEDULE_COLUMNS)


def game_history(doc: dict, g: dict, wx_frame: pd.DataFrame | None = None) -> tuple[list[dict], dict]:
    """(player-game rows, game row) of one final game; the same fields as build_history."""
    r = boxscore_rows(doc, g)
    park = park_for(g["venue"], g["home"], g.get("season"))
    game = {**{k: g.get(k) for k in GAME_COLUMNS if k in g}, "park": park,
            "away_runs": next((x["team_runs"] for x in r if x["team"] == g["away"]), None),
            "home_runs": next((x["team_runs"] for x in r if x["team"] == g["home"]), None),
            "innings": max((x["innings"] for x in r), default=None), **weather_text(doc.get("info") or []),
            **(weather_at(wx_frame, g["game_date_utc"]) if wx_frame is not None else {})}
    return r, game


def build_history(client: Client, seasons: list[int], hitter_table: dict, pitcher_table: dict):
    """(player-game rows, game rows, missing gamePks) from cached schedules + boxscores."""
    rows, games, missing = [], [], []
    for s in seasons:
        wxf = _meteo_frames(client, s)
        for g in final_games(season_games(client, s)):
            doc = client.cached("boxscore", g["game_pk"])
            if doc is None:
                missing.append(g["game_pk"])
                continue
            r = boxscore_rows(doc, g)
            rows += r
            wx = weather_text(doc.get("info") or [])
            games.append({**{k: g.get(k) for k in GAME_COLUMNS if k in g}, "park": park_for(g["venue"], g["home"], s),
                          "away_runs": next((x["team_runs"] for x in r if x["team"] == g["away"]), None),
                          "home_runs": next((x["team_runs"] for x in r if x["team"] == g["home"]), None),
                          "innings": max((x["innings"] for x in r), default=None), **wx,
                          **weather_at(wxf.get(park_for(g["venue"], g["home"], s)), g["game_date_utc"])})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["dk_fp"] = dk_points(df, hitter_table, pitcher_table)
        df = df.reindex(columns=HISTORY_COLUMNS)
    gdf = pd.DataFrame(games).reindex(columns=GAME_COLUMNS)
    return df, gdf, missing


def save_history(df: pd.DataFrame, games: pd.DataFrame, root: Path, schedule: pd.DataFrame | None = None) -> list[Path]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = []
    frames = [("player_games.csv.gz", df), ("games.csv.gz", games)] + ([("schedule.csv.gz", schedule)]
                                                                       if schedule is not None else [])
    for name, frame in frames:
        p = root / name
        frame.to_csv(p, index=False, compression={"method": "gzip", "mtime": 0})
        out.append(p)
    return out


def load_history(root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root) if root else paths("MLB").history
    pg, gm = root / "player_games.csv.gz", root / "games.csv.gz"
    return (pd.read_csv(pg) if pg.exists() else pd.DataFrame(columns=HISTORY_COLUMNS),
            pd.read_csv(gm) if gm.exists() else pd.DataFrame(columns=GAME_COLUMNS))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MLB data: history build from the cached StatsAPI feeds")
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("build")
    x.add_argument("--cache", required=True)
    x.add_argument("--seasons", type=int, nargs="+", required=True)
    x.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    from .. import scoring
    df, gm, missing = build_history(Client(Path(a.cache), max_calls=0), a.seasons,
                                    scoring.table_for("MLB", "OF"), scoring.table_for("MLB", "P"))
    sch = schedule_rows(Client(Path(a.cache), max_calls=0), a.seasons)
    save_history(df, gm, Path(a.out), sch)
    print(json.dumps({"rows": int(len(df)), "games": int(len(gm)), "missing": len(missing), "missing_pks": missing[:20],
                      "schedule_rows": int(len(sch)), "postponed": int(sch["postponed"].sum()) if len(sch) else 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
