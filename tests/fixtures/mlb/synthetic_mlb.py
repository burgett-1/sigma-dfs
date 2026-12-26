"""Deterministic synthetic MLB league for the runner, model, sim and replay tests (W4b).

Fake names ("Nyy OF I") and fake DK ids only. Builds:
- `roster(team)`: 14 DK players per team (3 P: two SPs and an RP; 11 hitters);
- `salary_csv(games)`: a DK classic CSV in the owner's 9-column layout (or with Status);
- `history(days)`: player-game rows in the mlb/history format (data.HISTORY_COLUMNS) with
  full batting / pitching lines and dk_fp from the registry tables;
- `schedule_doc(games)`: a StatsAPI schedule (hydrate probablePitcher, lineups) document;
- `people_doc()`, `forecast_doc()`, `lobby_doc(groups)`.
"""
from __future__ import annotations

import csv
import io
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

ET_OFFSET = timedelta(hours=-4)          # July (EDT)
TEAMS = ["NYY", "BOS", "LAD", "SF", "ARI", "CWS", "HOU", "SEA", "CHC", "STL", "ATL", "MIA",
         "PHI", "NYM", "TEX", "MIN", "CLE", "DET", "KC", "TB", "TOR", "BAL", "SD", "COL",
         "MIL", "CIN", "PIT", "WSH", "LAA", "ATH"]
POS11 = ["C", "1B", "2B", "3B", "SS", "OF", "OF", "OF", "1B/OF", "2B/SS", "C/1B"]
NOW = datetime(2027, 7, 7, 16, 0, tzinfo=timezone.utc)          # 12:00 ET, before every game


def _cap(t):
    return t[0] + t[1:].lower()


def roster(team: str) -> list[dict]:
    i = TEAMS.index(team)
    out = []
    for j, (pos, kind) in enumerate([("SP", "P"), ("SP", "P"), ("RP", "P")] + [(p, p) for p in POS11]):
        letter = chr(ord("A") + j)
        nm = f"{_cap(team)} {pos.replace('/', '')} {letter}"
        out.append({"name": nm, "team": team, "pos": pos.split("/")[0] if kind == "P" else pos,
                    "roster": "P" if kind == "P" else pos, "dk_id": 71000000 + i * 100 + j + 1,
                    "player_id": 600000 + i * 100 + j + 1, "sp": pos == "SP", "rp": pos == "RP",
                    "hitter": kind != "P", "bats": "LRS"[(i + j) % 3], "throws": "RL"[(i + j) % 2]})
    return out


def salary(p: dict) -> int:
    rng = np.random.default_rng(p["dk_id"])
    if p["sp"]:
        return int(rng.integers(60, 112)) * 100
    if p["rp"]:
        return int(rng.integers(40, 60)) * 100
    return int(rng.integers(20, 62)) * 100


def salary_csv(games: list[tuple[str, str, datetime]], status: dict | None = None, extra_roster: dict | None = None) -> str:
    """games: (away, home, start_utc). status: {name: "O"} adds DK's Status column."""
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    head = ["Position", "Name + ID", "Name", "ID", "Roster Position", "Salary", "Game Info", "TeamAbbrev",
            "AvgPointsPerGame"] + (["Status"] if status is not None else [])
    w.writerow(head)
    for away, home, start in games:
        et = (start + ET_OFFSET)
        info = f"{away}@{home} {et.strftime('%m/%d/%Y %I:%M%p')} ET"
        for t in (away, home):
            for p in roster(t):
                rp = (extra_roster or {}).get(p["name"], p["roster"])
                row = [p["pos"], f"{p['name']} ({p['dk_id']})", p["name"], p["dk_id"], rp, salary(p), info, t,
                       f"{(salary(p) / 1000) * 1.6:.2f}"]
                if status is not None:
                    row.append(status.get(p["name"], ""))
                w.writerow(row)
    return f.getvalue()


def _team_id(t):
    from pipeline.sports.mlb import teams as T
    return T.TEAMS[t][0]


def _venue(home):
    from pipeline.sports.mlb import data as D
    return D.parks()["parks"][home]["venue"]


def schedule_doc(games: list[dict]) -> dict:
    """games: {pk, away, home, start_utc, game_type='R', code='S', game_number=1, probable: {team: dk name},
    lineups: {team: [names]}}"""
    dates: dict[str, list] = {}
    for g in games:
        day = (g["start_utc"] + ET_OFFSET).date().isoformat()
        teams = {}
        for side in ("away", "home"):
            t = g[side]
            d = {"team": {"id": _team_id(t), "name": t}}
            sp = (g.get("probable") or {}).get(t)
            if sp:
                p = next(x for x in roster(t) if x["name"] == sp)
                d["probablePitcher"] = {"id": p["player_id"], "fullName": p["name"]}
            teams[side] = d
        raw = {"gamePk": g["pk"], "gameType": g.get("game_type", "R"), "season": str(g["start_utc"].year),
               "gameDate": g["start_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"), "officialDate": day,
               "status": {"codedGameState": g.get("code", "S"), "detailedState": g.get("state", "Scheduled")},
               "teams": teams, "venue": {"id": 1, "name": g.get("venue") or _venue(g["home"])},
               "gameNumber": g.get("game_number", 1), "doubleHeader": g.get("double_header", "N")}
        lu = {}
        for side in ("away", "home"):
            names = (g.get("lineups") or {}).get(g[side])
            if names:
                ros = {x["name"]: x for x in roster(g[side])}
                lu[f"{side}Players"] = [{"id": ros[n]["player_id"], "fullName": n} for n in names]
        if lu:
            raw["lineups"] = lu
        dates.setdefault(day, []).append(raw)
    return {"dates": [{"date": d, "games": gs} for d, gs in sorted(dates.items())]}


def people_doc(teams=TEAMS) -> dict:
    return {"people": [{"id": p["player_id"], "fullName": p["name"], "batSide": {"code": p["bats"]},
                        "pitchHand": {"code": p["throws"]}, "primaryPosition": {"abbreviation": p["pos"]}}
                       for t in teams for p in roster(t)]}


def forecast_doc(start: datetime, precip: float = 0.0, temp: float = 75.0, wind: float = 6.0, wdir: float = 180.0) -> dict:
    t0 = start.replace(minute=0, second=0) - timedelta(hours=24)
    times = [(t0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(72)]
    return {"hourly": {"time": times, "temperature_2m": [temp] * 72, "wind_speed_10m": [wind] * 72,
                       "wind_direction_10m": [wdir] * 72, "precipitation": [precip] * 72}}


def lobby_doc(groups: list[dict], types: dict | None = None) -> dict:
    """groups: {dg, gt, start_utc, count, tag}."""
    types = types or {2: "Classic", 96: "Showdown Captain Mode", 135: "Tiers"}
    return {"DraftGroups": [{"DraftGroupId": g["dg"], "ContestTypeId": g.get("ct", g["gt"]), "GameTypeId": g["gt"],
                             "StartDate": g["start_utc"].strftime("%Y-%m-%dT%H:%M:%S.0000000Z"),
                             "DraftGroupTag": g.get("tag", ""), "GameCount": g.get("count", 2),
                             "ContestStartTimeSuffix": g.get("suffix", ""), "Sport": "MLB"} for g in groups],
            "GameTypes": [{"GameTypeId": k, "Name": v} for k, v in types.items()]}


# ── history ──────────────────────────────────────────────────────────────────
RATES = {"1b": 0.145, "2b": 0.045, "3b": 0.004, "hr": 0.033, "bb": 0.085, "hbp": 0.011, "so": 0.225}


_HIST: dict = {}


def history(days: int = 40, end: date = date(2027, 7, 6), teams=tuple(TEAMS[:8]), seed: int = 3) -> pd.DataFrame:
    """Player-game rows for `teams` playing each other daily up to `end` (inclusive). Cached (a copy)."""
    key = (days, end, tuple(teams), seed)
    if key not in _HIST:
        _HIST[key] = _history(days, end, list(teams), seed)
    return _HIST[key].copy()


def _history(days, end, teams, seed) -> pd.DataFrame:
    from pipeline.sports import scoring
    from pipeline.sports.mlb import data as D
    rng = np.random.default_rng(seed)
    rows = []
    pk = 900000
    for d in range(days):
        day = end - timedelta(days=days - 1 - d)
        order = list(teams)
        rng.shuffle(order) if d % 3 == 0 else None
        for a, h in zip(order[0::2], order[1::2]):
            pk += 1
            runs = {}
            lines = {}
            for t in (a, h):
                ros = roster(t)
                hitters = [p for p in ros if p["hitter"]]
                bench = rng.choice(len(hitters), size=2, replace=False)
                starters = [p for i, p in enumerate(hitters) if i not in bench][:9]
                r_tot = 0
                lines[t] = []
                for slot, p in enumerate(starters, start=1):
                    pa = int(rng.poisson(4.65 - 0.11 * slot))
                    pr = np.array([RATES[k] for k in ("1b", "2b", "3b", "hr", "bb", "hbp", "so")])
                    pr = pr * (0.85 + 0.3 * ((p["player_id"] % 7) / 6))
                    outc = rng.choice(8, size=pa, p=np.append(pr, 1 - pr.sum()))
                    st = {k: int((outc == i).sum()) for i, k in enumerate(("1b", "2b", "3b", "hr", "bb", "hbp", "so"))}
                    rr = int(st["hr"] + rng.binomial(st["1b"] + st["2b"] + st["3b"] + st["bb"], 0.3))
                    rbi = int(st["hr"] + rng.binomial(st["1b"] + st["2b"] + st["3b"], 0.35))
                    r_tot += rr
                    hh = st["1b"] + st["2b"] + st["3b"] + st["hr"]
                    lines[t].append({"player_id": p["player_id"], "name": p["name"], "role": "H",
                                     "position": p["pos"].split("/")[0], "order": slot, "sub": 0, "starter": 1,
                                     "pa": pa, "ab": pa - st["bb"] - st["hbp"], "h": hh, **st, "r": rr, "rbi": rbi,
                                     "ibb": 0, "sb": int(rng.binomial(1, 0.06)), "cs": 0})
                runs[t] = r_tot
            for t, o in ((a, h), (h, a)):
                ros = roster(t)
                sp = ros[d % 2]
                rp = ros[2]
                sp_outs = int(rng.integers(12, 22))
                bf = sp_outs + int(rng.integers(5, 10))
                opp_bat = [x for x in lines[o] if x["role"] == "H"]
                opp_h = sum(x["h"] for x in opp_bat)
                k = int(sum(x["so"] for x in opp_bat) * sp_outs / 27)
                er = int(round(runs[o] * sp_outs / 27))
                win = int(runs[t] > runs[o] and sp_outs >= 15 and rng.random() < 0.7)
                for p, outs, bfx, kk, ee, ww, st_ in ((sp, sp_outs, bf, k, er, win, 1), (rp, 27 - sp_outs, 30, 2, 0, 0, 0)):
                    lines[t].append({"player_id": p["player_id"], "name": p["name"], "role": "P", "position": "P",
                                     "order": 0, "sub": 0, "starter": st_, "outs": outs, "bf": bfx, "k": kk,
                                     "h_allowed": int(opp_h * outs / 27), "er": ee, "r_allowed": ee,
                                     "bb_allowed": int(rng.integers(0, 4)), "hbp_allowed": 0, "w": ww, "l": 0,
                                     "cg": 0, "sho": 0, "nh": 0, "gs": st_, "pitches": bfx * 4, "hr_allowed": 0,
                                     "pitch_seq": 1 if st_ else 2})
            for t, o in ((a, h), (h, a)):
                for x in lines[t]:
                    rows.append({"season": day.year, "date": day.isoformat(), "game_pk": pk, "game_number": 1,
                                 "double_header": "N", "game_type": "R", "status_code": "F", "venue_id": 1,
                                 "venue": _venue(h), "park": h, "team": t, "opp": o, "home": t == h,
                                 "team_runs": runs[t], "opp_runs": runs[o], "innings": 9.0, **x})
    df = pd.DataFrame(rows).reindex(columns=D.HISTORY_COLUMNS)
    num = [c for c in D.HISTORY_COLUMNS if c not in ("date", "double_header", "game_type", "status_code", "venue",
                                                       "park", "team", "opp", "name", "role", "position", "weather",
                                                       "wind_text", "roof_text", "first_pitch_text", "home")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df["dk_fp"] = D.dk_points(df.fillna({c: 0 for c in num}), scoring.table_for("MLB", "OF"),
                              scoring.table_for("MLB", "P"))
    return df


class FakeNet:
    """URL router: lobby, salary CSVs, the hydrated schedule and Open-Meteo forecasts. Counts calls."""

    def __init__(self, lobby=None, csvs=None, schedules=None, forecast=None):
        self.lobby, self.csvs, self.schedules = lobby or {"DraftGroups": []}, csvs or {}, schedules or {}
        self.forecast = forecast
        self.calls: list[str] = []

    def get_json(self, url):
        self.calls.append(url)
        if "draftkings" in url:
            return self.lobby
        if "statsapi" in url and "schedule" in url:
            day = url.split("date=")[1].split("&")[0]
            return self.schedules.get(day, {"dates": []})
        if "open-meteo" in url:
            if self.forecast is None:
                raise RuntimeError("no forecast")
            return self.forecast
        raise RuntimeError(f"unexpected url {url}")

    def get_text(self, url):
        self.calls.append(url)
        dg = int(url.split("draftGroupId=")[1].split("&")[0])
        return self.csvs[dg]


def history_ready(r):
    """W4b-6 (C4B-1): a test that injects its own history (r.hist) opens the publish gate, which
    otherwise needs the prior two seasons' Final games >= 95% in the runner's own history and
    cache. The gate itself is tested with the real coverage (test_mlb_history_gate.py)."""
    r.history_coverage = lambda now: {"seasons": [], "games": 1, "of": 1, "share": 1.0, "pct": 100, "ready": True}
    return r
