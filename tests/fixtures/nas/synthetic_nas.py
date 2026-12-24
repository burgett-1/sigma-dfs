"""Synthetic NASCAR Cup league for offline tests: 40 fake drivers ("Driver Aa"),
13 fake teams, 30 past races (2026) in the pipeline.sports.nas.data history format,
an upcoming race (race list + NASCAR-shaped weekend feed: entry list, practice and
qualifying sessions, optionally the official grid), a DK lobby row (gt/ct 173) and
DK salary CSVs in the real format (Roster Position D, `Game Info` = race name,
TeamAbbrev "Nasca"). A non-Cup CSV (drivers not in the entry list) exercises the
"Not modelled (series)" fail-closed path. Deterministic; fake names and ids only."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
N = 40
NOW = datetime(2027, 3, 5, 15, 0, tzinfo=timezone.utc)          # Thursday before the race
RACE_START = datetime(2027, 3, 8, 15, 30, tzinfo=ET)             # Sunday 15:30 ET
DG, SERIES_DG = 980001, 980002
RACE_ID = 99901
RACE_NAME = "Synthetic 400"
TRACK_ID = 41                    # Kansas (intermediate) in nas/tracks.json
LAPS = 267
TRACKS = [41, 22, 105, 99, 42, 14]


def name(i: int) -> str:
    """Letters only (name normalisation drops digits): Driver Aa, Driver Ab, ..."""
    return f"Driver {chr(65 + i // 26)}{chr(97 + i % 26)}"


def did(i: int) -> int:
    return 7_000 + i


def team(i: int) -> int:
    return 800 + i // 3


def skill(i: int) -> float:
    return float(1.6 - 3.2 * i / N + np.random.default_rng(300 + i).normal(0, 0.25))


def history(seed: int = 4, races: int = 30):
    """(rows, race_table) DataFrames in the nas.data format."""
    import pandas as pd
    from pipeline.sports import scoring
    from pipeline.sports.nas import data as D
    rng = np.random.default_rng(seed)
    t = scoring.table_for("NAS")
    rows, rtab = [], []
    day = date(2026, 2, 15)
    for k in range(races):
        rid, tid = 99000 + k, TRACKS[k % len(TRACKS)]
        laps = [267, 400, 200, 110, 267, 500][k % len(TRACKS)]
        sk = np.array([skill(i) for i in range(N)])
        q = sk + rng.gumbel(size=N) * 0.8
        start = np.argsort(np.argsort(-q)) + 1
        perf = sk + 0.3 * -np.log(start) + rng.gumbel(size=N)
        dnf = rng.random(N) < 0.1
        dnf_lap = np.where(dnf, rng.integers(1, laps, size=N), laps)
        key = np.where(dnf, dnf_lap - 1e6, perf)
        finish = np.argsort(np.argsort(-key)) + 1
        caut = int(rng.integers(3, 10))
        green = laps - caut * 5
        led = rng.multinomial(laps, np.exp(1.5 * perf) / np.exp(1.5 * perf).sum())
        fast = rng.multinomial(green, np.exp(0.6 * perf) / np.exp(0.6 * perf).sum())
        led = np.where(dnf, 0, led)
        led[np.argmax(np.where(dnf, -1e9, perf))] += laps - led.sum()
        fast = np.where(dnf, 0, fast)
        fast[np.argmax(np.where(dnf, -1e9, perf))] += green - fast.sum()
        prac = 170 + sk + rng.normal(0, 0.5, N)
        for i in range(N):
            r = {"season": 2026, "race_id": rid, "date": day.isoformat(), "race_name": f"Synthetic Race {k}",
                 "track_id": tid, "track_name": f"Track {tid}", "driver_id": did(i), "name": name(i), "car": str(i + 1),
                 "team_id": team(i), "team_name": f"Team {team(i)}", "owner_id": team(i), "make": "Make",
                 "start": int(start[i]), "finish": int(finish[i]), "status": "Accident" if dnf[i] else "Running",
                 "laps_completed": int(dnf_lap[i]), "laps_led": int(led[i]), "fastest_laps": int(fast[i]),
                 "fast_laps_loop": int(fast[i]), "fast_laps_green": int(fast[i]), "finish_track": int(finish[i]), "practice_rank": np.nan, "practice_speed": float(prac[i]),
                 "qual_rank": int(start[i]), "qual_speed": float(180 - start[i] * 0.1), "avg_ps": float(finish[i]),
                 "rating": 100.0, "dq": 0, "dnf": int(dnf[i]), "n_cars": N}
            r["dk_fp"] = D.dk_points(r, t)
            rows.append(r)
        rtab.append({"season": 2026, "race_id": rid, "date": day.isoformat(), "race_name": f"Synthetic Race {k}",
                     "track_id": tid, "track_name": f"Track {tid}", "scheduled_laps": laps, "laps_run": laps,
                     "cautions": caut, "caution_laps": caut * 5, "green_laps": green, "lead_changes": 10, "n_cars": N,
                     "leaders": 6})
        day += timedelta(days=7)
    return pd.DataFrame(rows), pd.DataFrame(rtab)


def seed_history(root=None):
    from pipeline.sports.nas import data as D
    df, rt = history()
    D.save_history(df[D.HISTORY_COLUMNS], rt[D.RACE_COLUMNS], root)


def salary(i: int) -> int:
    return int(round((8000 + 1400 * skill(i)) / 100.0) * 100)


def salary_csv(statuses: dict | None = None, series: bool = False) -> str:
    head = "Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame"
    lines, nid = [head], 93_000_000 if not series else 94_000_000
    for i in range(N if not series else 36):
        nid += 1
        nm = name(i) if not series else f"Feeder Driver {chr(65 + i // 26)}{chr(97 + i % 26)}"
        lines.append(f"D,{nm} ({nid}),{nm},{nid},D,{salary(i)},{RACE_NAME},Nasca,{30 + 8 * skill(i):.2f}")
    return "\n".join(lines) + "\n"


def race_list() -> list[dict]:
    return [{"race_id": RACE_ID, "series_id": 1, "race_season": 2027, "race_name": RACE_NAME, "race_type_id": 1,
             "track_id": TRACK_ID, "track_name": "Kansas Speedway",
             "race_date": RACE_START.replace(tzinfo=None).isoformat(), "scheduled_laps": LAPS,
             "scheduled_distance": 400}]


def weekend(grid: bool = False, withdrawn: tuple = (), final: bool = False) -> dict:
    """Weekend feed: practice + qualifying sessions; with grid, the official
    starting lineup in weekend_race.results (finishing data empty until final)."""
    q = sorted(range(N), key=lambda i: -skill(i))
    runs = [{"run_type": 1, "run_name": "Practice", "run_date": "2027-03-07T11:00:00",
             "results": [{"driver_id": did(i), "driver_name": name(i), "car_number": str(i + 1),
                          "best_lap_speed": 170 + skill(i)} for i in range(N)]},
            {"run_type": 2, "run_name": "Qualifying", "run_date": "2027-03-07T13:00:00",
             "results": [{"driver_id": did(i), "driver_name": name(i), "car_number": str(i + 1),
                          "best_lap_speed": 180 - k * 0.1} for k, i in enumerate(q)]}]
    res = []
    if grid:
        for k, i in enumerate(q):
            if name(i) in withdrawn:
                continue
            res.append({"driver_id": did(i), "driver_fullname": name(i), "car_number": str(i + 1), "team_id": team(i),
                        "team_name": f"Team {team(i)}", "starting_position": k + 1,
                        "finishing_position": (k + 1) if final else 0, "laps_completed": LAPS if final else 0,
                        "laps_led": 0, "finishing_status": "Running" if final else ""})
    return {"weekend_race": [{"race_id": RACE_ID, "race_name": RACE_NAME, "track_id": TRACK_ID,
                              "race_date": RACE_START.replace(tzinfo=None).isoformat(), "scheduled_laps": LAPS,
                              "results": res}],
            "weekend_runs": runs}


def lobby(series: bool = False) -> dict:
    t = RACE_START.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    g = [{"DraftGroupId": DG, "ContestTypeId": 173, "GameTypeId": 173, "DraftGroupTag": "Featured", "StartDate": t,
          "GameCount": 1, "ContestStartTimeSuffix": " (Cup)"}]
    if series:
        g.append({"DraftGroupId": SERIES_DG, "ContestTypeId": 173, "GameTypeId": 173, "DraftGroupTag": "",
                  "StartDate": t, "GameCount": 1, "ContestStartTimeSuffix": " (Xfinity)"})
    return {"DraftGroups": g}


class Feed:
    """Fake network: lobby, race list, weekend feed, forecast and DK CSVs (state mutable for lifecycle tests)."""

    def __init__(self, grid: bool = False, series: bool = False):
        self.grid, self.series, self.withdrawn, self.final = grid, series, (), False
        self.urls: list[str] = []

    def get_json(self, url: str):
        self.urls.append(url)
        if "lobby" in url:
            return lobby(self.series)
        if "race_list_basic" in url:
            return race_list()
        if "weekend-feed" in url:
            return weekend(self.grid, self.withdrawn, self.final)
        if "open-meteo" in url:
            return {"hourly": {"time": [], "precipitation": []}}
        raise ValueError(f"unexpected url {url}")

    def get_text(self, url: str) -> str:
        self.urls.append(url)
        return salary_csv(series=f"draftGroupId={SERIES_DG}" in url)


_FEED = Feed()
fake_get_json = _FEED.get_json
fake_dk_text = _FEED.get_text


# ── Daytona week (Critic C1): two Duels and the 500, one DK group per race ────
# Fake ids and names; the same 40 synthetic drivers. Duel 1 = even drivers,
# Duel 2 = odd drivers (20 each, 60 laps), the 500 = all 40 (200 laps).
DUEL1, DUEL2, D500 = 99911, 99912, 99913
DG_DUEL1, DG_DUEL2, DG_500 = 981001, 981002, 981003
DAYTONA = 105
DUEL1_START = datetime(2027, 2, 18, 19, 0, tzinfo=ET)
DUEL2_START = datetime(2027, 2, 18, 20, 45, tzinfo=ET)
D500_START = datetime(2027, 2, 21, 14, 30, tzinfo=ET)
DAYTONA_INFO = {DG_DUEL1: "Duel 1 at Daytona", DG_DUEL2: "Duel 2 at Daytona", DG_500: "DAYTONA 500"}


def daytona_members(race_id: int) -> list[int]:
    return [i for i in range(N) if race_id == D500 or (i % 2 == 0) == (race_id == DUEL1)]


def daytona_race_list(placeholder: bool = False) -> list[dict]:
    """Race list rows (race_type_id 2 = exhibition). With placeholder, every time
    is 00:00 (the 2027 list's unscheduled form)."""
    def t(d):
        return (d.replace(hour=0, minute=0) if placeholder else d).replace(tzinfo=None).isoformat()
    return [{"race_id": rid, "series_id": 1, "race_season": 2027, "race_name": nm, "race_type_id": ty,
             "track_id": DAYTONA, "track_name": "Daytona International Speedway", "race_date": t(st),
             "scheduled_laps": laps, "scheduled_distance": laps * 2.5}
            for rid, nm, ty, st, laps in ((DUEL1, " Duel 1 at DAYTONA", 2, DUEL1_START, 60),
                                          (DUEL2, "Duel 2 at DAYTONA", 2, DUEL2_START, 60),
                                          (D500, "DAYTONA 500", 1, D500_START, 200))]


def daytona_weekend(race_id: int, lineup: bool = False, placeholder: bool = False) -> dict:
    """Entry list in weekend_race.results (starting_position 0 until the lineup posts)."""
    mem = daytona_members(race_id)
    order = sorted(mem, key=lambda i: -skill(i))
    st = {DUEL1: DUEL1_START, DUEL2: DUEL2_START, D500: D500_START}[race_id]
    res = [{"driver_id": did(i), "driver_fullname": name(i), "car_number": str(i + 1), "team_id": team(i),
            "team_name": f"Team {team(i)}", "starting_position": (order.index(i) + 1) if lineup else 0,
            "finishing_position": 0, "laps_completed": 0, "laps_led": 0, "finishing_status": ""} for i in mem]
    t = (st.replace(hour=0, minute=0) if placeholder else st).replace(tzinfo=None).isoformat()
    return {"weekend_race": [{"race_id": race_id, "track_id": DAYTONA, "race_date": t, "results": res}],
            "weekend_runs": []}


def daytona_csv(dg: int) -> str:
    rid = {DG_DUEL1: DUEL1, DG_DUEL2: DUEL2, DG_500: D500}[dg]
    head = "Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame"
    lines = [head]
    for i in daytona_members(rid):
        nid = 95_000_000 + dg % 1000 * 100 + i
        lines.append(f"D,{name(i)} ({nid}),{name(i)},{nid},D,{salary(i)},{DAYTONA_INFO[dg]},Nasca,{30 + 8 * skill(i):.2f}")
    return "\n".join(lines) + "\n"


class DaytonaFeed:
    """Fake network for Daytona week: the lobby lists `groups` (draft group ->
    start), the race list, the three weekend feeds (lineups posted per race id
    in `lineups`) and the DK CSVs."""

    def __init__(self, groups: dict, placeholder: bool = False, race_list_rows: list | None = None):
        self.groups, self.placeholder, self.lineups = dict(groups), placeholder, set()
        self.rows = race_list_rows
        self.urls: list[str] = []

    def get_json(self, url: str):
        self.urls.append(url)
        if "lobby" in url:
            return {"DraftGroups": [{"DraftGroupId": dg, "ContestTypeId": 173, "GameTypeId": 173,
                                     "DraftGroupTag": "Featured" if dg == DG_500 else "",
                                     "StartDate": st.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                                     "GameCount": 1, "ContestStartTimeSuffix": " (Cup)"} for dg, st in self.groups.items()]}
        if "race_list_basic" in url:
            return self.rows if self.rows is not None else daytona_race_list(self.placeholder)
        if "weekend-feed" in url:
            rid = int(url.rstrip("/").split("/")[-2])
            return daytona_weekend(rid, rid in self.lineups, self.placeholder)
        if "open-meteo" in url:
            return {"hourly": {"time": [], "precipitation": []}}
        raise ValueError(f"unexpected url {url}")

    def get_text(self, url: str) -> str:
        self.urls.append(url)
        dg = int(url.split("draftGroupId=")[1].split("&")[0])
        return daytona_csv(dg)
