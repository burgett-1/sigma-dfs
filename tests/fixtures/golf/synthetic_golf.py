"""Synthetic PGA TOUR league for offline tests: 132 fake golfers ("Golfer Aa"),
two seasons of round scores built in the pipeline.sports.golf.data history
format, an upcoming 120-golfer event as an ESPN-shaped leaderboard (pre-event,
with R1 tee times and waves; `leaderboard(state="in")` gives a mid-round state),
and DK salary CSVs in the real format (`Game Info` = tournament name, TeamAbbrev
"Golf"). Deterministic."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
N = 132
FIELD = 120
NOW = datetime(2027, 1, 13, 15, 0, tzinfo=timezone.utc)
FIRST_TEE = datetime(2027, 1, 14, 7, 0, tzinfo=ET)
CLASSIC_DG, ROUND2_DG = 990001, 990002
EVENT_ID = "401899001"
EVENT = "Synthetic Open"
PAR = 70
PARS = [4, 4, 3, 4, 4, 4, 3, 4, 5, 4, 4, 3, 4, 4, 4, 3, 4, 5]


def name(i: int) -> str:
    """Letters only (name normalisation drops digits): Golfer Aa, Golfer Ab, ..."""
    return f"Golfer {chr(65 + i // 26)}{chr(97 + i % 26)}"


def gid(i: int) -> str:
    return str(9_100_000 + i)


def skill(i: int) -> float:
    return float(2.2 - 4.4 * i / N + np.random.default_rng(500 + i).normal(0, 0.3))


def history_rows(seed: int = 9, events: int = 40) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    day = date(2025, 1, 9)
    for e in range(events):
        field = sorted(rng.choice(N, 120, replace=False))
        par = 72 if e % 2 else 70
        diff = rng.normal(0, 1.0, size=4)
        wave = {g: ("AM" if (g + e) % 2 else "PM") for g in field}
        tot = {}
        strokes = {}
        for r in (1, 2):
            ws = rng.normal(0, 0.6, size=2)
            for g in field:
                s = par + 1.0 + diff[r - 1] + (ws[0] if (wave[g] == "AM") == (r == 1) else ws[1]) - skill(g) + rng.normal(0, 2.8)
                strokes[(g, r)] = round(s)
                tot[g] = tot.get(g, 0) + round(s)
        cut_line = sorted(tot.values())[64]
        made = [g for g in field if tot[g] <= cut_line]
        for r in (3, 4):
            for g in made:
                s = par + 1.0 + diff[r - 1] - skill(g) + rng.normal(0, 2.8)
                strokes[(g, r)] = round(s)
                tot[g] += round(s)
        order = sorted(made, key=lambda g: tot[g])
        pos = {}
        for g in made:
            pos[g] = 1 + sum(1 for h in made if tot[h] < tot[g])
        ties = {p: sum(1 for g in made if pos[g] == p) for p in set(pos.values())}
        ev = f"40189{e:04d}"
        for (g, r), s in strokes.items():
            rows.append({"season": day.year, "event_id": ev, "event": f"Synthetic Event {e}", "date": day.isoformat(),
                         "course": "Synthetic CC", "par": par, "round": r, "strokes": float(s), "to_par": float(s - par),
                         "tee_time": "", "wave": wave[g] if r <= 2 else "", "golfer_id": gid(g), "name": name(g),
                         "status": "STATUS_FINISH" if g in made else "STATUS_CUT", "made_cut": int(g in made), "wd": 0,
                         "finish_pos": pos.get(g, 0), "finish_ties": ties.get(pos.get(g, 0), 0), "n_field": len(field),
                         "cut_score": cut_line - 2 * par, "cut_count": len(made), "major": 0,
                         "rounds_played": 4 if g in made else 2})
        del order
        day += timedelta(days=14)
    return rows


def seed_history():
    import pandas as pd
    from pipeline.sports.golf import data as D
    D.save_history(pd.DataFrame(history_rows()))


def salary(i: int) -> int:
    return int(round((8300 + 1100 * skill(i)) / 100.0) * 100)


def salary_csv(kind: str = "classic", statuses: dict | None = None, extra_unknown: int = 0) -> str:
    head = "Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame,Status"
    lines, nid = [head], 91_000_000 if kind == "classic" else 92_000_000
    for i in range(FIELD + extra_unknown):
        nid += 1
        nm = name(i) if i < FIELD else f"Unknown Golfer {chr(65 + i % 26)}{chr(97 + i // 26 % 26)}"
        st = (statuses or {}).get(nm, "")
        lines.append(f"G,{nm} ({nid}),{nm},{nid},G,{salary(i)},{EVENT},Golf,{50 + 8 * skill(i):.1f},{st}")
    return "\n".join(lines) + "\n"


def leaderboard(state: str = "pre") -> dict:
    """ESPN leaderboard for the upcoming event. state "in": round 1 in progress,
    golfer 0 through 9 holes at -3, golfer 1 finished R1 with 66."""
    comps = []
    for i in range(FIELD):
        tee = FIRST_TEE + timedelta(minutes=11 * (i // 3)) if i < FIELD // 2 else \
            FIRST_TEE + timedelta(hours=5, minutes=11 * ((i - FIELD // 2) // 3))
        ls = [{"period": 1, "teeTime": tee.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")}]
        st = {"period": 1, "thru": 0, "detail": "E", "type": {"name": "STATUS_SCHEDULED"}, "position": {"displayName": "-"}}
        if state == "in" and i == 0:
            st.update(thru=9, detail="-3", type={"name": "STATUS_IN_PROGRESS"})
        if state == "in" and i == 1:
            ls[0]["value"] = 66.0
            st.update(period=2, thru=0, detail="-4", type={"name": "STATUS_IN_PROGRESS"})
        comps.append({"id": gid(i), "status": st, "linescores": ls, "athlete": {"displayName": name(i)}})
    holes = [{"number": k + 1, "shotsToPar": p} for k, p in enumerate(PARS)]
    return {"events": [{"id": EVENT_ID, "name": EVENT, "date": FIRST_TEE.astimezone(timezone.utc).isoformat()[:10] + "T12:00Z",
                        "status": {"type": {"state": state}, "period": 1},
                        "tournament": {"cutScore": None, "cutCount": None, "major": False, "numberOfRounds": 4},
                        "competitions": [{"competitors": comps}],
                        "courses": [{"host": True, "name": "Synthetic GC", "shotsToPar": PAR, "holes": holes}]}]}


def scoreboard() -> dict:
    return {"events": [{"id": EVENT_ID, "name": EVENT}], "leagues": [{"calendar": []}]}


def lobby(single_round: bool = False) -> dict:
    t = FIRST_TEE.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    g = [{"DraftGroupId": CLASSIC_DG, "ContestTypeId": 29, "GameTypeId": 6, "DraftGroupTag": "Featured", "StartDate": t,
          "GameCount": 1}]
    if single_round:
        t2 = (FIRST_TEE + timedelta(days=1)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        g.append({"DraftGroupId": ROUND2_DG, "ContestTypeId": 86, "GameTypeId": 86, "DraftGroupTag": "",
                  "StartDate": t2, "GameCount": 1, "ContestStartTimeSuffix": " (R2)"})
    return {"DraftGroups": g}


def fake_dk_text(url: str) -> str:
    return salary_csv("single_round" if f"draftGroupId={ROUND2_DG}" in url else "classic")


def fake_get_json(url: str):
    if "lobby" in url:
        return lobby()
    if "leaderboard" in url:
        return leaderboard()
    if "scoreboard" in url:
        return scoreboard()
    raise AssertionError(f"unexpected request {url}")
