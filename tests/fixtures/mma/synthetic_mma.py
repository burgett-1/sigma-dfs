"""Synthetic UFC league for offline tests: 48 fake fighters in 4 weight classes,
two years of past cards built through pipeline.sports.mma.data (DK points by the
registry table), a 12-bout upcoming card as an ESPN-shaped scoreboard, and a DK
salary CSV in the real column format (fake names "Fighter Aa", fake ids). The DK
`Game Info` uses the event-name form (DK's MMA format is unverified), so fighters
are paired to bouts from the ESPN card; `salary_csv(paired=True)` gives `A@B`
pairs instead. Deterministic."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
CLASSES = ["Lightweight", "Welterweight", "Middleweight", "Flyweight"]
N_FIGHTERS = 48
NOW = datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)
CARD_START = datetime(2026, 12, 12, 19, 0, tzinfo=ET)
CARD_DG = 980001
EVENT_ID = "600099001"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWX"


def name(i: int) -> str:
    return f"Fighter {LETTERS[i // 2]}{'ab'[i % 2]}"


def fid(i: int) -> str:
    return str(7_100_000 + i)


def skill(i: int) -> float:
    return float(np.random.default_rng(100 + i).normal(0, 1))


def card_bouts() -> list[tuple[int, int, int, str]]:
    """(a, b, scheduled rounds, weight class) for the upcoming card's 12 bouts;
    the last bout is the 5-round main event."""
    out = []
    for k in range(12):
        a, b = 4 * k % N_FIGHTERS, (4 * k + 2) % N_FIGHTERS + 1
        out.append((a, b, 5 if k == 11 else 3, CLASSES[k % 4]))
    return out


def history_rows(seed: int = 3, cards: int = 60) -> list[dict]:
    from pipeline.sports.mma import data as D
    rng = np.random.default_rng(seed)
    rows = []
    day = date(2024, 12, 7)
    for c in range(cards):
        ev = f"60009{c:04d}"
        for k in range(10):
            a, b = rng.choice(N_FIGHTERS, 2, replace=False)
            wc = CLASSES[int(a) % 4]
            sr = 5 if k == 9 else 3
            pa = 1 / (1 + np.exp(-(skill(int(a)) - skill(int(b)))))
            a_wins = rng.random() < pa
            u = rng.random()
            method = "KO" if u < 0.32 else ("SUB" if u < 0.5 else "DEC")
            rnd = int(rng.choice([1, 2, 3], p=[0.5, 0.3, 0.2])) if method != "DEC" else sr
            clock = float(rng.uniform(20, 300)) if method != "DEC" else 300.0
            bt = {"event_id": ev, "event": f"UFC Synthetic {c}", "bout_id": f"{ev}{k:02d}", "date": day.isoformat(),
                  "order": k, "weight_class": wc, "sched_rounds": sr, "completed": True, "period": rnd, "clock": clock,
                  "fighters": [{"id": fid(int(a)), "name": name(int(a)), "winner": bool(a_wins)},
                               {"id": fid(int(b)), "name": name(int(b)), "winner": not a_wins}], "odds": []}
            mins = ((rnd - 1) * 300 + clock) / 60.0
            stats = {}
            for f in bt["fighters"]:
                vol = 1.0 + 0.2 * skill(int(f["id"]) - 7_100_000)
                st = {"totalStrikesLanded": int(rng.poisson(7 * vol * mins)), "sigStrikesLanded": 0,
                      "takedownsLanded": int(rng.poisson(0.12 * mins)), "reversals": int(rng.random() < 0.02),
                      "knockDowns": int(f["winner"] and method == "KO" and rng.random() < 0.75),
                      "timeInControl": float(rng.gamma(2, 12 * mins))}
                st["sigStrikesLanded"] = int(st["totalStrikesLanded"] * 0.6)
                stats[f["id"]] = {"splits": {"categories": [{"name": "general", "stats": [
                    {"name": k2, "value": v} for k2, v in st.items()]}]}}
            status = {"period": rnd, "clock": clock, "type": {"completed": True},
                      "result": {"name": {"KO": "ko-tko", "SUB": "submission", "DEC": "decision---unanimous"}[method],
                                 "displayName": {"KO": "KO/TKO", "SUB": "Submission", "DEC": "Decision - Unanimous"}[method]}}
            rows += D.fight_rows(bt, status, stats)
        day += timedelta(days=7)
    return rows


def seed_history():
    from pipeline.sports.mma import data as D
    D.save_history(D.frame(history_rows()))


def salary(i: int) -> int:
    return int(round((8000 + 900 * skill(i)) / 100.0) * 100)


def salary_csv(paired: bool = False, statuses: dict | None = None) -> str:
    head = "Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame,Status"
    lines, nid = [head], 81_000_000
    for k, (a, b, sr, wc) in enumerate(card_bouts()):
        for i in (a, b):
            nid += 1
            info = (f"F{a:02d}@F{b:02d} {CARD_START:%m/%d/%Y %I:%M%p} ET" if paired
                    else f"UFC Synthetic Card {CARD_START:%m/%d/%Y %I:%M%p} ET")
            st = (statuses or {}).get(name(i), "")
            lines.append(f"F,{name(i)} ({nid}),{name(i)},{nid},F,{salary(i)},{info},{name(i).split()[1].upper()},"
                         f"{60 + 10 * skill(i):.1f},{st}")
    return "\n".join(lines) + "\n"


def scoreboard(odds: bool = False, swap: dict | None = None) -> dict:
    """ESPN-shaped scoreboard for the upcoming card. `swap` = {old index: new index}
    replaces a fighter (late replacement)."""
    comps = []
    for k, (a, b, sr, wc) in enumerate(card_bouts()):
        a, b = (swap or {}).get(a, a), (swap or {}).get(b, b)
        c = {"id": f"{EVENT_ID}{k:02d}", "date": CARD_START.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
             "type": {"abbreviation": wc}, "format": {"regulation": {"periods": sr}},
             "status": {"period": 0, "clock": 0, "type": {"completed": False}},
             "competitors": [{"id": fid(a), "order": 1, "winner": False, "athlete": {"displayName": name(a)}},
                             {"id": fid(b), "order": 2, "winner": False, "athlete": {"displayName": name(b)}}]}
        if odds:
            c["odds"] = [{"homeAthleteOdds": {"moneyLine": -200}, "awayAthleteOdds": {"moneyLine": 170}}]
        comps.append(c)
    return {"events": [{"id": EVENT_ID, "name": "UFC Synthetic Card",
                        "date": CARD_START.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                        "competitions": comps}], "leagues": [{"calendar": []}]}


def lobby() -> dict:
    t = CARD_START.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return {"DraftGroups": [{"DraftGroupId": CARD_DG, "ContestTypeId": 168, "GameTypeId": 168, "DraftGroupTag": "Featured",
                             "StartDate": t, "GameCount": 12}]}


def fake_dk_text(url: str) -> str:
    return salary_csv()


def fake_get_json(url: str):
    if "lobby" in url:
        return lobby()
    if "scoreboard" in url:
        return scoreboard()
    raise AssertionError(f"unexpected request {url}")
