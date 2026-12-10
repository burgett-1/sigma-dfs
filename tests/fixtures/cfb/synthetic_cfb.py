"""Synthetic college football league for offline tests: 8 teams in 4 games, one
season of player-games (ESPN codes) built through pipeline.sports.cfb.data, an
ESPN-shaped scoreboard for the slate date, and DraftKings salary CSVs in the real
format whose team codes partly differ from ESPN's (exercises the team join).
Fake names ("Alp Qb A") and ids. Deterministic."""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
# (dk away, dk home, espn away, espn home, location away, location home)
GAMES = [("ALPST", "BETA", "ALP", "BETA", "Alpha State", "Beta"), ("GAM", "DELT", "GAM", "DELT", "Gamma", "Delta"),
         ("EPS", "ZETU", "EPS", "ZET", "Epsilon", "Zeta"), ("ETA", "THET", "ETA", "THET", "Eta", "Theta")]
ESPN = {g[0]: g[2] for g in GAMES} | {g[1]: g[3] for g in GAMES}
LOC = {g[2]: g[4] for g in GAMES} | {g[3]: g[5] for g in GAMES}
TEAMS = [t for g in GAMES for t in (g[2], g[3])]
NOW = datetime(2026, 11, 28, 15, 0, tzinfo=timezone.utc)
KICK = [datetime(2026, 11, 28, 12, 0, tzinfo=ET), datetime(2026, 11, 28, 15, 30, tzinfo=ET),
        datetime(2026, 11, 28, 15, 30, tzinfo=ET), datetime(2026, 11, 28, 19, 30, tzinfo=ET)]
CLASSIC_DG, SHOWDOWN_DG = 970001, 970002
ROSTER = [("QB", 2), ("RB", 3), ("WR", 5), ("TE", 1), ("K", 1)]
SHARE = {"QB": [(0, 0.20, 0.95), (0, 0.02, 0.05)], "RB": [(0.08, 0.50, 0), (0.05, 0.25, 0), (0.02, 0.08, 0)],
         "WR": [(0.26, 0.01, 0), (0.20, 0, 0), (0.14, 0, 0), (0.06, 0, 0), (0.03, 0, 0)], "TE": [(0.08, 0, 0)],
         "K": [(0, 0, 0)]}
SALARY = {"QB": [8800, 5200], "RB": [7800, 5400, 4000], "WR": [8200, 6600, 5200, 4000, 3200], "TE": [3400], "K": [4200]}


def name(team: str, pos: str, i: int) -> str:
    return f"{team.title()} {pos.title()} {'ABCDE'[i]}"


def pid(team: str, pos: str, i: int) -> str:
    return f"{TEAMS.index(team) + 1}{['QB', 'RB', 'WR', 'TE', 'K'].index(pos)}{i}"


def history_rows(seed: int = 6, weeks: int = 12) -> list[dict]:
    rng = np.random.default_rng(seed)
    q = {t: rng.normal(0, 1) for t in TEAMS}
    rows = []
    for week in range(1, weeks + 1):
        order = TEAMS[week % 8:] + TEAMS[:week % 8]
        for k in range(0, 8, 2):
            a, h = order[k], order[k + 1]
            total = 56 + 4 * (q[a] + q[h])
            spread_home = 3 * (q[h] - q[a]) + 2
            pts = {h: max(0, int(rng.normal(total / 2 + spread_home / 2, 10))),
                   a: max(0, int(rng.normal(total / 2 - spread_home / 2, 10)))}
            gid = f"4019{week:02d}{k}"
            for team, opp, home in ((h, a, True), (a, h, False)):
                g = rng.normal(0, 1)
                pa, ra = max(20, int(rng.normal(32 + 2 * g, 5))), max(20, int(rng.normal(36 - g, 5)))
                base = {"season": 2026, "week": week, "game_id": gid, "team": team, "opp": opp, "home": home,
                        "team_pass_att": pa, "team_rush_att": ra, "team_targets": int(pa * 0.62), "team_points": pts[team],
                        "opp_points": pts[opp], "spread": (-spread_home if home else spread_home), "total": total,
                        "roof": "", "wind": None}
                for pos, n in ROSTER:
                    for i in range(n):
                        ts, cs, as_ = SHARE[pos][i]
                        r = {**base, "player_id": pid(team, pos, i), "name": name(team, pos, i),
                             "position": "WR" if pos == "TE" else pos}
                        tg = int(rng.binomial(int(pa * 0.62), ts)) if ts else 0
                        ca = int(rng.binomial(ra, cs)) if cs else 0
                        r.update(targets=tg, rec=tg, rec_yds=max(0.0, tg * rng.normal(12.5 + g, 3)) if tg else 0.0,
                                 rec_td=int(rng.poisson(0.07 * tg)), carries=ca,
                                 rush_yds=max(0.0, ca * rng.normal(4.8, 1.3)) if ca else 0.0,
                                 rush_td=int(rng.poisson(0.035 * ca)))
                        if pos == "QB":
                            att = int(pa * as_)
                            r.update(attempts=att, completions=int(att * 0.62),
                                     pass_yds=max(0.0, att * rng.normal(8.6 + 0.6 * g, 1.4)),
                                     pass_td=int(rng.poisson(0.07 * att)), int=int(rng.poisson(0.025 * att)))
                        if pos == "K":
                            r.update(position="K", xp=int(rng.poisson(3.0)), fg_0_39=int(rng.poisson(1.3)))
                        rows.append(r)
    return rows


def seed_history():
    from pipeline.sports.cfb import data as D
    D.save_history(D.frame(history_rows()))


def _info(away, home, kick):
    return f"{away}@{home} {kick:%m/%d/%Y %I:%M%p} ET"


def salary_csv(kind: str = "classic") -> str:
    head = "Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame,Status"
    lines, nid = [head], 71_000_000
    games = GAMES if kind == "classic" else GAMES[:1]
    for gi, (da, dh, ea, eh, la, lh) in enumerate(games):
        kick = KICK[gi]
        for dk_t, e_t in ((da, ea), (dh, eh)):
            for pos, n in ROSTER:
                for i in range(n):
                    if kind == "classic" and pos in ("TE", "K"):
                        continue
                    nm, sal = name(e_t, pos, i), SALARY[pos][i]
                    avg = round(sal / 1000 * 2.6, 1)
                    if kind == "classic":
                        rp = {"QB": "QB/S-FLEX", "RB": "RB/FLEX/S-FLEX", "WR": "WR/FLEX/S-FLEX"}[pos]
                        nid += 1
                        lines.append(f"{pos},{nm} ({nid}),{nm},{nid},{rp},{sal},{_info(da, dh, kick)},{dk_t},{avg},")
                    else:
                        nid += 1
                        lines.append(f"{pos},{nm} ({nid}),{nm},{nid},CPT,{int(sal * 1.5)},{_info(da, dh, kick)},{dk_t},{avg},")
                        nid += 1
                        lines.append(f"{pos},{nm} ({nid}),{nm},{nid},UTIL,{sal},{_info(da, dh, kick)},{dk_t},{avg},")
    return "\n".join(lines) + "\n"


def scoreboard() -> dict:
    """ESPN-shaped FBS scoreboard for the slate date (ESPN codes, lines)."""
    evs = []
    for gi, (da, dh, ea, eh, la, lh) in enumerate(GAMES):
        evs.append({"id": f"40199{gi}", "date": KICK[gi].astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "status": {"type": {"completed": False}},
                    "competitions": [{"venue": {"indoor": False}, "competitors": [
                        {"homeAway": "home", "team": {"abbreviation": eh, "location": lh, "shortDisplayName": lh}},
                        {"homeAway": "away", "team": {"abbreviation": ea, "location": la, "shortDisplayName": la}}],
                        "odds": [{"spread": -3.5, "overUnder": 55.5}]}]})
    return {"events": evs}


def lobby() -> dict:
    t = KICK[0].astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return {"DraftGroups": [
        {"DraftGroupId": CLASSIC_DG, "ContestTypeId": 94, "GameTypeId": 94, "DraftGroupTag": "Featured",
         "StartDate": t, "GameCount": 4},
        {"DraftGroupId": SHOWDOWN_DG, "ContestTypeId": 95, "GameTypeId": 95, "DraftGroupTag": "",
         "StartDate": t, "GameCount": 1, "ContestStartTimeSuffix": " (ALPST @ BETA)"}]}


def fake_dk_text(url: str) -> str:
    if f"draftGroupId={SHOWDOWN_DG}" in url:
        return salary_csv("showdown")
    return salary_csv("classic")


def fake_get_json(url: str):
    if "lobby" in url:
        return lobby()
    if "scoreboard" in url:
        return scoreboard()
    if "injuries" in url:
        return {"injuries": []}
    raise AssertionError(f"unexpected request {url}")


def context():
    """None: the runner's own context job builds the CFB context from scoreboard()."""
    return None
