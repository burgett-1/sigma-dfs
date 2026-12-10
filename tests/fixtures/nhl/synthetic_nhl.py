"""Synthetic NHL league for offline tests: 8 teams in 4 games, two seasons of
player-games built through pipeline.sports.nhl.data (DK points by the registry
table), true forward lines / D pairs / PP units, a shift-chart sample generated
from those lines, and DraftKings salary CSVs in the real format (fake names "Bos
C A", fake ids; a `Starting` column flags one goalie). Deterministic."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
GAMES = [("TOR", "BOS"), ("SEA", "EDM"), ("NYR", "PIT"), ("LAK", "VGK")]       # away @ home
TEAMS = [t for g in GAMES for t in g]
NOW = datetime(2026, 11, 28, 15, 0, tzinfo=timezone.utc)
KICK = [datetime(2026, 11, 28, 19, 0, tzinfo=ET)] * 2 + [datetime(2026, 11, 28, 22, 0, tzinfo=ET)] * 2
CLASSIC_DG, SHOWDOWN_DG = 960001, 960002
# skaters per team: (label, position, line, pp_unit, toi minutes)
SKATERS = [("C A", "C", "F1", "1", 19), ("W A", "W", "F1", "1", 19), ("W B", "W", "F1", "1", 18),
           ("C B", "C", "F2", "1", 17), ("W C", "W", "F2", "2", 16), ("W D", "W", "F2", "2", 16),
           ("C C", "C", "F3", "2", 14), ("W E", "W", "F3", "", 13), ("W F", "W", "F3", "", 13),
           ("C D", "C", "F4", "", 10), ("W G", "W", "F4", "", 9), ("W H", "W", "F4", "", 9),
           ("D A", "D", "D1", "1", 23), ("D B", "D", "D1", "2", 22), ("D C", "D", "D2", "", 20),
           ("D D", "D", "D2", "", 19), ("D E", "D", "D3", "", 16), ("D F", "D", "D3", "", 15)]
SALARY = {"F1": 8000, "F2": 6200, "F3": 4600, "F4": 3200, "D1": 6000, "D2": 4400, "D3": 3000}
GOALIES = [("G A", 8200), ("G B", 7400)]


def name(team: str, label: str) -> str:
    return f"{team.title()} {label}"


def pid(team: str, label: str) -> int:
    return 8_900_000 + TEAMS.index(team) * 100 + (SKATERS + [(g[0],) for g in GOALIES]).index(
        next(x for x in SKATERS + [(g[0],) for g in GOALIES] if x[0] == label))


def opp_of(team: str) -> str:
    for a, h in GAMES:
        if team in (a, h):
            return h if team == a else a
    return ""


def true_units() -> dict:
    """{player_id: {line, pp_unit}} as built into the fixture."""
    return {pid(t, s[0]): {"line": s[2], "pp_unit": s[3]} for t in TEAMS for s in SKATERS}


def history_rows(seed: int = 4, days: int = 60) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    gid = 2025020000
    for season, start in ((2025, date(2025, 10, 8)), (2026, date(2026, 10, 1))):
        for d in range(days):
            day = start + timedelta(days=2 * d)
            order = TEAMS[d % 8:] + TEAMS[:d % 8]
            for k in range(0, 8, 2):
                gid += 1
                a, h = order[k], order[k + 1]
                lam = {h: 3.2, a: 2.9}
                goals = {t: int(rng.poisson(lam[t])) for t in (a, h)}
                sog = {t: int(rng.normal(30, 4)) for t in (a, h)}
                for team, opp in ((h, a), (a, h)):
                    base = {"season": season, "date": day.isoformat(), "game_id": gid, "team": team, "opp": opp,
                            "home": team == h, "team_goals": goals[team], "opp_goals": goals[opp],
                            "team_sog": sog[team], "opp_sog": sog[opp]}
                    share = rng.dirichlet([3.0] * len(SKATERS))
                    g_left = goals[team]
                    for i, (lab, pos, line, pp, toi) in enumerate(SKATERS):
                        q = (toi / 16.0) * (1.4 if pp == "1" else 1.0)
                        g = int(min(g_left, rng.poisson(goals[team] * share[i] * 0.9)))
                        g_left -= g
                        a_ = int(rng.poisson(0.35 * q))
                        rows.append({**base, "player_id": pid(team, lab), "name": name(team, lab), "position": pos,
                                     "toi_s": int(toi * 60 + rng.normal(0, 60)), "g": g, "a": a_, "pts": g + a_,
                                     "sog": int(rng.poisson(2.4 * q if pos != "D" else 1.5)),
                                     "blk": int(rng.poisson(1.8 if pos == "D" else 0.5)), "sh_pts": int(rng.random() < 0.01),
                                     "so_g": 0, "pp_g": int(g and pp == "1")})
                    starter = 0 if rng.random() < 0.75 else 1
                    for j, (lab, _) in enumerate(GOALIES):
                        st = j == starter
                        ga = goals[opp] if st else 0
                        dec = ("W" if goals[team] > goals[opp] else "O" if goals[team] == goals[opp] else "L") if st else ""
                        rows.append({**base, "player_id": pid(team, lab), "name": name(team, lab), "position": "G",
                                     "toi_s": 3600 if st else 0, "starter": st, "sa": sog[opp] if st else 0,
                                     "sv": (sog[opp] - ga) if st else 0, "ga": ga, "decision": dec,
                                     "win": int(dec == "W"), "otl": int(dec == "O"), "shutout": int(st and ga == 0),
                                     "full_game": st})
    return rows


def seed_history(lines_doc: bool = True):
    """Write the synthetic history (and the true lines) into the NHL data root."""
    from pipeline.sports.nhl import data as D
    from pipeline.sports.paths import paths
    import json
    D.save_history(D.frame(history_rows()))
    if lines_doc:
        P = paths("NHL")
        P.state.mkdir(parents=True, exist_ok=True)
        (P.state / "lines.json").write_text(json.dumps(
            {"players": {str(k): {**v, "confidence": 0.9} for k, v in true_units().items()},
             "source": {t: "shift_charts" for t in TEAMS}}))


def _info(away, home, kick):
    return f"{away}@{home} {kick:%m/%d/%Y %I:%M%p} ET"


def salary_csv(kind: str = "classic", start_flag: str = "BOS") -> str:
    head = "Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame,Status,Starting"
    lines = [head]
    nid = 61_000_000
    games = GAMES if kind == "classic" else GAMES[:1]
    for away, home in games:
        kick = KICK[GAMES.index((away, home))]
        for team in (away, home):
            for lab, pos, line, pp, toi in SKATERS:
                nid += 1
                sal = SALARY[line] + (300 if pp == "1" else 0)
                dk_pos = pos if pos != "W" else ("LW" if lab.endswith(("A", "C", "E", "G")) else "RW")
                rp = f"{pos}/UTIL"
                avg = round(sal / 1000 * 1.9, 1)
                if kind == "classic":
                    lines.append(f"{dk_pos},{name(team, lab)} ({nid}),{name(team, lab)},{nid},{rp},{sal},{_info(away, home, kick)},{team},{avg},,")
                else:
                    lines.append(f"{dk_pos},{name(team, lab)} ({nid}),{name(team, lab)},{nid},CPT,{int(sal * 1.5)},{_info(away, home, kick)},{team},{avg},,")
                    nid += 1
                    lines.append(f"{dk_pos},{name(team, lab)} ({nid}),{name(team, lab)},{nid},FLEX,{sal},{_info(away, home, kick)},{team},{avg},,")
            for k, (lab, sal) in enumerate(GOALIES):
                flag = "P" if team == start_flag and k == 0 else ""
                nid += 1
                if kind == "classic":
                    lines.append(f"G,{name(team, lab)} ({nid}),{name(team, lab)},{nid},G,{sal},{_info(away, home, kick)},{team},14.0,,{flag}")
                else:
                    lines.append(f"G,{name(team, lab)} ({nid}),{name(team, lab)},{nid},CPT,{int(sal * 1.5)},{_info(away, home, kick)},{team},14.0,,{flag}")
                    nid += 1
                    lines.append(f"G,{name(team, lab)} ({nid}),{name(team, lab)},{nid},FLEX,{sal},{_info(away, home, kick)},{team},14.0,,{flag}")
    return "\n".join(lines) + "\n"


def lobby(now: datetime = NOW) -> dict:
    t = KICK[0].astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return {"DraftGroups": [
        {"DraftGroupId": CLASSIC_DG, "ContestTypeId": 125, "GameTypeId": 125, "DraftGroupTag": "Featured",
         "StartDate": t, "GameCount": 4, "ContestStartTimeSuffix": None},
        {"DraftGroupId": SHOWDOWN_DG, "ContestTypeId": 127, "GameTypeId": 127, "DraftGroupTag": "",
         "StartDate": t, "GameCount": 1, "ContestStartTimeSuffix": " (TOR @ BOS)"},
        {"DraftGroupId": 960009, "ContestTypeId": 125, "GameTypeId": 125, "DraftGroupTag": "",
         "StartDate": (now + timedelta(hours=60)).isoformat().replace("+00:00", "Z"), "GameCount": 6}]}


def fake_dk_text(url: str) -> str:
    if f"draftGroupId={SHOWDOWN_DG}" in url:
        return salary_csv("showdown")
    if f"draftGroupId={CLASSIC_DG}" in url:
        return salary_csv("classic")
    return "Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame\n"


def fake_get_json(url: str):
    if "lobby" in url:
        return lobby()
    if "scoreboard" in url:
        return {"events": []}
    if "injuries" in url:
        return {"injuries": []}
    raise AssertionError(f"unexpected request {url}")


def context() -> dict:
    """ESPN-scoreboard-shaped NHL context: total 6.0, home favoured 58%."""
    out = {}
    for away, home in GAMES:
        out[home] = {"opp": away, "total": 6.0, "p_win": 0.58, "home": True}
        out[away] = {"opp": home, "total": 6.0, "p_win": 0.42, "home": False}
    return out


PP_WINDOWS = [(1, 300, 420), (2, 200, 320), (3, 600, 720)]     # (period, start, end): `team` on the power play
TEAM_IDS = {"BOS": 6, "TOR": 10}


def pbp_stub(team: str = "BOS", opp: str = "TOR") -> dict:
    """Play-by-play (real API shape) with the opponent's minor penalties that open
    PP_WINDOWS, and one short-handed goal and one shootout goal."""
    plays = [{"typeDescKey": "penalty", "periodDescriptor": {"number": per, "periodType": "REG"},
              "timeInPeriod": f"{a // 60:02d}:{a % 60:02d}",
              "details": {"duration": (b - a) // 60, "eventOwnerTeamId": TEAM_IDS[opp]}} for per, a, b in PP_WINDOWS]
    plays.append({"typeDescKey": "goal", "periodDescriptor": {"number": 2, "periodType": "REG"}, "situationCode": "1541",
                  "details": {"eventOwnerTeamId": TEAM_IDS[team], "scoringPlayerId": pid(team, "C B"),
                              "assist1PlayerId": pid(team, "D A")}})
    plays.append({"typeDescKey": "goal", "periodDescriptor": {"number": 5, "periodType": "SO"},
                  "details": {"eventOwnerTeamId": TEAM_IDS[team], "scoringPlayerId": pid(team, "W A")}})
    return {"homeTeam": {"id": TEAM_IDS[team], "abbrev": team}, "awayTeam": {"id": TEAM_IDS[opp], "abbrev": opp},
            "plays": plays, "rosterSpots": []}


def shift_chart(team: str = "BOS", opp: str = "TOR", seed: int = 2) -> dict:
    """A shift-chart response (real API shape) where each line / pair / PP unit
    shares its shifts, with small random offsets, plus power-play windows."""
    rng = np.random.default_rng(seed)
    data, sid = [], 1
    for t in (team, opp):
        for period in (1, 2, 3):
            clock = 0
            k = 0
            while clock < 1150:
                line = ["F1", "F2", "F3", "F4"][k % 4]
                dline = ["D1", "D2", "D3"][k % 3]
                dur = int(rng.integers(35, 55))
                on_pp = t == team and any(per == period and a <= clock < b for per, a, b in PP_WINDOWS)
                for lab, pos, ln, pp, toi in SKATERS:
                    if (pp == "1") if on_pp else (ln in (line, dline)):
                        s0 = clock + int(rng.integers(0, 4))
                        e0 = min(1200, s0 + dur)
                        data.append({"id": sid, "duration": f"{(e0 - s0) // 60:02d}:{(e0 - s0) % 60:02d}",
                                     "startTime": f"{s0 // 60:02d}:{s0 % 60:02d}", "endTime": f"{e0 // 60:02d}:{e0 % 60:02d}",
                                     "period": period, "playerId": pid(t, lab), "teamAbbrev": t, "typeCode": 517})
                        sid += 1
                clock += dur
                k += 1
    return {"data": data, "total": len(data)}
