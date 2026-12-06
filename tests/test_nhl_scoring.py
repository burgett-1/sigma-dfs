"""NHL DK scoring (registry nhl-v1, verified:false): hand-computed cases at every
bonus boundary, short-handed and shootout points, goalie win/loss/OTL, 34 vs 35
saves, shutout vs shared net; and the boxscore + play-by-play mapping on trimmed
real-format samples (W2.12 AC23, AC30 play-by-play gap)."""
import json
from pathlib import Path

import pytest

from pipeline.sports.nhl import data as D

FIX = Path(__file__).parent / "fixtures" / "nhl"


def _sk(**k):
    base = {"position": "C", "g": 0, "a": 0, "sog": 0, "blk": 0, "sh_pts": 0, "so_g": 0}
    base.update(k)
    base.setdefault("pts", base["g"] + base["a"])
    return base


def _gk(**k):
    base = {"position": "G", "sv": 0, "ga": 0, "win": 0, "otl": 0, "shutout": 0}
    base.update(k)
    return base


# (stats, hand-computed DK points)
SKATER_CASES = [
    (_sk(), 0.0),
    (_sk(g=1), 8.5),
    (_sk(a=1), 5.0),
    (_sk(sog=1), 1.5),
    (_sk(blk=1), 1.3),
    (_sk(g=2, sog=2), 2 * 8.5 + 2 * 1.5),                         # 2 goals: no hat-trick bonus
    (_sk(g=3, sog=3), 3 * 8.5 + 3 * 1.5 + 3 + 3),                 # hat trick: goal bonus + 3-point bonus
    (_sk(sog=4), 6.0),                                            # 4 SOG: no bonus
    (_sk(sog=5), 7.5 + 3),                                        # 5 SOG: bonus
    (_sk(blk=2), 2.6),                                            # 2 blocks: no bonus
    (_sk(blk=3), 3.9 + 3),                                        # 3 blocks: bonus
    (_sk(g=1, a=1), 13.5),                                        # 2 points: no bonus
    (_sk(g=1, a=2), 8.5 + 10 + 3),                                # 3 points: bonus
    (_sk(a=3), 15 + 3),
    (_sk(g=3, a=1, sog=6, blk=4), 25.5 + 5 + 9 + 5.2 + 3 + 3 + 3 + 3),   # all four bonuses at once
    (_sk(g=1, sog=1, sh_pts=1), 8.5 + 1.5 + 2),                   # short-handed goal
    (_sk(a=1, sh_pts=1), 5 + 2),                                  # short-handed assist
    (_sk(so_g=1), 1.5),                                           # shootout goal
    (_sk(so_g=2), 3.0),
    (_sk(position="D", a=2, sog=3, blk=5), 10 + 4.5 + 6.5 + 3),
    (_sk(position="W", g=1, a=1, sog=5, blk=1), 8.5 + 5 + 7.5 + 1.3 + 3),
]
GOALIE_CASES = [
    (_gk(), 0.0),
    (_gk(win=1, sv=30, ga=2), 6 + 21 - 7),
    (_gk(sv=28, ga=4), 19.6 - 14),                                # regulation loss
    (_gk(otl=1, sv=31, ga=3), 2 + 21.7 - 10.5),                   # OT/SO loss
    (_gk(win=1, sv=34, ga=1), 6 + 23.8 - 3.5),                    # 34 saves: no bonus
    (_gk(win=1, sv=35, ga=1), 6 + 24.5 - 3.5 + 3),                # 35 saves: bonus
    (_gk(win=1, sv=29, ga=0, shutout=1), 6 + 20.3 + 4),           # full-game shutout
    (_gk(win=1, sv=29, ga=0, shutout=0), 6 + 20.3),               # shared-net shutout: no bonus
    (_gk(win=1, sv=40, ga=0, shutout=1), 6 + 28 + 4 + 3),         # shutout and 35+ saves
    (_gk(sv=12, ga=5), 8.4 - 17.5),                               # pulled, no decision
    (_gk(otl=1, sv=36, ga=2), 2 + 25.2 - 7 + 3),
]


@pytest.mark.parametrize("stats,want", SKATER_CASES + GOALIE_CASES)
def test_hand_computed(stats, want):
    got = float(D.dk_points(D.frame([stats])).iloc[0])
    assert got == pytest.approx(want, abs=0.01)


def test_case_count():
    assert len(SKATER_CASES) + len(GOALIE_CASES) >= 30


def test_registry_unverified():
    from pipeline.sports import get
    sc = get("NHL")["scoring"]
    assert sc["id"] == "nhl-v1" and sc["verified"] is False


def _load(name):
    return json.loads((FIX / name).read_text())


def test_boxscore_mapping_on_real_format_sample():
    box, pbp = _load("nhl_boxscore_sample.json"), _load("nhl_pbp_sample.json")
    rows = D.game_rows(box, pbp)
    assert rows
    sk = [r for r in rows if r["position"] != "G"]
    gs = [r for r in rows if r["position"] == "G"]
    assert {r["position"] for r in sk} <= {"C", "W", "D"}
    assert all(r["pts"] == r["g"] + r["a"] for r in sk)
    assert len({r["team"] for r in rows}) == 2
    # one decision per team at most; a single goalie who played the whole game carries full_game
    for team in {r["team"] for r in gs}:
        mine = [r for r in gs if r["team"] == team]
        assert sum(r["win"] for r in mine) + sum(1 for r in mine if r["decision"] == "L") + \
            sum(r["otl"] for r in mine) <= 1
        played = [r for r in mine if r["toi_s"] > 0]
        if len(played) == 1:
            assert played[0]["full_game"]
    df = D.frame(rows)
    assert (df["dk_fp"].notna()).all()
    # team goals == the sum of skater goals for each side
    for team, g in df[df["position"] != "G"].groupby("team"):
        assert int(g["g"].sum()) == int(g["team_goals"].iloc[0])


def test_pbp_short_handed_and_shootout():
    import sys
    sys.path.insert(0, str(FIX))
    import synthetic_nhl as H
    ex = D.pbp_extras(H.pbp_stub())
    assert ex[H.pid("BOS", "C B")]["sh_pts"] == 1          # SH goal (4 skaters vs 5)
    assert ex[H.pid("BOS", "D A")]["sh_pts"] == 1          # SH assist
    assert ex[H.pid("BOS", "W A")]["so_g"] == 1            # shootout goal
    assert ex[H.pid("BOS", "W A")]["sh_pts"] == 0


def test_pbp_even_strength_and_power_play_goals_are_not_short_handed():
    pbp = {"homeTeam": {"id": 1}, "awayTeam": {"id": 2}, "plays": [
        {"typeDescKey": "goal", "situationCode": "1551", "periodDescriptor": {"periodType": "REG"},
         "details": {"eventOwnerTeamId": 1, "scoringPlayerId": 11}},
        {"typeDescKey": "goal", "situationCode": "1451", "periodDescriptor": {"periodType": "REG"},
         "details": {"eventOwnerTeamId": 1, "scoringPlayerId": 12}},             # home PP (5 v 4)
        {"typeDescKey": "goal", "situationCode": "1451", "periodDescriptor": {"periodType": "REG"},
         "details": {"eventOwnerTeamId": 2, "scoringPlayerId": 21}}]}            # away SH (4 v 5)
    ex = D.pbp_extras(pbp)
    assert ex.get(11, {"sh_pts": 0})["sh_pts"] == 0
    assert ex.get(12, {"sh_pts": 0})["sh_pts"] == 0
    assert ex[21]["sh_pts"] == 1


def test_missing_pbp_means_zero_sh_and_so():
    box = _load("nhl_boxscore_sample.json")
    rows = D.game_rows(box, None)
    assert rows and all(r.get("sh_pts", 0) == 0 and r.get("so_g", 0) == 0 for r in rows if r["position"] != "G")
    assert D.pbp_extras(None) == {}


# F1 (Wave 2 Round 1): penalty strength, not raw skater digits. situationCode digits
# are away goalie, away skaters, home skaters, home goalie.
@pytest.mark.parametrize("code,scorer,sh", [
    ("1551", "home", False), ("1551", "away", False),
    ("1541", "home", True), ("1541", "away", False),
    ("1451", "away", True),
    ("0651", "home", False),          # empty net at even strength
    ("0641", "home", True),           # empty net while short-handed
    ("1550", "home", True),           # own goalie pulled while down a man (4 skaters + extra attacker vs 5)
    ("1560", "home", False),          # goalie pulled at full strength (6 v 5 attackers): strength 5 v 5, EV
    ("1441", "home", False), ("1441", "away", False),
])
def test_short_handed_by_penalty_strength(code, scorer, sh):
    pbp = {"homeTeam": {"id": 1}, "awayTeam": {"id": 2}, "plays": [
        {"typeDescKey": "goal", "situationCode": code, "periodDescriptor": {"periodType": "REG"},
         "details": {"eventOwnerTeamId": 1 if scorer == "home" else 2, "scoringPlayerId": 7, "assist1PlayerId": 8}}]}
    ex = D.pbp_extras(pbp)
    assert ex.get(7, {"sh_pts": 0})["sh_pts"] == int(sh)
    assert ex.get(8, {"sh_pts": 0})["sh_pts"] == int(sh)
