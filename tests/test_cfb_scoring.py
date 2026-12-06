"""CFB DK scoring (registry cfb-v1, verified:false): hand-computed cases incl. the
299/300 and 99/100 yardage thresholds and return TDs, the kicker table, and the
ESPN summary mapping on a trimmed real-format sample (W2.12 AC34). The 2-point gap
(not in ESPN box scores) is recorded in the registry notes and data.GAPS."""
import json
from pathlib import Path

import pytest

from pipeline.sports import get
from pipeline.sports.cfb import data as D

FIX = Path(__file__).parent / "fixtures" / "cfb"


def _p(pos="WR", **k):
    return {"position": pos, **k}


CASES = [
    (_p(), 0.0),
    (_p("QB", pass_yds=299, pass_td=2, int=1), 11.96 + 8 - 1),             # 299: no bonus
    (_p("QB", pass_yds=300, pass_td=2, int=1), 12 + 8 - 1 + 3),            # 300: bonus
    (_p("QB", pass_yds=250, rush_yds=40, rush_td=1), 10 + 4 + 6),
    (_p("RB", rush_yds=99, rush_td=1), 9.9 + 6),                           # 99: no bonus
    (_p("RB", rush_yds=100, rush_td=1), 10 + 6 + 3),                       # 100: bonus
    (_p("RB", rush_yds=120, rec=3, rec_yds=25, fum_lost=1), 12 + 3 + 3 + 2.5 - 1),
    (_p("WR", rec=6, rec_yds=99, rec_td=1), 6 + 9.9 + 6),
    (_p("WR", rec=6, rec_yds=100, rec_td=1), 6 + 10 + 6 + 3),
    (_p("WR", rec=1, rec_yds=8, ret_td=1), 1 + 0.8 + 6),                   # kick / punt return TD
    (_p("WR", rec=0, ret_td=2), 12.0),
    (_p("RB", rush_yds=150, rec=2, rec_yds=110), 15 + 3 + 2 + 11 + 3),     # both 100-yard bonuses
    (_p("QB", pass_yds=410, pass_td=5, int=2, rush_yds=105, rush_td=1), 16.4 + 20 - 2 + 3 + 10.5 + 6 + 3),
    (_p("QB", pass_yds=0, int=3, fum_lost=2), -5.0),
    (_p("K", xp=4, fg_0_39=2), 4 + 6),
    (_p("K", xp=0, fg_0_39=0), 0.0),
    (_p("WR", rec=10, rec_yds=0), 10.0),                                   # full PPR
]


@pytest.mark.parametrize("stats,want", CASES)
def test_hand_computed(stats, want):
    assert float(D.dk_points(D.frame([stats])).iloc[0]) == pytest.approx(want, abs=0.01)


def test_case_count_and_registry():
    assert len(CASES) >= 15
    sc = get("CFB")["scoring"]
    assert sc["id"] == "cfb-v1" and sc["verified"] is False
    assert "two_point_conversions" in D.GAPS
    assert "2-point" in sc["notes"]


def test_summary_mapping_on_real_format_sample():
    doc = json.loads((FIX / "espn_summary_sample.json").read_text())
    rows = D.summary_rows(doc, 2026, 13)
    assert rows
    df = D.frame(rows)
    assert set(df["position"]) <= {"QB", "RB", "WR", "K"}
    assert len(set(df["team"])) == 2
    qbs = df[df["position"] == "QB"]
    assert len(qbs) >= 1 and (qbs["attempts"] >= 5).all()
    assert (df["targets"] == df["rec"]).all()                 # ESPN has no targets: receptions used
    # both teams' rows carry the game's points
    for team, g in df.groupby("team"):
        assert g["team_points"].nunique() == 1
    assert df["dk_fp"].notna().all()


def test_scoreboard_events_parse():
    board = json.loads((FIX / "espn_scoreboard_w13.json").read_text())
    evs = D.events(board)
    assert evs and all({"id", "home", "away"} <= set(e) for e in evs)
