"""MMA DK scoring (registry mma-v1, verified:false), W3.14 AC18: hand-computed
cases for every win-bonus round, decision, the quick-win boundary (60 vs 61 s),
loss / draw / NC, control seconds, KD, reversal, total plus significant strikes;
and the ESPN core-API mapping on trimmed real-format samples."""
import json
from pathlib import Path

import pytest

from pipeline.sports import get, scoring
from pipeline.sports.mma import data as D

FIX = Path(__file__).parent / "fixtures" / "mma"
T = scoring.table_for("MMA")


def _f(**k):
    base = {"strikes": 0, "sig_strikes": 0, "control_s": 0, "td": 0, "rev": 0, "kd": 0,
            "win": 0, "decision": 0, "finish_round": 0, "finish_time_s": 0}
    base.update(k)
    return base


CASES = [
    (_f(), 0.0),
    (_f(strikes=10), 2.0),                                    # 0.2 per strike
    (_f(strikes=10, sig_strikes=6), 2.0 + 1.2),               # sig +0.2 on top
    (_f(control_s=100), 3.0),                                 # 0.03 per second
    (_f(td=2), 10.0),
    (_f(rev=1), 5.0),
    (_f(kd=1), 10.0),
    (_f(win=1, finish_round=1, finish_time_s=200), 90.0),
    (_f(win=1, finish_round=2, finish_time_s=450), 70.0),
    (_f(win=1, finish_round=3, finish_time_s=700), 45.0),
    (_f(win=1, finish_round=4, finish_time_s=1000), 40.0),
    (_f(win=1, finish_round=5, finish_time_s=1300), 40.0),
    (_f(win=1, decision=1), 30.0),
    (_f(win=1, finish_round=1, finish_time_s=60), 90.0 + 25.0),   # quick win at 60 s
    (_f(win=1, finish_round=1, finish_time_s=61), 90.0),          # 61 s: no quick win
    (_f(win=1, finish_round=1, finish_time_s=12, kd=1, strikes=3, sig_strikes=3), 90 + 25 + 10 + 0.6 + 0.6),
    (_f(win=0, finish_round=1, finish_time_s=40, strikes=2, sig_strikes=1), 0.4 + 0.2),    # loss: volume only
    (_f(win=0, decision=1, strikes=80, sig_strikes=50, td=1, control_s=120), 16 + 10 + 5 + 3.6),
    (_f(win=0, decision=1, strikes=60, sig_strikes=40), 12 + 8),                         # draw: no bonus
    (_f(win=0, strikes=20, sig_strikes=12, kd=1), 4 + 2.4 + 10),                          # no contest: volume scores
    (_f(win=1, decision=1, strikes=100, sig_strikes=70, td=3, control_s=300, rev=1),
     30 + 20 + 14 + 15 + 9 + 5),
    (_f(win=1, finish_round=2, finish_time_s=330, td=4, control_s=200), 70 + 20 + 6),     # R2 submission, grappler
    (_f(win=1, finish_round=3, finish_time_s=605, strikes=90, sig_strikes=60, kd=2), 45 + 18 + 12 + 20),
    (_f(win=1, decision=1, finish_time_s=900), 30.0),                                     # decision never quick-wins
    (_f(win=1, finish_round=2, finish_time_s=320), 70.0),                                 # quick win is R1 clock (fight time)
    (_f(control_s=1), 0.03),
]


@pytest.mark.parametrize("stats,want", CASES)
def test_hand_computed(stats, want):
    assert scoring.score(stats, T) == pytest.approx(want, abs=0.01)


def test_count_and_registry():
    assert len(CASES) >= 25
    sc = get("MMA")["scoring"]
    assert sc["id"] == "mma-v1" and sc["verified"] is False


def test_frame_matches_scalar():
    import pandas as pd
    df = pd.DataFrame([s for s, _ in CASES])
    got = scoring.score(df, T).tolist()
    assert got == pytest.approx([w for _, w in CASES], abs=0.01)


def test_espn_core_mapping():
    st = json.loads((FIX / "espn_core_stats_sample.json").read_text())
    s = D.fight_stats(st)
    assert set(s) == {"strikes", "sig_strikes", "td", "rev", "kd", "control_s"}
    assert s["strikes"] >= s["sig_strikes"] >= 0
    status = json.loads((FIX / "espn_core_status_sample.json").read_text())
    assert D.method_of(status) == "DEC"
    for name, want in (("ko-tko", "KO"), ("submission", "SUB"), ("decision---split", "DEC"), ("draw", "DRAW"),
                       ("no-contest", "NC"), ("disqualification", "DQ")):
        assert D.method_of({"result": {"name": name, "displayName": name}}) == want


def test_fight_rows_from_scoreboard_sample():
    board = json.loads((FIX / "espn_scoreboard_sample.json").read_text())
    bs = D.bouts(board)
    assert bs and all(len(b["fighters"]) == 2 for b in bs)
    b = bs[-1]
    status = {"period": b["period"], "clock": b["clock"], "result": {"name": "decision---unanimous"}}
    rows = D.fight_rows(b, status, {})
    assert len(rows) == 2 and {r["result"] for r in rows} <= {"W", "L"}
    assert sum(r["win"] for r in rows) == 1 and all(r["decision"] == 1 for r in rows)
    assert rows[0]["fight_s"] == (b["period"] - 1) * 300 + b["clock"]
    df = D.frame(rows)
    assert (df.loc[df["win"] == 1, "dk_fp"] >= 30).all()


def test_nc_and_draw_rows_get_no_bonus():
    b = {"event_id": "1", "event": "x", "bout_id": "2", "date": "2026-01-01", "order": 0, "weight_class": "Lightweight",
         "sched_rounds": 3, "period": 3, "clock": 300.0,
         "fighters": [{"id": "a", "name": "A", "winner": True}, {"id": "b", "name": "B", "winner": False}]}
    for res in ("draw---majority", "no-contest"):
        rows = D.fight_rows(b, {"period": 3, "clock": 300, "result": {"name": res}}, {})
        assert sum(r["win"] for r in rows) == 0
        assert D.frame(rows)["dk_fp"].tolist() == [0.0, 0.0]
