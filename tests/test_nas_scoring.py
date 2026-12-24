"""W4.3 / AC22: NAS scoring nas-v1 (finish table + place differential + laps led +
fastest laps), hand-computed cases, and the feed-derived zero-sum totals."""
import json
from pathlib import Path

import pytest

from pipeline.sports import scoring
from pipeline.sports.nas import data as D

T = scoring.table_for("NAS")
FIX = Path(__file__).parent / "fixtures" / "nas"

# (finish, start, laps led, fastest laps, expected) - each worked by hand
CASES = [
    (1, 1, 0, 0, 45.0), (2, 2, 0, 0, 42.0), (3, 3, 0, 0, 41.0), (4, 4, 0, 0, 40.0), (10, 10, 0, 0, 34.0),
    (11, 11, 0, 0, 32.0), (12, 12, 0, 0, 31.0), (20, 20, 0, 0, 23.0), (21, 21, 0, 0, 21.0), (22, 22, 0, 0, 20.0),
    (30, 30, 0, 0, 12.0), (31, 31, 0, 0, 10.0), (32, 32, 0, 0, 9.0), (39, 39, 0, 0, 2.0), (40, 40, 0, 0, 1.0),
    (41, 41, 0, 0, 0.0), (45, 45, 0, 0, 0.0),                            # 41st or worse: 0 finish points
    (1, 6, 74, 24, 45 + 5 + 18.5 + 10.8),                                # 2026 Sonoma winner line
    (39, 3, 24, 1, 2 - 36 + 6 + 0.45),                                   # negative place differential
    (36, 1, 51, 0, 5 - 35 + 12.75),                                      # DNF: classified finish, pole start
    (5, 38, 0, 0, 39 + 33),                                              # start at the rear: +33
    (12, 12, 100, 0, 31 + 25.0),                                         # laps led only
    (12, 12, 0, 20, 31 + 9.0),                                           # fastest laps only
    (2, 1, 199, 150, 42 - 1 + 49.75 + 67.5),                             # dominator, lost the lead late
    (20, 15, 1, 1, 23 - 5 + 0.25 + 0.45),
    (41, 20, 0, 0, 0 - 21),                                              # 41st: no finish points, PD counts
]


@pytest.mark.parametrize("fin,start,led,fast,exp", CASES)
def test_hand_cases(fin, start, led, fast, exp):
    got = scoring.score({"finish_pos": fin, "start_pos": start, "laps_led": led, "fastest_laps": fast}, T)
    assert got == pytest.approx(exp, abs=0.01)


def test_case_count():
    assert len(CASES) >= 25


def test_start_basis_is_official_lineup():
    # a driver dropped to the rear (backup car) keeps his official start: DK scores from it
    from pipeline.sports import get
    assert get("NAS")["scoring"]["start_basis"] == "official_lineup"
    row = {"finish": 10, "start": 3, "laps_led": 0, "fastest_laps": 0}
    assert D.dk_points(row, T) == pytest.approx(34 - 7)


def test_rain_shortened_scores_official_results():
    # a shortened race scores its official results: same table, fewer laps
    row = {"finish": 1, "start": 2, "laps_led": 80, "fastest_laps": 30}
    assert D.dk_points(row, T) == pytest.approx(45 + 1 + 20 + 13.5)


def test_frame_scoring_matches_dict():
    import pandas as pd
    df = pd.DataFrame([{"finish_pos": c[0], "start_pos": c[1], "laps_led": c[2], "fastest_laps": c[3]} for c in CASES])
    assert list(scoring.score(df, T)) == pytest.approx([c[4] for c in CASES], abs=0.01)


def test_other_sports_unaffected_by_place_diff():
    nba = scoring.table_for("NBA")
    assert "place_diff" not in (nba.get("per_stat") or {})
    assert scoring.score({"pts": 10, "start_pos": 5, "finish_pos": 1}, nba) == scoring.score({"pts": 10}, nba)


def test_feed_zero_sum_on_trimmed_sample():
    """Real-format trimmed feed (fixture): sum laps led = laps run, sum fastest = green laps."""
    doc = json.loads((FIX / "feed_sample.json").read_text())
    rows, race = D.race_rows(2026, doc["weekend"], doc["laps"], None, T)
    assert sum(r["laps_led"] for r in rows) == race["laps_run"]
    assert sum(r["fastest_laps"] for r in rows) == race["green_laps"]
    assert race["green_laps"] + race["caution_laps"] == race["laps_run"]


def test_renamed_feed_field_fails_closed():
    doc = json.loads((FIX / "feed_sample.json").read_text())
    for r in doc["weekend"]["weekend_race"][0]["results"]:
        r["laps_led_x"] = r.pop("laps_led")
    with pytest.raises(D.FeedChanged):
        D.race_rows(2026, doc["weekend"], doc["laps"], None, T)


def test_dq_scored_on_track_finish_and_loop_fastest_laps():
    """W4a round 2 (AC22): DK settles before post-race DQs, so a disqualified driver
    scores his on-track finish; DK's fastest-lap count is the loop-data count."""
    row = {"finish": 38, "finish_track": 2, "start": 4, "laps_led": 6, "fastest_laps": 7, "dq": 1}
    assert D.dk_points(row, T) == pytest.approx(42 + 2 + 0.25 * 6 + 0.45 * 7)
    assert D.dk_points({**row, "dq": 0}, T) == pytest.approx(3 + (4 - 38) + 0.25 * 6 + 0.45 * 7)
    assert D.dk_points({**row, "finish_track": 0}, T) == D.dk_points({**row, "dq": 0}, T)
    doc = json.loads((FIX / "feed_sample.json").read_text())
    did = int(doc["weekend"]["weekend_race"][0]["results"][0]["driver_id"])
    loop = [{"drivers": [{"driver_id": did, "fast_laps": 99}]}]
    rows, _ = D.race_rows(2026, doc["weekend"], doc["laps"], loop, T)
    r = next(x for x in rows if x["driver_id"] == did)
    assert r["fastest_laps"] == 99 and r["fast_laps_green"] != 99 and r["finish_track"] > 0
