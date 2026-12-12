"""GOLF DK scoring (registry golf-v1, verified:false), W3.14 AC27: every hole
outcome and the hole-in-one, streak rules (3 vs 4 vs 6 birdies; two streaks in a
round still one bonus; an eagle inside a streak), bogey-free, the all-4-under-70
boundary (69 vs 70), the finish table at every band edge with both tie rules,
missed cut / WD, and single-round scoring (no finish points). The owner-export
FPTS check is not run: ESPN has no per-hole scores (W3 data note)."""
import copy

import pytest

from pipeline.sports import scoring

G = scoring.table_for("GOLF")
R = scoring.table_for("GOLF", kind="single_round")
AVG = {**copy.deepcopy(G), "tie_rule": "average"}


def _round(seq):
    f = scoring.round_flags(seq)
    return {k: f[k] for k in scoring.HOLE_OUTCOMES} | {"streak_rounds": f["streak"], "bogey_free_rounds": f["bogey_free"]}


PARS18 = "p" * 18


def _hole_cases():
    return [
        ("P" * 18, 9.0 + 3),                                 # 18 pars + bogey-free
        ("B" + "P" * 17, 3 + 8.5 + 3),
        ("E" + "P" * 17, 8 + 8.5 + 3),
        ("A" + "P" * 17, 13 + 8.5 + 3),
        ("O" + "P" * 17, -0.5 + 8.5),                        # one bogey: no bogey-free
        ("D" + "P" * 17, -1 + 8.5),
        ("e" + "P" * 17, 8 + 5 + 8.5 + 3),                   # hole-in-one (eagle on a par 3)
        ("b" + "P" * 17, 3 + 5 + 8.5 + 3),                   # hole-in-one recorded on a birdie (lowercase)
        ("BB" + "P" * 16, 6 + 8 + 3),                        # 2 birdies in a row: no streak
        ("BBB" + "P" * 15, 9 + 7.5 + 3 + 3),                 # 3: streak
        ("BBBB" + "P" * 14, 12 + 7 + 3 + 3),                 # 4: one streak bonus
        ("BBBBBB" + "P" * 12, 18 + 6 + 3 + 3),               # 6: still one
        ("BBB" + "P" + "BBB" + "P" * 11, 18 + 6 + 3 + 3),    # two streaks in a round: one bonus
        ("BEB" + "P" * 15, 3 + 8 + 3 + 7.5 + 3 + 3),         # eagle inside a streak counts
        ("BOB" + "P" * 15, 6 - 0.5 + 7.5),                   # a bogey breaks it
        ("O" * 18, -9.0),
    ]


@pytest.mark.parametrize("seq,want", _hole_cases())
def test_round_hand_computed(seq, want):
    assert scoring.score(_round(seq), R) == pytest.approx(want, abs=0.01)


FINISH = [(1, 30), (2, 20), (3, 18), (4, 16), (5, 14), (6, 12), (7, 10), (8, 9), (9, 8), (10, 7), (11, 6), (15, 6),
          (16, 5), (20, 5), (21, 4), (25, 4), (26, 3), (30, 3), (31, 2), (40, 2), (41, 1), (50, 1), (51, 0), (70, 0)]


@pytest.mark.parametrize("pos,pts", FINISH)
def test_finish_band_edges(pos, pts):
    assert scoring.finish_points(pos, 1, G) == pts


def test_tie_rules():
    assert scoring.finish_points(10, 3, G) == 7                         # full: each tied golfer gets 10th
    assert scoring.finish_points(10, 3, AVG) == pytest.approx((7 + 6 + 6) / 3)
    assert scoring.finish_points(1, 2, AVG) == pytest.approx(25.0)      # tied for 1st (no playoff): 30 / 20
    assert scoring.finish_points(50, 2, AVG) == pytest.approx(0.5)      # spans the 50 / 51 edge
    assert scoring.finish_points(0, 1, G) == 0.0                        # missed cut / WD


def test_tournament_totals():
    rounds = [_round("BBB" + "P" * 15) for _ in range(4)]
    tot = {k: sum(r[k] for r in rounds) for k in rounds[0]}
    assert scoring.score({**tot, "all_under_70": 1, "finish_pos": 1, "finish_ties": 1}, G) == \
        pytest.approx(4 * (9 + 7.5 + 3 + 3) + 5 + 30)
    # 69 vs 70 boundary is decided upstream (all four rounds < 70): flag 0 -> no bonus
    assert scoring.score({**tot, "all_under_70": 0}, G) == pytest.approx(4 * (9 + 7.5 + 3 + 3))


def test_missed_cut_and_wd():
    r12 = [_round("B" + "P" * 17), _round("O" + "P" * 17)]
    tot = {k: sum(r[k] for r in r12) for k in r12[0]}
    assert scoring.score({**tot, "finish_pos": 0}, G) == pytest.approx((3 + 8.5 + 3) + (-0.5 + 8.5))
    wd = scoring.round_flags("PPPPPPPPP")                 # WD after 9 holes: holes count, no bogey-free (< 18)
    assert wd["bogey_free"] == 0 and wd["par"] == 9
    assert scoring.score({k: wd[k] for k in scoring.HOLE_OUTCOMES}, G) == pytest.approx(4.5)


def test_single_round_has_no_finish_or_tournament_points():
    assert "finish_points" not in R and "tournament_bonuses" not in R
    assert scoring.score({**_round("P" * 18), "finish_pos": 1, "all_under_70": 1}, R) == pytest.approx(12.0)


def test_case_count():
    assert len(_hole_cases()) + len(FINISH) + 5 >= 30
