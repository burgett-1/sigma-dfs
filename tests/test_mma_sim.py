"""Joint MMA bout simulation (W3.14 AC20): exactly one winner (none for a draw),
P(win) and P(method / round) match the inputs, negative bout-pair correlation, and
fight minutes drive both fighters' volume."""
import numpy as np
import pytest

from pipeline.sports.mma import model as M
from pipeline.sports.mma import sim as MS

S = 20000


def _par(p_a=0.65, rounds=3):
    rate = {"strikes": 7.0, "sig_strikes": 4.0, "td": 0.15, "control_s": 20.0, "rev": 0.01, "kd": 0.03}
    return {"p_a": p_a, "method_a": [0.35, 0.15, 0.50], "method_b": [0.25, 0.20, 0.55],
            "round_share": [0.5, 0.3, 0.2, 0.0, 0.0] if rounds == 3 else [0.4, 0.25, 0.17, 0.11, 0.07],
            "sched_rounds": rounds, "r1_times": None, "rate_a": dict(rate), "rate_b": dict(rate)}


@pytest.fixture(scope="module")
def res():
    return MS.simulate_bout(_par(), S, np.random.default_rng(1))


def test_exactly_one_winner_or_none(res):
    w = res["win"]
    draw = res["method"] == 3
    assert (w.sum(axis=1)[~draw] == 1).all() and (w.sum(axis=1)[draw] == 0).all()
    from pipeline.sports import scoring
    bonus = scoring.table_for("MMA")["win_bonus"]
    # the loser never carries a win bonus: his points are volume only (< any bonus + volume of the winner rarely)
    assert (res["points"][w[:, 0], 0] >= bonus["decision"]).all()


def test_win_probability_matches(res):
    decided = res["method"] != 3
    p = res["win"][:, 0].sum() / decided.sum()
    assert p == pytest.approx(0.65, abs=0.01)


def test_method_and_round_match(res):
    a = res["win"][:, 0]
    for k, want in enumerate([0.35, 0.15]):
        assert ((res["method"] == k) & a).sum() / a.sum() == pytest.approx(want, abs=0.01)
    fin = res["finish_round"] > 0
    for r, want in ((1, 0.5), (2, 0.3), (3, 0.2)):
        assert (res["finish_round"][fin] == r).mean() == pytest.approx(want, abs=0.01)


def test_pair_correlation_negative(res):
    c = np.corrcoef(res["points"][:, 0], res["points"][:, 1])[0, 1]
    assert c < 0


def test_minutes_drive_both_fighters_volume():
    par = _par()
    out = MS.simulate_bout(par, S, np.random.default_rng(2))
    from pipeline.sports import scoring
    t = scoring.table_for("MMA")
    # volume only = points minus the winner's bonus
    bonus = np.zeros_like(out["points"])
    for j in (0, 1):
        dec = out["finish_round"] == 0
        b = np.where(dec, 30.0, np.select([out["finish_round"] == r for r in (1, 2, 3)], [90.0, 70.0, 45.0], 0.0))
        quick = (~dec) & (out["fight_s"] <= 60)
        bonus[:, j] = (b + 25.0 * quick) * out["win"][:, j]
    vol = out["points"] - bonus
    dec = (out["method"] == 2)
    r1 = out["finish_round"] == 1
    for j in (0, 1):
        assert vol[dec, j].mean() > vol[r1, j].mean()
    assert t["win_bonus"]["decision"] == 30


def test_five_round_main_event_has_rounds_4_5():
    out = MS.simulate_bout(_par(rounds=5), 5000, np.random.default_rng(3))
    assert set(np.unique(out["finish_round"])) <= {0, 1, 2, 3, 4, 5}
    assert (out["finish_round"] >= 4).any()


def test_summary_probabilities_sum():
    out = MS.simulate_bout(_par(), 5000, np.random.default_rng(4))
    sm = MS.summarize(out)
    tot = sm["a"]["p_win"] + sm["b"]["p_win"] + sm["p_draw"]
    assert tot == pytest.approx(1.0, abs=1e-9)
    for side in ("a", "b"):
        x = sm[side]
        assert x["p_ko"] + x["p_sub"] + x["p_dec"] == pytest.approx(x["p_win"], abs=1e-9)
        assert x["p_quick"] <= x["p_r1"] <= x["p_win"]
    assert M.P_DRAW > 0
