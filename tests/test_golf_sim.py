"""GOLF tournament simulation (W3.14 AC28, AC29, AC30 conditioning): the cut is
the rule plus ties in every scenario, missed-cut golfers keep exactly R1 + R2
points, small fields never cut, majors' overrides apply, one winner always, P(cut)
sums to the expected cut-makers, wave correlation, single-round scoring, and live
conditioning reproduces the strokes already played."""
import numpy as np
import pytest

from pipeline.sports import scoring
from pipeline.sports.golf import sim as GS

S = 2000


def _field(n=120, wave=True):
    return [{"golfer_id": str(i), "skill": 2.0 - 4.0 * i / n, "sigma": 2.8,
             "wave_r1": ("AM" if i % 2 else "PM") if wave else ""} for i in range(n)]


@pytest.fixture(scope="module")
def res():
    return GS.simulate(_field(), S, np.random.default_rng(1), par_total=72, event_name="Synthetic Open")


def test_cut_is_rule_plus_ties(res):
    st = res["strokes"]
    tot = st[:, :, 0] + st[:, :, 1]
    for s in range(200):
        kth = np.sort(tot[s])[64]
        assert res["made_cut"][s].sum() == (tot[s] <= kth).sum()
        assert (res["made_cut"][s] == (tot[s] <= kth)).all()


def test_missed_cut_keep_r1_r2_only(res):
    miss = ~res["made_cut"]
    assert (res["strokes"][:, :, 2][miss] == 0).all() and (res["strokes"][:, :, 3][miss] == 0).all()
    assert (res["finish"][miss] == 0).all()


def test_one_winner_and_p_cut_sum(res):
    assert ((res["finish"] == 1).sum(axis=1) == 1).all()
    assert res["p_cut"].sum() == pytest.approx(res["made_cut"].sum(axis=1).mean(), abs=0.5)
    assert res["p_win"].sum() == pytest.approx(1.0)
    assert np.corrcoef(np.arange(120), res["p_cut"])[0, 1] < -0.8          # better golfers make more cuts


def test_no_cut_for_small_field_and_major_override():
    small = GS.simulate(_field(78), 300, np.random.default_rng(2), event_name="Synthetic Invitational")
    assert small["made_cut"].all()
    assert GS.cut_rule("Masters Tournament", 90)["top"] == 50
    assert GS.cut_rule("U.S. Open", 156)["top"] == 60
    assert GS.cut_rule("The Open Championship", 156)["top"] == 70
    assert GS.cut_rule("PGA Championship", 156)["top"] == 70
    m = GS.simulate(_field(90), 300, np.random.default_rng(3), event_name="Masters Tournament")
    tot = m["strokes"][:, :, 0] + m["strokes"][:, :, 1]
    assert all(m["made_cut"][s].sum() == (tot[s] <= np.sort(tot[s])[49]).sum() for s in range(300))


def test_wave_correlation():
    sw, sg = 0.8, 2.8
    field = [{"golfer_id": str(i), "skill": 0.0, "sigma": sg, "wave_r1": "AM" if i < 2 else "PM"} for i in range(4)]
    r = GS.simulate(field, 20000, np.random.default_rng(4), event_name="x", sigma_wave=sw)
    r1 = r["strokes"][:, :, 0]
    r1 = r1 - r1.mean(axis=1, keepdims=True) * 0                     # day shock is shared by all four
    same = np.corrcoef(r1[:, 0], r1[:, 1])[0, 1]
    opp = np.corrcoef(r1[:, 0], r1[:, 2])[0, 1]
    day = GS.SIGMA_DAY ** 2
    tot = sg ** 2 + sw ** 2 + day
    assert same == pytest.approx((sw ** 2 + day) / tot, abs=0.03)
    assert opp == pytest.approx(day / tot, abs=0.03)                # only the course-day shock is shared
    r2 = r["strokes"][:, :, 1]
    assert np.corrcoef(r1[:, 0], r2[:, 0])[0, 1] == pytest.approx(0.0, abs=0.03)   # waves swap; rounds independent


def test_single_round_has_no_finish_points():
    r = GS.simulate(_field(60), 500, np.random.default_rng(5), kind="single_round", rounds=(2,))
    assert (r["finish"] == 0).all() and (r["strokes"][:, :, 0] == 0).all() and (r["strokes"][:, :, 1] > 0).all()


def test_live_conditioning_keeps_played_strokes():
    field = _field(90)
    state = {"0": {"done": {1: 66.0}, "cur": (2, 9, -3), "cut": None},
             "1": {"done": {1: 75.0, 2: 74.0}, "cur": None, "cut": False}}
    r = GS.simulate(field, 500, np.random.default_rng(6), par_total=72, event_name="x", state=state)
    assert (r["strokes"][:, 0, 0] == 66).all()
    assert (r["strokes"][:, 1, 0] == 75).all() and (r["strokes"][:, 1, 1] == 74).all()
    assert not r["made_cut"][:, 1].any()                     # already missed the cut
    r2 = r["strokes"][:, 0, 1] - 72
    assert r2.max() <= -3 + 9 * 2 and r2.min() >= -3 - 9 * 3     # -3 thru 9 plus 9 simulated holes


def test_level_shifts_scoring():
    lo = GS.simulate(_field(60), 400, np.random.default_rng(7), level=-1.0)
    hi = GS.simulate(_field(60), 400, np.random.default_rng(7), level=2.0)
    d = hi["strokes"][:, :, 0].mean() - lo["strokes"][:, :, 0].mean()
    assert d == pytest.approx(3.0, abs=0.3)
    assert scoring.table_for("GOLF")["tie_rule"] in ("full", "average")
