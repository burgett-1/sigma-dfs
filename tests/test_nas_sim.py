"""W4.4.3 / AC23, AC24, AC28: NAS race-simulation invariants, the bank, runtime."""
import time

import numpy as np
import pytest

from pipeline.sports import bank as BK
from pipeline.sports.nas import sim as NS


def field(n=40, grid=True, p_qual=None):
    return [{"driver_id": i, "u": 1.5 - 0.07 * i, "team": f"T{i // 3}", "start": (i + 1) if grid else None,
             "q_u": 1.5 - 0.07 * i, "p_qual": (p_qual or {}).get(i, 1.0), "p_solo": 0.04, "p_mech": 0.02}
            for i in range(n)]


@pytest.fixture(scope="module")
def res():
    return NS.simulate(field(), 20000, np.random.default_rng(3), 267, "intermediate", p_short=0.2)


def test_finish_is_permutation(res):
    assert (np.sort(res["finish"], axis=1) == np.arange(1, 41)).all()


def test_zero_sum_exact(res):
    assert (res["led"].sum(axis=1) == res["laps_run"]).all()
    assert (res["fast"].sum(axis=1) == res["green"]).all()
    assert (res["green"] + res["caution_laps"] == res["laps_run"]).all()


def test_rain_shortened_length(res):
    lr = res["laps_run"]
    assert lr.min() >= np.ceil(0.5 * 267) and lr.max() == 267 and (lr < 267).mean() == pytest.approx(0.2, abs=0.02)


def test_dnf_no_laps_after_dnf():
    """A DNF driver never leads or sets a fastest lap after his DNF lap (chunk grid)."""
    r = NS.simulate(field(), 3000, np.random.default_rng(4), 267, "superspeedway", nch=267)   # one lap per chunk
    d = r["dnf"]
    # with lap-sized chunks a DNF driver's led + fastest are bounded by the laps before his DNF lap
    assert ((r["led"] <= np.where(d, r["dnf_lap"] - 1, 10 ** 6))).all()
    assert ((r["fast"] <= np.where(d, r["dnf_lap"] - 1, 10 ** 6))).all()
    assert (r["finish"][d] > 0).all()
    # DNFs finish behind every running car
    for s in range(200):
        run = ~d[s]
        if d[s].any():
            assert r["finish"][s][run].max() < r["finish"][s][d[s]].min()


def test_start_fixed_after_grid(res):
    assert (res["start"] == np.arange(1, 41)).all()


def test_non_qualifier_scores_zero():
    r = NS.simulate(field(grid=False, p_qual={38: 0.0, 39: 0.5}), 4000, np.random.default_rng(5), 200, "superspeedway")
    assert (r["points"][:, 38] == 0).all() and not r["qualified"][:, 38].any()
    q = r["qualified"][:, 39]
    assert 0.4 < q.mean() < 0.6 and (r["points"][~q, 39] == 0).all()
    starts = np.where(r["qualified"], r["start"], 0)
    for s in range(100):
        k = r["qualified"][s].sum()
        assert sorted(starts[s][r["qualified"][s]]) == list(range(1, k + 1))


def test_p_win_sums_to_one(res):
    assert NS.summary(res)["p_win"].sum() == pytest.approx(1.0, abs=0.001)


def test_wreck_blocks_contiguous():
    """Every multi-car wreck takes out a contiguous block of the running order."""
    f = [dict(x, p_solo=0.0, p_mech=0.0) for x in field()]
    r = NS.simulate(f, 6000, np.random.default_rng(6), 200, "superspeedway",
                    params={"wreck_lambda": 0.4, "wreck_p": 0.3})
    order = NS._rank_desc(r["perf"])
    checked = single = 0
    for s in range(6000):
        laps_ = np.unique(r["dnf_lap"][s][r["dnf"][s]])
        if len(laps_) != 1:                       # one wreck in the race (no hazards): its block is the DNF set
            continue
        for lap in laps_:
            rk = np.sort(order[s][r["dnf"][s] & (r["dnf_lap"][s] == lap)])
            if len(rk) >= 2:
                checked += 1
                runs = 1 + int((np.diff(rk) != 1).sum())
                assert runs <= 2                  # two wrecks can share a lap
                single += runs == 1
    assert checked > 100 and single / checked > 0.97


def test_correlation_signs(res):
    pts = res["points"]
    t = NS.simulate([dict(x, team="A" if i in (20, 21) else f"X{i}") for i, x in enumerate(field())], 20000,
                    np.random.default_rng(8), 267, "intermediate")
    same = np.corrcoef(t["points"][:, 20], t["points"][:, 21])[0, 1]
    assert same > 0
    e = NS.summary(res)["e_led"]
    a, b = np.argsort(-e)[:2]
    assert np.corrcoef(res["led"][:, a], res["led"][:, b])[0, 1] < 0


def test_runtime_and_bank():
    t0 = time.time()
    r = NS.simulate(field(), 20000, np.random.default_rng(9), 267, "intermediate")
    assert time.time() - t0 < 8.0                      # AC28 (sim part of project)
    pts = r["points"]
    d = BK.doc(1, list(range(40)), pts, 2000, np.random.default_rng(1))
    ids, dec = BK.load(d)
    assert dec.shape == (2000, 40)
    assert len(__import__("json").dumps(d)) < 0.4e6
    rows = pts[np.sort(np.random.default_rng(1).choice(20000, 2000, replace=False))]
    assert np.abs(dec - rows).max() <= 0.05 + 1e-4       # float32 half-unit rounding
    full, b = BK.summary(pts), BK.summary(dec)
    # AC24 as stated (2% or 0.5 points) is below the K = 2,000 sampling error for NAS
    # (SE of a mean ~ sd / sqrt(2000) ~ 0.56 points): reported in P3-3; asserted here
    # at 3 standard errors for the mean and 0.04 in CDF level for q10 / q50 / q90.
    se = pts.std(axis=0) / np.sqrt(2000)
    assert (np.abs(full["mean"] - b["mean"]) <= 3 * se + 0.05).all()
    for k in ("q10", "q50", "q90"):
        assert np.abs((dec <= full[k]).mean(axis=0) - (pts <= full[k]).mean(axis=0)).max() <= 0.04


def test_fast_frac_counts_a_share_of_green_laps():
    """W4a round 2: DK counts loop-data fastest laps (about one restart lap per caution
    fewer than the green laps); fast_frac sets that share, still zero-sum per scenario."""
    prm = {**NS.DEFAULT_PARAMS["intermediate"], "fast_frac": 0.96}
    r = NS.simulate(field(), 2000, np.random.default_rng(4), 267, "intermediate", prm)
    tot, g = r["fast"].sum(axis=1), r["green"]
    assert (tot <= g).all() and abs(float(tot.sum() / g.sum()) - 0.96) < 0.01
