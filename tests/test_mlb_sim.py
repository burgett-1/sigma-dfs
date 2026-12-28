"""MLB game simulation (B6): AC7 invariants, the W rule, runtime (AC11: a 15-game project
< 20 s at S = 10,000). Synthetic league; the PA-per-slot check against the 2025 averages
reads the local history (skip if absent)."""
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline import config
from pipeline.sports.mlb import model as M
from pipeline.sports.mlb import sim as G

FIX = Path(__file__).parent / "fixtures" / "mlb"
sys.path.insert(0, str(FIX))
sys.path.insert(0, str(Path(__file__).parent))
import synthetic_mlb as SY  # noqa: E402

HIST = Path(__file__).resolve().parents[1] / "data" / "mlb" / "history" / "player_games.csv.gz"
LG = np.array([0.1424, 0.0422, 0.0034, 0.0309, 0.0975, 0.2237, 0.0])
LG[-1] = 1 - LG.sum()


def _side(v=LG, bf=21.5, att=0.1, succ=0.78):
    return G.Side(np.tile(v, (9, 1)), np.tile(v, (9, 1)), np.full(9, att), np.full(9, succ), bf)


@pytest.fixture(scope="module")
def res():
    return G.simulate(_side(), _side(), 6000, np.random.default_rng(5))


def test_outs_three_per_half_except_walkoffs(res):
    for inning, b, outs in res["outs_log"]:
        played = outs >= 0
        short = played & (outs < 3)
        if b == 0 or inning < 9:
            assert not short.any(), (inning, b)               # every top half and every half before the 9th
        else:
            # a short bottom half is a walk-off: the home team won
            assert (res["score"][short, 1] > res["score"][short, 0]).all()


def test_runs_sum_and_rbi(res):
    for side, b in (("away", 0), ("home", 1)):
        st = res[side]["hitters"]
        assert (st["r"].sum(1) == res["score"][:, b]).all()       # sum of R = team runs (no coin-flip ties here)
        assert (st["rbi"].sum(1) <= res["score"][:, b]).all()     # RBI <= runs
        assert (st["hr"] <= st["r"]).all() and (st["hr"] <= st["rbi"]).all()


def test_one_winner_and_w_rule(res):
    aw, hw = res["away"]["team_win"], res["home"]["team_win"]
    assert (aw ^ hw).all()                                        # exactly one team wins every game
    for side in ("away", "home"):
        r = res[side]
        w = r["sp"]["w"]
        assert not (w & ~r["team_win"]).any()                    # a W only for the winning team
        assert ((w.astype(int) + r["bullpen_w"].astype(int)) == r["team_win"].astype(int)).all()
        assert (r["sp"]["outs"][w] >= 15).all()                   # starter not eligible -> no SP W
    assert 0.15 < res["away"]["sp"]["w"].mean() < 0.4


def test_pa_monotone_by_slot(res):
    for side in ("away", "home"):
        pa = res[side]["hitters"]["pa"].mean(0)
        assert all(pa[i] >= pa[i + 1] for i in range(8)), pa


def test_dk_points_formula(res):
    st = res["away"]["hitters"]
    want = 3 * st["1b"] + 5 * st["2b"] + 8 * st["3b"] + 10 * st["hr"] + 2 * st["r"] + 2 * st["rbi"] + 2 * st["bb"] + 5 * st["sb"]
    assert np.allclose(res["away"]["dk_h"], want)
    p = res["home"]["sp"]
    want = 0.75 * p["outs"] + 2 * p["k"] + 4 * p["w"] - 2 * p["er"] - 0.6 * (p["h"] + p["bb"]) + 2.5 * p["cg"] \
        + 2.5 * p["sho"] + 5 * p["nh"]
    assert np.allclose(p["dk"], want, atol=1e-4)
    assert not (p["sho"] & ~p["cg"]).any() and not (p["nh"] & ~p["cg"]).any()


def test_better_hitters_score_more():
    hot = LG.copy()
    hot[3] *= 1.6
    hot[-1] = 1 - hot[:-1].sum()
    a = G.Side(np.vstack([np.tile(hot, (1, 1)), np.tile(LG, (8, 1))]), np.vstack([hot, np.tile(LG, (8, 1))]),
               np.full(9, 0.1), np.full(9, 0.78), 21.5)
    r = G.simulate(a, _side(), 6000, np.random.default_rng(2))
    assert r["away"]["hitters"]["hr"][:, 0].mean() > 1.3 * r["away"]["hitters"]["hr"][:, 1].mean()


@pytest.mark.skipif(not HIST.exists(), reason="local history only")
def test_pa_per_slot_matches_2025():
    """AC7: empirical PA per slot within +-0.05 of the 2025 averages (league-average teams)."""
    d = pd.read_csv(HIST, usecols=["season", "role", "order", "game_pk", "team", "pa", "date", "starter", "player_id",
                                   "1b", "2b", "3b", "hr", "bb", "hbp", "so", "sb", "cs", "bf", "h_allowed",
                                   "hr_allowed", "bb_allowed", "hbp_allowed", "k", "opp", "park"])
    h = d[(d.role == "H") & (d.season == 2025) & (d.order > 0)]
    want = h.groupby(["game_pk", "team", "order"]).pa.sum().groupby("order").mean().to_numpy()
    F = M.Features(d.assign(dk_fp=0.0), "2026-01-01", {})
    R = M.Rates(F, {}, 2026)
    sp = M.log5(R.lg, R.sp_lg, R.lg)
    s = lambda: G.Side(np.tile(sp, (9, 1)), np.tile(M.log5(R.lg, R.pen_lg, R.lg), (9, 1)),   # noqa: E731
                       np.full(9, R.sb_att), np.full(9, R.sb_succ), R.sp_bf_lg)
    r = G.simulate(s(), s(), 20000, np.random.default_rng(11))
    got = (r["away"]["hitters"]["pa"].mean(0) + r["home"]["hitters"]["pa"].mean(0)) / 2
    diff = got - want
    print("PA per slot sim", got.round(3), "2025", want.round(3), "diff", diff.round(3))
    assert np.abs(diff).max() <= 0.05, diff


def best_of(fn, n: int = 3, limit: float = 20.0) -> list[float]:
    """AC11 timing on a shared dev machine (A4B-1): wall time of fn(), re-run only while it
    is >= limit, at most n times. One run under the limit passes; a slow first run that is
    only concurrent load (other suites, the owner's updater) does not fail the suite. The
    limit itself is never relaxed, and every attempt is printed."""
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
        if times[-1] < limit:
            break
    return times


def fifteen_game_runner(tmp_path):
    from test_mlb_runner import _two_game_setup, _runner     # noqa: PLC0415
    teams = SY.TEAMS
    t0 = SY.NOW + timedelta(hours=7)
    games = [(teams[2 * i], teams[2 * i + 1], t0 + timedelta(minutes=10 * i)) for i in range(15)]
    sg = [{"pk": 5000 + i, "away": a, "home": h, "start_utc": t,
           "probable": {a: f"{a[0] + a[1:].lower()} SP A", h: f"{h[0] + h[1:].lower()} SP B"}}
          for i, (a, h, t) in enumerate(games)]
    net = _two_game_setup(games=games, sched_games=sg)
    r = _runner(net, tmp_path, hist=SY.history(teams=tuple(SY.TEAMS)))
    r.S = 10000
    for job in ("lobby", "salaries", "context"):
        getattr(r, job)(SY.NOW)
    return r


def test_fifteen_game_project_under_20s(tmp_path, monkeypatch):
    """AC11: a 15-game project at S = 10,000 (synthetic league, fake network)."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    r = fifteen_game_runner(tmp_path)
    times = best_of(lambda: r.project(SY.NOW))
    print(f"15-game project: {', '.join(f'{t:.1f}' for t in times)} s")
    assert len({x["game_pk"] for x in r.rows[501]}) == 15
    assert min(times) < 20.0


# ── A4B-1: the faster paths give the same output as before ──────────────────
def _hash_free_equal(a, b, path="") -> None:
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _hash_free_equal(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _hash_free_equal(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), path
    else:
        assert a == b, path


def _rand_side(rng, S=None, exit_p=False):
    alpha = np.array([14, 4.5, 0.5, 3, 9, 22, 47.0])
    if S:
        bs = np.stack([rng.dirichlet(alpha, 9) for _ in range(4)])[rng.integers(0, 4, S)]
        bp = np.stack([rng.dirichlet(alpha, 9) for _ in range(4)])[rng.integers(0, 4, S)]
        sa, ss, bf = rng.uniform(0, 0.15, (S, 9)), rng.uniform(0.6, 0.85, (S, 9)), rng.uniform(18, 27, S)
    else:
        bs, bp = rng.dirichlet(alpha, 9), rng.dirichlet(alpha, 9)
        sa, ss, bf = rng.uniform(0, 0.15, 9), rng.uniform(0.6, 0.85, 9), float(rng.uniform(18, 27))
    ep = None
    if exit_p:
        ep = rng.dirichlet(np.ones(8) * 0.3 + np.array([0, 0, 0, 0, 0, 0, 0, 6.0]), 9)
        if S:
            ep = np.broadcast_to(ep, (S, 9, 8)).copy()
    return G.Side(bs, bp, sa, ss, bf, ep)


def _pin_4b(monkeypatch):
    """Wave 4c: the reference loop is the 4b sim; pin the F1 mechanics constants to the 4b values."""
    from pipeline.sports.mlb import calibrate as C
    for k in C.OPT:
        monkeypatch.setattr(G, k, C.WAVE4B[k])


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("exit_p", [False, True])
@pytest.mark.parametrize("seed", [0, 1])
def test_simulate_matches_the_reference_loop(batched, exit_p, seed, monkeypatch):
    """A4B-1: the live-row loop is bit-identical to the pre-change full-width loop
    (tests/fixtures/mlb/sim_reference.py): every output array, dtype and the outs log, with
    per-game and batched (per-scenario) inputs, with and without the B9d exit model.
    Wave 4c: the frozen reference carries the 4b mechanics constants, so the sim is pinned to them."""
    import sim_reference as REF
    _pin_4b(monkeypatch)
    S = 3000
    rng = np.random.default_rng(100 + seed)
    a, h = _rand_side(rng, S if batched else None, exit_p), _rand_side(rng, S if batched else None, exit_p)
    new = G.simulate(a, h, S, np.random.default_rng(900 + seed))
    old = REF.simulate(a, h, S, np.random.default_rng(900 + seed))
    assert new["innings"].max() >= 10                       # extra innings (and their runner on 2nd) covered
    _hash_free_equal(new, old)


def test_simulate_matches_the_reference_with_weak_hitting(monkeypatch):
    """Low scoring: long extra innings, the 13-inning tie rule and the walk-off path."""
    import sim_reference as REF
    _pin_4b(monkeypatch)
    weak = LG * np.array([0.5, 0.5, 0.5, 0.3, 0.5, 1.3, 1.0])
    weak[-1] = 0
    weak[-1] = 1 - weak.sum()
    s = lambda: _side(weak, bf=27)                         # noqa: E731
    new = G.simulate(s(), s(), 4000, np.random.default_rng(3))
    old = REF.simulate(s(), s(), 4000, np.random.default_rng(3))
    assert (new["innings"] == G.MAX_INNINGS).any()
    _hash_free_equal(new, old)


def _mlb_pool(n_games=8, seed=2, big="none"):
    from test_wave4b_framework import _mlb_rows
    from pipeline import sim
    from pipeline.sports import slots as S2
    rows = _mlb_rows(seed=seed, n_games=n_games, big_team=big)
    return sim.build_pool(rows, "classic", S2.spec("MLB", "classic"))


def test_mlb_fast_rules_match_the_generic_rules(monkeypatch):
    """A4B-1: `_mlb_rules_ok` gives `rules_ok`'s answer on random full and partial MLB lineups,
    for every stack / partial combination."""
    from pipeline import sim
    pool = _mlb_pool(n_games=3, seed=4, big="T0")
    rng = np.random.default_rng(8)
    n = len(pool.mu)
    cases = [rng.choice(n, size=int(rng.integers(1, 11)), replace=False).tolist() for _ in range(4000)]
    pb = pool.spec.bit("P")
    hit = [i for i in range(n) if not pool.code[i] & pb]
    pit = [i for i in range(n) if pool.code[i] & pb]
    for _ in range(1500):                    # lineups near the edges: stacks of 3-6 hitters, 2 P
        t = int(rng.integers(0, pool.n_team))
        th = [i for i in hit if pool.team[i] == t]
        k = int(rng.integers(3, 7))
        rest = rng.choice([i for i in hit if pool.team[i] != t], size=8 - min(k, len(th)), replace=False).tolist()
        cases.append(th[:k] + rest + rng.choice(pit, size=2, replace=False).tolist())
    got = {}
    for fast in (True, False):
        monkeypatch.setattr(sim, "_MLB_FAST", fast)
        got[fast] = [sim.rules_ok(lu, pool, stack=st, partial=pa) for lu in cases
                     for st in (True, False) for pa in (True, False)]
    assert got[True] == got[False]
    assert 0.05 < np.mean(got[True]) < 0.95                    # both answers occur


@pytest.mark.parametrize("n_games,big", [(8, "none"), (4, "T0")])
def test_mlb_fast_lineups_match_the_generic_search(monkeypatch, n_games, big):
    """A4B-1: with the MLB fast paths (`_pair_swaps_mlb`, `_mlb_rules_ok`) the best lineup of
    every simulated draw is the same as with the generic search."""
    from pipeline import sim
    pool = _mlb_pool(n_games=n_games, big=big)
    scores = sim.sample_scores(pool, 40, np.random.default_rng(6), {}).astype(np.float64)
    rules = {"max_per_team": 9, "min_salary": 0}
    got = {}
    for fast in (True, False):
        monkeypatch.setattr(sim, "_MLB_FAST", fast)
        got[fast] = [sim.best_lineup(sc, pool, rules) for sc in scores]
    assert got[True] == got[False] and all(lu is not None for lu in got[True])


def test_mlb_fast_pair_swaps_match_on_random_lineups(monkeypatch):
    """`_pair_swaps_mlb` vs `_pair_swaps` straight from random greedy lineups (before the single
    swaps), so improving pair swaps really occur."""
    from pipeline import sim
    pool = _mlb_pool(n_games=6, seed=5)
    rng = np.random.default_rng(12)
    scores = sim.sample_scores(pool, 60, rng, {}).astype(np.float64)
    ok = lambda lu: sim.rules_ok(lu, pool)                     # noqa: E731
    improved = 0
    for sc in scores:
        lu0 = sim._best_lineup(sc, pool, {"max_per_team": 9}, seed=None, rule_ok=None)
        if lu0 is None:
            continue
        lu0 = list(lu0)
        for a in rng.choice(len(lu0), size=3, replace=False).tolist():   # worsen 3 spots: same code, worst score
            same = [i for i in range(len(pool.mu)) if pool.code[i] == pool.code[lu0[a]] and i not in lu0]
            if same:
                lu0[a] = min(same, key=lambda i: (sc[i], i))
        perm = rng.permutation(len(lu0)).tolist()
        lu0 = [lu0[i] for i in perm]
        out = {}
        for fast in (True, False):
            monkeypatch.setattr(sim, "_MLB_FAST", fast)
            for ro in (None, ok):
                lu = list(lu0)
                out[(fast, ro is None)] = (sim._pair_swaps(lu, sc, pool, 9, rule_ok=ro), lu)
        assert out[(True, True)] == out[(False, True)] and out[(True, False)] == out[(False, False)]
        improved += out[(True, True)][0]
    assert improved >= 10
