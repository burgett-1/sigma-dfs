"""MMA win probability and model features (W3.14 AC21, AC25): exact de-vig,
the salary-implied fallback (monotone in the salary gap), k refitted when odds and
salaries exist, odds parsing, Odds API pairs, and history features."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from pipeline.sports.mma import data as D
from pipeline.sports.mma import model as M

FIX = Path(__file__).parent / "fixtures" / "mma"
sys.path.insert(0, str(FIX))
import synthetic_mma as H  # noqa: E402


def test_devig_exact():
    a, b = D.american_to_prob(-200), D.american_to_prob(170)
    assert a == pytest.approx(2 / 3) and b == pytest.approx(100 / 270)
    pa, pb = D.devig(a, b)
    assert pa + pb == pytest.approx(1.0, abs=1e-12) and pa == pytest.approx(a / (a + b), abs=1e-12)
    assert D.american_to_prob(0) is None and D.american_to_prob("x") is None


def test_bout_odds_from_espn_shape():
    b = D.bouts(H.scoreboard(odds=True))[0]
    pa, pb = D.bout_odds(b)
    assert pa > pb and pa + pb == pytest.approx(1.0)


def test_salary_fallback_monotone():
    ps = [M.salary_p(8000 + d, 8000) for d in range(-3000, 3001, 500)]
    assert all(b > a for a, b in zip(ps, ps[1:]))
    assert M.salary_p(8000, 8000) == pytest.approx(0.5)


def test_k_refit_recovers_market():
    true_k = 1.4
    pairs = [(s, 8000, M.salary_p(s, 8000, true_k)) for s in range(6500, 10000, 300)]
    assert M.refit_k(pairs) == pytest.approx(true_k, abs=0.06)
    assert M.refit_k(pairs[:2]) == M.SALARY_K               # too few bouts: default


def test_odds_api_pairs():
    doc = [{"bookmakers": [{"markets": [{"key": "h2h", "outcomes": [{"name": "Fighter Aa", "price": -150},
                                                                      {"name": "Fighter Ab", "price": 130}]}]}]}]
    out = D.odds_api_pairs(doc)
    (k, (pa, pb)), = out.items()
    assert pa + pb == pytest.approx(1.0) and pa > pb


def test_features_and_bout_params():
    hist = D.frame(H.history_rows())
    F = M.Features(hist, "2026-12-12")
    a, b = H.fid(0), H.fid(3)
    par = M.bout_params(F, {"fighter_id": a}, {"fighter_id": b}, 0.6, 3, "Lightweight")
    for k in ("method_a", "method_b"):
        assert sum(par[k]) == pytest.approx(1.0) and min(par[k]) >= 0
    assert sum(par["round_share"][:3]) > 0.99
    assert all(v >= 0 for v in par["rate_a"].values())
    assert F.n_fights(a) >= 2 and F.n_fights("unknown") == 0
    p = M.elo_p(F, a, b)
    assert 0 < p < 1 and M.elo_p(F, b, a) == pytest.approx(1 - p)


def test_better_fighters_rate_higher():
    hist = D.frame(H.history_rows())
    F = M.Features(hist, "2026-12-12")
    best = max(range(H.N_FIGHTERS), key=H.skill)
    worst = min(range(H.N_FIGHTERS), key=H.skill)
    assert M.elo_p(F, H.fid(best), H.fid(worst)) > 0.5
    assert math.isfinite(np.mean(list(F.elo.values())))
