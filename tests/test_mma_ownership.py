"""MMA ownership (W3.14 AC22): sums to 600 +/- 0.5, every fighter <= 80,
opponents' combined ownership <= 100, OUT fighters 0."""
import numpy as np
import pytest

from pipeline.sports.mma import ownership as O


def _rows(n_bouts=12, seed=4):
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_bouts):
        for j in range(2):
            proj = float(rng.uniform(40, 110)) * (1.6 if b == 0 and j == 0 else 1.0)
            sal = int(rng.integers(6500, 10000))
            rows.append({"name": f"F{b}{j}", "competition_id": f"F{b}0 vs F{b}1", "proj": proj, "mean": proj, "salary": sal,
                         "value": proj / sal * 1000, "p_win": 0.85 if j == 0 and b < 3 else 0.5,
                         "main_event": int(b >= n_bouts - 2), "status": ""})
    return rows


def test_sum_cap_and_pairs():
    rows = _rows()
    O.estimate(rows)
    assert sum(r["own"] for r in rows) == pytest.approx(600.0, abs=0.5)
    assert max(r["own"] for r in rows) <= 80.0 + 1e-6
    for b in range(12):
        assert rows[2 * b]["own"] + rows[2 * b + 1]["own"] <= 100.0 + 1e-6


def test_out_fighter_owns_zero():
    rows = _rows()
    rows[5]["status"] = "OUT"
    O.estimate(rows)
    assert rows[5]["own"] == 0.0
    assert sum(r["own"] for r in rows) == pytest.approx(600.0, abs=0.5)


def test_pair_cap_respreads():
    own = np.array([90.0, 60.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0])
    out = O.pair_cap(own * 600 / own.sum(), ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f"], 80.0)
    assert out.sum() == pytest.approx(600.0) and out[0] + out[1] <= 100.0 + 1e-6 and out.max() <= 80.0 + 1e-6
