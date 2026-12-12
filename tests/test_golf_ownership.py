"""GOLF ownership (W3.14 AC33): sums to 600 +/- 0.5, every golfer <= 60, WD 0."""
import numpy as np
import pytest

from pipeline.sports.golf import ownership as O


def _rows(n=120):
    rng = np.random.default_rng(1)
    out = []
    for i in range(n):
        proj = float(80 - 0.4 * i + rng.normal(0, 3))
        sal = int(11000 - 40 * i)
        out.append({"name": f"G{i}", "salary": sal, "proj": proj, "mean": proj, "value": proj / sal * 1000,
                    "form": float(rng.random()), "p_win": max(0.0, 0.05 - i * 0.0005), "status": ""})
    return out


def test_ownership_sum_cap_wd():
    rows = _rows()
    rows[3]["status"] = "OUT"
    O.estimate(rows)
    assert sum(r["own"] for r in rows) == pytest.approx(600.0, abs=0.5)
    assert max(r["own"] for r in rows) <= 60.0 + 1e-6
    assert rows[3]["own"] == 0.0
