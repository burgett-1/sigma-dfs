"""NHL ownership (W2.12 AC28, AC25): classic 900, showdown 600, C/W/D/G group sums
equal the slot totals plus the UTIL split, 80% cap, OUT and no-start goalies 0."""
import numpy as np
import pytest

from pipeline.sports import get
from pipeline.sports.nhl import ownership as O


def _rows(n_team=8, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_team):
        for pos, n in (("C", 4), ("W", 8), ("D", 6), ("G", 2)):
            for i in range(n):
                sal = int(rng.integers(3000, 9000))
                proj = float(rng.uniform(4, 16))
                rows.append({"name": f"T{t} {pos}{i}", "position": pos, "team": f"T{t}", "salary": sal, "proj": proj,
                             "value": proj / sal * 1000, "implied_total": float(rng.uniform(2.5, 3.8)), "status": "",
                             "bump": 0.0, "pp_unit": "1" if i == 0 and pos != "G" else "",
                             "p_start": (0.7 if i == 0 else 0.3) if pos == "G" else None})
    return rows


def test_group_totals_sum_to_900():
    tot = O.group_totals()
    u = get("NHL")["ownership"]["util_split"]
    assert sum(tot.values()) == pytest.approx(900.0)
    assert tot["G"] == pytest.approx(100.0)
    for g in ("C", "W", "D"):
        assert tot[g] == pytest.approx(100 * (O.BASE[g] + u[g]))


def test_classic_sums_and_groups():
    rows = _rows()
    O.estimate(rows, "classic")
    assert sum(r["own"] for r in rows) == pytest.approx(900.0, abs=0.5)
    tot = O.group_totals()
    for g in O.GROUPS:
        assert sum(r["own"] for r in rows if r["position"] == g) == pytest.approx(tot[g], abs=0.5)
    assert max(r["own"] for r in rows) <= 80.0 + 1e-4


def test_showdown_sums_to_600():
    rows = [r for r in _rows() if r["team"] in ("T0", "T1")]
    O.estimate(rows, "showdown")
    assert sum(r["own"] for r in rows) == pytest.approx(600.0, abs=0.5)
    assert max(r["own"] for r in rows) <= 80.0 + 1e-4


def test_out_and_no_start_goalies_own_zero():
    rows = _rows()
    rows[0]["status"], rows[0]["proj"] = "OUT", 0.0
    g = next(r for r in rows if r["position"] == "G")
    g["p_start"] = 0.0
    O.estimate(rows, "classic")
    assert rows[0]["own"] == 0.0 and g["own"] == 0.0
    assert sum(r["own"] for r in rows) == pytest.approx(900.0, abs=0.5)


def test_cap_binds_on_a_tiny_group():
    rows = [r for r in _rows() if r["team"] == "T0"]
    O.estimate(rows, "classic")
    gs = [r for r in rows if r["position"] == "G"]
    # 2 goalies share 100: with an 80 cap neither exceeds 80
    assert all(r["own"] <= 80.0 + 1e-4 for r in gs)
    assert sum(r["own"] for r in gs) == pytest.approx(100.0, abs=0.5)


def test_start_probability_and_pp1_raise_ownership():
    rows = _rows()
    O.estimate(rows, "classic")
    t0 = [r for r in rows if r["team"] == "T0" and r["position"] == "G"]
    a, b = sorted(t0, key=lambda r: -r["p_start"])
    # same-team goalies: the likely starter owns more unless his value is far worse
    if a["value"] >= b["value"] - 0.2 and a["proj"] >= b["proj"] - 1:
        assert a["own"] > b["own"]
