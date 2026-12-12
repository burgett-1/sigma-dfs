"""Wave 2 carry-overs scheduled into Wave 3 (W3.7, W3.14 AC35-AC38): the new NFL
switches (all off in production: the N3/R4 grid found no passing point, R8a / R8b
failed their criteria; P3-3 has the numbers), their mechanics, the 510ca32
overlay, and the NHL lines health warning (fake clock)."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from pipeline import health, sports

OV510 = Path(__file__).parent / "fixtures" / "sports" / "legacy_overlay_510ca32.json"


def test_production_switches_and_overlay():
    n = sports.get("NFL")
    o, p = n["ownership"], n["projection"]
    assert o["showdown_split"] is False and n["field_version"] == 1
    assert o["cpt_temperature"] == 1.0 and o["cpt_cap"] is None and o["field_gumbel_t"] == 1.0
    assert p["bonus_calibration"] is False and p["early_prior"] is False and p["sigma_refit"] is False
    legacy = sports.load(overlay=str(OV510))["sports"]["NFL"]
    for k in ("cpt_temperature", "cpt_cap", "field_gumbel_t", "showdown_split"):
        assert legacy["ownership"][k] == o[k]
    assert legacy["projection"]["bonus_calibration"] is False


@pytest.fixture
def split_on(monkeypatch):
    def apply(**own):
        reg = sports.merge(sports.REGISTRY, {"sports": {"NFL": {"field_version": 2,
                                                                "ownership": {"showdown_split": True, **own}}}})
        monkeypatch.setattr(sports, "REGISTRY", reg)
    return apply


def _rows():
    from tests.test_wave2_carryovers import _showdown_rows
    return _showdown_rows()


def test_cpt_temperature_and_cap(split_on):
    from pipeline.sports.nfl import ownership as O
    split_on()
    base = _rows()
    O.estimate(base, "showdown")
    split_on(cpt_temperature=2.0, cpt_cap=25)              # merged on top of the first overlay
    hot = _rows()
    O.estimate(hot, "showdown")
    cb, ch = np.array([r["cpt_own"] for r in base]), np.array([r["cpt_own"] for r in hot])
    assert ch.max() <= 25.0 + 1e-6 and ch.max() < cb.max()
    assert ch.sum() == pytest.approx(100.0, abs=0.5) and sum(r["own"] for r in hot) == pytest.approx(600.0, abs=0.5)
    assert max(r["own"] for r in hot) <= 80.0 + 1e-6


def test_field_gumbel_temperature(split_on):
    from pipeline import sim
    split_on(field_gumbel_t=1.5)
    assert sim._field_gumbel_t("NFL") == 1.5
    split_on(field_gumbel_t=1.0)
    assert sim._field_gumbel_t("NFL") == 1.0


def test_pav_and_calibration_error():
    from pipeline.sports.nfl import backtest as B
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    kx, ky = B.pav(x, y)
    assert all(b >= a for a, b in zip(ky, ky[1:])) and ky[-1] == 1.0
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 0.6, 5000)
    yy = (rng.random(5000) < p).astype(float)
    assert B.calibration_error(p, yy) < 0.03
    assert B.calibration_error(p, (rng.random(5000) < p * 0.5).astype(float)) > 0.05
    assert B.calibration_error(p[:100], yy[:100]) is None          # no decile with n >= 150


def test_bonus_expectation_with_calibration():
    from pipeline.sports.nfl import model as M
    raw = M.bonus_expectation(280.0, "pass_yds", 300, 3.0)
    cal = M.bonus_expectation(280.0, "pass_yds", 300, 3.0, cal={"pass_yds": {"x": [0.0, 1.0], "y": [0.0, 0.5]}})
    assert cal == pytest.approx(raw / 2, rel=1e-6)


def test_nhl_lines_health_warns_after_24h_and_clears():
    import sys
    sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "nhl"))
    import synthetic_nhl as H
    from pipeline.sports.nhl import runner as R
    H.seed_history(lines_doc=False)
    r = R.NHLRunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)
    hist = r.load_history()
    t0 = datetime(2026, 11, 28, 12, tzinfo=timezone.utc)
    health._scoped.clear()
    with health.scope("NHL"):
        r._lines_health({"BOS": "toi_rank"}, hist, t0)
        assert "NHL lines" not in health.snapshot("NHL")
        r._lines_health({"BOS": "toi_rank"}, hist, t0 + timedelta(hours=25))
        assert health.snapshot("NHL")["NHL lines"]["ok"] is False
        r._lines_health({"BOS": "shift_charts"}, hist, t0 + timedelta(hours=26))
        assert "NHL lines" not in health.snapshot("NHL")
        assert "lines_fallback_since" not in r.state()
        r._lines_health({"BOS": "shift_charts"}, hist, t0 + timedelta(hours=27))      # fine: nothing written
        assert "NHL lines" not in health.snapshot("NHL")
