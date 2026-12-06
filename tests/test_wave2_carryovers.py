"""Wave 1 carry-overs scheduled into Wave 2 (W2.8, W2.12 C13-C20), each behind a
registry switch whose legacy value (tests/fixtures/sports/legacy_overlay_46b8231.json)
restores 46b8231. Real-slate targets (N3/R4 on 157076, R6 vs owner exports) are
skip-if-absent; the measured values are in P3-3."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline import health, sports

OVERLAY = Path(__file__).parent / "fixtures" / "sports" / "legacy_overlay_46b8231.json"


@pytest.fixture
def legacy(monkeypatch):
    monkeypatch.setattr(sports, "REGISTRY", sports.load(overlay=str(OVERLAY)))


def test_overlay_pins_every_switch(legacy):
    n = sports.get("NFL")
    assert n["scoring"]["id"] == "nfl-v1" and n["field_version"] == 1
    assert n["ownership"]["showdown_split"] is False
    assert n["projection"]["sigma_refit"] is False and n["projection"]["early_prior"] is False
    assert (n.get("sim") or {}).get("fast") is None


def test_production_switches():
    """Wave 2 Round 1: F4 turns sigma_refit / early_prior off, and F2's re-measure on
    real 157076 missed the W2.8 targets, so production NFL showdown is back on the
    legacy (Wave 1) switches. Only the R6 scoring (nfl-v2) stays on."""
    n = sports.get("NFL")
    assert n["scoring"]["id"] == "nfl-v2"
    assert n["field_version"] == 1 and n["ownership"]["showdown_split"] is False
    assert n["projection"]["sigma_refit"] is False and n["projection"]["early_prior"] is False
    assert sports.load(overlay=str(OVERLAY))["sports"]["NBA"] == sports.REGISTRY["sports"]["NBA"]


@pytest.fixture
def split_on(monkeypatch):
    reg = sports.merge(sports.REGISTRY, {"sports": {"NFL": {"field_version": 2, "ownership": {"showdown_split": True}}}})
    monkeypatch.setattr(sports, "REGISTRY", reg)


# ── N1 ───────────────────────────────────────────────────────────────────────
def _nhl_rows():
    import sys
    sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "nhl"))
    import synthetic_nhl as H
    from pipeline.sports.nhl import runner as R
    H.seed_history()
    r = R.NHLRunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)
    for job in ("lobby", "salaries", "context"):
        getattr(r, job)(H.NOW)
    r.ctx = H.context()
    r.project(H.NOW)
    return r, H


def test_n1_field_guard_resets_when_filled(monkeypatch):
    from pipeline import sim
    r, H = _nhl_rows()
    rows = r.rows[H.CLASSIC_DG]
    from pipeline.sports import slots
    sp = slots.spec("NHL", "classic")
    health._status.clear()
    with health.scope("NHL"):
        real = sim.sample_field
        monkeypatch.setattr(sim, "sample_field", lambda pool, n, rng, rules: real(pool, n, rng, rules)[:n // 4])
        sim.build_slate_lineups(rows, r.rules(), {}, n_lineups=10, sims=200, field_size=200, exact=False,
                                spec=sp, loadings=r.loadings())
        assert health.snapshot("NHL")["Simulation field"]["ok"] is False
        monkeypatch.setattr(sim, "sample_field", real)
        sim.build_slate_lineups(rows, r.rules(), {}, n_lineups=10, sims=200, field_size=200, exact=False,
                                spec=sp, loadings=r.loadings())
        assert health.snapshot("NHL")["Simulation field"]["ok"] is True


def test_n1_nba_path_never_writes_the_key():
    import inspect
    from pipeline import sim
    src = inspect.getsource(sim.build_slate_lineups)
    assert 'if spec.sport != "NBA"' in src and src.index('if spec.sport != "NBA"') < src.index('"Simulation field"')


# ── N3 / R4 ───────────────────────────────────────────────────────────────────
def _showdown_rows(seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for team in ("AAA", "BBB"):
        for pos, n in (("QB", 2), ("RB", 3), ("WR", 5), ("TE", 2), ("K", 1), ("DST", 1)):
            for i in range(n):
                proj = float({"QB": 20, "RB": 11, "WR": 10, "TE": 6, "K": 7, "DST": 6}[pos] * (1.0 if i == 0 else 0.35)
                             * rng.uniform(0.85, 1.15))
                sal = int(2000 + proj * 450)
                rows.append({"name": f"{team} {pos}{i}", "position": pos, "team": team, "opp": "BBB" if team == "AAA" else "AAA",
                             "proj": proj, "salary": sal, "value": proj / sal * 1000, "status": "", "bump": 0.0})
    return rows


def test_n3_showdown_split_sums_and_qbs(split_on):
    from pipeline.sports.nfl import ownership as O
    rows = _showdown_rows()
    O.estimate(rows, "showdown")
    assert sum(r["own"] for r in rows) == pytest.approx(600.0, abs=0.5)
    assert sum(r["cpt_own"] for r in rows) == pytest.approx(100.0, abs=0.5)
    qbs = O.starting_qbs(rows)
    assert sum(r["own"] for r in rows if id(r) in qbs) >= 90.0


def test_n3_legacy_has_no_cpt_split(legacy):
    from pipeline.sports.nfl import ownership as O
    rows = _showdown_rows()
    O.estimate(rows, "showdown")
    assert sum(r["own"] for r in rows) == pytest.approx(600.0, abs=0.5)
    assert all("cpt_own" not in r for r in rows)


def test_field_version_switch(legacy):
    from pipeline import sim
    assert sim._field_version("NFL") == 1


def test_field_version_production():
    from pipeline import sim
    assert sim._field_version("NFL") == 1 and sim._field_version("NBA") == 1


def test_field_version_switch_on(split_on):
    from pipeline import sim
    assert sim._field_version("NFL") == 2


# ── F2: joint CPT + FLEX cap and the value-term price floor ─────────────────────
def test_f2_joint_cap_keeps_leg_totals_and_cap():
    from pipeline.sports.nfl import ownership as O
    cpt = np.array([60.0, 20.0, 10.0, 5.0, 5.0, 0, 0, 0, 0, 0])
    flex = np.array([70.0, 75.0, 79.0, 60.0, 50.0, 50.0, 40.0, 30.0, 26.0, 20.0])
    c, f = O.joint_cap(cpt, flex, 80.0)
    assert c.sum() == pytest.approx(100.0) and f.sum() == pytest.approx(500.0)
    assert (c + f).max() <= 80.0 + 1e-6 and (c >= -1e-9).all() and (f >= -1e-9).all()


def test_f2_split_never_above_80_and_price_floor(split_on):
    from pipeline.sports.nfl import ownership as O
    rows = _showdown_rows()
    rows[5].update(salary=200, proj=3.0, value=15.0)          # a $200 player: value term floored at $1,000
    O.estimate(rows, "showdown")
    assert max(r["own"] for r in rows) <= 80.0 + 1e-6
    assert sum(r["own"] for r in rows) == pytest.approx(600.0, abs=0.5)
    assert sum(r["cpt_own"] for r in rows) == pytest.approx(100.0, abs=0.5)
    assert O._floored([rows[5]])[0]["value"] == pytest.approx(3.0)


# ── R6 ───────────────────────────────────────────────────────────────────────
def _pa_frame():
    return pd.DataFrame({"game_id": ["g", "g"], "team": ["AAA", "BBB"], "opp": ["BBB", "AAA"],
                         "opp_points": [27.0, 10.0], "def_st_td": [0.0, 1.0]})


def test_r6_points_allowed_v2():
    from pipeline.sports.nfl import data as D
    pa = D._points_allowed(_pa_frame())
    assert list(pa) == [20.0, 10.0]          # AAA's opponent scored one D/ST TD: 27 - 7


def test_r6_points_allowed_legacy(legacy):
    from pipeline.sports.nfl import data as D
    assert list(D._points_allowed(_pa_frame())) == [27.0, 10.0]


# ── R8 ───────────────────────────────────────────────────────────────────────
def test_r8_fit_sigma_recovers_slope():
    from pipeline.sports.nfl import backtest as B
    from pipeline.sports.nfl import model as M
    rng = np.random.default_rng(1)
    mu = rng.uniform(150, 320, 4000)
    df = pd.DataFrame({"position": "QB", "pass_yds_mu": mu, "pass_yds": mu + rng.normal(0, 1, 4000) * (20 + 0.30 * mu),
                       "rush_yds_mu": np.nan, "rush_yds": 0.0, "rec_yds_mu": np.nan, "rec_yds": 0.0})
    out = B.fit_sigma(df)
    a, b = out["pass_yds"]
    prior_b = M.SIGMA["pass_yds"][1]
    assert b == pytest.approx(prior_b + B.SIGMA_SHRINK * (0.30 - prior_b), abs=0.03)


def test_r8_switches_read_from_registry(legacy):
    import inspect
    from pipeline.sports.nfl import model as M
    src = inspect.getsource(M.project)
    assert 'pcfg.get("sigma_refit")' in src and 'pcfg.get("early_prior")' in src
    assert sports.get("NFL")["projection"]["sigma_refit"] is False


# ── real-slate N3/R4 target (skip-if-absent) ────────────────────────────────────
DK_DIR = os.environ.get("ANALYST_DK_DIR", "")


@pytest.mark.skipif(not (DK_DIR and (Path(DK_DIR) / "sal_96_157076.csv").exists()), reason="no real 157076 file")
def test_real_157076_showdown_ships_legacy():
    """F2 re-measure missed the W2.8 targets (duplicates 92%, top lineup 27% with the
    split on), so production is the legacy field: own sums to 600, nothing above
    80, no cpt_own, full fill and spend >= $47,000. Targets move to Wave 3."""
    from pipeline import sim
    from pipeline.sources import draftkings as DK
    from pipeline.sports import slots
    from pipeline.sports.nfl import ownership as O
    s = DK.Slate(157076, "x", DK.parse_dt("2026-11-27T20:00:00Z"), 0, True, kind="showdown")
    DK.load_salary_csv(s, (Path(DK_DIR) / "sal_96_157076.csv").read_text(encoding="utf-8-sig"), "NFL")
    rows = [{**p, "position": p["position"].split("/")[0], "proj": max(0.5, float(p.get("dk_avg") or 0.5)),
             "mean": max(0.5, float(p.get("dk_avg") or 0.5)), "status": "", "bump": 0.0} for p in s.players]
    for r in rows:
        r["value"] = r["proj"] / max(r["salary"], 1) * 1000
    O.estimate(rows, "showdown")
    assert sum(r["own"] for r in rows) == pytest.approx(600.0, abs=0.5)
    assert max(r["own"] for r in rows) <= 80.0 + 1e-6 and all("cpt_own" not in r for r in rows)
    pool = sim.build_pool(rows, "showdown", slots.spec("NFL", "showdown"))
    field = sim.sample_field(pool, 10_000, np.random.default_rng(1), {})
    assert len(field) >= 9_500
    spend = [int(pool.cpt_sal[f[0]] + sum(pool.sal[j] for j in f[1:])) for f in field]
    assert np.median(spend) >= 47_000


def test_f2_cpt_own_published_only_with_the_split(split_on):
    from pipeline import config
    from pipeline.run import CSV_HEADER
    from pipeline.sports.nfl import data as D
    from pipeline.sports.nfl import runner as R
    from tests.fixtures.nfl import synthetic_nfl as N
    from tests.test_nfl_runner import _get_json, _pass
    D.save_history(N.history())
    r = R.NFLRunner(get_json=_get_json(), get_text=N.fake_dk_text)
    _pass(r)
    root = Path(config.DATA_DIR) / "nfl"
    sd = (root / "slates" / "900002.csv").read_text().splitlines()
    assert sd[0].split(",") == CSV_HEADER + ["CptOwn"]
    assert sum(float(x.split(",")[-1]) for x in sd[1:]) == pytest.approx(100.0, abs=0.5)
    assert (root / "slates" / "900001.csv").read_text().splitlines()[0].split(",") == CSV_HEADER
    proj = json.loads((root / "projections.json").read_text())
    assert any(p.get("cpt_own") for p in proj["players"])


def test_f2_no_cpt_column_in_production():
    from pipeline import config
    from pipeline.run import CSV_HEADER
    from pipeline.sports.nfl import data as D
    from pipeline.sports.nfl import runner as R
    from tests.fixtures.nfl import synthetic_nfl as N
    from tests.test_nfl_runner import _get_json, _pass
    D.save_history(N.history())
    r = R.NFLRunner(get_json=_get_json(), get_text=N.fake_dk_text)
    _pass(r)
    root = Path(config.DATA_DIR) / "nfl"
    assert (root / "slates" / "900002.csv").read_text().splitlines()[0].split(",") == CSV_HEADER
    assert all("cpt_own" not in p for p in json.loads((root / "projections.json").read_text())["players"])
