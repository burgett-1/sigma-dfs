"""GOLF runner on the synthetic league (W3.14 AC26, AC31, AC33, AC34): an
independent DK-rules validator, csv extras, banks, ownership, thin data / not
modelled / WD, and runtime. No network."""
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from pipeline import config
from pipeline.config import SIM

FIX = Path(__file__).parent / "fixtures" / "golf"
sys.path.insert(0, str(FIX))
import synthetic_golf as H  # noqa: E402

from pipeline.sports.golf import runner as R  # noqa: E402


@pytest.fixture
def small(monkeypatch):
    for k, v in (("lineups", 100), ("sims", 3000), ("field_lineups", 300), ("portfolio_sims", 1000)):
        monkeypatch.setitem(SIM, k, v)


@pytest.fixture
def runner():
    H.seed_history()
    return R.GolfRunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)


def _pass(r, now=H.NOW):
    for job in ("lobby", "salaries", "context"):
        getattr(r, job)(now)
    return r.project(now)


def _root():
    return Path(config.DATA_DIR) / "golf"


def legal(ids, text=None) -> str | None:
    rows = {int(r["ID"]): r for r in csv.DictReader(io.StringIO(text or H.salary_csv()))}
    if len(ids) != 6 or len(set(ids)) != 6:
        return "size"
    if any(int(i) not in rows for i in ids):
        return "unknown id"
    if sum(int(rows[int(i)]["Salary"]) for i in ids) > 50000:
        return "cap"
    return None


def test_project_outputs(runner):
    t0 = time.time()
    _pass(runner)
    assert time.time() - t0 < 10.0 + 10.0                     # project < 10 s (dev Mac) plus test overhead
    rows = runner.rows[H.CLASSIC_DG]
    assert sum(r["own"] for r in rows) == pytest.approx(600.0, abs=0.5)
    assert max(r["own"] for r in rows) <= 60.0 + 1e-6
    top = max(rows, key=lambda r: r["proj"])
    assert top["p_cut"] > 0.6 and top["p_win"] > 0.0
    head = (_root() / "slates" / f"{H.CLASSIC_DG}.csv").read_text().splitlines()[0]
    assert head.endswith("PCut,PTop10,PTop20,PWin,Wave,Tee,Modelled")
    bank = json.loads((_root() / "banks" / f"{H.CLASSIC_DG}.json").read_text())
    assert bank["K"] == 2000 and len(bank["players"]) == 120
    meta = json.loads((_root() / "meta.json").read_text())
    assert meta["modelled"] is True and "limits" in meta


def test_lineups_and_field_legal(runner, small):
    _pass(runner)
    assert runner.sim(H.NOW, {"slate_id": H.CLASSIC_DG, "phase": "fast", "req": "t"})["sim_errors"] == []
    lu = json.loads((_root() / "lineups" / f"{H.CLASSIC_DG}.json").read_text())
    assert lu["lineups"] and all(legal(x["ids"]) is None for x in lu["lineups"])
    from pipeline import sim
    from pipeline.sports import slots
    pool = sim.build_pool(runner.rows[H.CLASSIC_DG], "classic", slots.spec("GOLF", "classic"),
                          bank=runner.bank_for(H.CLASSIC_DG))
    field = sim.sample_field(pool, 300, np.random.default_rng(1), runner.rules())
    assert len(field) >= 285 and all(legal([int(pool.ids[i]) for i in f]) is None for f in field)


def test_opt_from_bank(runner):
    _pass(runner)
    runner.opt(H.NOW, H.CLASSIC_DG)
    assert sum(r["opt_pct"] for r in runner.rows[H.CLASSIC_DG]) == pytest.approx(600.0, abs=1.0)


def test_wd_and_low_history(runner):
    runner.get_text = lambda u: H.salary_csv(statuses={H.name(0): "WD"}, extra_unknown=0)
    _pass(runner)
    rows = {r["name"]: r for r in runner.rows[H.CLASSIC_DG]}
    assert rows[H.name(0)]["proj"] == 0 and rows[H.name(0)]["own"] == 0


def test_not_modelled_when_field_does_not_join(runner):
    runner.get_text = lambda u: H.salary_csv().replace("Golfer", "Pro")       # nobody joins the ESPN PGA field
    _pass(runner)
    rows = runner.rows[H.CLASSIC_DG]
    assert all(r["proj"] == 0 for r in rows)
    meta = json.loads((_root() / "meta.json").read_text())
    assert meta["modelled"] is False and "Not modelled" in meta["note"]
    assert not (_root() / "banks" / f"{H.CLASSIC_DG}.json").exists()


def test_unknown_golfers_in_a_modelled_field(runner):
    runner.get_text = lambda u: H.salary_csv(extra_unknown=6)
    _pass(runner)
    rows = runner.rows[H.CLASSIC_DG]
    unknown = [r for r in rows if r["name"].startswith("Unknown")]
    assert len(unknown) == 6 and all(r["proj"] == 0 for r in unknown)
