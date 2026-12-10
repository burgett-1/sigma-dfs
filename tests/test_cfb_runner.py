"""CFB runner jobs on the synthetic league (W2.12 AC32, AC33, AC35-37): an
independent DK-rules validator, QB-stack rule, 2-QB builds, implied correlations,
ownership totals, pruned pool, team join through the runner, no network."""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pipeline import config
from pipeline.config import SIM

FIX = Path(__file__).parent / "fixtures" / "cfb"
sys.path.insert(0, str(FIX))
import synthetic_cfb as C  # noqa: E402

from pipeline.sports.cfb import runner as R  # noqa: E402


@pytest.fixture
def small_sims(monkeypatch):
    for k, v in (("lineups", 120), ("sims", 3000), ("field_lineups", 300), ("portfolio_sims", 1000)):
        monkeypatch.setitem(SIM, k, v)


@pytest.fixture
def runner():
    C.seed_history()
    return R.CFBRunner(get_json=C.fake_get_json, get_text=C.fake_dk_text)


def _pass(r, now=C.NOW):
    for job in ("lobby", "salaries", "context"):
        getattr(r, job)(now)
    return r.project(now)


def _root():
    return Path(config.DATA_DIR) / "cfb"


def _csv(kind):
    return list(csv.DictReader(io.StringIO(C.salary_csv(kind))))


def classic_legal(ids, rows=None):
    by = {int(r["ID"]): r for r in rows or _csv("classic")}
    if len(ids) != 8 or len(set(ids)) != 8:
        return "size"
    ps = [by.get(int(i)) for i in ids]
    if any(p is None for p in ps):
        return "unknown id"
    pos = [p["Position"] for p in ps]
    if pos[:6] != ["QB", "RB", "RB", "WR", "WR", "WR"]:
        return f"order {pos}"
    if pos[6] not in ("RB", "WR") or pos[7] not in ("QB", "RB", "WR"):
        return "flex"
    if sum(int(p["Salary"]) for p in ps) > 50000:
        return "cap"
    if len({p["Game Info"].split(" ")[0] for p in ps}) < 2:
        return "games"
    return None


def _qb_stacked(ids, rows=None):
    by = {int(r["ID"]): r for r in rows or _csv("classic")}
    ps = [by[int(i)] for i in ids]
    return any(sum(1 for o in ps if o["TeamAbbrev"] == q["TeamAbbrev"] and o["Position"] == "WR") >= 1
               for q in ps if q["Position"] == "QB")


def test_team_join_and_projection(runner):
    _pass(runner)
    tm = json.loads((_root() / "state" / "team_map.json").read_text())
    assert len(tm) == 4 and tm["EPS@ZETU"]["home"] == "ZET"
    rows = runner.rows[C.CLASSIC_DG]
    assert all(r["team"] in {g[0] for g in C.GAMES} | {g[1] for g in C.GAMES} for r in rows)   # DK codes
    assert sum(1 for r in rows if r["proj"] > 0) > 0.8 * len(rows)
    meta = json.loads((_root() / "meta.json").read_text())
    assert meta.get("low_data") is True


def test_ownership_totals_and_prune(runner):
    _pass(runner)
    from pipeline.sports.cfb import ownership as O
    rows = runner.rows[C.CLASSIC_DG]
    assert sum(r["own"] for r in rows) == pytest.approx(800.0, abs=0.5)
    for p, tot in O.group_totals().items():
        assert sum(r["own"] for r in rows if r["position"].split("/")[0] == p) == pytest.approx(tot, abs=0.5)
    assert sum(r["own"] for r in runner.rows[C.SHOWDOWN_DG]) == pytest.approx(600.0, abs=0.5)
    pruned = runner.sim_rows(rows)
    assert len(pruned) <= 300 and all(r["proj"] >= 3.0 for r in pruned)


def test_classic_lineups_legal_and_qb_stacked(runner, small_sims):
    _pass(runner)
    res = runner.sim(C.NOW, {"slate_id": C.CLASSIC_DG, "phase": "fast", "req": "t"})
    assert res["sim_errors"] == []
    lu = json.loads((_root() / "lineups" / f"{C.CLASSIC_DG}.json").read_text())
    assert lu["slots"] == ["QB", "RB", "RB", "WR", "WR", "WR", "FLEX", "S-FLEX"]
    assert lu["lineups"]
    for x in lu["lineups"]:
        assert classic_legal(x["ids"]) is None, classic_legal(x["ids"])
        assert _qb_stacked(x["ids"])


def test_field_legal_and_two_qb_builds(runner):
    _pass(runner)
    from pipeline import sim
    from pipeline.sports import slots
    pool = sim.build_pool(runner.sim_rows(runner.rows[C.CLASSIC_DG]), "classic", slots.spec("CFB", "classic"),
                          runner.loadings())
    field = sim.sample_field(pool, 300, np.random.default_rng(1), runner.rules())
    assert len(field) >= 285
    for f in field:
        assert classic_legal([int(pool.ids[i]) for i in sim.slot_order(f, pool)]) is None
    lus = sim.generate_lineups(pool, 80, runner.rules(), {}, seed=3, exact=False)
    two = 0
    qb = pool.spec.bit("QB")
    for lu in lus:
        ids = [int(pool.ids[i]) for i in sim.slot_order(lu, pool)]
        assert classic_legal(ids) is None and _qb_stacked(ids)
        two += sum(1 for i in lu if pool.code[i] & qb) == 2
    assert two / len(lus) >= 0.20


def test_implied_qb_wr_correlations(runner):
    _pass(runner)
    from pipeline import sim
    from pipeline.sports import slots
    pool = sim.build_pool(runner.sim_rows(runner.rows[C.CLASSIC_DG]), "classic", slots.spec("CFB", "classic"),
                          runner.loadings())
    L = pool.load
    implied = L @ L.T
    names = pool.names
    qb = names.index("Alp Qb A")
    own_wr = names.index("Alp Wr A")
    opp_wr = names.index("Beta Wr A")
    assert 0.25 <= implied[qb, own_wr] <= 0.50
    assert 0.05 <= implied[qb, opp_wr] <= 0.20
    z = sim._factor_z(pool, 60000, np.random.default_rng(5))
    emp = np.corrcoef(z[:, [qb, own_wr, opp_wr]].T)
    assert abs(emp[0, 1] - implied[qb, own_wr]) <= 0.04
    assert abs(emp[0, 2] - implied[qb, opp_wr]) <= 0.04


def test_showdown_legal(runner, small_sims):
    pytest.importorskip("highspy")
    _pass(runner)
    runner.sim(C.NOW, {"slate_id": C.SHOWDOWN_DG, "phase": "fast", "req": "t"})
    lu = json.loads((_root() / "lineups" / f"{C.SHOWDOWN_DG}.json").read_text())
    rows = _csv("showdown")
    by = {int(r["ID"]): r for r in rows}
    flex = {r["Name"]: int(r["Salary"]) for r in rows if r["Roster Position"] == "UTIL"}
    assert lu["lineups"]
    for x in lu["lineups"]:
        ps = [by[int(i)] for i in x["ids"]]
        assert ps[0]["Roster Position"] == "CPT" and all(p["Roster Position"] == "UTIL" for p in ps[1:])
        assert len({p["Name"] for p in ps}) == 6
        assert int(ps[0]["Salary"]) == int(flex[ps[0]["Name"]] * 1.5)
        assert sum(int(p["Salary"]) for p in ps) <= 50000 and len({p["TeamAbbrev"] for p in ps}) == 2


def test_unmatched_game_excluded_with_health_note(runner):
    from pipeline import health
    board = C.scoreboard()
    board["events"] = board["events"][:3]
    runner.get_json = lambda u: board if "scoreboard" in u else C.fake_get_json(u)
    _pass(runner)
    rows = {r["name"]: r for r in runner.rows[C.CLASSIC_DG]}
    assert rows["Eta Qb A"]["proj"] == 0.0 and rows["Eta Qb A"]["own"] == 0.0
    assert health.snapshot("CFB")["CFB team join"]["ok"] is False


def test_published_files_carry_no_private_identifiers(runner):
    _pass(runner)
    blob = "".join(p.read_text(errors="ignore") for p in _root().rglob("*") if p.is_file() and p.suffix in (".json", ".csv"))
    assert "fakeuser" not in blob and "EntryId" not in blob
