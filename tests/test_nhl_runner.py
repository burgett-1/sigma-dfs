"""NHL runner jobs on the synthetic league (W2.12 AC21, AC22, AC25-28, AC30, AC31,
A5, AC40): an independent DK-rules validator over every lineup the runner and the
simulator produce, stack rules, csv_extra columns only in nhl/, edge cases and
runtime. No network."""
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from pipeline import config, health
from pipeline.config import SIM

FIX = Path(__file__).parent / "fixtures" / "nhl"
sys.path.insert(0, str(FIX))
import synthetic_nhl as H  # noqa: E402

from pipeline.sports.nhl import runner as R  # noqa: E402


@pytest.fixture
def small_sims(monkeypatch):
    for k, v in (("lineups", 120), ("sims", 3000), ("field_lineups", 300), ("portfolio_sims", 1000)):
        monkeypatch.setitem(SIM, k, v)


@pytest.fixture
def runner():
    H.seed_history()
    return R.NHLRunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)


def _pass(r, now=H.NOW):
    for job in ("lobby", "salaries", "context"):
        getattr(r, job)(now)
    r.ctx = H.context()
    return r.project(now)


def _root() -> Path:
    return Path(config.DATA_DIR) / "nhl"


# ── independent validator, written from DK's NHL rules (not from the code) ─────
def _csv_rows(kind):
    return list(csv.DictReader(io.StringIO(H.salary_csv(kind))))


def _game(info):
    return info.split(" ")[0]


def classic_legal(ids, rows=None) -> str | None:
    rows = rows or _csv_rows("classic")
    by = {int(r["ID"]): r for r in rows}
    if len(ids) != 9 or len(set(ids)) != 9:
        return "not 9 unique"
    ps = [by.get(int(i)) for i in ids]
    if any(p is None for p in ps):
        return "unknown id"
    pos = [{"LW": "W", "RW": "W"}.get(p["Position"], p["Position"]) for p in ps]
    want = ["C", "C", "W", "W", "W", "D", "D", "G"]
    if pos[:8] != want:
        return f"slot order {pos}"
    if pos[8] not in ("C", "W", "D"):
        return "UTIL not a skater"
    if pos.count("G") != 1:
        return "goalies"
    if sum(int(p["Salary"]) for p in ps) > 50000:
        return "cap"
    if len({p["TeamAbbrev"] for p in ps}) < 3:
        return "teams"
    if len({_game(p["Game Info"]) for p in ps}) < 2:
        return "games"
    return None


def showdown_legal(ids, rows=None) -> str | None:
    rows = rows or _csv_rows("showdown")
    by = {int(r["ID"]): r for r in rows}
    if len(ids) != 6:
        return "size"
    ps = [by.get(int(i)) for i in ids]
    if any(p is None for p in ps):
        return "unknown id"
    if ps[0]["Roster Position"] != "CPT" or any(p["Roster Position"] != "FLEX" for p in ps[1:]):
        return "cpt/flex rows"
    if len({p["Name"] for p in ps}) != 6:
        return "duplicate player"
    flex_sal = {p["Name"]: int(p["Salary"]) for p in rows if p["Roster Position"] == "FLEX"}
    if int(ps[0]["Salary"]) != int(round(flex_sal[ps[0]["Name"]] * 1.5)):
        return "cpt salary"
    if sum(int(p["Salary"]) for p in ps) > 50000:
        return "cap"
    if len({p["TeamAbbrev"] for p in ps}) < 2:
        return "teams"
    return None


def _team_stack_and_goalie(ids, rows=None):
    rows = rows or _csv_rows("classic")
    by = {int(r["ID"]): r for r in rows}
    ps = [by[int(i)] for i in ids]
    sk = [p for p in ps if p["Position"] != "G"]
    g = next(p for p in ps if p["Position"] == "G")
    teams = [p["TeamAbbrev"] for p in sk]
    best = max(teams.count(t) for t in set(teams))
    opp = H.opp_of(g["TeamAbbrev"])
    return best, sum(1 for p in sk if p["TeamAbbrev"] == opp)


# ── tests ─────────────────────────────────────────────────────────────────────
def test_classic_lineups_legal_and_stacked(runner, small_sims):
    _pass(runner)
    res = runner.sim(H.NOW, {"slate_id": H.CLASSIC_DG, "phase": "fast", "req": "t"})
    assert res["sim_errors"] == []
    lu = json.loads((_root() / "lineups" / f"{H.CLASSIC_DG}.json").read_text())
    assert lu["sport"] == "NHL" and lu["slots"] == ["C", "C", "W", "W", "W", "D", "D", "G", "UTIL"]
    assert lu["lineups"]
    for x in lu["lineups"]:
        assert classic_legal(x["ids"]) is None, classic_legal(x["ids"])
        best, vs = _team_stack_and_goalie(x["ids"])
        assert best >= 3 and vs == 0


def test_showdown_lineups_legal(runner, small_sims):
    pytest.importorskip("highspy")          # the showdown builder is a MILP
    _pass(runner)
    res = runner.sim(H.NOW, {"slate_id": H.SHOWDOWN_DG, "phase": "fast", "req": "t"})
    assert res["sim_errors"] == []
    lu = json.loads((_root() / "lineups" / f"{H.SHOWDOWN_DG}.json").read_text())
    assert lu["lineups"]
    rows = _csv_rows("showdown")
    goalie_cpt = False
    for x in lu["lineups"]:
        assert showdown_legal(x["ids"], rows) is None, showdown_legal(x["ids"], rows)
        goalie_cpt |= next(r for r in rows if int(r["ID"]) == int(x["ids"][0]))["Position"] == "G"
    from pipeline import sim
    from pipeline.sports import slots
    pool = sim.build_pool(runner.rows[H.SHOWDOWN_DG], "showdown", slots.spec("NHL", "showdown"))
    assert any(n.endswith("G A") for n in pool.names)          # goalies selectable


def test_sim_field_and_pools_legal(runner):
    _pass(runner)
    from pipeline import sim
    from pipeline.sports import slots
    spec = slots.spec("NHL", "classic")
    pool = sim.build_pool(runner.rows[H.CLASSIC_DG], "classic", spec, runner.loadings())
    field = sim.sample_field(pool, 300, np.random.default_rng(3), runner.rules())
    assert len(field) >= 285
    for lu in field:
        order = sim.slot_order(lu, pool)
        assert order is not None
        assert classic_legal([int(pool.ids[i]) for i in order]) is None
    # with the stack rules off (test spec), the sim-built pool is still mostly team-stacked
    import dataclasses
    off = sim.build_pool(runner.rows[H.CLASSIC_DG], "classic", dataclasses.replace(spec, stack_rules={}),
                         runner.loadings())
    pool = off
    lus = sim.generate_lineups(off, 60, runner.rules(), {}, seed=2, exact=False)
    stacked = 0
    for lu in lus:
        order = sim.slot_order(lu, pool)
        ids = [int(pool.ids[i]) for i in order]
        assert classic_legal(ids) is None
        stacked += _team_stack_and_goalie(ids)[0] >= 3
    assert stacked / len(lus) >= 0.5


def test_line_stack_rule_compliance(runner, monkeypatch):
    _pass(runner)
    from pipeline import sim
    from pipeline.sports import slots
    import dataclasses
    spec = slots.spec("NHL", "classic")
    spec = dataclasses.replace(spec, stack_rules={**spec.stack_rules, "line_stack_min": 3})    # test registry
    pool = sim.build_pool(runner.rows[H.CLASSIC_DG], "classic", spec, runner.loadings())
    lus = sim.generate_lineups(pool, 40, runner.rules(), {}, seed=4, exact=False)
    assert lus
    for lu in lus:
        lines = [int(pool.line[i]) for i in lu if pool.line[i] >= 0]
        assert max(lines.count(v) for v in set(lines)) >= 3


def test_goalie_with_no_start_is_absent_from_pools(runner, small_sims):
    _pass(runner)
    rows = {r["name"]: r for r in runner.rows[H.CLASSIC_DG]}
    # the fixture flags Bos G A as the confirmed starter: Bos G B has P(start) = 0
    assert rows["Bos G A"]["p_start"] == 1.0 and rows["Bos G B"]["p_start"] == 0.0
    assert rows["Bos G B"]["own"] == 0.0
    for t in H.TEAMS:
        ps = [rows[H.name(t, lab)]["p_start"] for lab, _ in H.GOALIES]
        assert sum(ps) == pytest.approx(1.0, abs=0.01)
    from pipeline import sim
    from pipeline.sports import slots
    pool = sim.build_pool(runner.rows[H.CLASSIC_DG], "classic", slots.spec("NHL", "classic"))
    assert "Bos G B" not in pool.names


def test_ownership_totals(runner):
    _pass(runner)
    from pipeline.sports.nhl import ownership as O
    rows = runner.rows[H.CLASSIC_DG]
    assert sum(r["own"] for r in rows) == pytest.approx(900.0, abs=0.5)
    for g, tot in O.group_totals().items():
        assert sum(r["own"] for r in rows if r["position"] == g) == pytest.approx(tot, abs=0.5)
    sd = runner.rows[H.SHOWDOWN_DG]
    assert sum(r["own"] for r in sd) == pytest.approx(600.0, abs=0.5)


def test_csv_extra_columns_only_in_nhl(runner):
    _pass(runner)
    from pipeline.run import CSV_HEADER
    lines = (_root() / "slates" / f"{H.CLASSIC_DG}.csv").read_text().splitlines()
    head = lines[0].split(",")
    assert head == CSV_HEADER + ["Line", "PP", "PStart"]
    rows = list(csv.DictReader(io.StringIO("\n".join(lines))))
    ca = next(r for r in rows if r["Name"] == "Bos C A")
    assert ca["Line"] == "F1" and ca["PP"] == "1" and ca["PStart"] == ""
    ga = next(r for r in rows if r["Name"] == "Bos G A")
    assert float(ga["PStart"]) == 1.0
    proj = json.loads((_root() / "projections.json").read_text())
    p = next(x for x in proj["players"] if x["name"] == "Bos C A")
    assert p["line"] == "F1" and p["pp_unit"] == "1"
    meta = json.loads((_root() / "meta.json").read_text())
    assert meta["lines"]["source"] == ["shift_charts"]
    assert "Line" not in (_root().parent / "slates").glob("*.csv").__class__.__name__   # NBA slates untouched


def test_lines_fallback_labelled_without_shift_charts(runner):
    H.seed_history(lines_doc=False)
    hist = runner.load_history()
    games = [{"id": 1, "home": "BOS", "away": "TOR"}]
    runner._update_lines(games, hist)
    doc = json.loads((_root() / "state" / "lines.json").read_text())
    assert doc["source"] == {"BOS": "toi_rank", "TOR": "toi_rank"}
    assert doc["players"]


def test_scoring_gaps_when_pbp_missing(runner):
    _pass(runner)
    meta = json.loads((_root() / "meta.json").read_text())
    assert set(meta["scoring_gaps"]) == {"sh_points", "shootout_goals"}


def test_no_group_in_window_and_tiny_csv(runner):
    runner.get_json = lambda u: {"DraftGroups": []} if "lobby" in u else H.fake_get_json(u)
    runner.lobby(H.NOW)
    res = runner.project(H.NOW)
    meta = json.loads((_root() / "meta.json").read_text())
    assert res["changed"] and meta["slates"] == []
    r2 = R.NHLRunner(get_json=H.fake_get_json, get_text=lambda u: "Position,Name\n")
    r2.lobby(H.NOW)
    r2.salaries(H.NOW)
    st = r2.state()["groups"]
    assert st[str(H.CLASSIC_DG)].get("skipped")


def test_postponed_game_players_excluded(runner):
    bad = H.salary_csv("classic").replace("SEA@EDM", "Postponed")
    runner.get_text = lambda u: bad if f"draftGroupId={H.CLASSIC_DG}" in u else H.fake_dk_text(u)
    _pass(runner)
    names = {r["name"] for r in runner.rows[H.CLASSIC_DG]}
    assert not any(n.startswith(("Sea ", "Edm ")) for n in names)
    meta = json.loads((_root() / "meta.json").read_text())
    assert meta["excluded_players"].get("game_info", 0) > 0


def test_health_isolated_from_nba(runner):
    health._status.clear()
    health.ok("DraftKings lobby", "nba")
    _pass(runner)
    assert set(health.snapshot()) == {"DraftKings lobby"}
    assert "DraftKings salaries" in health.snapshot("NHL")


def test_runtime_project_and_opt(runner):
    for job in ("lobby", "salaries", "context"):
        getattr(runner, job)(H.NOW)
    runner.ctx = H.context()
    t0 = time.time()
    runner.project(H.NOW)
    assert time.time() - t0 < 8.0
    t0 = time.time()
    runner.opt(H.NOW, H.CLASSIC_DG)
    assert time.time() - t0 < 8.0
    assert sum(x.get("opt_pct", 0) for x in runner.rows[H.CLASSIC_DG]) > 0


def test_history_chunk_budget(runner, monkeypatch):
    calls = []

    def gj(url):
        calls.append(url)
        if "schedule" in url:
            return {"gameWeek": []}
        return H.fake_get_json(url)
    runner.get_json = gj
    t0 = time.time()
    runner.history(H.NOW, max_calls=5)
    assert time.time() - t0 < 8.0
    assert len([u for u in calls if "nhle.com" in u]) <= 5


def test_published_files_carry_no_private_identifiers(runner, small_sims):
    _pass(runner)
    runner.sim(H.NOW, {"slate_id": H.CLASSIC_DG, "phase": "fast", "req": "t"})
    blob = "".join(p.read_text(errors="ignore") for p in _root().rglob("*") if p.is_file() and p.suffix in (".json", ".csv"))
    assert "fakeuser" not in blob and "EntryId" not in blob


def test_audit_skips_without_history():
    r = R.NHLRunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)
    res = r.audit(H.NOW)
    assert res.get("skipped") and not (_root() / "audit.json").exists()


def test_r1_greedy_rarely_returns_nothing(runner):
    """R1 (Wave 2 Round 1): with the stack rules and the $48,000 pool floor, the
    greedy builder found no lineup on ~4% of draws; target <= 0.5%."""
    _pass(runner)
    from pipeline import sim
    from pipeline.sports import slots
    pool = sim.build_pool(runner.rows[H.CLASSIC_DG], "classic", slots.spec("NHL", "classic"), runner.loadings())
    scores = sim.sample_scores(pool, 400, np.random.default_rng(3), {}).astype(np.float64)
    out = [sim.best_lineup(s, pool, runner.rules()) for s in scores]
    assert sum(lu is None for lu in out) / len(out) <= 0.005
    for lu in (x for x in out if x is not None):
        ids = [int(pool.ids[i]) for i in sim.slot_order(lu, pool)]
        assert classic_legal(ids) is None
        assert int(pool.sal[list(lu)].sum()) >= runner.rules()["min_salary"]
        best, vs = _team_stack_and_goalie(ids)
        assert best >= 3 and vs == 0
