"""Analyst (Phase 3, Wave 2): independent checks of NHL and CFB.

The validators below read the raw DK salary CSV and apply DraftKings' rules as the
plan states them (W2.2), not the code under test:
- NHL classic: C C W W W D D G UTIL in order, every slot label one of the player's
  Roster Position tokens (so UTIL is skaters-only, G only in G), 9 unique, <= $50k,
  >= 3 teams, >= 2 games; registry stack rules: >= 3 skaters from one team and no
  skater facing the lineup's goalie.
- Showdown (NHL FLEX / CFB UTIL): CPT row + 5 flex rows, captain not repeated,
  CPT salary 1.5x his flex row, <= $50k, both teams.
- CFB classic: QB RB RB WR WR WR FLEX S-FLEX by Roster Position tokens, <= $50k,
  >= 2 games, >= 1 QB stacked with a same-team WR/RB? (registry: WR or TE; CFB has
  no TE, so WR).
Scoring cases are worked by hand from the DK NHL rules in W2.2. Synthetic ids only.
"""
from __future__ import annotations

import csv
import io
import os
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from pipeline import config, sim
from pipeline.config import SIM
from pipeline.sports import scoring, slots

FIXN = Path(__file__).parent / "fixtures" / "nhl"
FIXC = Path(__file__).parent / "fixtures" / "cfb"
sys.path.insert(0, str(FIXN))
sys.path.insert(0, str(FIXC))
import synthetic_nhl as H  # noqa: E402
import synthetic_cfb as CF  # noqa: E402

NHL_ORDER = ["C", "C", "W", "W", "W", "D", "D", "G", "UTIL"]
CFB_ORDER = ["QB", "RB", "RB", "WR", "WR", "WR", "FLEX", "S-FLEX"]


@pytest.fixture(autouse=True)
def _scoped_health():
    from pipeline import health
    with health.scope("NHL"):
        yield


class DK:
    def __init__(self, text: str):
        self.by = {}
        for r in csv.DictReader(io.StringIO(text.lstrip("﻿"))):
            if not (r.get("ID") or "").strip().isdigit():
                continue
            gi = r["Game Info"].split(" ")[0]
            away, _, home = gi.partition("@")
            t = r["TeamAbbrev"].strip()
            self.by[int(r["ID"])] = {"pos": r["Position"].strip(), "slots": set(r["Roster Position"].split("/")),
                                     "sal": int(r["Salary"]), "team": t, "opp": home if t == away else away,
                                     "game": gi, "name": r["Name"].strip()}

    def person(self, i):
        return (self.by[i]["name"], self.by[i]["team"])


def nhl_classic_violations(ids, f: DK, stack=True):
    ids = [int(i) for i in ids]
    if len(ids) != 9 or len(set(ids)) != 9 or any(i not in f.by for i in ids):
        return ["size/ids"]
    P = [f.by[i] for i in ids]
    v = [f"{p['pos']} in {s}" for p, s in zip(P, NHL_ORDER) if s not in p["slots"]]
    if sum("G" in p["slots"] for p in P) != 1:
        v.append("goalie count")
    if sum(p["sal"] for p in P) > 50_000:
        v.append("cap")
    if len({p["team"] for p in P}) < 3:
        v.append("teams<3")
    if len({p["game"] for p in P}) < 2:
        v.append("games<2")
    g = next((p for p in P if "G" in p["slots"]), None)
    sk = [p for p in P if "G" not in p["slots"]]
    if g and any(p["team"] == g["opp"] for p in sk):
        v.append("skater faces own goalie")
    if stack and max(Counter(p["team"] for p in sk).values()) < 3:
        v.append("no 3-skater stack")
    return v


def showdown_violations(ids, f: DK, flex_label="FLEX"):
    ids = [int(i) for i in ids]
    if len(ids) != 6 or len(set(ids)) != 6 or any(i not in f.by for i in ids):
        return ["size/ids"]
    P = [f.by[i] for i in ids]
    v = []
    if "CPT" not in P[0]["slots"] or any(flex_label not in p["slots"] for p in P[1:]):
        v.append("slot rows")
    if len({f.person(i) for i in ids}) != 6:
        v.append("captain repeated")
    flex = {f.person(i): p["sal"] for i, p in f.by.items() if flex_label in p["slots"]}
    if P[0]["sal"] != round(1.5 * flex.get(f.person(ids[0]), -1)):
        v.append("CPT salary")
    if sum(p["sal"] for p in P) > 50_000:
        v.append("cap")
    if len({p["team"] for p in P}) < 2:
        v.append("one team")
    return v


def cfb_classic_violations(ids, f: DK, stack=True):
    ids = [int(i) for i in ids]
    if len(ids) != 8 or len(set(ids)) != 8 or any(i not in f.by for i in ids):
        return ["size/ids"]
    P = [f.by[i] for i in ids]
    v = [f"{p['pos']} in {s}" for p, s in zip(P, CFB_ORDER) if s not in p["slots"]]
    if any(p["pos"] not in ("QB", "RB", "WR") for p in P):
        v.append("non QB/RB/WR")
    if sum(p["sal"] for p in P) > 50_000:
        v.append("cap")
    if len({p["game"] for p in P}) < 2:
        v.append("games<2")
    qbs = [p for p in P if p["pos"] == "QB"]
    if stack and not any(any(o is not q and o["team"] == q["team"] and o["pos"] == "WR" for o in P) for q in qbs):
        v.append("no QB stack")
    return v


def test_validators_flag_bad_lineups():
    f = DK(H.salary_csv("classic"))
    by = {}
    for i, p in f.by.items():
        by.setdefault((p["team"], p["pos"] if p["pos"] in ("C", "D", "G") else "W"), []).append(i)
    good = [by[("BOS", "C")][0], by[("BOS", "C")][1], by[("BOS", "W")][0], by[("EDM", "W")][5], by[("PIT", "W")][5],
            by[("EDM", "D")][4], by[("PIT", "D")][4], by[("VGK", "G")][1], by[("PIT", "C")][3]]
    assert nhl_classic_violations(good, f) == [], nhl_classic_violations(good, f)
    g_in_util = good[:8] + [by[("PIT", "G")][1]]
    assert any("UTIL" in x for x in nhl_classic_violations(g_in_util, f))
    faces = good[:7] + [by[("TOR", "G")][1]] + good[8:]                 # TOR goalie faces the BOS skaters
    assert "skater faces own goalie" in nhl_classic_violations(faces, f)
    two_teams = [by[("BOS", "C")][0], by[("BOS", "C")][1], by[("BOS", "W")][0], by[("BOS", "W")][1],
                 by[("EDM", "W")][5], by[("EDM", "D")][4], by[("EDM", "D")][5], by[("EDM", "G")][1], by[("BOS", "D")][5]]
    assert "teams<3" in nhl_classic_violations(two_teams, f)


# ─────────────────────────────────────────────────────────────────────────────
# NHL: runner-projected synthetic slate
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def nhl(tmp_path_factory):
    from pipeline import health
    from pipeline.sports.nhl import runner as R
    tmp = tmp_path_factory.mktemp("an-nhl")
    old = config.DATA_DIR
    config.DATA_DIR = tmp
    try:
        with health.scope("NHL"):
            H.seed_history()
            r = R.NHLRunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)
            for job in ("lobby", "salaries", "context"):
                getattr(r, job)(H.NOW)
            r.ctx = H.context()
            r.project(H.NOW)
        return {k: [dict(x) for x in v] for k, v in r.rows.items()}, r.rules(), r
    finally:
        config.DATA_DIR = old


def _sp(kind):
    return slots.spec("NHL", kind)


def test_nhl_fast_lineups_field_greedy_legal(nhl, monkeypatch):
    rows, rules, _ = nhl
    f = DK(H.salary_csv("classic"))
    monkeypatch.setitem(SIM, "portfolio_sims", 1500)
    res = sim.build_slate_lineups([dict(r) for r in rows[H.CLASSIC_DG]], rules, {}, n_lineups=150, sims=4000,
                                  field_size=300, seed=4, exact=False, kind="classic", spec=_sp("classic"))
    assert res["slots"] == NHL_ORDER and len(res["lineups"]) >= 50
    bad = [(lu["ids"], nhl_classic_violations(lu["ids"], f)) for lu in res["lineups"] if nhl_classic_violations(lu["ids"], f)]
    assert not bad, bad[:3]
    pool = sim.build_pool([dict(r) for r in rows[H.CLASSIC_DG]], "classic", _sp("classic"))
    field = sim.sample_field(pool, 400, np.random.default_rng(2), rules)
    fb = [nhl_classic_violations([int(pool.ids[i]) for i in sim.slot_order(lu, pool)], f, stack=False) for lu in field]
    assert len(field) >= 300 and not any(fb), [x for x in fb if x][:3]
    misses = 0
    for s in sim.sample_scores(pool, 200, np.random.default_rng(3), {}).astype(float):
        lu = sim.best_lineup(s, pool, rules)
        if lu is None:                     # W2 finding: greedy gives up on ~4% of NHL draws (exact solves them)
            misses += 1
            continue
        assert nhl_classic_violations([int(pool.ids[i]) for i in sim.slot_order(lu, pool)], f) == []
    assert misses <= 0.10 * 200, misses


def test_nhl_opt_rates_by_position(nhl):
    from pipeline import ownership
    rows, rules, _ = nhl
    work = [dict(r) for r in rows[H.CLASSIC_DG]]
    ownership.optimal_rates(work, "classic", rules, None, sims=150, spec=_sp("classic"))
    tot = Counter()
    for r in work:
        tot[r["position"]] += r["opt_pct"]
    assert abs(sum(tot.values()) - 900) < 1e-6 and abs(tot["G"] - 100) < 1e-6
    assert 200 - 1e-6 <= tot["C"] <= 300 + 1e-6 and 300 - 1e-6 <= tot["W"] <= 400 + 1e-6
    assert 200 - 1e-6 <= tot["D"] <= 300 + 1e-6


def test_nhl_exact_and_showdown_legal(nhl, monkeypatch):
    pytest.importorskip("highspy")
    rows, rules, _ = nhl
    monkeypatch.setitem(SIM, "portfolio_sims", 1500)
    f, sdf = DK(H.salary_csv("classic")), DK(H.salary_csv("showdown"))
    res = sim.build_slate_lineups([dict(r) for r in rows[H.CLASSIC_DG]], rules, {}, n_lineups=100, sims=3000,
                                  field_size=200, exact=True, kind="classic", spec=_sp("classic"))
    assert res["lineups"] and not [x for lu in res["lineups"] for x in nhl_classic_violations(lu["ids"], f)]
    sd_rows = [dict(r) for r in rows[H.SHOWDOWN_DG]]
    for r in sd_rows:                                              # make a goalie the best value
        if r["position"] == "G" and r.get("p_start", 1) > 0.5:
            r["mean"] = r["proj"] = 40.0
    for exact in (False, True):
        res = sim.build_slate_lineups(sd_rows, rules, {}, n_lineups=80, sims=3000, field_size=300, exact=exact,
                                      kind="showdown", spec=_sp("showdown"))
        assert res["lineups"] and not [x for lu in res["lineups"] for x in showdown_violations(lu["ids"], sdf)]
        assert any(sdf.by[i]["pos"] == "G" for lu in res["lineups"] for i in lu["ids"])
        assert res.get("field_size", 0) >= 0.95 * 300


def test_nhl_showdown_captain_scores_1_5x(nhl):
    rows, _, _ = nhl
    pool = sim.build_pool([dict(r) for r in rows[H.SHOWDOWN_DG]], "showdown", _sp("showdown"))
    pool.q = None
    pool.p_play[:] = 1.0
    lu = tuple(int(i) for i in np.argsort(-pool.mu)[:6])
    res = sim.run_contest(pool, [lu], [], 40_000, {}, seed=2)
    want = 1.5 * pool.mu[lu[0]] + pool.mu[list(lu[1:])].sum()
    assert abs(res["mean"][0] / want - 1) < 0.02


def test_nhl_ownership_totals_and_goalies(nhl):
    rows, _, r = nhl
    c = rows[H.CLASSIC_DG]
    tot = Counter()
    for x in c:
        tot[x["position"]] += x["own"]
    assert abs(sum(tot.values()) - 900) < 0.5 and abs(tot["G"] - 100) < 0.5
    assert max(x["own"] for x in c) <= 80 + 1e-9
    assert all(x["own"] == 0 for x in c if x["position"] == "G" and x.get("p_start", 1) == 0)
    by_team = Counter()
    for x in c:
        if x["position"] == "G":
            by_team[x["team_dk"]] += x.get("p_start", 0)
    assert all(abs(v - 1) <= 0.01 for v in by_team.values()), by_team
    s = rows[H.SHOWDOWN_DG]
    assert abs(sum(x["own"] for x in s) - 600) < 0.5


# ─────────────────────────────────────────────────────────────────────────────
# NHL scoring, hand-computed from the DK rules (W2.2)
# ─────────────────────────────────────────────────────────────────────────────
SK = scoring.table_for("NHL", "C")
GO = scoring.table_for("NHL", "G")


@pytest.mark.parametrize("line,pts", [
    ({"g": 2, "a": 0, "sog": 4, "blk": 2, "pts": 2}, 17 + 6 + 2.6),                 # 25.6: no bonus
    ({"g": 3, "a": 0, "sog": 4, "blk": 0, "pts": 3}, 25.5 + 6 + 3 + 3),              # hat trick + 3 points
    ({"g": 0, "a": 0, "sog": 5, "blk": 0, "pts": 0}, 7.5 + 3),                       # 5 SOG
    ({"g": 0, "a": 0, "sog": 0, "blk": 3, "pts": 0}, 3.9 + 3),                       # 3 blocks
    ({"g": 0, "a": 3, "sog": 1, "blk": 0, "pts": 3}, 15 + 1.5 + 3),                  # 3 assists
    ({"g": 3, "a": 1, "sog": 6, "blk": 3, "pts": 4}, 25.5 + 5 + 9 + 3.9 + 12),       # all four bonuses
    ({"g": 1, "a": 1, "sog": 2, "blk": 0, "pts": 2, "sh_pts": 2}, 8.5 + 5 + 3 + 4),  # SH goal + SH assist
    ({"g": 0, "a": 0, "sog": 0, "blk": 0, "pts": 0, "so_g": 1}, 1.5),                # shootout goal only
])
def test_nhl_skater_hand_cases(line, pts):
    assert scoring.score(line, SK) == pytest.approx(pts, abs=0.005)


@pytest.mark.parametrize("line,pts", [
    ({"win": 1, "sv": 30, "ga": 2}, 6 + 21 - 7),
    ({"win": 0, "sv": 34, "ga": 4}, 23.8 - 14),
    ({"win": 0, "sv": 35, "ga": 4}, 24.5 - 14 + 3),
    ({"otl": 1, "sv": 28, "ga": 3}, 2 + 19.6 - 10.5),
    ({"win": 1, "sv": 31, "ga": 0, "shutout": 1}, 6 + 21.7 + 4),
    ({"win": 1, "sv": 12, "ga": 0, "shutout": 0}, 6 + 8.4),                             # shared-net: no SO bonus
])
def test_nhl_goalie_hand_cases(line, pts):
    assert scoring.score(line, GO) == pytest.approx(pts, abs=0.005)


# ─────────────────────────────────────────────────────────────────────────────
# CFB (enabled:false, still tested so it can be switched on)
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def cfb(tmp_path_factory):
    from pipeline import health
    from pipeline.sports.cfb import runner as R
    tmp = tmp_path_factory.mktemp("an-cfb")
    old = config.DATA_DIR
    config.DATA_DIR = tmp
    try:
        with health.scope("CFB"):
            CF.seed_history()
            r = R.CFBRunner(get_json=CF.fake_get_json, get_text=CF.fake_dk_text)
            for job in ("lobby", "salaries", "context"):
                getattr(r, job)(CF.NOW)
            r.project(CF.NOW)
        return {k: [dict(x) for x in v] for k, v in r.rows.items()}, r.rules()
    finally:
        config.DATA_DIR = old


def test_cfb_fast_lineups_and_field_legal(cfb, monkeypatch):
    rows, rules = cfb
    f = DK(CF.salary_csv("classic"))
    monkeypatch.setitem(SIM, "portfolio_sims", 1500)
    sp = slots.spec("CFB", "classic")
    res = sim.build_slate_lineups([dict(r) for r in rows[CF.CLASSIC_DG]], rules, {}, n_lineups=150, sims=4000,
                                  field_size=300, seed=4, exact=False, kind="classic", spec=sp)
    assert res["slots"] == CFB_ORDER and len(res["lineups"]) >= 50
    bad = [x for lu in res["lineups"] for x in cfb_classic_violations(lu["ids"], f)]
    assert not bad, bad[:3]
    two_qb = np.mean([sum(f.by[i]["pos"] == "QB" for i in lu["ids"]) == 2 for lu in res["lineups"]])
    pool = sim.build_pool([dict(r) for r in rows[CF.CLASSIC_DG]], "classic", sp)
    field = sim.sample_field(pool, 300, np.random.default_rng(2), rules)
    fb = [cfb_classic_violations([int(pool.ids[i]) for i in sim.slot_order(lu, pool)], f, stack=False) for lu in field]
    assert len(field) >= 200 and not any(fb)
    assert len(pool.mu) <= 300
    print("CFB 2-QB share of fast lineups:", two_qb)


def test_cfb_ownership_totals(cfb):
    rows, _ = cfb
    c = rows[CF.CLASSIC_DG]
    assert abs(sum(x["own"] for x in c) - 800) < 0.5 and max(x["own"] for x in c) <= 80 + 1e-9
    s = rows[CF.SHOWDOWN_DG]
    assert abs(sum(x["own"] for x in s) - 600) < 0.5


def test_cfb_showdown_legal(cfb):
    pytest.importorskip("highspy")
    rows, rules = cfb
    sdf = DK(CF.salary_csv("showdown"))
    res = sim.build_slate_lineups([dict(r) for r in rows[CF.SHOWDOWN_DG]], rules, {}, n_lineups=80, sims=3000,
                                  field_size=300, exact=True, kind="showdown", spec=slots.spec("CFB", "showdown"))
    assert res["lineups"] and not [x for lu in res["lineups"] for x in showdown_violations(lu["ids"], sdf, "UTIL")]


CFT = scoring.table_for("CFB", "QB")


@pytest.mark.parametrize("line,pts", [
    ({"pass_yds": 299, "pass_td": 2, "int": 1}, 11.96 + 8 - 1),
    ({"pass_yds": 300, "pass_td": 2, "int": 1}, 12 + 8 - 1 + 3),
    ({"rush_yds": 99, "rush_td": 1}, 9.9 + 6), ({"rush_yds": 100}, 13.0),
    ({"rec": 8, "rec_yds": 100, "rec_td": 1}, 8 + 10 + 6 + 3), ({"ret_td": 1, "fum_lost": 1}, 5.0),
])
def test_cfb_hand_cases(line, pts):
    assert scoring.score(line, CFT) == pytest.approx(pts, abs=0.005)


def test_cfb_disabled_and_inert():
    from pipeline import sports
    assert sports.get("CFB")["enabled"] is False and "CFB" not in sports.enabled(env="")
    assert sports.enabled(env="") == ["NBA", "NFL", "NHL", "MLB", "GOLF", "MMA", "NAS"]   # W4.11 22(b): NAS enabled; W4.15: MLB enabled (B12)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-sport scheduler (fake clock, fake runners)
# ─────────────────────────────────────────────────────────────────────────────
class _Fake:
    chunked_history = False

    def __init__(self, lock):
        self.lock, self.calls = lock, []

    def status(self, now):
        return {"groups": 2, "next_lock": self.lock if self.lock > now else None, "in_progress": False,
                "last_group_seen_at": None, "empty_polls": 0, "slates": 2}

    def opt_candidates(self, now):
        return [1, 2, 3]

    def opt_needed(self, dg):
        return True

    def dg_index(self):
        return {}

    def opt(self, now, dg):
        self.calls.append(("opt", now))
        return {"changed": False}

    def audit(self, now):
        self.calls.append(("audit", now))
        return {"changed": True}

    def __getattr__(self, n):
        if n in ("lobby", "context", "project", "history"):
            return lambda now, *a, **k: self.calls.append((n, now)) or {"changed": False}
        if n == "salaries":
            return lambda now, ttl_s=None: self.calls.append((n, now)) or {"changed": False}
        raise AttributeError(n)


def test_scheduler_one_opt_per_loop_and_audit_weekdays(tmp_path):
    from pipeline.scheduler import Scheduler
    from zoneinfo import ZoneInfo
    start = datetime(2026, 11, 30, 5, tzinfo=timezone.utc)                    # Monday 00:00 ET
    fr = {"NFL": _Fake(start + timedelta(days=30)), "NHL": _Fake(start + timedelta(days=30))}
    s = Scheduler(["NFL", "NHL"], data_dir=tmp_path, runners=fr)
    per_loop = []
    for k in range(16 * 24 * 60):
        t = start + timedelta(minutes=k)
        before = sum(c[0] == "opt" for f in fr.values() for c in f.calls)
        s.run_due(t, 50.0, None)
        per_loop.append(sum(c[0] == "opt" for f in fr.values() for c in f.calls) - before)
        if k % 10 == 0:
            s.run_background(t, None)
    assert max(per_loop) <= 1 and sum(per_loop) > 0
    et = ZoneInfo("America/New_York")
    days = {code: [c[1].astimezone(et).strftime("%a %H") for c in f.calls if c[0] == "audit"] for code, f in fr.items()}
    # first audit seeds immediately (Monday 00 ET), then each sport on its registry weekday (10:00 ET window,
    # or 00:00 when the 8-day "missed window" fallback fires first after a Monday-midnight seed)
    assert days["NFL"][0].startswith("Mon") and all(d.startswith("Tue") for d in days["NFL"][1:]), days
    assert all(d.startswith("Mon") for d in days["NHL"]), days
    assert 2 <= len(days["NFL"]) <= 3 and 2 <= len(days["NHL"]) <= 3, days
    first = [c[1] for f in fr.values() for c in f.calls if c[0] == "audit"][:2]
    assert len(set(first)) == 2                                                # never two audits in one block
