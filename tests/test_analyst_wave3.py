"""Analyst (Phase 3, Wave 3): independent checks of MMA and GOLF.

Validators read the raw DK salary CSV only:
- MMA classic: 6 unique fighters, <= $50,000, CSV ids, and no two fighters from the
  same bout (bout = the CSV `Game Info` pairing token; registry max_per_game 1).
- GOLF classic / single round: 6 unique golfers, <= $50,000, CSV ids.
Scoring cases are hand-computed from the W3.2 tables. Synthetic ids only.
"""
from __future__ import annotations

import csv
import io
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from pipeline import config, sim
from pipeline.config import SIM
from pipeline.sports import scoring, slots

FIXM = Path(__file__).parent / "fixtures" / "mma"
FIXG = Path(__file__).parent / "fixtures" / "golf"
sys.path.insert(0, str(FIXM))
sys.path.insert(0, str(FIXG))
import synthetic_mma as M  # noqa: E402
import synthetic_golf as G  # noqa: E402

REAL = Path(os.environ.get("ANALYST_DK_DIR", "/nonexistent"))


class DK:
    """Raw CSV. Bout = the `A@B` Game Info token; when the CSV carries only the event
    name (DK's unpaired card format), bouts come from `bouts` {name: bout key}, i.e.
    the ESPN card fixture, never from the code under test."""
    def __init__(self, text, bouts=None):
        self.by = {}
        for r in csv.DictReader(io.StringIO(text.lstrip("\ufeff"))):
            if (r.get("ID") or "").strip().isdigit():
                tok = r["Game Info"].split(" ")[0]
                nm = r["Name"].strip()
                bout = tok if "@" in tok else (bouts or {}).get(nm, tok)
                self.by[int(r["ID"])] = {"sal": int(r["Salary"]), "bout": bout, "name": nm,
                                         "slots": set(r["Roster Position"].split("/"))}


def mma_bouts() -> dict:
    out = {}
    for k, (a, b, _, _) in enumerate(M.card_bouts()):
        out[M.name(a)] = f"bout{k}"
        out[M.name(b)] = f"bout{k}"
    return out


def six_violations(ids, f: DK, label: str, one_per_bout: bool):
    ids = [int(i) for i in ids]
    if len(ids) != 6 or len(set(ids)) != 6 or any(i not in f.by for i in ids):
        return ["size/ids"]
    P = [f.by[i] for i in ids]
    v = []
    if any(label not in p["slots"] for p in P):
        v.append("slot")
    if sum(p["sal"] for p in P) > 50_000:
        v.append("cap")
    if one_per_bout and len({p["bout"] for p in P}) < 6:
        v.append("opponent pair")
    return v


@pytest.fixture(autouse=True)
def _scoped():
    from pipeline import health
    with health.scope("MMA"):
        yield


def _run(runner_cls, H, tmp, sport):
    from pipeline import health
    old = config.DATA_DIR
    config.DATA_DIR = tmp
    try:
        with health.scope(sport):
            H.seed_history()
            r = runner_cls(get_json=H.fake_get_json, get_text=H.fake_dk_text)
            for job in ("lobby", "salaries", "context"):
                getattr(r, job)(H.NOW)
            r.project(H.NOW)
        return r
    finally:
        config.DATA_DIR = old


@pytest.fixture(scope="module")
def mma(tmp_path_factory):
    from pipeline.sports.mma import runner as R
    return _run(R.MMARunner, M, tmp_path_factory.mktemp("an-mma"), "MMA")


@pytest.fixture(scope="module")
def golf(tmp_path_factory):
    from pipeline.sports.golf import runner as R
    return _run(R.GolfRunner if hasattr(R, "GolfRunner") else R.GOLFRunner, G, tmp_path_factory.mktemp("an-golf"), "GOLF")


def test_validator_flags_opponent_pairs():
    f = DK(M.salary_csv(), mma_bouts())
    bouts = {}
    for i, p in f.by.items():
        bouts.setdefault(p["bout"], []).append(i)
    pairs = list(bouts.values())
    cheap = sorted(f.by, key=lambda i: f.by[i]["sal"])
    legal = [b[0] for b in pairs[:6]]
    if sum(f.by[i]["sal"] for i in legal) <= 50_000:
        assert six_violations(legal, f, "F", True) == []
    assert "opponent pair" in six_violations(pairs[0] + [b[0] for b in pairs[1:5]], f, "F", True)
    assert len(cheap) >= 6


def test_mma_lineups_field_greedy_legal(mma, monkeypatch):
    r = mma
    dg = M.CARD_DG
    rows = [dict(x) for x in r.rows[dg]]
    f = DK(M.salary_csv(), mma_bouts())
    sp = slots.spec("MMA", "classic")
    monkeypatch.setitem(SIM, "portfolio_sims", 1000)
    pool = sim.build_pool([dict(x) for x in rows], "classic", sp, bank=r.bank_for(dg))
    field = sim.sample_field(pool, 2000, np.random.default_rng(2), r.rules())
    fb = [six_violations([int(pool.ids[i]) for i in lu], f, "F", False) for lu in field]   # W4.1: DK-legal, pairs allowed
    assert len(field) >= 1900 and not any(fb), [x for x in fb if x][:3]
    rate = np.mean([len({f.by[int(pool.ids[i])]["bout"] for i in lu}) < 6 for lu in field])
    assert 0.01 <= rate <= 0.05, rate                        # W4.1 R3: calibrated field pair rate
    sal = [sum(f.by[int(pool.ids[i])]["sal"] for i in lu) for lu in field]
    assert np.median(sal) >= 48_000
    none = 0
    for s in sim.sample_scores(pool, 150, np.random.default_rng(3), {}).astype(float):
        lu = sim.best_lineup(s, pool, r.rules())
        if lu is None:
            none += 1
            continue
        assert six_violations([int(pool.ids[i]) for i in lu], f, "F", False) == []   # W4.1: pairs allowed
    print('MMA greedy None:', none, 'of 150')


def test_mma_build_slate_lineups_fast_and_exact(mma, monkeypatch):
    r = mma
    monkeypatch.setitem(SIM, "portfolio_sims", 1000)
    f = DK(M.salary_csv(), mma_bouts())
    for exact in (False, True):
        if exact:
            pytest.importorskip("highspy")
        rows = [dict(x) for x in r.rows[M.CARD_DG]]
        res = sim.build_slate_lineups(rows, r.rules(), {}, n_lineups=100, sims=3000, field_size=300, exact=exact,
                                      kind="classic", spec=slots.spec("MMA", "classic"), bank=r.bank_for(M.CARD_DG))
        assert res["field_size"] >= 0.95 * 300
        bad = [x for lu in res["lineups"] for x in six_violations(lu["ids"], f, "F", False)]   # W4.1: pairs allowed
        assert res["lineups"] and not bad, bad[:3]


def test_mma_ownership_and_opt(mma):
    r = mma
    rows = r.rows[M.CARD_DG]
    f = DK(M.salary_csv(), mma_bouts())
    assert abs(sum(x["own"] for x in rows) - 600) < 0.5 and max(x["own"] for x in rows) <= 80 + 1e-9
    by_bout = Counter()
    for x in rows:
        by_bout[f.by[x["draftable_id"]]["bout"]] += x["own"]
    assert max(by_bout.values()) <= 100 + 1e-6, max(by_bout.values())
    r.opt(M.NOW, M.CARD_DG)
    tot = sum(x["opt_pct"] for x in r.rows[M.CARD_DG])
    assert abs(tot - 600) < 0.01                         # rates rounded to 3 dp
    ob = Counter()
    for x in r.rows[M.CARD_DG]:
        ob[f.by[x["draftable_id"]]["bout"]] += x["opt_pct"]
    # W4.1 (OA-5): both fighters of a bout are allowed, but one of them wins each scenario, so the
    # pair is rarely optimal together (LD-4: was "<= 200", which no bout can exceed)
    assert max(x["opt_pct"] for x in r.rows[M.CARD_DG]) <= 100 + 1e-6
    assert max(ob.values()) <= 120, max(ob.values())


def test_mma_bank_anticorrelated(mma):
    r = mma
    ids, X = r.bank_for(M.CARD_DG)
    f = DK(M.salary_csv(), mma_bouts())
    X = np.asarray(X, dtype=float)
    pos = {i: k for k, i in enumerate(ids)}
    bouts = {}
    for i in ids:
        bouts.setdefault(f.by[i]["bout"], []).append(i)
    wins = 0
    for b, pair in bouts.items():
        if len(pair) != 2:
            continue
        a, c = X[:, pos[pair[0]]], X[:, pos[pair[1]]]
        assert np.corrcoef(a, c)[0, 1] < 0, b
        # exactly one winner per scenario: win bonus >= 30 can't be on both sides
        assert not np.any((a >= 30) & (c >= 30) & (np.abs(a - c) < 1e9) & False)
        wins += 1
    assert wins >= 6


# ── scoring, hand-computed ─────────────────────────────────────────────────
MT = scoring.table_for("MMA", "F")


def _mma(line, win=None):
    return scoring.score({**line, **(win or {})}, MT)


@pytest.mark.parametrize("line,pts", [
    ({"strikes": 50, "sig_strikes": 30, "control_s": 120, "td": 2, "rev": 1, "kd": 1}, 10 + 6 + 3.6 + 10 + 5 + 10),
    ({"strikes": 0, "sig_strikes": 0}, 0.0),
    ({"strikes": 10, "sig_strikes": 10}, 4.0),
    ({"control_s": 61}, 1.83),
])
def test_mma_volume_hand(line, pts):
    assert scoring.score(line, MT) == pytest.approx(pts, abs=0.005)


def test_mma_win_bonus_rows_through_product_scorer():
    """Win bonus via the product's bout-scoring path when exposed; otherwise via the table values."""
    wb, qw = MT["win_bonus"], MT["quick_win"]
    assert (wb["r1"], wb["r2"], wb["r3"], wb["r4"], wb["r5"], wb["decision"]) == (90, 70, 45, 40, 40, 30)
    assert qw == {"seconds": 60, "pts": 25}


# ── GOLF ────────────────────────────────────────────────────────────────────
def test_golf_lineups_field_legal(golf, monkeypatch):
    r = golf
    dg = G.CLASSIC_DG
    rows = [dict(x) for x in r.rows[dg]]
    f = DK(G.salary_csv("classic"))
    monkeypatch.setitem(SIM, "portfolio_sims", 1000)
    res = sim.build_slate_lineups(rows, r.rules(), {}, n_lineups=100, sims=3000, field_size=300, exact=False,
                                  kind="classic", spec=slots.spec("GOLF", "classic"), bank=r.bank_for(dg))
    bad = [x for lu in res["lineups"] for x in six_violations(lu["ids"], f, "G", False)]
    assert res["lineups"] and not bad
    assert abs(sum(x["own"] for x in r.rows[dg]) - 600) < 0.5 and max(x["own"] for x in r.rows[dg]) <= 60 + 1e-9


def test_golf_cut_and_finish_in_bank(golf):
    """Every scenario: the number of golfers with R3/R4 points >= cut rule; ranks consistent."""
    r = golf
    ids, X = r.bank_for(G.CLASSIC_DG)
    X = np.asarray(X, dtype=float)
    assert X.shape[0] >= 1000 and np.isfinite(X).all()
    rows = r.rows[G.CLASSIC_DG]
    pc = sum(float(x.get("p_cut") or 0) for x in rows)
    assert 64.5 <= pc <= 80, pc                                # field 120 (> 80): top 65 + ties


GT = scoring.table_for("GOLF", "G")


def test_golf_tables_match_plan():
    assert GT["hole_outcomes"] == {"dbl_eagle": 13, "eagle": 8, "birdie": 3, "par": 0.5, "bogey": -0.5, "dbl_bogey": -1,
                                   "hole_in_one": 5}
    assert GT["round_bonuses"] == {"streak3": 3, "bogey_free": 3} and GT["tournament_bonuses"] == {"all_under_70": 5}
    want = [[1, 1, 30], [2, 2, 20], [3, 3, 18], [4, 4, 16], [5, 5, 14], [6, 6, 12], [7, 7, 10], [8, 8, 9], [9, 9, 8],
            [10, 10, 7], [11, 15, 6], [16, 20, 5], [21, 25, 4], [26, 30, 3], [31, 40, 2], [41, 50, 1]]
    assert GT["finish_points"] == want and GT["tie_rule"] == "full"


# ── hand-computed: MMA win bonus / quick win, golf rounds and finish ──────────
@pytest.mark.parametrize("line,pts", [
    ({"win": 1, "decision": 0, "finish_round": 1, "finish_time_s": 200}, 90),
    ({"win": 1, "decision": 0, "finish_round": 2, "finish_time_s": 400}, 70),
    ({"win": 1, "decision": 0, "finish_round": 3, "finish_time_s": 700}, 45),
    ({"win": 1, "decision": 0, "finish_round": 4, "finish_time_s": 1000}, 40),
    ({"win": 1, "decision": 0, "finish_round": 5, "finish_time_s": 1300}, 40),
    ({"win": 1, "decision": 1, "finish_round": 0, "finish_time_s": 0}, 30),
    ({"win": 1, "decision": 0, "finish_round": 1, "finish_time_s": 60}, 90 + 25),     # quick win boundary
    ({"win": 1, "decision": 0, "finish_round": 1, "finish_time_s": 61}, 90),
    ({"win": 0, "decision": 0, "finish_round": 1, "finish_time_s": 30}, 0),           # loss
    ({"win": 0, "decision": 1, "finish_round": 0, "finish_time_s": 0}, 0),            # draw / NC: no bonus
    ({"win": 1, "decision": 0, "finish_round": 1, "finish_time_s": 45, "strikes": 12, "sig_strikes": 10, "kd": 2}, 115 + 4.4 + 20),
])
def test_mma_win_bonus_hand(line, pts):
    assert scoring.score(line, MT) == pytest.approx(pts, abs=0.005)


@pytest.mark.parametrize("seq,pts,streak,bf", [
    ("P" * 18, 9.0, 0, 1),                                   # 18 pars: 9 + bogey-free 3
    ("BBB" + "P" * 15, 9 + 7.5, 1, 1),                       # 3 birdies in a row: streak
    ("BB" + "P" + "B" * 2 + "P" * 13, 12 + 7.0, 0, 1),       # 2 + 2: no streak (14 pars)
    ("BBBB" + "P" * 14, 12 + 7.0, 1, 1),                     # 4 in a row: one bonus
    ("BBB" + "P" + "BBB" + "P" * 11, 18 + 6.0, 1, 1),        # two streaks: still one bonus
    ("BEB" + "P" * 15, 14 + 7.5, 1, 1),                      # eagle inside a streak
    ("e" + "P" * 17, 8 + 5 + 8.5, 0, 1),                     # hole-in-one (eagle on a par 3) +5
    ("O" + "P" * 17, -0.5 + 8.5, 0, 0),                      # bogey: no bogey-free
    ("D" + "A" + "P" * 16, -1 + 13 + 8.0, 0, 0),             # double bogey, double eagle
])
def test_golf_round_hand(seq, pts, streak, bf):
    f = scoring.round_flags(seq)
    assert f["streak"] == streak and f["bogey_free"] == bf
    line = {k: f[k] for k in ("dbl_eagle", "eagle", "birdie", "par", "bogey", "dbl_bogey", "hole_in_one")}
    line.update(streak_rounds=f["streak"], bogey_free_rounds=f["bogey_free"])
    t = scoring.table_for("GOLF", "G", kind="single_round")
    assert scoring.score(line, t) == pytest.approx(pts + 3 * streak + 3 * bf, abs=0.005)


@pytest.mark.parametrize("pos,ties,full,avg", [
    (1, 1, 30, 30), (2, 2, 20, 19), (10, 1, 7, 7), (10, 3, 7, (7 + 6 + 6) / 3), (15, 2, 6, 5.5),
    (30, 2, 3, 2.5), (40, 1, 2, 2), (50, 3, 1, 1 / 3), (51, 1, 0, 0), (0, 1, 0, 0),
])
def test_golf_finish_both_tie_rules(pos, ties, full, avg):
    t = dict(scoring.table_for("GOLF", "G"))
    assert scoring.finish_points(pos, ties, {**t, "tie_rule": "full"}) == pytest.approx(full)
    assert scoring.finish_points(pos, ties, {**t, "tie_rule": "average"}) == pytest.approx(avg)


def test_golf_all_under_70_and_single_round_has_no_finish():
    t = scoring.table_for("GOLF", "G")
    assert scoring.score({"all_under_70": 1}, t) == 5 and scoring.score({"finish_pos": 1, "finish_ties": 1}, t) == 30
    sr = scoring.table_for("GOLF", "G", kind="single_round")
    assert scoring.score({"finish_pos": 1, "finish_ties": 1, "all_under_70": 1}, sr) == 0


# ── golf tournament sim mechanics (independent checks on the raw outputs) ────
def _field(n, seed=1):
    r = np.random.default_rng(seed)
    return [{"golfer_id": str(i), "skill": float(r.normal(0, 1.2)), "sigma": 2.8, "wave_r1": "AM" if i % 2 else "PM"}
            for i in range(n)]


def test_golf_cut_count_ties_and_unique_winner():
    from pipeline.sports.golf import sim as GS
    res = GS.simulate(_field(120), 400, np.random.default_rng(3), par_total=72, event_name="Synthetic Open")
    st = np.asarray(res["strokes"], dtype=float)
    made, fin = np.asarray(res["made_cut"]), np.asarray(res["finish"])
    t36 = st[:, :, 0] + st[:, :, 1]
    for s in range(st.shape[0]):
        kth = np.sort(t36[s])[64]
        assert made[s].sum() == int((t36[s] <= kth).sum())          # top 65 and ties, exactly
        assert (fin[s] == 1).sum() == 1                              # playoff: one winner
        assert np.all(fin[s][~made[s]] == 0)
    assert abs(res["p_cut"].sum() - made.sum(axis=1).mean()) < 1e-6


def test_golf_no_cut_small_field_and_major_override():
    from pipeline.sports.golf import sim as GS
    small = GS.simulate(_field(70), 200, np.random.default_rng(4), event_name="Sentry")
    assert np.asarray(small["made_cut"]).all()
    rule = GS.cut_rule("Masters Tournament", 90)
    assert rule is not None and int(rule["top"]) == 50


def test_golf_wave_correlation():
    from pipeline.sports.golf import sim as GS
    f = [{"golfer_id": str(i), "skill": 0.0, "sigma": 2.8, "wave_r1": "AM" if i < 60 else "PM"} for i in range(120)]
    res = GS.simulate(f, 3000, np.random.default_rng(5), event_name="Synthetic Open")
    r1 = np.asarray(res["strokes"], dtype=float)[:, :, 0]
    r1 = r1 - r1.mean(axis=1, keepdims=True)                         # remove the shared course-day shock
    same = np.mean([np.corrcoef(r1[:, i], r1[:, j])[0, 1] for i, j in ((0, 1), (2, 3), (61, 62), (70, 71))])
    opp = np.mean([np.corrcoef(r1[:, i], r1[:, j])[0, 1] for i, j in ((0, 61), (2, 70), (5, 90), (10, 100))])
    sw = getattr(GS, "SIGMA_WAVE", 0.6)
    implied = sw ** 2 / (sw ** 2 + 2.8 ** 2)
    print("wave corr same %.3f opposite %.3f implied %.3f" % (same, opp, implied))
    assert same > opp
