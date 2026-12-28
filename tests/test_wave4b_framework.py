"""Wave 4b framework: the LD-2 private-folder guard (B0); MLB rules and conformance follow in B1."""
from pathlib import Path

import pytest

from pipeline import contests, health

CODE_ROOT = Path(contests.__file__).resolve().parents[1]
ROWS = [{"name": "Test Player", "proj": 10.0, "own": 5.0, "salary": 5000}]


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    """A fake $HOME so the guard's ~/SigmaDFS-Private is a scratch dir (never the real one)."""
    home = tmp_path / "home"
    (home / "SigmaDFS-Private" / "projections").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SIGMA_ALLOW_PRIVATE_WRITES", raising=False)
    monkeypatch.delenv("SIGMA_PROD_ROOT", raising=False)
    monkeypatch.setattr(contests, "SNAPSHOTS", home / "SigmaDFS-Private" / "projections")
    return home


def _written(home):
    return sorted(p for p in (home / "SigmaDFS-Private").rglob("*.json"))


def test_ld2_refuses_private_write_from_dev_checkout(fake_home):
    health._status.pop("private_guard", None)
    contests.snapshot(123, "2027-03-25", ROWS, sport="MLB")
    assert _written(fake_home) == []                                   # nothing written
    note = health.snapshot()["private_guard"]
    assert note["ok"] is False and "non-production" in note["detail"]
    assert not contests.private_write_allowed(fake_home / "SigmaDFS-Private" / "x.json")


def test_ld2_allows_production_checkout(fake_home, monkeypatch):
    monkeypatch.setenv("SIGMA_PROD_ROOT", str(CODE_ROOT))              # this checkout = "production"
    contests.snapshot(123, "2027-03-25", ROWS, sport="MLB")
    assert [p.name for p in _written(fake_home)] == ["123.json"]


def test_ld2_allows_override(fake_home, monkeypatch):
    monkeypatch.setenv("SIGMA_ALLOW_PRIVATE_WRITES", "1")
    contests.snapshot(7, "2027-03-25", ROWS)                           # NBA layout
    assert [p.name for p in _written(fake_home)] == ["7.json"]


def test_ld2_override_must_be_exactly_1(fake_home, monkeypatch):
    monkeypatch.setenv("SIGMA_ALLOW_PRIVATE_WRITES", "yes")
    contests.snapshot(7, "2027-03-25", ROWS)
    assert _written(fake_home) == []


def test_ld2_paths_outside_private_are_unaffected(fake_home, tmp_path, monkeypatch):
    monkeypatch.setattr(contests, "SNAPSHOTS", tmp_path / "scratch_private" / "projections")
    contests.snapshot(9, "2027-03-25", ROWS, sport="NHL")
    assert (tmp_path / "scratch_private" / "projections" / "nhl" / "2027-03-25" / "9.json").exists()
    assert _written(fake_home) == []


# ── B1: MLB registry, the 5-hitter rule, the independent DK legality validator ──
import json as _json                                                     # noqa: E402
import itertools as _it                                                  # noqa: E402

import numpy as np                                                       # noqa: E402

from pipeline import sim, sports as _sports                              # noqa: E402
from pipeline.sports import slots as S                                   # noqa: E402

CONF4B = _json.loads((Path(__file__).parent / "fixtures" / "sports" / "conformance_w4b.json").read_text())
MLB_SLOTS = ["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF"]


def dk_mlb_legal(players) -> bool:
    """Independent DK MLB classic check, written from DK's rules (not the code under test).
    players: [{id, positions: "1B/OF", team, game, salary}] in any order."""
    if len(players) != 10 or len({p["id"] for p in players}) != 10:
        return False
    if sum(p["salary"] for p in players) > 50000:
        return False
    if len({p["team"] for p in players}) < 2 or len({p["game"] for p in players}) < 2:
        return False
    hitters = {}
    for p in players:
        if "P" not in p["positions"].split("/"):
            hitters[p["team"]] = hitters.get(p["team"], 0) + 1
    if any(n > 5 for n in hitters.values()):
        return False
    # slot assignment by brute force over the 10 slots (permutations of the distinct labels)
    elig = [set(p["positions"].split("/")) for p in players]

    def fill(i, used):
        if i == 10:
            return True
        for j, lab in enumerate(MLB_SLOTS):
            if j not in used and lab in elig[i] and fill(i + 1, used | {j}):
                return True
        return False
    return fill(0, frozenset())


def _vec_players(c, sp):
    return [{"id": c["ids"][k], "code": S.pos_code(c["positions"][k], sp), "salary": c["salaries"][k],
             "team": c["teams"][k], "opp": "", "game": c["games"][k]} for k in range(10)]


def test_b1_mlb_registry_classic_only():
    s = _sports.get("MLB")
    assert list(s["kinds"]) == ["classic"] and s["enabled"] is True      # LD-1; enabled at B12
    assert s["game_type_names"] == {"Classic": "classic"} and s["kinds"]["classic"]["max_hitters_per_team"] == 5
    sp = S.spec("MLB", "classic")
    assert sp.max_hitters_per_team == 5 and sp.size == 10 and sp.cap == 50000 and not sp.showdown
    assert S.spec("NFL", "classic").max_hitters_per_team == 0           # no other sport gets the rule


def test_b1_validators_new_keys():
    reg = _sports.load()
    bad = _json.loads(_json.dumps(reg))
    bad["sports"]["MLB"]["kinds"]["classic"]["max_hitters_per_team"] = -1
    bad["sports"]["MLB"]["game_type_names"] = {"Showdown Captain Mode": "showdown"}   # no such kind
    errs = _sports.validate(bad)
    assert "MLB.classic: max_hitters_per_team must be a non-negative integer" in errs
    assert "MLB: game_type_names must map game type names to kinds" in errs
    bad["sports"]["MLB"]["kinds"]["classic"]["max_hitters_per_team"] = True
    assert any("max_hitters_per_team" in e for e in _sports.validate(bad))
    assert _sports.validate(reg) == []


def test_b1_conformance_vectors_python():
    sp = S.spec("MLB", "classic")
    assert CONF4B["slots"] == list(sp.labels)
    for c in CONF4B["mlb_legality"]:
        pl = _vec_players(c, sp)
        indep = dk_mlb_legal([{**p, "positions": c["positions"][k]} for k, p in enumerate(pl)])
        assert indep == c["legal"], c["name"]
        for stack in (True, False):
            assert S.lineup_legal(pl, sp, stack=stack) == c["legal"], (c["name"], stack)


def _mlb_rows(seed=1, n_games=4, big_team="T0"):
    """Synthetic MLB slate: n_games games, each team 2 P + C 1B 2B 3B SS OF OF OF + a 1B/OF and a 2B/SS.
    big_team's hitters project far above everyone (tempting a 6+ stack)."""
    rng = np.random.default_rng(seed)
    rows, did = [], 1000
    for g in range(n_games):
        a, h = f"T{2 * g}", f"T{2 * g + 1}"
        for team, opp in ((a, h), (h, a)):
            for pos in ["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF", "1B/OF", "2B/SS"]:
                did += 1
                hit = pos != "P"
                proj = (14 if hit else 18) * (2.2 if (team == big_team and hit) else 1.0) * rng.uniform(0.7, 1.2)
                rows.append({"draftable_id": did, "name": f"P{did}", "position": pos, "team_dk": team, "opp_dk": opp,
                             "competition_id": f"G{g}", "salary": int(rng.integers(30, 60)) * 100 if hit else
                             int(rng.integers(60, 110)) * 100, "proj": round(proj, 2), "mean": round(proj, 2),
                             "std_dev": round(proj * 0.8, 2), "own": float(rng.uniform(1, 30)), "status": ""})
    return rows


RULES = {"max_per_team": 9, "max_per_game": 10, "min_salary": 0, "field_min_salary": 0, "stack_rules": None}


def _by_index(pool, rows):
    pos = {r["draftable_id"]: r["position"] for r in rows}
    return lambda lu: [{"id": int(pool.ids[i]), "positions": pos[int(pool.ids[i])], "team": int(pool.team[i]),
                        "game": int(pool.game[i]), "salary": int(pool.sal[i])} for i in lu]


def test_b1_greedy_milp_field_obey_five_hitter_cap():
    rows = _mlb_rows()
    sp = S.spec("MLB", "classic")
    pool = sim.build_pool(rows, "classic", sp)
    conv = _by_index(pool, rows)
    rng = np.random.default_rng(5)
    scores = sim.sample_scores(pool, 40, rng, {})
    six_tempting = 0
    for sc in scores.astype(np.float64):
        lu = sim.best_lineup(sc, pool, RULES)
        assert lu is not None and dk_mlb_legal(conv(lu)), "greedy"
        top = np.argsort(-sc)                                            # would the unconstrained top-10 break it?
        six_tempting += int(max(np.bincount(pool.team[[i for i in top[:12] if not pool.code[i] & sp.bit("P")]])) > 5)
        if sim.have_highs():
            ex = sim.exact_lineup(sc, pool, RULES, lu)
            assert ex is not None and dk_mlb_legal(conv(ex)), "milp"
            assert sc[list(ex)].sum() >= sc[list(lu)].sum() - 1e-6
    assert six_tempting > 0                                              # the fixture really tempts a 6-stack
    field = sim.sample_field(pool, 300, np.random.default_rng(3), RULES)
    assert len(field) >= 285 and all(dk_mlb_legal(conv(lu)) for lu in field)


def test_b1_rules_ok_partial_and_stack_false():
    rows = _mlb_rows()
    sp = S.spec("MLB", "classic")
    pool = sim.build_pool(rows, "classic", sp)
    t0_hit = [i for i in range(len(pool.mu)) if pool.team[i] == pool.team[0] and not pool.code[i] & sp.bit("P")]
    t0_p = [i for i in range(len(pool.mu)) if pool.team[i] == pool.team[0] and pool.code[i] & sp.bit("P")]
    assert sim.rules_ok(t0_hit[:5] + t0_p, pool, partial=True)
    assert not sim.rules_ok(t0_hit[:6], pool, partial=True)
    assert not sim.rules_ok(t0_hit[:6], pool, stack=False, partial=True)


def test_b1_independent_validator_rejects_what_it_should():
    base = [{"id": k, "positions": p, "team": "A" if k < 7 else "B", "game": "g1" if k < 7 else "g2", "salary": 5000}
            for k, p in enumerate(MLB_SLOTS)]
    assert dk_mlb_legal(base)                                            # 5 A hitters + 2 A pitchers
    six = [dict(p) for p in base]
    six[7]["team"], six[7]["game"] = "A", "g1"
    assert not dk_mlb_legal(six)
    for perm in _it.islice(_it.permutations(range(10)), 0, 50):          # order-independent
        assert dk_mlb_legal([base[i] for i in perm])


# ── B7: correlation (bank switch) and game_void ───────────────────────────────
import os as _os                                                         # noqa: E402
import sys as _sys                                                       # noqa: E402
from datetime import datetime as _dt, timedelta as _td, timezone as _tz   # noqa: E402

_FIXM = Path(__file__).parent / "fixtures" / "mlb"
_sys.path.insert(0, str(_FIXM))
_sys.path.insert(0, str(Path(__file__).parent))
_REPO = Path(__file__).resolve().parents[1]
_HIST = _REPO / "data" / "mlb" / "history"


def _void_runner(tmp_path, monkeypatch, precip=4.0, S=1000):
    from pipeline import config
    import synthetic_mlb as SY
    from test_mlb_runner import _two_game_setup, _runner, _run
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    net = _two_game_setup()
    net.forecast = SY.forecast_doc(SY.NOW, precip=precip)
    r = _runner(net, tmp_path)
    r.S = S
    _run(r)
    return r


def test_b7_registry_bank_switch_recorded():
    reg = _sports.get("MLB")
    assert reg["sim_model"] == "bank" and reg["corr"]["model"] == "bank"
    prog = _REPO / "data" / ".devcache" / "w4b" / "progress.json"
    if not prog.exists():                                                   # A4B-8: local-only (gitignored)
        return                                                              # the registry check above still runs
    pr = _json.loads(prog.read_text())
    if pr["steps"]["B7"].get("bank_switch"):                                # recorded at B7 close
        assert pr["steps"]["B7"]["bank_switch"]["decision"] == "bank"


def test_b7_game_void_rate_and_zero_together(tmp_path, monkeypatch):
    """AC14 (Python): void rate = PPD within 0.005 over 100,000 draws; a voided game's players
    all score 0 together; the other game is untouched."""
    r = _void_runner(tmp_path, monkeypatch)
    ids, scen = r.bank_for(501)
    rows = {int(x["draftable_id"]): x for x in r.rows[501]}
    pool = sim.build_pool([dict(x) for x in r.rows[501]], "classic", S.spec("MLB", "classic"), bank=(ids, scen))
    draws = sim.sample_scores(pool, 100000, np.random.default_rng(4), {})
    by_game = {}
    for j, i in enumerate(pool.ids):
        by_game.setdefault(rows[int(i)]["game_pk"], []).append(j)
    for pk, cols in by_game.items():
        ppd = r._games[pk]["p_ppd"]
        assert 0.03 < ppd < 0.3
        sp = [j for j in cols if rows[int(pool.ids[j])].get("role") == "SP"]
        void = (draws[:, cols] == 0).all(1)
        assert abs(void.mean() - ppd) <= 0.005, (pk, void.mean(), ppd)
        assert (draws[~void][:, sp] != 0).any(1).mean() > 0.97            # a played game: the starters score
    a, b = list(by_game.values())
    va, vb = (draws[:, a] == 0).all(1), (draws[:, b] == 0).all(1)
    assert abs((va & vb).mean() - va.mean() * vb.mean()) < 0.003            # games void independently


def test_b7_no_void_in_a_dome_or_dry(tmp_path, monkeypatch):
    r = _void_runner(tmp_path, monkeypatch, precip=0.0)
    ids, scen = r.bank_for(501)
    for pk, g in r._games.items():
        assert g["p_ppd"] < 0.01


def test_b7_bank_void_fixture_parity(tmp_path, monkeypatch):
    """The fixture bank web/tests reads (tests/fixtures/mlb/bank_void.json) is reproduced
    exactly by the runner (Python and JS sample the same bank; JS checks the void rate)."""
    # Wave 4c: the frozen fixture was sampled with the 4b mechanics constants; pin the sim to them (logged)
    from pipeline.sports.mlb import calibrate as _C
    with _C.constants(_C.IDENTITY):
        from pipeline.sports import bank as BK
        r = _void_runner(tmp_path, monkeypatch)
        ids, scen = r.bank_for(501)
        rows = {int(x["draftable_id"]): x for x in r.rows[501]}
        keep = []
        for pk in sorted(r._games):
            keep += [j for j, i in enumerate(ids) if rows[i]["game_pk"] == pk][:12]
        doc = BK.doc(501, [ids[j] for j in keep], scen[:, keep], 1000, np.random.default_rng(11), "fixture",
                     _dt(2027, 7, 7, tzinfo=_tz.utc))
        rows = {int(x["draftable_id"]): x for x in r.rows[501]}
        doc["games"] = {str(ids[j]): str(rows[ids[j]]["game_pk"]) for j in keep}
        doc["ppd"] = {str(pk): round(g["p_ppd"], 6) for pk, g in r._games.items()}
        fx = _FIXM / "bank_void.json"
        if not fx.exists():                                                    # written once (B7), then frozen
            fx.write_text(_json.dumps(doc, indent=None, separators=(",", ":")))
        want = _json.loads(fx.read_text())
        assert want["data"] == doc["data"] and want["players"] == doc["players"] and want["ppd"] == doc["ppd"]
        _, sc = BK.load(want)
        for pk in set(want["games"].values()):
            cols = [j for j, i in enumerate(want["players"]) if want["games"][str(i)] == pk]
            void = (sc[:, cols] == 0).all(1)
            assert abs(void.mean() - want["ppd"][pk]) <= 0.0015                # stratified: exact up to 1/K


_AC12_F1_MISS = "AC12 gap4 -0.0303 under F1 constants, accepted by lead 2026-12-28; revisit in F1b"


@pytest.mark.skipif(not (_HIST / "player_games.csv.gz").exists(), reason="local history only")
def test_b7_corr_study_ac12_ac13(tmp_path):
    """AC12 / AC13 on 2025: the copula fails (-> bank switch); the bank (game sim on real games)
    is within 0.03 on all 5 pairs. Writes corr_table.json (aggregates) to tmp, or with
    SIGMA_W4B_WRITE=1 (a dev step) to data/.devcache/w4b/B7 (A4B-5)."""
    from pipeline.sports.mlb import backtest as B, data as D, model as M
    d, g = D.load_history(_HIST)
    r = B.corr_study(d, S=20000, games=g, hands=M.load_hands(_REPO / "data" / ".devcache" / "cache" / "mlb"))
    out = _REPO / "data" / ".devcache" / "w4b" / "B7" if _os.environ.get("SIGMA_W4B_WRITE") == "1" else tmp_path
    out.mkdir(parents=True, exist_ok=True)
    (out / "corr_table.json").write_text(_json.dumps(r, indent=1))
    assert r["empirical_2025"]["n_team_games"] > 4000 and r["game_sim_real_games"]["games"] > 400
    assert r["decision"] == "bank" and not r["copula_passes"]
    # Wave 4c (A4C-2): only the AC12 gap check is an expected failure, and strictly so: the known miss
    # is asserted, so a pass (or a different miss) fails this test and gets noticed. Tolerance unchanged.
    gap = r["ac12_bank_real_minus_empirical"]
    assert not r["bank_passes_ac12"] and abs(gap["gap4"]) > 0.03, (
        "AC12 now passes under the current constants: remove the expected miss", gap)
    pytest.xfail(_AC12_F1_MISS)


def test_rules_rows_fixture_matches_python_and_4a_snapshot():
    """A4B-7: conformance_w4b.json rules_rows (what web/tests/wave4b.test.mjs holds the JS panel
    to) are the Python rulecheck rows and hash of every sport; every sport but MLB is still
    identical to the Wave 4a snapshot (the two new rows are MLB-only)."""
    from pipeline.sports import rulecheck
    reg = _json.loads((_REPO / "web" / "src" / "sports" / "registry.json").read_text())
    w4 = _json.loads((Path(__file__).parent / "fixtures" / "sports" / "conformance_w4.json").read_text())["registry_snapshot"]
    assert set(CONF4B["rules_rows"]) == set(reg["sports"])
    for code, s in reg["sports"].items():
        rows = [[r["group"], r["item"], r["path"], r["display"]] for r in rulecheck.rows(code, reg)]
        assert CONF4B["rules_rows"][code] == {"hash": rulecheck.hash_of(s), "rows": rows}, code
        if code != "MLB":
            assert w4[code] == CONF4B["rules_rows"][code], code
    paths = [r[2] for r in CONF4B["rules_rows"]["MLB"]["rows"]]
    assert "kinds.classic.max_hitters_per_team" in paths and "game_type_names" in paths
