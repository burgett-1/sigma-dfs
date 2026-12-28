"""Wave 4c (MLB follow-ups, team_workflow.md W4c.3): F3, A4BS-3/4/5 (C1), the dev 2024 history
and the backtest audit fields (C2), F1 mechanics (C3), the pinned reference block and the note
rule (C4/C5). CI-safe on synthetic data unless marked local (skipped without the dev data)."""
from __future__ import annotations

import ast
import inspect
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline import config, health
from pipeline.sources import draftkings as DK

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "mlb"))
import synthetic_mlb as S  # noqa: E402

BASE_SRC = REPO / "data" / ".devcache" / "baselines" / "ca8a83ad" / "src"


# ── C1 / F3: the learned-group list is capped ────────────────────────────────
def test_f3_groups_capped():
    DK.learned_game_types.clear()
    names = {}
    with health.scope("MLB"):
        for dg in range(1, 5001):
            assert DK._learn_game_type("MLB", {"DraftGroupId": dg, "GameType": "Showdown Captain Mode"}, 96,
                                       {}, names, None) is None
    g = DK.learned_game_types["MLB"][96]["groups"]
    assert len(g) <= DK.MAX_LEARNED_GROUPS == 200 and g == list(range(4801, 5001))
    # a group still in the lobby (recent) gets no second note
    calls = []
    orig = health.ok
    try:
        health.ok = lambda *a, **k: calls.append(a)
        with health.scope("MLB"):
            for dg in range(4981, 5001):
                DK._learn_game_type("MLB", {"DraftGroupId": dg, "GameType": "Showdown Captain Mode"}, 96, {}, names, None)
    finally:
        health.ok = orig
    assert calls == [] and DK.learned_game_types["MLB"][96]["groups"] == list(range(4801, 5001))
    DK.learned_game_types.clear()


def test_f3_learned_note_after_unmodelled_sighting():
    """Side note fixed: a type first seen as unmodelled, later name-mapped, gets its 'learned' note once."""
    DK.learned_game_types.clear()
    fails = []
    orig = health.fail
    try:
        health.fail = lambda *a, **k: fails.append(a)
        with health.scope("MLB"):
            DK._learn_game_type("MLB", {"DraftGroupId": 1, "GameType": "Odd"}, 77, {}, {}, None)
            for dg in (2, 3):
                out = DK._learn_game_type("MLB", {"DraftGroupId": dg, "GameType": "Classic"}, 77, {}, {"Classic": "classic"}, 70)
                assert out == {"kind": "classic", "csv_ct": 70, "learned": True}
    finally:
        health.fail = orig
    assert len(fails) == 1 and "learned (unverified)" in fails[0][1]
    DK.learned_game_types.clear()


def test_f3_existing_502_case(tmp_path):
    from tests import test_mlb_runner as TR
    DK.learned_game_types.clear()
    TR.test_game_types_learned_by_name_and_others_ignored(tmp_path)
    DK.learned_game_types.clear()


# ── C1 / A4BS-3, A4BS-4 ──────────────────────────────────────────────────────
def _gate(tmp_path, monkeypatch):
    from tests import test_mlb_history_gate as G
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    DK.learned_game_types.clear()
    return G


def test_a4bs3_no_stale_lineups(tmp_path, monkeypatch):
    G = _gate(tmp_path, monkeypatch)
    from pipeline.sports.mlb import runner as R
    games = G._prior_games(5)
    net = G._slate_net()
    r = G._synthetic(R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text))
    G._seed_cache(r, games)
    G._seed_games(r, [g["pk"] for s in games.values() for g in s])
    G._run(r)
    r.opt(G.S.NOW, 501)
    r.sim(G.S.NOW, {"slate_id": 501, "phase": "fast"})
    root = tmp_path / "data" / "mlb"
    assert any((root / "lineups").glob("*.json"))
    (r.P.history / "games.csv.gz").unlink()
    r.project(G.S.NOW)
    assert not list((root / "lineups").glob("*.json")) if (root / "lineups").exists() else True


def test_a4bs4_partial_season_pct(tmp_path, monkeypatch):
    G = _gate(tmp_path, monkeypatch)
    from pipeline.sports.mlb import runner as R, data as D
    from datetime import timedelta
    games = {season: [{"pk": season * 10000 + k, "away": "LAD", "home": "MIL", "code": "F", "state": "Final",
                       "start_utc": datetime(season, 4, 1, 23, 10, tzinfo=timezone.utc) + timedelta(days=k % 150)}
                      for k in range(2430)] for season in (2025, 2026)}      # a full season each, in season
    r = R.MLBRunner(data_dir=tmp_path / "data")
    G._seed_cache(r, games)
    G._seed_games(r, [g["pk"] for g in games[2025]])          # 2025 complete; 2026 none in history yet
    a, b = D.month_ranges(2026)[-1]
    (r.P.cache / "schedule" / f"{a}_{b}_R.json").unlink()    # 2026 still missing one month schedule
    cov = r.history_coverage(G.S.NOW)
    assert cov["ready"] is False and 45 <= cov["pct"] <= 55, cov
    # it rises as 2026 games arrive (the month schedule still missing: the gate stays closed)
    G._seed_games(r, [g["pk"] for g in games[2025]] + [g["pk"] for g in games[2026][:1000]])
    cov2 = r.history_coverage(G.S.NOW)
    assert cov2["ready"] is False and cov2["pct"] >= cov["pct"], (cov, cov2)
    # every game in history but the month still missing: still closed
    G._seed_games(r, [g["pk"] for s_ in games.values() for g in s_])
    cov = r.history_coverage(G.S.NOW)
    assert cov["ready"] is False and cov["pct"] < 100


# ── C1 / A4BS-5: one counted MLB call = one HTTP attempt ─────────────────────
def _fake_pool(monkeypatch, outcome):
    import urllib3
    from urllib3.connectionpool import HTTPConnectionPool
    calls = []

    def fake(self, conn, method, url, *a, **k):
        calls.append(url)
        if outcome == "conn":
            raise urllib3.exceptions.NewConnectionError(conn, "refused (fake, no socket)")
        return urllib3.response.HTTPResponse(body=io.BytesIO(b'{"ok": 1}'), headers={"Content-Type": "application/json"},
                                             status=outcome, preload_content=False, request_method=method)
    monkeypatch.setattr(HTTPConnectionPool, "_make_request", fake)
    return calls


@pytest.mark.parametrize("outcome", [503, 429, "conn", 200])
def test_a4bs5_once_is_one_attempt(monkeypatch, outcome):
    import requests
    from pipeline import http as H
    monkeypatch.setattr(H, "_session_once", None)
    calls = _fake_pool(monkeypatch, outcome)
    if outcome == 200:
        assert H.get_json_once("https://example.invalid/x") == {"ok": 1}
        assert H.get_text_once("https://example.invalid/y") == '{"ok": 1}'
        assert len(calls) == 2
        return
    with pytest.raises(requests.RequestException):
        H.get_json_once("https://example.invalid/x")
    assert len(calls) == 1
    with pytest.raises(requests.RequestException):
        H.get_text_once("https://example.invalid/y")
    assert len(calls) == 2


def test_a4bs5_mlb_counted_clients_use_once(tmp_path, monkeypatch):
    from pipeline import http as H
    from pipeline.sports.mlb import runner as R
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    seen = []
    for name in ("get_json", "get_text", "get_json_once", "get_text_once"):
        monkeypatch.setattr(H, name, (lambda n: lambda url, **k: seen.append(n) or ("x" if "text" in n else {}))(name))
    r = R.MLBRunner(data_dir=tmp_path / "data")
    r.sleep = lambda s: None                     # no real pacing waits in the test
    r._get("https://example.invalid/a")
    r.client(1).get_json("https://example.invalid/b")
    r._savant_client(1, None).get_json("https://example.invalid/c")
    assert seen == ["get_json_once", "get_json_once", "get_text_once"]


def _funcs(src: str, names) -> dict:
    tree = ast.parse(src)
    return {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}


@pytest.mark.skipif(not (BASE_SRC / "pipeline" / "http.py").exists(), reason="baseline src (dev cache) absent")
def test_http_shared_session_unchanged():
    from pipeline import http as H
    names = ("session", "get_text", "get_json", "get_bytes")
    base = _funcs((BASE_SRC / "pipeline" / "http.py").read_text(), names)
    assert set(base) == set(names)
    for n in names:
        assert inspect.getsource(getattr(H, n)).rstrip() == base[n].rstrip(), n


# ── C2: the dev 2024 history and the backtest audit fields ───────────────────
def _syn_games(h: pd.DataFrame) -> pd.DataFrame:
    """A GAME_COLUMNS frame from synthetic player rows (home flag per row)."""
    from pipeline.sports.mlb import data as D
    rows = []
    for pk, g in h.groupby("game_pk"):
        hm, aw = g[g["home"].astype(bool)].iloc[0], g[~g["home"].astype(bool)].iloc[0]
        rows.append({"season": int(hm["season"]), "date": str(hm["date"]), "game_pk": int(pk), "status_code": "F",
                     "park": hm["park"], "away": aw["team"], "home": hm["team"],
                     "away_runs": int(aw["team_runs"]), "home_runs": int(hm["team_runs"])})
    return pd.DataFrame(rows).reindex(columns=D.GAME_COLUMNS)


def _two_seasons():
    from datetime import date
    h24 = S.history(days=24, end=date(2024, 6, 30), seed=5)
    h24 = h24.assign(game_pk=h24["game_pk"] + 100000)
    h25 = S.history(days=24, end=date(2025, 6, 30), seed=6)
    return h24, h25


def test_load_dev_history_concatenates_older_first(tmp_path):
    from pipeline.sports.mlb import backtest as B, data as D
    h24, h25 = _two_seasons()
    D.save_history(h24, _syn_games(h24), tmp_path / "h24", pd.DataFrame({"date": ["2024-06-01"], "postponed": [0]}))
    D.save_history(h25, _syn_games(h25), tmp_path / "h", pd.DataFrame({"date": ["2025-06-01"], "postponed": [1]}))
    pg, gm, sc = B.load_dev_history(tmp_path / "h", extra=[tmp_path / "h24"])
    assert len(pg) == len(h24) + len(h25) and len(gm) == h24["game_pk"].nunique() + h25["game_pk"].nunique()
    assert list(pg["season"].iloc[[0, -1]]) == [2024, 2025] and list(sc["postponed"]) == [0, 1]
    bad = tmp_path / "bad"
    D.save_history(h24.drop(columns=["dk_fp"]), _syn_games(h24), bad)
    with pytest.raises(ValueError):
        B.load_dev_history(tmp_path / "h", extra=[bad])


def test_run_all_judges_2025_plus_only_and_has_the_new_fields(tmp_path):
    """AC4c-2.3 / 2.4: 2024 rows are history only; the plain baseline, slot fields and scoring are written."""
    from pipeline.sports.mlb import backtest as B
    h24, h25 = _two_seasons()
    hist = pd.concat([h24, h25], ignore_index=True)
    gm = pd.concat([_syn_games(h24), _syn_games(h25)], ignore_index=True)
    doc = B.run_all(hist, out_root=tmp_path, games=gm, schedule=pd.DataFrame(), n=20, last_days=None)
    assert doc["design"]["seasons"] == [2025] and set(doc["metrics"]) <= {"all", "2025"}
    hb = doc["metrics"]["all"]["hitter"]
    assert {"rmse_base_plain", "ratio_plain", "bias_by_slot", "pa_gap_by_slot"} <= set(hb)
    assert set(hb["bias_by_slot"]) == {str(i) for i in range(1, 10)}
    assert {"bias_home", "bias_away", "pa_gap", "per_pa"} <= set(doc["metrics"]["all"]["team_runs"])
    assert doc["scoring"]["verified"] is False and doc["scoring"]["id"]
    assert "2024: backtest history only (not judged)" in doc["design"]["walk_forward"]
    # the weekly (production) audit shape: scoring present and unverified
    wk = B.run_all(hist, out_root=tmp_path, games=gm, schedule=pd.DataFrame(), n=20, last_days=3)
    assert wk["scoring"]["verified"] is False and set(wk["design"]["seasons"]) <= {2025, 2026}


def test_base_plain_by_hand():
    from datetime import date
    from pipeline.sports.mlb import backtest as B, model as M
    h = S.history(days=40, end=date(2025, 6, 30), seed=7)
    day = sorted(h["date"].astype(str).unique())[-1]
    F = M.Features(h[h["date"].astype(str) < day], day, {})
    B._BASE_CACHE.clear()
    st = F.H[F.H["starter"] == 1]
    lg = float(st["dk_fp"].mean())
    for pid in list(st["player_id"].unique())[:5] + [-1]:
        v = list(st[st["player_id"] == pid]["dk_fp"].tail(30))
        assert B._base_h_plain(F, pid) == pytest.approx((sum(v) + 10 * lg) / (len(v) + 10))


def test_production_never_reads_history_2024(tmp_path, monkeypatch):
    """AC4c-2.2: the runner has no path to the dev 2024 history, and its outputs are byte-identical
    with or without a data/mlb/history_2024 dir present."""
    src = (REPO / "pipeline" / "sports" / "mlb" / "runner.py").read_text()
    assert "history_2024" not in src and "load_dev_history" not in src
    from tests import test_mlb_history_gate as G
    from pipeline.sports.mlb import runner as R, data as D
    outs = []
    for k, with24 in enumerate((False, True)):
        d = tmp_path / f"d{k}" / "data"
        monkeypatch.setattr(config, "DATA_DIR", d)
        DK.learned_game_types.clear()
        if with24:
            h24, _ = _two_seasons()
            D.save_history(h24, _syn_games(h24), d / "mlb" / "history_2024")
        games = G._prior_games(5)
        net = G._slate_net()
        r = G._synthetic(R.MLBRunner(data_dir=d, get_json=net.get_json, get_text=net.get_text))
        G._seed_cache(r, games)
        G._seed_games(r, [g["pk"] for s_ in games.values() for g in s_])
        G._run(r)
        root = d / "mlb"
        outs.append({str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
                     if p.is_file() and p.suffix == ".csv" and "history" not in str(p.relative_to(root))})
    assert outs[0] and outs[0] == outs[1]


# ── C3 / F1: the Savant fix, the mechanics constants and the fit guards ──────
def _rates(day="2026-04-01", savant=None, seed=7, fixed_slots=False):
    from datetime import date
    from pipeline.sports.mlb import model as M
    h = S.history(days=40, end=date(2025, 6, 30), seed=seed)
    if fixed_slots:                 # every starter always bats in his modal slot
        st = (h["role"] == "H") & (h["starter"] == 1)
        mode = h[st].groupby("player_id")["order"].agg(lambda x: int(x.mode().iloc[0]))
        h.loc[st, "order"] = h.loc[st, "player_id"].map(mode)
    F = M.Features(h, day, {})
    return M.Rates(F, savant or {}, int(day[:4])), F, h


def test_savant_slot_relative_no_double_count():
    """A league whose xwOBA ratio is fully explained by slot: r == 1 for every slot's starters, so
    the Savant board adds nothing on top of the slot prior."""
    _, F, h = _rates(fixed_slots=True)
    st = h[(h["role"] == "H") & (h["starter"] == 1)]
    assert (st.groupby("player_id")["order"].nunique() == 1).all()
    slot_of = st.groupby("player_id")["order"].first()
    sav = {("H", int(p)): 0.85 + 0.03 * s for p, s in slot_of.items()}
    Rs, _, _ = _rates(savant=sav, fixed_slots=True)
    R0, _, _ = _rates(fixed_slots=True)
    for s in range(1, 10):
        assert Rs.savant_slot[s] == pytest.approx(0.85 + 0.03 * s)
    for p, s in list(slot_of.items())[:20]:
        assert np.allclose(Rs.hitter(int(p), s), R0.hitter(int(p), s))


def test_savant_hr_linear():
    from pipeline.sports.mlb import model as M
    for sv in (0.8, 1.0, 1.2):
        R, _, _ = _rates(savant={("H", 999999): sv})
        R.savant_slot = {}                    # no slot reference: the league value 1.0
        v = R.hitter(999999, None)
        assert v[3] == pytest.approx(R.lg[3] * sv, rel=1e-9)        # HR scales by r, not r^2
        assert v[0] == pytest.approx(R.lg[0] * sv, rel=1e-9)
    del M


def test_home_mult_closed_form():
    from pipeline.sports.mlb import calibrate as C
    rows = []
    for pk, park in ((1, "X"), (2, "X"), (3, None)):
        big = 50 if park is None else 1          # the neutral-site game is excluded
        rows.append({"date": "2025-05-01", "game_pk": pk, "role": "H", "home": True, "pa": 100 * big,
                     "1b": 20 * big, "2b": 6, "3b": 1, "hr": 4, "bb": 9, "hbp": 1, "so": 18})
        rows.append({"date": "2025-05-01", "game_pk": pk, "role": "H", "home": False, "pa": 100 * big,
                     "1b": 10 * big, "2b": 6, "3b": 1, "hr": 1, "bb": 9, "hbp": 1, "so": 20})
    pg = pd.DataFrame(rows)
    gm = pd.DataFrame({"date": ["2025-05-01"] * 3, "game_pk": [1, 2, 3], "park": ["X", "X", None]})
    m = C.home_mult(pg, gm)
    assert m["1b"] == pytest.approx(2 ** 0.5, abs=1e-4) and m["hr"] == pytest.approx(2.0, abs=1e-4)
    assert m["2b"] == pytest.approx(1.0) and m["k"] == pytest.approx((18 / 20) ** 0.5, abs=1e-4)


def test_home_mult_applied_home_only(monkeypatch):
    from types import SimpleNamespace as NS
    from pipeline.sports.mlb import backtest as B, model as M, sim as G
    monkeypatch.setattr(G, "HOME_MULT", np.array([1.1, 1.2, 1.3, 1.4, 1.5, 0.9]))
    assert np.allclose(M.home_mult(True), [1.1, 1.2, 1.3, 1.4, 1.5, 0.9, 1.0])
    assert np.allclose(M.home_mult(False), [1 / 1.1, 1 / 1.2, 1 / 1.3, 1 / 1.4, 1 / 1.5, 1 / 0.9, 1.0])
    assert np.allclose(M.home_mult(None), np.ones(7))
    seen = []
    monkeypatch.setattr(M, "matchup", lambda R, p, b, v, t, pf, wx, slot=None, home=None: seen.append(home) or np.ones(7) / 7)
    R = NS(parks={}, pitcher=lambda p: np.ones(7) / 7, bullpen=lambda t: np.ones(7) / 7, sb=lambda p: (0.0, 0.0),
           sp_bf=lambda p: 22.0, exit_p=lambda p, s: np.ones(8) / 8)
    F = NS(throws=lambda p: "R", bats=lambda p: "R")
    lu = {"A": list(range(1, 10)), "H": list(range(11, 20))}
    B._sides(R, F, {"park": "X", "weather": {}}, lu, {"A": 1, "H": 2}, "A", "H")
    assert seen == [False] * 18 + [True] * 18
    seen.clear()
    B._sides(R, F, {"park": None, "weather": {}}, lu, {"A": 1, "H": 2}, "A", "H")      # neutral / unknown park
    assert seen == [None] * 36


def _subbed_history():
    """Synthetic starts with substitutes: per-player sub rates differ and so do start counts."""
    from datetime import date
    h = S.history(days=40, end=date(2025, 6, 30), seed=9)
    rng = np.random.default_rng(1)
    st = h[(h["role"] == "H") & (h["starter"] == 1)]
    rate = {p: rng.uniform(0.02, 0.5) for p in st["player_id"].unique()}
    subs = []
    for r in st.to_dict("records"):
        if rng.random() < rate[r["player_id"]]:
            subs.append({**r, "player_id": 7000000 + len(subs), "starter": 0, "sub": 1, "pa": 1})
    return pd.concat([h, pd.DataFrame(subs)[h.columns]], ignore_index=True)


def test_sub_centre_matches_slot_table(monkeypatch):
    """M2: with sub_centre on, the starters' (decay-weighted) mean exit probability equals the slot table."""
    from pipeline.sports.mlb import model as M, sim as G
    h = _subbed_history()
    F = M.Features(h, "2025-07-01", {})
    R = M.Rates(F, {}, 2025)
    st = F.H[(F.H["starter"] == 1) & F.H["order"].between(1, 9)]
    w = 0.5 ** ((pd.Timestamp("2025-07-01") - pd.to_datetime(st["date"])).dt.days.to_numpy() / M.HALF_LIFE_DAYS)
    for on in (True, False):
        monkeypatch.setattr(G, "SUB_CENTRE", on)
        q = np.array([1.0 - R.exit_p(int(p), int(o))[-1] for p, o in zip(st["player_id"], st["order"])])
        for s in range(1, 10):
            m = st["order"].to_numpy() == s
            mean = float((q[m] * w[m]).sum() / w[m].sum())
            if on:
                assert mean == pytest.approx(R.sub_q[s - 1], abs=0.01), s
    monkeypatch.setattr(G, "SUB_CENTRE", False)


def test_sept_term(monkeypatch):
    from pipeline.sports.mlb import calibrate as C, model as M, sim as G
    h = _subbed_history()
    monkeypatch.setattr(G, "SEPT_SUB_MULT", 1.5)
    q = {}
    for day in ("2025-08-15", "2025-09-15"):
        R = M.Rates(M.Features(h, day, {}), {}, 2025)
        R.sub_player = {}                         # same table both days: only the September term differs
        R.sub_q = np.full(9, 0.2)
        q[day] = 1.0 - R.exit_p(None, 3)[-1]
    assert q["2025-08-15"] == pytest.approx(0.2) and q["2025-09-15"] == pytest.approx(0.3)
    # the closed form: September share / April-August share
    rows = []
    for k, (month, subbed) in enumerate([(5, 1), (5, 0), (5, 0), (5, 0), (9, 1), (9, 0)]):
        base = {"date": f"2025-{month:02d}-10", "game_pk": k, "team": "A", "order": 1, "role": "H"}
        rows.append({**base, "starter": 1, "sub": 0})
        if subbed:
            rows.append({**base, "starter": 0, "sub": 1})
    assert C.sept_sub_mult(pd.DataFrame(rows)) == pytest.approx(0.5 / 0.25)


def _toy_side(p1b=0.5):
    from pipeline.sports.mlb import sim as G
    v = np.array([p1b, 0, 0, 0, 0, 1 - p1b, 0.0])          # singles and strikeouts only
    return G.Side(np.tile(v, (9, 1)), np.tile(v, (9, 1)), np.zeros(9), np.zeros(9), 27.0)


def test_two_out_advancement(monkeypatch):
    """Fixed RNG: the 2-out constants equal to the < 2-out ones reproduce the 4b sim exactly; sending
    every runner from second on a 2-out single scores more runs, holding them all scores fewer."""
    from pipeline.sports.mlb import sim as G
    runs = {}
    for val in (G.P_2ND_SCORES_ON_1B, 1.0, 0.0):
        monkeypatch.setattr(G, "P_2ND_SCORES_ON_1B_2OUT", val)
        r = G.simulate(_toy_side(), _toy_side(), 4000, np.random.default_rng(5))
        runs[val] = float(r["away"]["runs"].mean() + r["home"]["runs"].mean())
    monkeypatch.setattr(G, "P_2ND_SCORES_ON_1B_2OUT", G.P_2ND_SCORES_ON_1B)
    monkeypatch.setattr(G, "P_1ST_SCORES_ON_2B_2OUT", G.P_1ST_SCORES_ON_2B)
    assert runs[1.0] > runs[G.P_2ND_SCORES_ON_1B] > runs[0.0]
    # (the reference-loop equality with the 4b constants is in test_mlb_sim.py, pinned to the 4b values)


def test_sim_counters_change_no_output():
    from pipeline.sports.mlb import sim as G
    a = G.simulate(_toy_side(0.3), _toy_side(0.3), 1000, np.random.default_rng(2))
    cnt = {}
    b = G.simulate(_toy_side(0.3), _toy_side(0.3), 1000, np.random.default_rng(2), counters=cnt)
    for side in ("away", "home"):
        assert np.array_equal(a[side]["runs"], b[side]["runs"]) and np.array_equal(a[side]["dk_h"], b[side]["dk_h"])
    ok = b["innings"] < G.MAX_INNINGS          # a game still tied after 13 gets a coin-flip run with no PA (by design)
    assert ok.mean() > 0.95
    for i, side in enumerate(("away", "home")):
        c = cnt["sides"][i]
        pa = b[side]["hitters"]["pa"].sum(1)
        # the accounting rule (R4C.1): PA = outs + R + LOB - ghost runners
        assert np.array_equal(pa[ok], (c["outs"] + b[side]["runs"] + c["lob"] - c["ghost"])[ok]), side


def test_mechanics_json_schema_and_bounds():
    from pipeline.sports.mlb import calibrate as C, sim as G
    doc = json.loads(G.MECHANICS_PATH.read_text())
    c = doc["constants"]
    assert set(c) == {"home_mult", "sub_centre", "sept_sub_mult", *C.OPT} and set(c["home_mult"]) == set(C.HOME_KEYS)
    if c == C.IDENTITY:
        return                                      # the Wave 4b values (SD-2 revert)
    for k in C.OPT:
        lo, hi = C.BOUNDS[k]
        assert lo <= c[k] <= hi, k
    assert all(0.8 <= v <= 1.25 for v in c["home_mult"].values()) and 1.0 <= c["sept_sub_mult"] <= 2.0
    assert doc["fit"]["history_max_date"] < C.FIT_BEFORE and doc["fit"]["data"].startswith("2024-25")


def test_fit_refuses_2026_rows():
    from pipeline.sports.mlb import calibrate as C
    df = pd.DataFrame({"date": ["2025-09-30", "2026-03-27"], "game_pk": [1, 2], "park": ["X", "X"], "status_code": ["F", "F"]})
    with pytest.raises(ValueError):
        C.assert_pre2026(df)
    with pytest.raises(ValueError):
        C.fit_days(df)
    with pytest.raises(ValueError):
        C.home_mult(df.assign(role="H"), df)
    assert list(C.drop_2026(df)["date"]) == ["2025-09-30"]


def test_calibrate_not_imported_by_runner():
    """No production module imports calibrate (AST: every import statement), and none names it."""
    for f in sorted((REPO / "pipeline").rglob("*.py")):
        if f.name == "calibrate.py":
            continue
        src = f.read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            assert not any("calibrate" in n for n in names), f


JUDGE = REPO / "data" / ".devcache" / "tools" / "mlb_w4c_judge.py"


@pytest.mark.skipif(not JUDGE.exists(), reason="dev tool (local only)")
def test_c4_runner_refuses_without_freeze(tmp_path, monkeypatch, capsys):
    """The judge returns before loading any data: no freeze record, or any file differing from it."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("w4c_judge", JUDGE)
    J = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(J)
    monkeypatch.setattr(sys, "argv", ["judge", "--freeze", str(tmp_path / "none.json")])
    assert J.main() == 2 and "REFUSED: no freeze record" in capsys.readouterr().out
    bad = tmp_path / "f.json"
    bad.write_text(json.dumps({"files": {"pipeline/sports/mlb/sim.py": "0" * 64}, "S": 300}))
    monkeypatch.setattr(sys, "argv", ["judge", "--freeze", str(bad)])
    assert J.main() == 2 and "REFUSED: live files differ" in capsys.readouterr().out
    assert "pandas" not in J.__dict__                      # nothing was loaded


@pytest.mark.skipif(not (REPO / "data" / "mlb" / "history_2024" / "games.csv.gz").exists(), reason="local dev data only")
def test_fit_moments_in_sample_2025():
    """The installed constants' provenance: fitted on 2024-25 only, and the fit moved the moments toward real."""
    from pipeline.sports.mlb import calibrate as C, sim as G
    doc = json.loads(G.MECHANICS_PATH.read_text())
    if doc["constants"] == C.IDENTITY:
        pytest.skip("Wave 4b constants installed (no fit)")
    f = doc["fit"]
    assert f["history_max_date"] < "2026-01-01" and f["fit_days"]["last"] < "2026-01-01"
    b, a = f["moments_before_4b"]["pooled"], f["moments_after"]["pooled"]
    for q in ("pa", "lob"):
        assert abs(a[q]["sim"] - a[q]["real"]) < abs(b[q]["sim"] - b[q]["real"]), q


# ── C5 (F2): the pinned reference block, the note rule (SD-1), the weekly audit keeps both ──
NOTE_4B = ("MLB model, first season: read with care. Tested walk-forward on 2025–26 (83,250 hitter games, "
           "9,250 starts). It beats a trailing-average baseline by about 1% on hitter and pitcher DK-points error, "
           "2.5% on strikeouts and 1% on team runs, short of its targets. Hitters project about 0.2 pts high. "
           "Its outcome ranges are well calibrated and its postponement risk beats the base rate. "
           "No market data was used in the test.")
# The 4b pooled block (A4B.4 / data/mlb/audit.json at ca8a83ad), hitter ratio_plain from the Analyst's A4B.4 recompute
M4B = {"hitter": {"n": 83250, "bias": 0.2285, "ratio": 0.9916, "ratio_plain": 0.9937},
       "pitcher": {"n": 9250, "ratio": 0.9884, "k_ratio": 0.9752}, "team_runs": {"ratio": 0.9915}}
V4B = {"hitter_rmse": {"pass": False}, "pitcher_rmse": {"pass": False}, "pitcher_k_mae": {"pass": False},
       "team_runs_mae": {"pass": False}, "hitter_coverage": {"pass": True}, "pitcher_coverage": {"pass": True},
       "ppd_brier": {"pass": True}}


def test_note_rule_reproduces_4b_text():
    from pipeline.sports.mlb import backtest as B
    assert B.READ_WITH_CARE_4B == NOTE_4B
    assert B.note_from_block(M4B, V4B, True, "2025–26") == NOTE_4B


def test_note_rule_cases():
    import copy
    from pipeline.sports.mlb import backtest as B
    assert [B._edge(r) for r in (1.0, 1.002, 0.996, 0.995, 0.986, 0.985, 0.9752, 0.9776, 0.9775, 0.96)] == [
        "no edge", "no edge", "less than 1%", "about 1%", "about 1%", "1.5%", "2.5%", "2%", "2.5%", "4%"]
    m = copy.deepcopy(M4B)
    m["hitter"]["bias"] = 0.04
    assert "Hitter projections are unbiased on average." in B.note_from_block(m, V4B, True, "x")
    m["hitter"]["bias"] = -0.149
    assert "Hitters project about 0.1 pts low." in B.note_from_block(m, V4B, True, "x")
    m["hitter"]["bias"] = 0.15
    assert "Hitters project about 0.2 pts high." in B.note_from_block(m, V4B, True, "x")
    m["pitcher"]["ratio"] = 0.97                                    # split hitter / pitcher phrases
    t = B.note_from_block(m, V4B, True, "x")
    assert "by about 1% on hitter, 3% on pitcher DK-points error, 2.5% on strikeouts and 1% on team runs, short of its targets." in t
    v = copy.deepcopy(V4B)
    v["pitcher_k_mae"]["pass"] = True
    assert "meeting its strikeout target and short of the others." in B.note_from_block(m, v, True, "x")
    for k in B.NOTE_TARGET_NAMES:
        v[k]["pass"] = True
    assert ", meeting its targets." in B.note_from_block(m, v, True, "x")
    v["hitter_coverage"]["pass"] = False
    assert "Its outcome ranges are not well calibrated, but its postponement risk beats the base rate." in B.note_from_block(m, v, True, "x")
    m["team_runs"]["ratio"] = 1.01
    assert "and 2.5% on strikeouts, with no edge on team runs" in B.note_from_block(m, V4B, False, "x")
    assert "well calibrated, but its postponement risk does not beat the base rate." in B.note_from_block(m, V4B, False, "x")


def test_reference_committed_and_note_matches():
    from pipeline.sports.mlb import backtest as B
    ref = B.load_reference()
    assert ref is not None and set(ref["metrics"]) == {"all", "2025", "2026"}
    assert B.READ_WITH_CARE == B.note_from_reference(ref)
    assert "Tested walk-forward on 2026, out of sample" in B.READ_WITH_CARE
    assert f"({ref['metrics']['2026']['hitter']['n']:,} hitter games, {ref['metrics']['2026']['pitcher']['n']:,} starts)" in B.READ_WITH_CARE
    assert ref["labels"]["2026"] == "out of sample" and "in-sample" in ref["labels"]["2025"]
    assert set(ref["verdicts_by_season"]) == {"2025", "2026"}


def test_reference_constants_sha():
    import hashlib
    from pipeline.sports.mlb import backtest as B
    ref = B.load_reference()
    live = hashlib.sha256((REPO / "pipeline/sports/mlb/mechanics.json").read_bytes()).hexdigest()
    assert ref["constants_sha"] == live


def _mini_audit(tmp_path, monkeypatch, last_days):
    from pipeline.sports.mlb import backtest as B
    fake = {"hitter": [], "pitcher": [], "T": []}
    monkeypatch.setattr(B, "walk_forward", lambda *a, **k: fake)
    monkeypatch.setattr(B, "ppd_metrics", lambda sch: {})
    monkeypatch.setattr(B, "metrics", lambda rec: {"all": {"hitter": {"n": 9, "ratio": 1.0, "coverage": {"0.5": 0.5}},
                                                            "pitcher": {"n": 1, "ratio": 1.0, "k_ratio": 1.0, "coverage": {"0.5": 0.5}},
                                                            "team_runs": {"n": 2, "ratio": 1.0}}})
    import pandas as pd
    games = pd.DataFrame({"date": ["2026-07-01", "2026-07-02"], "season": [2026, 2026], "status_code": ["F", "F"]})
    return B.run_all(pd.DataFrame(), out_root=tmp_path, games=games, schedule=pd.DataFrame(), n=10, last_days=last_days)


def test_weekly_audit_keeps_reference_and_scoring(tmp_path, monkeypatch):
    import json
    from pipeline.sports.mlb import backtest as B
    doc = _mini_audit(tmp_path, monkeypatch, 14)
    on_disk = json.loads((tmp_path / "mlb" / "audit.json").read_text())
    assert on_disk["reference"] == B.load_reference() == json.loads(B.REFERENCE_PATH.read_text())
    assert on_disk["scoring"]["verified"] is False and doc["scoring"]["verified"] is False
    assert on_disk["note"] == B.READ_WITH_CARE
    assert on_disk["window"] == {"last_days": 14, "n_hitter": 9, "label": "last 14 game days, n = 9"}
    full = _mini_audit(tmp_path, monkeypatch, None)
    assert "window" not in full and full["reference"] == on_disk["reference"]


def test_placeholder_has_reference(tmp_path):
    import json
    from pipeline.sports.mlb import backtest as B
    from pipeline.sports.mlb.runner import MLBRunner
    from pipeline.sports.paths import paths

    class _R(MLBRunner):                      # no network, no config: only the placeholder path
        P = None
    r = _R.__new__(_R)
    r.P, r.sport = paths("MLB", tmp_path), "MLB"
    r.cfg = lambda: {"scoring": {"id": "mlb-v1", "verified": False, "source": "s", "as_of": "d"}}
    r.P.root.mkdir(parents=True, exist_ok=True)
    r._audit_placeholder()
    doc = json.loads((r.P.root / "audit.json").read_text())
    assert doc["reference"] == B.load_reference() and doc["note"] == B.READ_WITH_CARE and doc["scoring"]["verified"] is False


# ── C4C-1 (Critic): an existing audit.json gets note / reference / scoring refreshed, nothing else ──
def _placeholder_runner(root):
    from pipeline.sports.mlb.runner import MLBRunner
    from pipeline.sports.paths import paths

    class _R(MLBRunner):                      # no network, no config: only the placeholder path
        P = None
    r = _R.__new__(_R)
    r.P, r.sport = paths("MLB", root), "MLB"
    r.cfg = lambda: {"scoring": {"id": "mlb-v1", "verified": False, "source": "s", "as_of": "d"}}
    r.P.root.mkdir(parents=True, exist_ok=True)
    return r


def _dump(obj):
    return json.dumps(obj, indent=1, default=str)     # the runner's _write_json format


def test_c4c1_4b_placeholder_upgraded(tmp_path):
    from pipeline.sports.mlb import backtest as B
    r = _placeholder_runner(tmp_path)
    p = r.P.root / "audit.json"
    p.write_text(_dump({"version": 1, "sport": "MLB", "note": B.READ_WITH_CARE_4B,
                        "scoring": {"id": "mlb-v1", "verified": False, "source": "s", "as_of": "old"}}))
    r._audit_placeholder()
    doc = json.loads(p.read_text())
    assert doc["note"] == B.READ_WITH_CARE != B.READ_WITH_CARE_4B
    assert doc["reference"] == B.load_reference() is not None
    assert doc["scoring"] == {"id": "mlb-v1", "verified": False, "source": "s", "as_of": "d"}
    assert doc["scoring"]["verified"] is False
    assert list(doc)[:4] == ["version", "sport", "note", "scoring"] and doc["version"] == 1
    assert not p.with_suffix(".json.tmp").exists()


def test_c4c1_weekly_audit_keeps_metrics_window_verdicts(tmp_path):
    from pipeline.sports.mlb import backtest as B
    r = _placeholder_runner(tmp_path)
    p = r.P.root / "audit.json"
    metrics = {"all": {"hitter": {"n": 9, "ratio": 0.98731234567, "bias": 0.1430000001, "coverage": {"0.5": 0.5}}}}
    window = {"last_days": 14, "n_hitter": 9, "label": "last 14 game days, n = 9"}
    verdicts = {"hitter_rmse": {"pass": False, "value": 0.98731234567}}
    weekly = {"version": 1, "sport": "MLB", "generated_at": "2027-04-05T14:00:00+00:00", "label": "x",
              "note": B.READ_WITH_CARE_4B, "metrics": metrics, "ppd": {"brier": 0.01}, "verdicts": verdicts,
              "targets": B.TARGETS, "scoring": {"id": "mlb-v1", "verified": False, "source": "s", "as_of": "d"},
              "reference": {"stale": True}, "window": window}
    p.write_text(_dump(weekly))
    r._audit_placeholder()
    doc = json.loads(p.read_text())
    for k in ("metrics", "window", "verdicts", "ppd", "targets", "generated_at", "label", "version", "sport"):
        assert _dump(doc[k]) == _dump(weekly[k])
    assert list(doc) == list(weekly)                       # key order kept
    assert doc["note"] == B.READ_WITH_CARE and doc["reference"] == B.load_reference()
    assert doc["scoring"] == weekly["scoring"] and doc["scoring"]["verified"] is False
    # a weekly audit that is already current is not rewritten at all
    current = dict(weekly, note=B.READ_WITH_CARE, reference=B.load_reference())
    p.write_text(_dump(current))
    before = p.read_bytes()
    mtime = p.stat().st_mtime_ns
    r._audit_placeholder()
    assert p.read_bytes() == before and p.stat().st_mtime_ns == mtime


def test_c4c1_second_call_is_noop(tmp_path):
    from pipeline.sports.mlb import backtest as B
    r = _placeholder_runner(tmp_path)
    p = r.P.root / "audit.json"
    p.write_text(_dump({"version": 1, "sport": "MLB", "note": B.READ_WITH_CARE_4B,
                        "scoring": {"id": "mlb-v1", "verified": False, "source": "s", "as_of": "d"}}))
    r._audit_placeholder()
    first = p.read_bytes()
    mtime = p.stat().st_mtime_ns
    r._audit_placeholder()
    assert p.read_bytes() == first and p.stat().st_mtime_ns == mtime
    # empty dir: written once, then a no-op too
    r2 = _placeholder_runner(tmp_path / "fresh")
    r2._audit_placeholder()
    b = r2.P.root.joinpath("audit.json").read_bytes()
    r2._audit_placeholder()
    assert r2.P.root.joinpath("audit.json").read_bytes() == b


# ── C4C-4 (Critic): a type first name-mapped, later unmapped, no KeyError on "groups" ──
def test_c4c4_mapped_then_unmapped_no_keyerror():
    DK.learned_game_types.clear()
    with health.scope("MLB"):
        out = DK._learn_game_type("MLB", {"DraftGroupId": 1, "GameType": "Classic"}, 88, {}, {"Classic": "classic"}, None)
        assert out == {"kind": "classic", "csv_ct": 88, "learned": True}
        assert DK._learn_game_type("MLB", {"DraftGroupId": 2, "GameType": "Renamed"}, 88, {}, {}, None) is None
        assert DK._learn_game_type("MLB", {"DraftGroupId": 2, "GameType": "Renamed"}, 88, {}, {}, None) is None
    assert DK.learned_game_types["MLB"][88]["groups"] == [2]
    DK.learned_game_types.clear()
