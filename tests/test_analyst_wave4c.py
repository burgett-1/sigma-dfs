"""Analyst-4c (Wave 4c, MLB follow-ups): independent checks of the no-leak protocol, the C4
judgment, the pre-registered outcome rows, the F1 mechanics, the C1 fixes, the C2 isolation of
the 2024 dev history and the C5 reference block. Tests marked local skip without the dev data
(data/.devcache, data/mlb/history*). Nothing here writes outside tmp_path; 0 network."""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
W4C = REPO / "data" / ".devcache" / "w4c"
TOOLS = REPO / "data" / ".devcache" / "tools"
CACHE = REPO / "data" / ".devcache" / "cache" / "mlb"
HIST = REPO / "data" / "mlb" / "history"
H24 = REPO / "data" / "mlb" / "history_2024"
BASE_SRC = REPO / "data" / ".devcache" / "baselines" / "ca8a83ad" / "src"
MLB = REPO / "pipeline" / "sports" / "mlb"

local_state = pytest.mark.skipif(not (W4C / "freeze.json").exists(), reason="local dev state only")
local_hist = pytest.mark.skipif(not (H24 / "games.csv.gz").exists() or not (HIST / "games.csv.gz").exists(),
                                reason="local dev history only")


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _utc_mtime(p) -> float:
    return Path(p).stat().st_mtime


# ── 1. the no-leak protocol ──────────────────────────────────────────────────
@local_state
def test_a4c_freeze_precedes_the_judge_and_is_recorded():
    """freeze.json is older than every C4 output; its sha is the one progress.json, C4.done,
    judge.json and audit_reference.json carry; the judge ran once (no rerun log)."""
    fz = W4C / "freeze.json"
    h = _sha(fz)
    prog = json.loads((W4C / "progress.json").read_text())
    c4 = json.loads((W4C / "C4.done.json").read_text())
    judge = json.loads((W4C / "C4" / "judge.json").read_text())
    ref = json.loads((MLB / "audit_reference.json").read_text())
    assert prog["steps"]["C4"]["freeze_sha256"] == c4["freeze_sha256"] == judge["freeze_sha256"] == ref["freeze_sha256"] == h
    t = _utc_mtime(fz)
    for p in [W4C / "C4" / x for x in ("audit_full.json", "records.pkl", "judge.json")] + [W4C / "C4log" / "judge_stdout.txt"]:
        assert _utc_mtime(p) > t + 60, p                 # the judge ran ~880 s after the freeze
    assert json.loads(fz.read_text())["written_at"] < ref["generated_at"]
    assert not (W4C / "C4" / "reruns.log").exists() and c4["judge_runs"] == 1
    assert judge["hash_check_after"] == "ok"
    # the C3 step (in-sample, 2025 only) finished before the freeze; C5 after the judge
    assert prog["steps"]["C3"]["finished"] <= json.loads(fz.read_text())["written_at"] < prog["steps"]["C4"]["finished"]
    assert prog["steps"]["C4"]["finished"] < prog["steps"]["C5"]["finished"]


def _strip_c5(src: str) -> str:
    """The live backtest.py minus the C5 edits (made after the judge): the note-rule block, the
    READ_WITH_CARE_4B rename and the run_all `reference` / `window` additions."""
    i = src.index("# ── Wave 4c C5 (F2)")
    end = "READ_WITH_CARE = note_from_reference(load_reference())\n\n\n"
    j = src.index(end) + len(end)
    s = src[:i] + src[j:]
    s = s.replace("# C4B-2 (Critic, Wave 4b, ruling 1): the 4b audit note, verbatim. Wave 4c: the W4c.5 rule reproduces it from the\n"
                  "# 4b pooled numbers (test_note_rule_reproduces_4b_text); the live note is READ_WITH_CARE below (SD-1, the 2026 block)\n"
                  "READ_WITH_CARE_4B = (",
                  "# C4B-2 (Critic, Wave 4b, ruling 1): the audit note, verbatim; the Accuracy tab shows it for MLB\nREAD_WITH_CARE = (")
    s = s.replace(',\n           "scoring": _scoring_block(),\n'
                  '           # Wave 4c C5: the committed C4 block, verbatim (never recomputed here); the rolling window is labelled\n'
                  '           "reference": load_reference()}', ',\n           "scoring": _scoring_block()}')
    s = re.sub(r"    if last_days:\n        nh = int\(.*?\n        doc\[\"window\"\] = .*?\n", "", s, flags=re.S)
    return s


@local_state
def test_a4c_live_files_match_freeze_backtest_only_c5_after():
    """Every frozen file is byte-identical to freeze.json except backtest.py, and backtest.py
    minus exactly the C5 edits hashes to the frozen sha: nothing the judge ran changed after it."""
    fz = json.loads((W4C / "freeze.json").read_text())
    bad = [rel for rel, h in fz["files"].items() if _sha(REPO / rel) != h]
    assert bad == ["pipeline/sports/mlb/backtest.py"], bad
    src = (MLB / "backtest.py").read_text()
    assert hashlib.sha256(_strip_c5(src).encode()).hexdigest() == fz["files"]["pipeline/sports/mlb/backtest.py"]


@local_state
def test_a4c_fit_provenance_2025_days_and_no_2026():
    """r1 / r2 fit on 2025 days only (r0 on 2024 + 2025); every revision's history ends before
    2026; the installed constants are r2 and are what audit_reference / freeze name."""
    live = json.loads((MLB / "mechanics.json").read_text())
    r2 = json.loads((W4C / "C3" / "mechanics_r2.json").read_text())
    assert live == r2 and _sha(MLB / "mechanics.json") == json.loads((MLB / "audit_reference.json").read_text())["constants_sha"]
    for r in (0, 1, 2):
        f = json.loads((W4C / "C3" / f"mechanics_r{r}.json").read_text())["fit"]
        assert f["history_max_date"] < "2026-01-01"
        assert f["fit_days"]["last"] < "2026-01-01"
        if r:
            assert f["fit_days"]["n_2024"] == 0 and f["fit_days"]["first"].startswith("2025") and f["fit_days"]["d24"] is False
    # the fit objective is boxscore moments only: no DK points / bias / RMSE / AC18 quantity
    assert set(live["fit"]["moments_primary"]) <= {"pa", "runs", "lob", "outs", "runs_home", "runs_away"}
    src = (MLB / "calibrate.py").read_text() + (TOOLS / "mlb_w4c_fit.py").read_text()
    for word in ("dk_fp", "dk_points", "rmse", "walk_forward", "run_all", "metrics(", "TARGETS", "audit"):
        assert word not in src, word


def _load_fit_tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location("a4c_fit_tool", TOOLS / "mlb_w4c_fit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scramble_2026(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Every numeric column of the 2026 rows replaced by noise (outcomes, DK points, weather...)."""
    if df is None or not len(df) or "date" not in df:
        return df
    d = df.copy()
    m = d["date"].astype(str) >= "2026-01-01"
    for c in d.columns:
        if c in ("date", "season", "game_pk", "player_id", "team", "home", "away", "role", "starter", "order"):
            continue
        if pd.api.types.is_numeric_dtype(d[c]):
            d.loc[m, c] = rng.integers(0, 50, int(m.sum())).astype(d[c].dtype)
    return d


def _cache_view(tmp: Path, games: pd.DataFrame) -> Path:
    """A symlink view of the MLB dev cache with every 2026 boxscore and the 2026 Savant boards
    replaced by garbage, so any read of them changes or breaks the fit."""
    v = tmp / "cache"
    v.mkdir()
    g26 = set(int(x) for x in games.loc[games["date"].astype(str) >= "2026-01-01", "game_pk"])
    for sub in CACHE.iterdir():
        if sub.name not in ("boxscore", "savant"):
            (v / sub.name).symlink_to(sub)
            continue
        (v / sub.name).mkdir()
        for f in sub.iterdir():
            junk = (sub.name == "boxscore" and f.stem.isdigit() and int(f.stem) in g26) or (sub.name == "savant" and "2026" in f.name)
            if junk:
                (v / sub.name / f.name).write_text('{"teams": {"away": {}, "home": {}}, "csv": "garbage"}')
            else:
                (v / sub.name / f.name).symlink_to(f)
    return v


@local_hist
def test_a4c_fit_unchanged_when_2026_outcomes_scrambled(tmp_path, monkeypatch):
    """The F1 fit (mlb_w4c_fit.py + calibrate.py) on the real dev data vs the same with every
    2026 outcome scrambled (history rows, 2026 boxscores, 2026 Savant boards): the loaded frames,
    the closed forms (M1, M3), the fit days, the per-day sim inputs and a short Nelder-Mead run
    (the fitted M4-M9) are identical. So no 2026 number can reach the shipped constants."""
    fit = _load_fit_tool()
    C = fit.C
    real_loader = fit.B.load_dev_history
    pg0, gm0 = fit.load()
    rng = np.random.default_rng(2026)

    def scrambled(*a, **k):
        return tuple(_scramble_2026(x, rng) for x in real_loader(*a, **k))
    pg_all, gm_all, _ = real_loader(HIST, extra=[H24])
    assert (gm_all["date"].astype(str) >= "2026-01-01").sum() > 2000          # 2026 is really there to scramble
    sc_pg = _scramble_2026(pg_all, np.random.default_rng(1))
    m26 = pg_all["date"].astype(str) >= "2026-01-01"
    assert (sc_pg.loc[m26, "dk_fp"].to_numpy() != pg_all.loc[m26, "dk_fp"].to_numpy()).mean() > 0.5   # the scramble bites
    monkeypatch.setattr(fit.B, "load_dev_history", scrambled)
    pg1, gm1 = fit.load()
    pd.testing.assert_frame_equal(pg0, pg1)
    pd.testing.assert_frame_equal(gm0, gm1)
    mech = json.loads((MLB / "mechanics.json").read_text())["constants"]
    assert C.home_mult(pg1, gm1) == mech["home_mult"]
    assert C.sept_sub_mult(pg1) == mech["sept_sub_mult"]
    days0 = C.fit_days(gm0, plan="r2")
    assert days0 == C.fit_days(gm1, plan="r2") and len(days0) == 89 and all(d.startswith("2025") for d in days0)
    # per-day inputs and a short optimiser run, real cache vs the garbage-2026 cache view
    days = days0[:2]
    closed = {"home_mult": mech["home_mult"], "sub_centre": True, "sept_sub_mult": mech["sept_sub_mult"]}
    hands = fit.M.load_hands(CACHE)
    outs = []
    for cache in (CACHE, _cache_view(tmp_path, gm_all)):
        monkeypatch.setattr(fit, "CACHE", cache)
        inp = fit.build_inputs(pg1, gm1, days, closed, hands)
        pks = sorted({it[0] for _, items in inp for it in items})
        real = C.real_team_games(Path(cache) / "boxscore", pks)
        day_of = {it[0]: d for d, items in inp for it in items}
        real["day"] = real["game_pk"].map(day_of)
        se = C.real_se(real)
        lo = [C.BOUNDS[k][0] for k in C.OPT]
        hi = [C.BOUNDS[k][1] for k in C.OPT]

        def f(x):
            c = {**closed, **{k: float(v) for k, v in zip(C.OPT, x)}}
            return C.objective(C.moments(C.sim_team_games(inp, c, S=10, seed=C.SEED), real), se, C.MOMENT_PLANS["r2"])
        x, fx, n, _ = C.nelder_mead(f, [C.START[k] for k in C.OPT], lo, hi, max_evals=9)
        outs.append((repr([(d, [(pk, [np.asarray(a).tobytes() for a in A], [np.asarray(a).tobytes() for a in Hm])
                                for pk, A, Hm in items]) for d, items in inp]), real.to_json(), list(np.round(x, 10)), fx, n))
    assert outs[0] == outs[1]


@local_hist
def test_a4c_closed_forms_recomputed_independently():
    """M1 home_mult and M3 sept_sub_mult recomputed here from the 2024-25 history with my own
    code (not calibrate.py) match mechanics.json; M1's away side is 1 / home."""
    from pipeline.sports.mlb import backtest as B
    pg, gm, _ = B.load_dev_history(HIST, extra=[H24])
    pg = pg[pg["date"].astype(str) < "2026-01-01"]
    gm = gm[gm["date"].astype(str) < "2026-01-01"]
    mech = json.loads((MLB / "mechanics.json").read_text())["constants"]
    parked = set(gm.loc[gm["park"].notna(), "game_pk"].astype(int))
    h = pg[(pg["role"] == "H") & pg["game_pk"].astype(int).isin(parked)]
    home = h["home"].astype(str).str.lower().isin(("true", "1"))
    num = {"1b": h["1b"], "2b": h["2b"], "3b": h["3b"], "hr": h["hr"], "bb": h["bb"].fillna(0) + h["hbp"].fillna(0), "k": h["so"]}
    for k, col in num.items():
        rate_h = col[home].fillna(0).sum() / h.loc[home, "pa"].sum()
        rate_a = col[~home].fillna(0).sum() / h.loc[~home, "pa"].sum()
        assert mech["home_mult"][k] == pytest.approx(np.sqrt(rate_h / rate_a), abs=6e-5), k
    # September: share of (game, team, slot) starts where a substitute batted in the slot
    hh = pg[(pg["role"] == "H") & pg["order"].between(1, 9)].copy()
    hh["order"] = hh["order"].astype(int)
    sub = hh[hh["sub"].fillna(0).astype(int) > 0][["game_pk", "team", "order"]].drop_duplicates().assign(s=1)
    st = hh[hh["starter"] == 1][["game_pk", "team", "order", "date"]].merge(sub, how="left", on=["game_pk", "team", "order"])
    mo = pd.to_datetime(st["date"]).dt.month
    ratio = st.loc[mo == 9, "s"].fillna(0).mean() / st.loc[mo.between(4, 8), "s"].fillna(0).mean()
    assert mech["sept_sub_mult"] == pytest.approx(ratio, abs=6e-5)
    # sanity of the shipped values (baseball plausibility, not a fit target)
    hm = mech["home_mult"]
    assert hm["k"] < 1 < hm["bb"] and hm["3b"] == max(hm.values()) and all(0.95 < v < 1.07 for v in hm.values())
    assert 1.1 < mech["sept_sub_mult"] < 1.3
    from pipeline.sports.mlb import model as Mo
    assert np.allclose(Mo.home_mult(True)[:6] * Mo.home_mult(False)[:6], 1.0) and (Mo.home_mult(None) == 1).all()


def test_a4c_mechanics_bounds_and_at_bound_flags():
    """Every optimised constant is inside its bounds; P_ERROR sits exactly at its lower bound
    (the fit wanted fewer errors than allowed: recorded for F1b, the sim ROE is below the soft
    0.35-0.40 band)."""
    from pipeline.sports.mlb import calibrate as C, sim as G
    m = json.loads((MLB / "mechanics.json").read_text())
    c = m["constants"]
    for k in C.OPT:
        lo, hi = C.BOUNDS[k]
        assert lo <= c[k] <= hi, k
        assert getattr(G, k) == c[k], k
    at = [k for k in C.OPT if c[k] in C.BOUNDS[k]]
    assert at == ["P_ERROR"] and c["P_ERROR"] == C.BOUNDS["P_ERROR"][0]
    roe = m["fit"]["moments_after"]["2025"]["roe"]["sim"]
    assert roe < C.ROE_RANGE[0]                 # documented: the soft ROE moment is not met


# ── 2. the C4 table recomputed from the judge's per-row records ──────────────
def _mine(h, p, t) -> dict:
    r4 = lambda x: round(float(x), 4)      # noqa: E731
    rm = lambda a, b: r4(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))   # noqa: E731
    ma = lambda a, b: r4(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))           # noqa: E731
    gap = {str(s): r4((h[h.order == s].sim_pa - h[h.order == s].pa).mean()) for s in range(1, 10)}
    hm = t.home.astype(bool)
    return {"hitter_bias": r4((h.pred - h.y).mean()), "hitter_ratio": r4(rm(h.pred, h.y) / rm(h.base, h.y)),
            "hitter_ratio_plain": r4(rm(h.pred, h.y) / rm(h.base_plain, h.y)),
            "pa_gap_by_slot": gap, "pa_gap_per_slot_mean": r4(np.mean(list(gap.values()))),
            "pitcher_ratio": r4(rm(p.pred, p.y) / rm(p.base, p.y)), "pitcher_bias": r4((p.pred - p.y).mean()),
            "k_ratio": r4(ma(p.k_pred, p.k) / ma(p.k_base, p.k)), "runs_ratio": r4(ma(t.pred, t.y) / ma(t.base, t.y)),
            "runs_bias": r4((t.pred - t.y).mean()), "runs_bias_home": r4((t.pred - t.y)[hm].mean()),
            "runs_bias_away": r4((t.pred - t.y)[~hm].mean()),
            "hitter_coverage": {str(q): r4((h.pit <= q).mean()) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "pitcher_coverage": {str(q): r4((p.pit <= q).mean()) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "n_hitter": len(h), "n_pitcher": len(p)}


@pytest.mark.skipif(not (W4C / "C4" / "records.pkl").exists(), reason="local C4 records only")
def test_a4c_c4_table_recomputed_from_records():
    """My own metric code on C4/records.pkl reproduces judge.json and audit_reference.json for
    2025, 2026 and pooled (to the 4th decimal), with 2024 never judged."""
    rec = pd.read_pickle(W4C / "C4" / "records.pkl")
    assert _sha(W4C / "C4" / "records.pkl") == json.loads((W4C / "C4.done.json").read_text())["artifacts"]["data/.devcache/w4c/C4/records.pkl"]
    H, P, T = rec["H"], rec["P"], rec["T"]
    for x in (H, P, T):
        assert set(x["season"].unique()) == {2025, 2026}
    J = json.loads((W4C / "C4" / "judge.json").read_text())["table"]
    ref = json.loads((MLB / "audit_reference.json").read_text())["metrics"]
    for s, sel in (("all", None), ("2025", 2025), ("2026", 2026)):
        h, p, t = (x if sel is None else x[x.season == sel] for x in (H, P, T))
        mine = _mine(h, p, t)
        for k, v in mine.items():
            want = J[s][k]
            if isinstance(v, dict):
                assert all(abs(v[q] - want[q]) <= 1.01e-4 for q in v), (s, k, v, want)
            else:
                assert abs(v - want) <= 1.01e-4, (s, k, v, want)
        rb = ref[s]
        assert (mine["hitter_ratio"], mine["hitter_ratio_plain"], mine["pitcher_ratio"], mine["k_ratio"], mine["runs_ratio"]) == \
            (rb["hitter"]["ratio"], rb["hitter"]["ratio_plain"], rb["pitcher"]["ratio"], rb["pitcher"]["k_ratio"], rb["team_runs"]["ratio"])
        assert mine["n_hitter"] == rb["hitter"]["n"] and mine["n_pitcher"] == rb["pitcher"]["n"]
    # the same rows as the 4b judgment (same n per season)
    w4b = json.loads((REPO / "data" / "mlb" / "audit.json").read_text())["metrics"] if (REPO / "data/mlb/audit.json").exists() else None
    if w4b:
        for s in ("all", "2025", "2026"):
            assert w4b[s]["hitter"]["n"] == ref[s]["hitter"]["n"] and w4b[s]["pitcher"]["n"] == ref[s]["pitcher"]["n"]


# ── 3. the pre-registered outcome table, labels, note and SD-1 ───────────────
def test_a4c_outcome_rows_2_and_4_applied():
    """From the committed reference only (CI-safe): AC4c-4.1 misses on 2026, 4.2/4.3/4.4/4.6 hold,
    exactly one AC18 point verdict passes (strikeouts, on 2026 AND pooled), coverage passes, so rows
    2 and 4 apply and row 3/5 do not; the 4b registry badges are untouched."""
    from pipeline.sports.mlb import backtest as B
    ref = B.load_reference()
    m26, mall, m25 = ref["metrics"]["2026"], ref["metrics"]["all"], ref["metrics"]["2025"]
    tg = ref["targets"]
    assert abs(m26["hitter"]["bias"]) > 0.10                                         # 4.1 MISS (row 2)
    slot = m26["hitter"]["pa_gap_by_slot"]
    assert abs(sum(slot.values()) / 9) <= 0.04                                       # 4.2
    assert abs(m26["team_runs"]["bias"]) <= 0.05                                     # 4.3
    assert abs(m25["pitcher"]["bias"]) <= 0.40 and abs(m26["pitcher"]["bias"]) <= 0.40   # 4.4
    assert m26["hitter"]["ratio"] <= 0.9918 + 0.003 and m26["pitcher"]["ratio"] <= 0.9896 + 0.003   # 4.6 (row 3 not hit)
    v = ref["verdicts"]
    assert v["hitter_coverage"]["pass"] and v["pitcher_coverage"]["pass"]            # row 5 not hit
    passed = [k for k in ("hitter_rmse", "pitcher_rmse", "pitcher_k_mae", "team_runs_mae") if v[k]["pass"]]
    assert passed == ["pitcher_k_mae"]
    on = {"hitter_rmse": "ratio", "pitcher_rmse": "ratio", "pitcher_k_mae": "k_ratio", "team_runs_mae": "ratio"}
    blk = {"hitter_rmse": "hitter", "pitcher_rmse": "pitcher", "pitcher_k_mae": "pitcher", "team_runs_mae": "team_runs"}
    tk = {"hitter_rmse": "hitter_rmse_ratio", "pitcher_rmse": "pitcher_rmse_ratio", "pitcher_k_mae": "pitcher_k_mae_ratio",
          "team_runs_mae": "team_runs_mae_ratio"}
    for k in on:                                     # each verdict = the pooled number vs the unchanged target
        assert v[k]["pass"] == (mall[blk[k]][on[k]] <= tg[tk[k]]), k
        for s in ("2025", "2026"):
            assert ref["verdicts_by_season"][s][k]["pass"] == (ref["metrics"][s][blk[k]][on[k]] <= tg[tk[k]]), (s, k)
    assert m26["pitcher"]["k_ratio"] <= tg["pitcher_k_mae_ratio"]                    # row 4: met on 2026 too
    assert tg == {"hitter_rmse_ratio": 0.98, "pitcher_rmse_ratio": 0.95, "pitcher_k_mae_ratio": 0.97,
                  "team_runs_mae_ratio": 0.98, "coverage_tol": 0.05}                 # W4.14 targets unchanged
    assert ref["labels"] == {"2025": "mechanics constants fitted on 2024–25 aggregates (in-sample)", "2026": "out of sample"}
    reg = json.loads((REPO / "web" / "src" / "sports" / "registry.json").read_text())
    if (BASE_SRC / "web" / "src" / "sports" / "registry.json").exists():
        assert reg == json.loads((BASE_SRC / "web" / "src" / "sports" / "registry.json").read_text())   # badges stay


def test_a4c_note_is_the_rule_on_the_2026_block_by_hand():
    """The shipped note, rebuilt by hand from the 2026 numbers (not with note_from_block)."""
    from pipeline.sports.mlb import backtest as B
    ref = B.load_reference()
    m = ref["metrics"]["2026"]
    p = {k: round((1 - x) * 100, 6) for k, x in (("h", m["hitter"]["ratio_plain"]), ("p", m["pitcher"]["ratio"]),
                                                  ("k", m["pitcher"]["k_ratio"]), ("r", m["team_runs"]["ratio"]))}
    assert 0.5 <= p["h"] < 1.5 and 0.5 <= p["p"] < 1.5 and 0.5 <= p["r"] < 1.5 and 3.25 <= p["k"] < 3.75
    assert 0.05 <= m["hitter"]["bias"] < 0.15
    want = ("MLB model, first season: read with care. Tested walk-forward on 2026, out of sample "
            f"({m['hitter']['n']:,} hitter games, {m['pitcher']['n']:,} starts). It beats a trailing-average baseline by "
            "about 1% on hitter and pitcher DK-points error, 3.5% on strikeouts and 1% on team runs, meeting its strikeout "
            "target and short of the others. Hitters project about 0.1 pts high. Its outcome ranges are well calibrated "
            "and its postponement risk beats the base rate. No market data was used in the test.")
    assert B.READ_WITH_CARE == want
    assert (m["hitter"]["n"], m["pitcher"]["n"]) == (40716, 4524)


@pytest.mark.skipif(not (REPO / "data" / "mlb" / "audit.json").exists(), reason="local 4b audit only")
def test_a4c_note_rule_4b_inputs_are_the_4b_audit_numbers():
    """The 4b numbers test_note_rule_reproduces_4b_text feeds the rule are the committed 4b
    audit's pooled block (plain hitter ratio 0.9937 is the A4B.4 Analyst number, not in that file)."""
    sys.path.insert(0, str(Path(__file__).parent))
    import test_wave4c as T
    a = json.loads((REPO / "data" / "mlb" / "audit.json").read_text())["metrics"]["all"]
    assert T.M4B["hitter"]["n"] == a["hitter"]["n"] and T.M4B["hitter"]["bias"] == a["hitter"]["bias"]
    assert T.M4B["hitter"]["ratio"] == a["hitter"]["ratio"]
    assert T.M4B["pitcher"]["ratio"] == a["pitcher"]["ratio"] and T.M4B["pitcher"]["k_ratio"] == a["pitcher"]["k_ratio"]
    assert T.M4B["team_runs"]["ratio"] == a["team_runs"]["ratio"] and T.M4B["pitcher"]["n"] == a["pitcher"]["n"]
    from pipeline.sports.mlb import backtest as B
    assert B.note_from_block(T.M4B, T.V4B, True, "2025–26") == B.READ_WITH_CARE_4B


# ── 4. F1 mechanics: the sim's accounting identity and DK-legal outputs ──────
def _side(rng, S=None, exit_p=True):
    v = np.array([0.15, 0.05, 0.006, 0.033, 0.095, 0.22, 0.0])
    v[6] = 1 - v.sum()
    bat = np.tile(v, (9, 1)) * rng.uniform(0.85, 1.15, (9, 7))
    bat /= bat.sum(1, keepdims=True)
    from pipeline.sports.mlb import sim as G
    ex = None
    if exit_p:
        q = rng.uniform(0.05, 0.3, 9)
        m = np.array([0.05, 0.15, 0.3, 0.3, 0.15, 0.04, 0.01])
        ex = np.column_stack([q[:, None] * m, 1 - q])
    return G.Side(bat, bat * np.array([1, 1, 1, 1.1, 1.15, 0.95, 1]) / (bat * np.array([1, 1, 1, 1.1, 1.15, 0.95, 1])).sum(1, keepdims=True),
                  np.full(9, 0.06), np.full(9, 0.75), 22.0, ex)


@pytest.mark.parametrize("consts", ["f1", "4b", "extreme"])
def test_a4c_sim_pa_accounting_identity(consts, monkeypatch):
    """Per side and scenario: PA = outs + runs + LOB - ghost runners (R4C.1), exactly, under the
    shipped F1 constants, the 4b constants, and the bounds' extremes (P_ERROR 0.035, every
    advancement at its upper bound); outs per completed half are 3 except a walk-off."""
    from pipeline.sports.mlb import calibrate as C, sim as G
    c = {"f1": json.loads((MLB / "mechanics.json").read_text())["constants"], "4b": C.IDENTITY,
         "extreme": {**C.IDENTITY, "home_mult": {k: 1.06 for k in C.HOME_KEYS}, "sub_centre": True, "sept_sub_mult": 1.3,
                     **{k: C.BOUNDS[k][1] for k in C.OPT}}}[consts]
    rng = np.random.default_rng(41)
    with C.constants(c):
        cnt = {}
        S = 4000
        res = G.simulate(_side(rng), _side(rng), S, np.random.default_rng(7), counters=cnt)
    d = {}
    for b, name in ((0, "away"), (1, "home")):
        r, k = res[name], cnt["sides"][b]
        lhs = r["hitters"]["pa"].sum(1).astype(int)
        rhs = k["outs"] + r["runs"].astype(int) + k["lob"] - k["ghost"]
        d[name] = lhs - rhs
        assert (r["runs"] >= 0).all() and (k["lob"] >= 0).all() and (k["roe"] >= 0).all()
    # the only gap is the 4b tie rule: still tied after 13 innings -> one coin-flip run, no PA, to the winner
    tb = (d["away"] != 0) | (d["home"] != 0)
    assert set(np.unique(np.r_[d["away"], d["home"]])) <= {0, -1}
    assert not ((d["away"] != 0) & (d["home"] != 0)).any()
    assert (res["innings"][tb] == 13).all()
    win_away = res["away"]["runs"] > res["home"]["runs"]
    assert ((d["away"] != 0) <= win_away).all() and ((d["home"] != 0) <= ~win_away).all()
    assert tb.mean() < 0.01
    assert (res["away"]["runs"] != res["home"]["runs"]).mean() > 0.97          # ties only at the 13-inning cap


def test_a4c_outs_dependent_advancement_is_vectorised():
    """The new 2-out branches are np.where on the outs array inside the existing vector draws (no
    per-scenario Python loop) and consume the same random draws as 4b (identity = 4b)."""
    src = (MLB / "sim.py").read_text()
    assert src.count("np.where(outs == 2, P_1ST_SCORES_ON_2B_2OUT, P_1ST_SCORES_ON_2B)") == 1
    assert src.count("np.where(outs == 2, P_2ND_SCORES_ON_1B_2OUT, P_2ND_SCORES_ON_1B)") == 1
    tree = ast.parse(src)
    sim = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "simulate")
    loops = [n for n in ast.walk(sim) if isinstance(n, ast.For)]
    base = ast.parse((BASE_SRC / "pipeline/sports/mlb/sim.py").read_text()) if (BASE_SRC / "pipeline/sports/mlb/sim.py").exists() else None
    if base is not None:
        bs = next(n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == "simulate")
        assert len(loops) == len([n for n in ast.walk(bs) if isinstance(n, ast.For)])       # no new loop


def _slate_rows(root: Path) -> dict:
    rows = {}
    for f in (root / "slates").glob("*.csv"):
        for r in pd.read_csv(f).to_dict("records"):
            rows[int(r["DKID"])] = r
    return rows


@pytest.mark.skipif(not (REPO / "data/.devcache/baselines/w4c_mlb_f2/out").exists(), reason="local replay baselines only")
def test_a4c_replay_lineups_dk_legal():
    """Every lineup in the pinned F1/F2 MLB replays (synthetic and real, both runs): 10 distinct
    players, 2 P / C / 1B / 2B / 3B / SS / 3 OF by slot, salary <= 50,000, <= 5 hitters per team,
    players from >= 2 games."""
    n = 0
    for lab in ("w4c_mlb_f1", "w4c_mlb_f2"):
        for run in ("mlb_syn_1", "mlb_syn_2", "mlb_real_1", "mlb_real_2"):
            root = REPO / "data/.devcache/baselines" / lab / "out" / run / "data" / "mlb"
            rows = _slate_rows(root)
            for f in sorted((root / "lineups").glob("*.json")):
                d = json.loads(f.read_text())
                slots = d["slots"]
                assert sorted(slots) == sorted(["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF"]), slots
                for lu in d["lineups"]:
                    ids = lu["ids"]
                    assert len(ids) == 10 == len(set(ids)), (f, lu["rank"])
                    ps = [rows[i] for i in ids]
                    for s, p in zip(slots, ps):
                        assert s in str(p["Position"]).split("/"), (f, lu["rank"], s, p["Position"])
                    assert sum(int(p["Salary"]) for p in ps) == lu["salary"] <= 50000
                    hit = pd.Series([p["Team"] for s, p in zip(slots, ps) if s != "P"]).value_counts()
                    assert hit.max() <= 5, (f, lu["rank"])
                    assert len({p["CorrGame"] for p in ps}) >= 2
                    n += 1
    assert n > 100


# ── 6. C1: F3, A4BS-3/4/5 ────────────────────────────────────────────────────
def test_a4c_once_getters_only_at_the_three_counted_mlb_sites():
    """get_json_once / get_text_once / session_once appear in pipeline/ only in http.py and at
    the three counted MLB sites (runner.py _get, client, _savant_client); no other sport, source
    or live/notify path uses them, and the shared session's retry config is the ca8a83ad one."""
    hits = []
    for p in (REPO / "pipeline").rglob("*.py"):
        if p.name == "http.py" and p.parent.name == "pipeline":
            continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if re.search(r"\b(get_json_once|get_text_once|session_once)\b", line):
                hits.append((str(p.relative_to(REPO)), line.strip()))
    assert [h[0] for h in hits] == ["pipeline/sports/mlb/runner.py"] * 3, hits
    src = (MLB / "runner.py").read_text()
    tree = ast.parse(src)
    owners = []
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        for fn in (n for n in cls.body if isinstance(n, ast.FunctionDef)):
            seg = ast.get_source_segment(src, fn)
            if "_once" in seg:
                owners.append(fn.name)
    assert sorted(owners) == ["_get", "_savant_client", "client"]
    from pipeline import http as H
    s1, s2 = H.session(), H.session_once()
    assert s1 is not s2 and s1 is H.session() and s2 is H.session_once()
    assert dict(s1.headers) == dict(s2.headers)
    for sch in ("https://", "http://"):
        assert s2.adapters[sch].max_retries.total == 0
    r = s1.adapters["https://"].max_retries
    assert (r.total, r.backoff_factor, sorted(r.status_forcelist)) == (3, 1.0, [429, 500, 502, 503, 504])


def test_a4c_one_counted_call_is_one_request(tmp_path):
    """The MLB counted client with a no-retry getter: each counted call issues exactly one getter
    call, a failure still counts, and the cap stops further requests."""
    from pipeline.sports.mlb import data as D
    calls = []

    def get(url):
        calls.append(url)
        raise OSError("fake 503")
    c = D.Client(tmp_path, get_json=get, max_calls=3)
    got = [c.fetch("boxscore", i, f"https://example.invalid/{i}") for i in range(6)]
    assert got == [None] * 6 and len(calls) == 3 and c.calls == 3 and len(c.errors) == 6


# ── 7. C2: the 2024 dev history is not reachable from production ─────────────
def test_a4c_history_2024_only_in_dev_paths():
    """history_2024 / load_dev_history are named only in backtest.py (the dev loader itself) and
    calibrate.py's docstring: no runner, scheduler, live, health or web file reads them, and the
    runner/scheduler import graph never calls load_dev_history."""
    allowed = {"pipeline/sports/mlb/backtest.py", "pipeline/sports/mlb/calibrate.py"}
    found = set()
    for p in list((REPO / "pipeline").rglob("*.py")) + [x for x in (REPO / "web" / "src").rglob("*") if x.is_file()]:
        t = p.read_text(errors="ignore")
        if "history_2024" in t or "load_dev_history" in t:
            found.add(str(p.relative_to(REPO)))
    assert found <= allowed, found - allowed
    bt = (MLB / "backtest.py").read_text()
    tree = ast.parse(bt)
    callers = {fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
               and "load_dev_history(" in (ast.get_source_segment(bt, fn) or "") and fn.name != "load_dev_history"}
    assert callers == set(), callers
    from pipeline.sports.mlb import runner as R
    assert R.PRIOR_SEASON_FLOOR == 2025


# ── 8. C5: the reference block cannot be overwritten ─────────────────────────
def test_a4c_nothing_writes_audit_reference():
    """No pipeline code writes audit_reference.json (it is read with read_text only)."""
    for p in (REPO / "pipeline").rglob("*.py"):
        t = p.read_text()
        for m in re.finditer(r"REFERENCE_PATH|audit_reference", t):
            line = t[t.rfind("\n", 0, m.start()) + 1: t.find("\n", m.end())]
            assert "write" not in line and "open(" not in line, (p, line)


def test_a4c_weekly_audit_with_different_numbers_keeps_reference_chip_and_note(tmp_path, monkeypatch):
    """A weekly run_all whose rolling metrics differ wildly still writes the committed reference
    byte-equal, scoring.verified False and the reference-derived note; a second weekly run over an
    existing audit.json changes none of them."""
    from pipeline.sports.mlb import backtest as B
    ref_bytes = B.REFERENCE_PATH.read_bytes()
    monkeypatch.setattr(B, "walk_forward", lambda *a, **k: {})
    monkeypatch.setattr(B, "ppd_metrics", lambda sch: {"n": 0})
    bad = {"all": {"hitter": {"n": 123, "ratio": 0.5, "bias": -3.0, "coverage": {"0.5": 0.9}},
                   "pitcher": {"n": 4, "ratio": 0.5, "k_ratio": 0.5, "coverage": {"0.5": 0.1}},
                   "team_runs": {"n": 8, "ratio": 0.5}}}
    monkeypatch.setattr(B, "metrics", lambda rec: bad)
    games = pd.DataFrame({"date": ["2027-05-01", "2027-05-02"], "season": [2027, 2027], "status_code": ["F", "F"]})
    for _ in range(2):
        doc = B.run_all(pd.DataFrame(), out_root=tmp_path, games=games, schedule=pd.DataFrame(), n=10)
        disk = json.loads((tmp_path / "mlb" / "audit.json").read_text())
        assert disk["reference"] == json.loads(ref_bytes) and disk["scoring"]["verified"] is False
        assert disk["note"] == B.READ_WITH_CARE and disk["window"]["label"] == "last 14 game days, n = 123"
        assert disk["metrics"] == bad and doc["design"]["seasons"] == [2027]
    assert B.REFERENCE_PATH.read_bytes() == ref_bytes


def test_a4c_insights_non_mlb_components_unchanged():
    """Every top-level function in insights.jsx other than the new MlbAccuracy and the router
    ModelAccuracy is byte-identical to ca8a83ad; ModelAccuracy differs by the MLB route only."""
    if not (BASE_SRC / "web/src/insights.jsx").exists():
        pytest.skip("baseline src absent")
    import difflib
    cur = (REPO / "web/src/insights.jsx").read_text()
    old = (BASE_SRC / "web/src/insights.jsx").read_text()
    d = [l for l in difflib.unified_diff(old.splitlines(), cur.splitlines(), lineterm="", n=0)
         if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    removed = [l for l in d if l.startswith("-")]
    assert removed == [], removed                      # purely additive
    added = "\n".join(l[1:] for l in d)
    assert "function MlbAccuracy" in added and added.count('audit.sport==="MLB"') + added.count("audit.sport === \"MLB\"") >= 1


# ── 9. AC12 under the strict xfail: the other assertions stay live ───────────
@pytest.mark.skipif(not (HIST / "player_games.csv.gz").exists(), reason="local history only")
def test_a4c_corr_study_other_checks_and_pinned_drift():
    """test_b7_corr_study_ac12_ac13 is xfail(strict) as a whole, which also hides its sample-size
    and AC13 decision asserts. Here they run live, and the AC12 failure is pinned to exactly the
    two recorded pairs at their recorded values (any further drift fails)."""
    from pipeline.sports.mlb import backtest as B, data as D, model as M
    d, g = D.load_history(HIST)
    r = B.corr_study(d, S=20000, games=g, hands=M.load_hands(CACHE))
    assert r["empirical_2025"]["n_team_games"] > 4000 and r["game_sim_real_games"]["games"] > 400
    assert r["decision"] == "bank" and not r["copula_passes"]
    gap = r["ac12_bank_real_minus_empirical"]
    over = {k for k, v in gap.items() if abs(v) > 0.03}
    assert over <= {"gap4", "sp_vs_own_hitters"}, gap
    assert gap["gap4"] == pytest.approx(-0.0303, abs=1e-4) and gap["sp_vs_own_hitters"] == pytest.approx(-0.0300, abs=1e-4)
    assert all(abs(v) <= 0.0305 for v in gap.values())


# ── Critic C4C-1 / C4C-4 spot-check (Analyst-4c) ─────────────────────────────
def _placeholder_runner(tmp_path):
    from pipeline.sports.mlb.runner import MLBRunner
    from pipeline.sports.paths import paths

    class _R(MLBRunner):                      # no network, no config: only the placeholder path
        P = None
    r = _R.__new__(_R)
    r.P, r.sport = paths("MLB", tmp_path), "MLB"
    reg = json.loads((REPO / "web" / "src" / "sports" / "registry.json").read_text())["sports"]["MLB"]
    r.cfg = lambda: {"scoring": reg["scoring"]}
    r.P.root.mkdir(parents=True, exist_ok=True)
    return r


def _dump(obj) -> str:
    return json.dumps(obj, indent=1, default=str)


def test_a4c_c4c1_seeded_4b_placeholder_upgraded(tmp_path):
    """The 4b placeholder as ca8a83ad wrote it (4b note, scoring, no reference) -> 4c note, reference,
    scoring; version / sport kept in place; verified stays false."""
    from pipeline.sports.mlb import backtest as B
    r = _placeholder_runner(tmp_path)
    p = r.P.root / "audit.json"
    sc = r.cfg()["scoring"]
    p.write_text(_dump({"version": 1, "sport": "MLB", "note": B.READ_WITH_CARE_4B,
                        "scoring": {k: sc.get(k) for k in ("id", "verified", "source", "as_of")}}))
    r._audit_placeholder()
    d = json.loads(p.read_text())
    assert list(d) == ["version", "sport", "note", "scoring", "reference"]
    assert d["note"] == B.READ_WITH_CARE != B.READ_WITH_CARE_4B and d["reference"] == B.load_reference()
    assert d["scoring"]["verified"] is False and d["version"] == 1 and d["sport"] == "MLB"


def test_a4c_c4c1_seeded_weekly_audit_other_keys_byte_equal(tmp_path, monkeypatch):
    """A full weekly audit as the 4b code wrote it (no reference, 4b note) keeps every other key
    byte-equal and in order; only note / reference / scoring change; a second call is a no-op
    (bytes and mtime); the write is tmp + replace."""
    from pipeline.sports.mlb import backtest as B
    r = _placeholder_runner(tmp_path)
    p = r.P.root / "audit.json"
    weekly = {"version": 1, "sport": "MLB", "generated_at": "2027-04-05T14:00:00+00:00", "label": "no market data",
              "note": B.READ_WITH_CARE_4B, "design": {"seasons": [2026, 2027], "last_days": 14, "S_per_game": 300},
              "metrics": {"all": {"hitter": {"n": 1234, "rmse": 7.123456789, "bias": -0.0001, "coverage": {"0.1": 0.1}},
                                  "pitcher": {"n": 98, "k_ratio": 0.97}}},
              "ppd": {"n": 0}, "verdicts": {"hitter_rmse": {"ratio": 1.0, "target": 0.98, "pass": False}},
              "targets": B.TARGETS, "scoring": {"id": "mlb-v1", "verified": False, "source": "old", "as_of": "2026-01-01"},
              "window": {"last_days": 14, "n_hitter": 1234, "label": "last 14 game days, n = 1,234"},
              "extra_future_key": [1, "x", None, 2.5e-07]}
    p.write_text(_dump(weekly))
    replaced = []
    orig = Path.replace

    def spy(self, target):
        replaced.append((self.name, Path(target).name))
        return orig(self, target)
    monkeypatch.setattr(Path, "replace", spy)
    r._audit_placeholder()
    assert replaced == [("audit.json.tmp", "audit.json")] and not (r.P.root / "audit.json.tmp").exists()
    d = json.loads(p.read_text())
    assert list(d) == list(weekly) + ["reference"]
    for k in weekly:
        if k not in ("note", "scoring"):
            assert _dump(d[k]) == _dump(weekly[k]), k
    assert d["note"] == B.READ_WITH_CARE and d["reference"] == B.load_reference() and d["scoring"]["verified"] is False
    b1, m1 = p.read_bytes(), p.stat().st_mtime_ns
    replaced.clear()
    r._audit_placeholder()
    assert replaced == [] and p.read_bytes() == b1 and p.stat().st_mtime_ns == m1


@pytest.mark.parametrize("body", ["{not json", "[1, 2]", "null", ""])
def test_a4c_c4c1_corrupt_or_non_dict_replaced(tmp_path, body):
    from pipeline.sports.mlb import backtest as B
    r = _placeholder_runner(tmp_path)
    p = r.P.root / "audit.json"
    p.write_text(body)
    r._audit_placeholder()
    d = json.loads(p.read_text())
    assert list(d) == ["version", "sport", "note", "scoring", "reference"] and d["note"] == B.READ_WITH_CARE


def test_a4c_c4c4_mapped_unmapped_mapped_sequence():
    """C4C-4: name-mapped, then unmapped (no KeyError, one note, capped list), then mapped again."""
    from pipeline.sources import draftkings as DK
    from pipeline import health
    DK.learned_game_types.clear()
    names = {"Classic": "classic"}
    with health.scope("MLB"):
        assert DK._learn_game_type("MLB", {"DraftGroupId": 1, "GameType": "Classic"}, 77, {}, names, None)["kind"] == "classic"
        for dg in range(2, 400):
            assert DK._learn_game_type("MLB", {"DraftGroupId": dg, "GameType": "Renamed"}, 77, {}, names, None) is None
        g = DK.learned_game_types["MLB"][77]["groups"]
        assert g == list(range(200, 400))
        assert DK._learn_game_type("MLB", {"DraftGroupId": 500, "GameType": "Classic"}, 77, {}, names, None)["kind"] == "classic"
        assert DK.learned_game_types["MLB"][77] == {"name": "Classic", "kind": "classic"}
    DK.learned_game_types.clear()
