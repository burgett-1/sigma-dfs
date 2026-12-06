"""NHL projection model on the synthetic league (W2.12 AC25, AC30, AC31): goalie
start probabilities (DK Starting flag, back-to-back rule, team sums), the no-history
fallback, Poisson helpers, environment from ESPN lines, runtime."""
import sys
import time
from pathlib import Path

import pytest

from pipeline.sports.nhl import data as D
from pipeline.sports.nhl import model as M

FIX = Path(__file__).parent / "fixtures" / "nhl"
sys.path.insert(0, str(FIX))
import synthetic_nhl as H  # noqa: E402

DAY = "2026-11-29"          # the day after a synthetic game day: back-to-back for every team


@pytest.fixture(scope="module")
def hist():
    return D.frame(H.history_rows())


def _players(teams=("BOS", "TOR"), flag=None, status=None):
    out = []
    for t in teams:
        for lab, pos, *_ in H.SKATERS:
            out.append({"dk_player_id": f"{t}-{lab}", "name": H.name(t, lab), "team": t, "opp": H.opp_of(t),
                        "position": pos, "status": "", "dk_avg": 8.0, "player_id": H.pid(t, lab), "salary": 5000,
                        "start_flag": None})
        for lab, sal in H.GOALIES:
            out.append({"dk_player_id": f"{t}-{lab}", "name": H.name(t, lab), "team": t, "opp": H.opp_of(t),
                        "position": "G", "status": (status or {}).get(f"{t}-{lab}", ""), "dk_avg": 14.0,
                        "player_id": H.pid(t, lab), "salary": sal,
                        "start_flag": (flag or {}).get(f"{t}-{lab}")})
    return out


def _by_id(rows):
    return {r["dk_player_id"]: r for r in rows}


def test_poisson_helpers():
    assert M.pois_tail(0, 2.0) == pytest.approx(1.0)
    assert M.pois_tail(1, 2.0) == pytest.approx(1 - 2.718281828 ** -2, abs=1e-6)
    w = M.win_probs(3.0, 3.0)
    assert w["win"] == pytest.approx(0.5, abs=1e-5)
    h, a = M.solve_lambdas(6.0, 0.6)
    assert h + a == pytest.approx(6.0) and h > a
    assert M.win_probs(h, a)["win"] == pytest.approx(0.6, abs=1e-3)
    assert M.solve_lambdas(6.0, None) == (3.0, 3.0)


def test_goalie_probs_sum_to_one_and_b2b(hist):
    rows = _by_id(M.project(_players(), hist, {}, DAY, 2026))
    for t in ("BOS", "TOR"):
        ps = [rows[f"{t}-{lab}"]["p_start"] for lab, _ in H.GOALIES]
        assert sum(ps) == pytest.approx(1.0, abs=0.01)
    F = M.Features(hist, DAY, 2026)
    for t in ("BOS", "TOR"):
        ids = [H.pid(t, lab) for lab, _ in H.GOALIES]
        share = F.start_share(t, ids)
        y = F.started_yesterday(t, DAY)
        assert y in ids
        s_y, tot = share[y], sum(share.values())
        lab = next(lab for lab, _ in H.GOALIES if H.pid(t, lab) == y)
        assert rows[f"{t}-{lab}"]["p_start"] == pytest.approx(M.B2B_FACTOR * s_y / tot, abs=1e-3)


def test_dk_starting_flag_wins(hist):
    rows = _by_id(M.project(_players(flag={"BOS-G B": True}), hist, {}, DAY, 2026))
    assert rows["BOS-G B"]["p_start"] == 1.0 and rows["BOS-G A"]["p_start"] == 0.0
    assert rows["BOS-G A"]["mean"] == 0.0 and rows["BOS-G B"]["mean"] > 0


def test_out_goalie_and_partner(hist):
    rows = _by_id(M.project(_players(status={"TOR-G A": "OUT"}), hist, {}, DAY, 2026))
    assert rows["TOR-G A"]["p_start"] == 0.0 and rows["TOR-G A"]["mean"] == 0.0
    assert rows["TOR-G B"]["p_start"] == pytest.approx(1.0)


def test_no_history_fallback_flagged(hist):
    ps = _players(teams=("BOS",))
    for p in ps:
        if p["dk_player_id"] == "BOS-G A":
            p["player_id"] = None
            p["start_flag"] = True
        if p["dk_player_id"] == "BOS-C A":
            p["player_id"] = None
    rows = _by_id(M.project(ps, hist, {}, DAY, 2026))
    for k in ("BOS-G A", "BOS-C A"):
        assert rows[k]["has_history"] is False
    assert rows["BOS-G A"]["mean"] == pytest.approx(M.FALLBACK_AVG_MULT * 14.0)
    assert rows["BOS-C A"]["mean"] == pytest.approx(M.FALLBACK_AVG_MULT * 8.0)


def test_vegas_environment_moves_means(hist):
    lo = {"BOS": {"opp": "TOR", "total": 5.0, "p_win": 0.5, "home": True},
          "TOR": {"opp": "BOS", "total": 5.0, "p_win": 0.5, "home": False}}
    hi = {k: {**v, "total": 7.5} for k, v in lo.items()}
    a = _by_id(M.project(_players(), hist, lo, DAY, 2026))
    b = _by_id(M.project(_players(), hist, hi, DAY, 2026))
    assert a["BOS-C A"]["env_source"].startswith("vegas")
    assert b["BOS-C A"]["mean"] > a["BOS-C A"]["mean"]
    assert b["BOS-C A"]["implied_total"] > a["BOS-C A"]["implied_total"]


def test_curves_and_lines(hist):
    lines = {H.pid("BOS", "C A"): {"line": "F1", "pp_unit": "1", "confidence": 0.9}}
    rows = _by_id(M.project(_players(), hist, {}, DAY, 2026, lines=lines))
    r = rows["BOS-C A"]
    assert r["line"] == "F1" and r["pp_unit"] == "1"
    q = r["q"]
    assert all(b >= a for a, b in zip(q, q[1:]))
    assert r["mean"] > 0 and r["proj"] >= 0
    sk = [x for x in rows.values() if x["position"] != "G"]
    assert all(x["p_start"] is None for x in sk)


def test_project_runtime_three_groups(hist):
    ps = _players(teams=tuple(H.TEAMS))
    t0 = time.time()
    for _ in range(3):
        M.project(ps, hist, H.context(), DAY, 2026)
    assert time.time() - t0 < 8.0


# AC29 as restated by the Critic (Wave 2 Round 1): skater RMSE <= the season-mean
# RMSE and Pearson correlation >= the season-mean correlation; the other AC29
# sub-targets unchanged. The synthetic league checks the report's shape; the
# backfilled history (skip-if-absent) checks the criterion itself.
def test_backtest_report_has_rmse_and_corr(hist):
    from pipeline.sports.nhl import backtest as B
    days = sorted(hist[hist["season"] == 2026]["date"].astype(str).unique())[15:18]
    rep = B.report(B.run(hist, days))
    sk = rep["dk_points"]["skaters"]
    for k in ("model", "season_mean", "last5"):
        assert {"mae", "rmse", "bias", "corr"} <= set(sk[k])
        assert sk[k]["rmse"] >= sk[k]["mae"]


_REAL_HIST = Path(__import__("os").environ.get("SIGMA_TEST_NHL_HISTORY", "/nonexistent"))


@pytest.mark.skipif(not (_REAL_HIST / "2026.csv.gz").exists(), reason="needs SIGMA_TEST_NHL_HISTORY (backfill)")
def test_ac29_restated_on_backfill():
    from pipeline.sports.nhl import backtest as B
    rep = B.run_all(D.load_history(_REAL_HIST), write=False)
    sk, g = rep["dk_points"]["skaters"], rep["dk_points"]["goalies"]
    assert sk["model"]["rmse"] <= sk["season_mean"]["rmse"] and sk["model"]["corr"] >= sk["season_mean"]["corr"]
    assert g["p_start_weighted"]["mae"] < g["season_mean"]["mae"]
    assert abs(rep["dk_points"]["overall"]["model"]["bias"]) <= 0.5
    sb = rep["distribution"]["held_out"]["share_below"]
    assert 0.05 <= sb["0.1"] <= 0.15 and 0.42 <= sb["0.5"] <= 0.58 and 0.86 <= sb["0.9"] <= 0.94
    assert rep["goalie_start_brier"] <= 0.20
