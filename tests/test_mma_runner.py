"""MMA runner on the synthetic UFC league (W3.14 AC17, AC22, AC23, AC25): an
independent DK-rules validator over every lineup (owner sims fast / exact, the
field), bout pairing from ESPN and from DK `A@B` Game Info (the real 157887 format,
skip-if-absent), ownership, odds sources, late replacement, low history, edge
cases. No network."""
import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from pipeline import config
from pipeline.config import SIM

FIX = Path(__file__).parent / "fixtures" / "mma"
sys.path.insert(0, str(FIX))
import synthetic_mma as H  # noqa: E402

from pipeline.sports.mma import runner as R  # noqa: E402

REAL = Path(os.environ.get("SIGMA_TEST_DEVCACHE", Path(__file__).resolve().parent.parent / "data" / ".devcache")) \
    / "dk" / "mma" / "sal_168_157887_prelock.csv"


@pytest.fixture
def small(monkeypatch):
    for k, v in (("lineups", 100), ("sims", 3000), ("field_lineups", 300), ("portfolio_sims", 1000)):
        monkeypatch.setitem(SIM, k, v)


@pytest.fixture
def runner():
    H.seed_history()
    return R.MMARunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)


def _pass(r, now=H.NOW):
    for job in ("lobby", "salaries", "context"):
        getattr(r, job)(now)
    return r.project(now)


def _root():
    return Path(config.DATA_DIR) / "mma"


def bout_of(csv_text: str) -> dict:
    """Independent of the code under test: bout membership from the ESPN card
    fixture (synthetic) by fighter name -> DK id."""
    ids = {r["Name"]: int(r["ID"]) for r in csv.DictReader(io.StringIO(csv_text))}
    out = {}
    for k, (a, b, _, _) in enumerate(H.card_bouts()):
        out[ids[H.name(a)]] = k
        out[ids[H.name(b)]] = k
    return out


def legal(ids, text=None) -> str | None:
    text = text or H.salary_csv()
    rows = {int(r["ID"]): r for r in csv.DictReader(io.StringIO(text))}
    if len(ids) != 6 or len(set(ids)) != 6:
        return "size"
    if any(int(i) not in rows for i in ids):
        return "unknown id"
    if sum(int(rows[int(i)]["Salary"]) for i in ids) > 50000:
        return "cap"
    return None                                              # W4.1 (OA-5): DK allows opponent pairs


def test_pairing_ownership_and_sources(runner):
    _pass(runner)
    rows = runner.rows[H.CARD_DG]
    assert len(rows) == 24 and all(r.get("competition_id") for r in rows)
    assert sum(r["own"] for r in rows) == pytest.approx(600.0, abs=0.5)
    assert max(r["own"] for r in rows) <= 80.0 + 1e-6
    by = {}
    for r in rows:
        by.setdefault(r["competition_id"], []).append(r)
    assert len(by) == 12 and all(len(v) == 2 for v in by.values())
    assert all(sum(x["own"] for x in v) <= 100.0 + 1e-6 for v in by.values())
    assert all(abs(sum(x["p_win"] for x in v) - 1.0) < 0.03 for v in by.values())      # draws ~1%
    assert {r["odds_source"] for r in rows} == {"salary-implied"}
    csv_text = (_root() / "slates" / f"{H.CARD_DG}.csv").read_text().splitlines()
    assert csv_text[0].endswith("Bout,PWin,PKO,PSUB,PDEC,PR1,OddsSource,LowHistory")
    bank = json.loads((_root() / "banks" / f"{H.CARD_DG}.json").read_text())
    assert bank["K"] == 2000 and len(bank["players"]) == 24


def test_market_odds_used_when_espn_has_them(runner):
    runner.get_json = lambda u: H.lobby() if "lobby" in u else H.scoreboard(odds=True)
    _pass(runner)
    rows = runner.rows[H.CARD_DG]
    assert {r["odds_source"] for r in rows} == {"market"}


def test_lineups_and_field_legal(runner, small):
    _pass(runner)
    res = runner.sim(H.NOW, {"slate_id": H.CARD_DG, "phase": "fast", "req": "t"})
    assert res["sim_errors"] == []
    lu = json.loads((_root() / "lineups" / f"{H.CARD_DG}.json").read_text())
    assert lu["lineups"]
    for x in lu["lineups"]:
        assert legal(x["ids"]) is None, legal(x["ids"])
    from pipeline import sim
    from pipeline.sports import slots
    b = runner.bank_for(H.CARD_DG)
    pool = sim.build_pool(runner.rows[H.CARD_DG], "classic", slots.spec("MMA", "classic"), bank=b)
    field = sim.sample_field(pool, 2000, np.random.default_rng(1), runner.rules())
    assert len(field) >= 1900
    rate = np.mean([len({int(pool.game[i]) for i in f}) < 6 for f in field])
    assert 0.01 <= rate <= 0.05, rate                        # W4.1 R3: calibrated field pair rate
    spend = []
    for f in field:
        ids = [int(pool.ids[i]) for i in f]
        assert legal(ids) is None
        spend.append(int(pool.sal[list(f)].sum()))
    assert np.median(spend) >= 48000


def test_exact_phase_legal(runner, small):
    pytest.importorskip("highspy")
    _pass(runner)
    runner.sim(H.NOW, {"slate_id": H.CARD_DG, "phase": "exact", "req": "t"})
    lu = json.loads((_root() / "lineups" / f"{H.CARD_DG}.json").read_text())
    assert lu["lineups"] and all(legal(x["ids"]) is None for x in lu["lineups"])


def test_opt_rates_from_bank(runner):
    _pass(runner)
    runner.opt(H.NOW, H.CARD_DG)
    rows = runner.rows[H.CARD_DG]
    assert sum(r["opt_pct"] for r in rows) == pytest.approx(600.0, abs=1.0)


def test_out_fighter_and_late_replacement(runner):
    runner.get_text = lambda u: H.salary_csv(statuses={H.name(0): "OUT"})
    _pass(runner)
    rows = {r["name"]: r for r in runner.rows[H.CARD_DG]}
    assert rows[H.name(0)]["own"] == 0 and rows[H.name(0)]["proj"] == 0
    # late replacement: ESPN swaps fighter 3 (opponent of 0) for an unknown newcomer -> bout reset
    new = 1                                                  # not on the card
    runner.get_json = lambda u: H.lobby() if "lobby" in u else H.scoreboard(swap={3: new})
    runner.get_text = lambda u: H.salary_csv().replace(H.name(3), H.name(new))
    runner.lobby(H.NOW)
    runner.salaries(H.NOW, ttl_s=None)                       # refetch the CSV (no 15-min cache)
    runner.context(H.NOW)
    runner.project(H.NOW)
    rows = {r["name"]: r for r in runner.rows[H.CARD_DG]}
    assert rows[H.name(new)]["opp_dk"] == H.name(0) and rows[H.name(0)]["opp_dk"] == H.name(new)


def test_low_history_flag(runner):
    _pass(runner)
    rows = runner.rows[H.CARD_DG]
    assert any(r["low_history"] is False for r in rows)
    H2 = R.MMARunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)
    from pipeline.sports.mma import data as D
    D.save_history(D.frame([]))
    _pass(H2)
    assert all(r["low_history"] for r in H2.rows[H.CARD_DG])


def test_no_card_and_unpopulated_csv(runner):
    runner.get_json = lambda u: {"DraftGroups": []} if "lobby" in u else H.scoreboard()
    runner.lobby(H.NOW)
    res = runner.project(H.NOW)
    meta = json.loads((_root() / "meta.json").read_text())
    assert res["changed"] and meta["slates"] == []
    r2 = R.MMARunner(get_json=H.fake_get_json, get_text=lambda u: "Position,Name,ID\n")
    r2.lobby(H.NOW)
    r2.salaries(H.NOW)
    assert r2.state()["groups"][str(H.CARD_DG)].get("skipped")


@pytest.mark.skipif(not REAL.exists(), reason="no real MMA salary file in data/.devcache/dk/mma")
def test_real_dk_bout_pairing_and_legality(small):
    from pipeline import sim
    from pipeline.sources import draftkings as DK
    from pipeline.sports import slots
    text = REAL.read_text(encoding="utf-8-sig")
    s = DK.Slate(157887, "x", DK.parse_dt("2026-12-12T22:00:00Z"), 0, True)
    DK.load_salary_csv(s, text, "MMA")
    assert s.excluded == {} and len(s.games) * 2 == len(s.players)
    assert all(p["opp"] for p in s.players)
    starts = {g["start_utc"] for g in s.games}
    assert len(starts) > 1                                   # per-bout start times (per-bout late swap)
    rows = [{**p, "proj": 50.0 + (p["salary"] - 8000) / 100, "mean": 50.0, "std_dev": 25.0, "own": 600 / len(s.players),
             "q": None} for p in s.players]
    pool = sim.build_pool(rows, "classic", slots.spec("MMA", "classic"))
    field = sim.sample_field(pool, 2000, np.random.default_rng(2), {})
    game = {int(pool.ids[i]): int(pool.game[i]) for i in range(len(pool.ids))}
    for f in field:
        ids = [int(pool.ids[i]) for i in f]
        assert len(set(ids)) == 6 and int(pool.sal[list(f)].sum()) <= 50000
    rate = np.mean([len({game[int(pool.ids[i])] for i in f}) < 6 for f in field])
    assert len(field) >= 1900 and 0.01 <= rate <= 0.05, rate   # W4.1 R3: calibrated field pair rate
    lus = sim.generate_lineups(pool, 30, {"min_salary": 47000}, {}, seed=2, exact=False)
    assert lus and all(len(set(lu)) == 6 and int(pool.sal[list(lu)].sum()) <= 50000 for lu in lus)  # builds: DK-legal, pairs allowed
