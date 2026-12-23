"""W4.4.5-W4.4.6 / AC21, AC26, AC27, AC28: the NAS runner on the synthetic league
(legality, fail-closed series, lifecycle, ownership and field), plus the owner's
real Sonoma CSV when it is present locally (data/.devcache, never committed)."""
import csv
import io
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "nas"))
import synthetic_nas as H  # noqa: E402

from pipeline import sim as SIM  # noqa: E402
from pipeline.sports import slots as SL  # noqa: E402
from pipeline.sports.nas import ownership as O  # noqa: E402
from pipeline.sports.nas import runner as R  # noqa: E402

SONOMA = Path(__file__).resolve().parents[1] / "data" / ".devcache" / "dk" / "nas" / "sonoma_2025-07-13.csv"


@pytest.fixture
def small(monkeypatch):
    from pipeline.sports import get
    monkeypatch.setitem(get("NAS")["projection"], "S", 3000)


def runner(grid=False, series=False):
    H.seed_history()
    f = H.Feed(grid=grid, series=series)
    return R.NASRunner(get_json=f.get_json, get_text=f.get_text), f


def drive(r, now):
    for j in ("lobby", "salaries", "context"):
        getattr(r, j)(now)
    return r.project(now)


def legal(lu, ids, sal):
    return len(lu) == 6 and len(set(lu)) == 6 and all(x in ids for x in lu) and sum(sal[x] for x in lu) <= 50000


def test_projection_and_legality(small):
    r, _ = runner(grid=True)
    t0 = time.time()
    drive(r, H.NOW)
    rows = r.rows[H.DG]
    assert len(rows) == H.N and all(x["modelled"] for x in rows)
    assert all(x["start_basis"] == "grid" for x in rows)
    own = np.array([x["own"] for x in rows])
    assert own.sum() == pytest.approx(600, abs=0.5) and own.max() <= 70 + 1e-6
    sal = {int(x["draftable_id"]): x["salary"] for x in rows}
    pool = SIM.build_pool(rows, "classic", SL.spec("NAS", "classic"), bank=r.bank_for(H.DG))
    field = SIM.sample_field(pool, 2000, np.random.default_rng(1), r.rules())
    assert len(field) >= 0.95 * 2000
    spends = [sum(int(pool.sal[i]) for i in lu) for lu in field]
    assert np.median(spends) >= 48000 and max(spends) <= 50000
    assert all(len(set(lu)) == 6 for lu in field)
    r.opt(H.NOW, H.DG)
    assert time.time() - t0 < 30
    lus = (r.state().get("opt") or {}).get(str(H.DG))
    assert lus is not None
    meta = __import__("json").loads((r.P.root / "meta.json").read_text())
    assert meta["modelled"] and meta["race_status"] == "grid_set" and meta["ownership_calibrated"] is False
    assert (r.P.root / "banks" / f"{H.DG}.json").stat().st_size < 0.4e6
    del sal


def test_non_cup_group_not_modelled(small):
    r, f = runner(series=True)
    f.series = True
    r.get_text = lambda url: H.salary_csv(series=True)
    drive(r, H.NOW)
    for rows in r.rows.values():
        assert all(x["proj"] == 0 and not x["modelled"] for x in rows)
        assert {x["note"] for x in rows} == {R.NOT_MODELLED}
    assert r.bank_for(H.DG) is None and not (r.P.root / "banks" / f"{H.DG}.json").exists()


def test_lifecycle(small):
    r, f = runner(grid=False)
    far = H.NOW - timedelta(days=1)            # 101 h before the race (inside the 120 h lobby window)
    drive(r, far)
    assert r.phase(far) == "posted" and r.status(far)["cadence_state"] == "lock_24_144h"
    drive(r, H.NOW + timedelta(hours=10))
    now = H.NOW + timedelta(hours=10)
    assert r.phase(now) == "pre_qualifying" and r.status(now)["cadence_state"] == "pre_qualifying"
    assert all(x["start_basis"] == "E[start]" for x in r.rows[H.DG])
    bank0 = (r.P.root / "banks" / f"{H.DG}.json").read_text()
    f.grid, f.withdrawn = True, (H.name(5),)
    res = r.context(now)
    assert res["grid_changed"] and r.phase(now) == "grid_set"
    assert (r.P.root / "banks" / f"{H.DG}.json").read_text() != bank0          # re-banked on the grid change
    w = next(x for x in r.rows[H.DG] if x["name"] == H.name(5))
    assert w["proj"] == 0 and w.get("play_prob") == 0.0                         # withdrawn / non-starter
    assert r.status(now)["cadence_state"] == "grid_set"
    soon = H.RACE_START - timedelta(hours=1)
    assert r.status(soon)["cadence_state"] == "lock_lt_3h"
    locked = H.RACE_START + timedelta(hours=1)
    assert r.phase(locked) == "locked" and r.project(locked).get("skipped") == "locked"
    assert r.status(locked)["cadence_state"] == "in_progress"
    late = H.RACE_START + timedelta(hours=8)
    r.context(late)
    assert r.phase(late) == "postponed"
    assert r.project(late).get("skipped") == "locked"                          # no new outputs
    f.final = True
    r.context(late)
    assert r.phase(late) == "final"
    assert not hasattr(r, "live") or r.live.__qualname__.startswith("SportRunner")   # no live scoring in 4a


def test_ownership_monotone_in_value():
    base = [{"proj": 30.0, "mean": 30.0, "value": 4.0, "salary": 7500, "start": 10 + i, "e_finish": 15.0,
             "e_led": 5.0, "e_fast": 3.0, "status": ""} for i in range(36)]
    for k in range(36):
        base[k] = dict(base[k], value=3.0 + 0.05 * k, salary=6000 + 150 * (k % 12))
    O.estimate(base)
    a = [x["own"] for x in base]
    bumped = [dict(x) for x in base]
    bumped[0]["value"] += 1.0
    O.estimate(bumped)
    assert bumped[0]["own"] >= a[0] and sum(x["own"] for x in bumped) == pytest.approx(600, abs=0.5)


def test_kill_switch():
    from pipeline import sports
    assert "NAS" not in sports.enabled(env="NBA")
    assert "NAS" not in sports.enabled(env="NBA,NFL,NHL,MMA,GOLF")
    assert "NAS" in sports.enabled(env="")


@pytest.mark.skipif(not SONOMA.exists(), reason="owner's Sonoma CSV is local-only (data/.devcache/dk/nas)")
def test_real_sonoma_csv_parses_and_is_legal():
    from pipeline.sources import draftkings as DK
    from pipeline.sources.draftkings import Slate
    text = SONOMA.read_text(encoding="utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 37 and {r["Roster Position"] for r in rows} == {"D"}
    assert {r["TeamAbbrev"] for r in rows} == {"Nasca"} and len({r["Game Info"] for r in rows}) == 1
    s = DK.load_salary_csv(Slate(draft_group_id=1, name="Sonoma", kind="classic", start_utc=None, games=[], game_count=1, featured=True), text,
                           sport="NAS")
    assert len(s.players) == 37 and all(p["position"] == "D" for p in s.players)
    spec = SL.spec("NAS", "classic")
    assert spec.size == 6 and spec.cap == 50000


# ── retest 3: the hand-maintained charter list (nas/charters.json) ─────────────
def _charter_case(season):
    import pandas as pd
    # history: cars 0..39 ran every race (the heuristic would call all 40 charters)
    hist = pd.DataFrame([{"race_id": k, "date": f"{season - 1}-0{1 + k // 10}-{1 + k % 10:02d}", "car": str(c),
                          "driver_id": 100 + c} for k in range(26) for c in range(40)])
    entry = [{"driver_id": 100 + c, "car": str(c)} for c in range(40)] + [{"driver_id": 900, "car": "01"},
                                                                          {"driver_id": 901, "car": "*66"}]
    field = [{"driver_id": e["driver_id"], "car": e["car"], "q_open": -0.01 * i} for i, e in enumerate(entry)]
    return hist, entry, field


def test_charter_list_overrides_the_heuristic(monkeypatch):
    listed = {str(c) for c in range(4, 40)}                      # 36 charters: cars 4..39 (not 0..3)
    monkeypatch.setattr(R, "load_charters", lambda: {2030: listed})
    hist, entry, field = _charter_case(2030)
    fs = R.field_status({"entry": entry, "grid": {}, "season": 2030}, field, hist, "2030-02-16")
    assert fs == {"entrants": 42, "field_size": 40, "charters": 36, "open_spots": 4}
    assert [f["open"] for f in field] == [True] * 4 + [False] * 36 + [True, True]


def test_missing_season_falls_back_to_the_heuristic(monkeypatch):
    monkeypatch.setattr(R, "load_charters", lambda: {2029: {"1"}})
    hist, entry, field = _charter_case(2030)
    fs = R.field_status({"entry": entry, "grid": {}, "season": 2030}, field, hist, "2030-02-16")
    assert fs == {"entrants": 42, "field_size": 40, "charters": 40, "open_spots": 0}   # heuristic: cars 0..39
    assert [f["open"] for f in field] == [False] * 40 + [True, True]


def test_charters_json_is_well_formed():
    import json
    doc = json.loads((Path(R.__file__).with_name("charters.json")).read_text())
    assert doc["_doc"]
    for season, v in doc["seasons"].items():
        assert season.isdigit() and len(v["cars"]) == len(set(v["cars"])) == 36
        assert all(isinstance(c, str) and c == c.strip() and not c.startswith("*") for c in v["cars"])
        assert set(v.get("teams") or {}) <= set(v["cars"])
    got = R.load_charters()
    assert set(got) == {int(s) for s in doc["seasons"]} and 2027 not in got        # 2027: heuristic until January
    if 2025 in got:
        assert {"35", "88"} <= got[2025] and not {"01", "56"} & got[2025]          # retest 3: Herbst/SVG in, Truex/LaJoie out


def test_overcount_treats_the_weakest_charters_as_open():
    hist, entry, field = _charter_case(2031)                      # no 2031 list: heuristic, 40 'charters' + 2 open
    import pandas as pd
    extra = pd.DataFrame([{"race_id": k, "date": f"2030-0{1 + k // 10}-{1 + k % 10:02d}", "car": "01", "driver_id": 900}
                          for k in range(26)])
    hist = pd.concat([hist, extra])                               # 41 'charters' for 40 spots
    field[40]["q_open"] = 1.0                                     # car 01 is strong; car 39 is the weakest charter
    fs = R.field_status({"entry": entry, "grid": {}, "season": 2031}, field, hist, "2031-02-16")
    assert fs["charters"] == 40 and fs["open_spots"] == 0
    assert sum(not f["open"] for f in field) == 40
    assert [f["driver_id"] for f in field if f["open"]] == [100 + 39, 901]      # the weakest charter (q_open) demoted


def test_n5_two_disjoint_groups_on_one_race_fail_closed(small):
    """Retest-3 N5: Duel 2 missing from the race list puts both Duel groups (19:00, 20:45) on
    Duel 1; with no entry list posted both join the fallback list. They share no driver, so
    neither is modelled as one merged race: both fail closed, with no bank."""
    import copy
    from datetime import datetime
    rows = [r for r in H.daytona_race_list() if int(r["race_id"]) != H.DUEL2]
    H.seed_history()
    f = H.DaytonaFeed({H.DG_DUEL1: H.DUEL1_START, H.DG_DUEL2: H.DUEL2_START}, False, rows)
    base = f.get_json

    def get_json(url):
        doc = base(url)
        if "weekend-feed" in url and int(url.rstrip("/").split("/")[-2]) == H.DUEL1:
            doc = copy.deepcopy(doc)
            doc["weekend_race"][0]["results"] = []
            doc["weekend_runs"] = []
        return doc
    f.get_json = get_json
    r = R.NASRunner(get_json=get_json, get_text=f.get_text)
    now = datetime(2027, 2, 17, 12, 0, tzinfo=H.ET)
    for j in ("lobby", "salaries", "context"):
        getattr(r, j)(now)
    r.project(now)
    assert r.group_race == {str(H.DG_DUEL1): H.DUEL1, str(H.DG_DUEL2): H.DUEL1}
    for dg in (H.DG_DUEL1, H.DG_DUEL2):
        assert r.rows[dg] and all(not x["modelled"] and x["note"] == R.NOT_MATCHED for x in r.rows[dg])
        assert r.bank_for(dg) is None
