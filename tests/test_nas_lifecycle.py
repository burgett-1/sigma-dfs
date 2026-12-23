"""Critic C1 (Wave 4a): the NAS race context is per DK draft group.

Each group is matched to the Cup race nearest its start (within 12 h; Game Info
vs race name breaks a tie), and each race is modelled with its own context,
laps, entry list and grid. Synthetic Daytona week (fake drivers; runs anywhere),
plus the acceptance check on the real 2025 race list and the cached 5544/5545/5546
weekend feeds (local-only data/.devcache and data/nas/history; skipped when absent)."""
import copy
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "nas"))
import synthetic_nas as H  # noqa: E402

from pipeline.sports.nas import runner as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FEEDS = ROOT / "data" / ".devcache" / "cache" / "nas"
REAL_HIST = ROOT / "data" / "nas" / "history"
ET = H.ET


@pytest.fixture
def small(monkeypatch):
    from pipeline.sports import get
    monkeypatch.setitem(get("NAS")["projection"], "S", 2000)


def drive(r, now):
    for j in ("lobby", "salaries", "context"):
        getattr(r, j)(now)
    return r.project(now)


def daytona(groups, placeholder=False, rows=None):
    H.seed_history()
    f = H.DaytonaFeed(groups, placeholder, rows)
    return R.NASRunner(get_json=f.get_json, get_text=f.get_text), f


def slate_meta(r, dg):
    return next(m for m in json.loads((r.P.root / "slates.json").read_text()) if m["id"] == dg)


def led_total(rows):
    return sum(x["e_led"] or 0 for x in rows)


# ── unit: matching and time parsing ─────────────────────────────────────────
def test_race_start_naive_is_et_and_offsets_are_respected():
    st, ph = R.race_start("2025-02-16T14:30:00")
    assert st == datetime(2025, 2, 16, 19, 30, tzinfo=timezone.utc) and not ph
    assert R.race_start("2025-02-16T19:30:00Z") == (datetime(2025, 2, 16, 19, 30, tzinfo=timezone.utc), False)
    assert R.race_start("2025-02-16T19:30:00+00:00")[0] == datetime(2025, 2, 16, 19, 30, tzinfo=timezone.utc)
    assert R.race_start("2025-02-16T14:30:00-05:00")[0] == datetime(2025, 2, 16, 19, 30, tzinfo=timezone.utc)
    assert R.race_start("2027-02-21T00:00:00") == (datetime(2027, 2, 21, 5, 0, tzinfo=timezone.utc), True)
    assert R.race_start("") == (None, False) and R.race_start("garbage") == (None, False)
    from pipeline.sports.nas import data as D
    assert D._dt("2025-02-16T14:30:00") == datetime(2025, 2, 16, 19, 30, tzinfo=timezone.utc)
    assert D._dt("2025-02-16T14:30:00Z") == datetime(2025, 2, 16, 14, 30, tzinfo=timezone.utc)
    assert D._dt("2025-02-16T14:30:00+01:00") == datetime(2025, 2, 16, 13, 30, tzinfo=timezone.utc)
    assert D._dt(None) is None
    # follow-up 6: next_race no longer re-labels an explicit offset as ET
    races = [{"race_id": 1, "race_date": "2025-02-16T19:30:00+00:00"}]
    assert R.next_race(races, datetime(2025, 2, 17, 19, 0, tzinfo=timezone.utc))["race_id"] == 1
    assert R.next_race(races, datetime(2025, 2, 17, 20, 0, tzinfo=timezone.utc)) is None


def test_match_race_nearest_window_tiebreak_and_placeholder():
    rows = H.daytona_race_list()
    utc = lambda d: d.astimezone(timezone.utc)   # noqa: E731
    assert R.match_race(rows, utc(H.D500_START))["race_id"] == H.D500
    assert R.match_race(rows, utc(H.D500_START + timedelta(hours=11)))["race_id"] == H.D500
    assert R.match_race(rows, utc(H.D500_START + timedelta(hours=13))) is None
    assert R.match_race(rows, utc(H.D500_START - timedelta(days=1))) is None           # Saturday: no race
    # both Duels inside the window: Game Info decides, whatever the group's start
    assert R.match_race(rows, utc(H.DUEL1_START), "Duel 2 at Daytona")["race_id"] == H.DUEL2
    assert R.match_race(rows, utc(H.DUEL2_START), "Bluegreen Vacations Duel 1 at Daytona")["race_id"] == H.DUEL1
    assert R.match_race(rows, utc(H.DUEL2_START), "")["race_id"] == H.DUEL2              # no info: nearest
    # 00:00 placeholders (the 2027 list): same Eastern date, then the name
    ph = H.daytona_race_list(placeholder=True)
    assert R.match_race(ph, utc(H.D500_START), "DAYTONA 500")["race_id"] == H.D500
    assert R.match_race(ph, utc(H.DUEL1_START), "Duel 2 at Daytona")["race_id"] == H.DUEL2
    assert R.match_race(ph, utc(H.DUEL1_START), "Duel 1 at Daytona")["race_id"] == H.DUEL1


def test_race_context_placeholder_time_uses_dk_lock():
    race = H.daytona_race_list(placeholder=True)[2]
    wk = H.daytona_weekend(H.D500, placeholder=True)
    lock = H.D500_START.astimezone(timezone.utc)
    c = R.race_context(race, wk, lock + timedelta(hours=5), lock_utc=lock)
    assert c["start_utc"] == lock.isoformat() and c["start_source"] == "dk_lock" and not c["postponed"]
    c = R.race_context(race, wk, lock + timedelta(hours=7), lock_utc=lock)
    assert c["postponed"]                                 # 6 h after DK's lock, not after the 00:00 placeholder
    # without the lock the placeholder (00:00 ET) is all there is
    assert R.race_context(race, wk, lock, lock_utc=None)["start_source"] == "placeholder"
    # a real feed time wins over the lock
    c = R.race_context(H.daytona_race_list()[2], H.daytona_weekend(H.D500), lock, lock_utc=lock - timedelta(hours=2))
    assert c["start_utc"] == lock.isoformat() and c["start_source"] == "feed"


# ── (a) synthetic Daytona week: the 500's group is modelled as the 500 ──────
@pytest.mark.parametrize("now_et", [datetime(2027, 2, 16, 16, 0), datetime(2027, 2, 17, 22, 0),
                                    datetime(2027, 2, 18, 21, 0)])
def test_daytona_500_group_models_the_500_all_week(small, now_et):
    now = now_et.replace(tzinfo=ET).astimezone(timezone.utc)
    r, f = daytona({H.DG_500: H.D500_START})
    drive(r, now)
    assert r.group_race[str(H.DG_500)] == H.D500
    ctx = r.ctxs[str(H.D500)]
    assert ctx["laps"] == 200 and not ctx["grid"]
    rows = r.rows[H.DG_500]
    assert len(rows) == H.N and all(x["modelled"] for x in rows)
    assert not [x for x in rows if x.get("note") == "Not starting"]
    assert led_total(rows) == pytest.approx(200, abs=0.5)           # 200 laps, not a Duel's 60
    assert not any(f"/{H.DUEL1}/" in u or f"/{H.DUEL2}/" in u for u in f.urls)
    m = slate_meta(r, H.DG_500)["nas"]
    assert m["race_id"] == H.D500 and m["laps"] == 200 and m["exhibition"] is False and m["modelled"]
    # the 500's lineup posts: grid set, re-banked
    f.lineups.add(H.D500)
    assert r.context(now)["grid_changed"]
    assert all(x["start_basis"] == "grid" for x in r.rows[H.DG_500])


# ── (b) two simultaneous groups get their own races ─────────────────────────
@pytest.mark.parametrize("same_start", [False, True])
def test_two_duel_groups_each_get_their_own_race(small, same_start):
    now = datetime(2027, 2, 17, 12, 0, tzinfo=ET).astimezone(timezone.utc)
    g2 = H.DUEL1_START if same_start else H.DUEL2_START
    r, f = daytona({H.DG_DUEL1: H.DUEL1_START, H.DG_DUEL2: g2, H.DG_500: H.D500_START})
    drive(r, now)
    assert r.group_race == {str(H.DG_DUEL1): H.DUEL1, str(H.DG_DUEL2): H.DUEL2, str(H.DG_500): H.D500}
    d1, d2, d5 = r.rows[H.DG_DUEL1], r.rows[H.DG_DUEL2], r.rows[H.DG_500]
    assert {x["name"] for x in d1} == {H.name(i) for i in H.daytona_members(H.DUEL1)}
    assert {x["name"] for x in d2} == {H.name(i) for i in H.daytona_members(H.DUEL2)}
    assert all(x["modelled"] for x in d1 + d2 + d5)
    assert led_total(d1) == pytest.approx(60, abs=0.5) and led_total(d2) == pytest.approx(60, abs=0.5)
    assert led_total(d5) == pytest.approx(200, abs=0.5)
    # each Duel's P(win) is over its own 20-car field; the same driver differs between his Duel and the 500
    assert sum(x["p_win"] for x in d1) == pytest.approx(1, abs=0.01)
    a = next(x for x in d1 if x["name"] == H.name(0))
    b = next(x for x in d5 if x["name"] == H.name(0))
    assert a["p_win"] > b["p_win"] and a["proj"] != b["proj"]
    for dg, rid, ex in ((H.DG_DUEL1, H.DUEL1, True), (H.DG_DUEL2, H.DUEL2, True), (H.DG_500, H.D500, False)):
        m = slate_meta(r, dg)["nas"]
        assert m["race_id"] == rid and m["exhibition"] is ex
        ids, scen = r.bank_for(dg)
        assert scen.shape[1] == len(ids) == len(r.rows[dg])
    # the Duels lock; the 500 keeps updating, and its lineup posting re-banks it
    after = datetime(2027, 2, 18, 23, 0, tzinfo=ET).astimezone(timezone.utc)
    duel_rows = copy.deepcopy(r.rows[H.DG_DUEL1])
    f.lineups.add(H.D500)
    res = r.context(after)
    assert res["grid_changed"] and r.phase(after) == "grid_set"
    assert all(x["start_basis"] == "grid" for x in r.rows[H.DG_500])
    assert [x["proj"] for x in r.rows[H.DG_DUEL1]] == [x["proj"] for x in duel_rows]    # locked: unchanged
    assert slate_meta(r, H.DG_DUEL1)["nas"]["race_status"] == "locked"


def test_unmatched_group_fails_closed(small):
    now = datetime(2027, 2, 18, 12, 0, tzinfo=ET).astimezone(timezone.utc)
    r, _ = daytona({H.DG_500: H.D500_START + timedelta(days=1)})        # Monday: no Cup race that day
    drive(r, now)
    assert r.group_race[str(H.DG_500)] is None
    rows = r.rows[H.DG_500]
    assert all(x["proj"] == 0 and not x["modelled"] and x["note"] == R.NOT_MATCHED for x in rows)
    assert r.bank_for(H.DG_500) is None
    assert slate_meta(r, H.DG_500)["nas"]["note"] == R.NOT_MATCHED
    meta = json.loads((r.P.root / "meta.json").read_text())
    assert meta["modelled"] is False and meta["note"] == R.NOT_MATCHED


def test_placeholder_race_list_matches_and_postpones_on_dk_lock(small):
    now = datetime(2027, 2, 17, 12, 0, tzinfo=ET).astimezone(timezone.utc)
    r, f = daytona({H.DG_DUEL1: H.DUEL1_START, H.DG_DUEL2: H.DUEL1_START, H.DG_500: H.D500_START}, placeholder=True)
    drive(r, now)
    assert r.group_race == {str(H.DG_DUEL1): H.DUEL1, str(H.DG_DUEL2): H.DUEL2, str(H.DG_500): H.D500}
    c = r.ctxs[str(H.D500)]
    assert c["start_source"] == "dk_lock" and c["start_utc"] == H.D500_START.astimezone(timezone.utc).isoformat()
    late = H.D500_START.astimezone(timezone.utc) + timedelta(hours=7)
    r.context(late)
    assert r.phase(late) == "postponed"


# ── C1 acceptance on the real 2025 Daytona week (local cache only) ──────────
def _real_ok():
    need = [FEEDS / "race_list" / "2025.json"] + [FEEDS / "weekend" / f"2025_{i}.json" for i in (5544, 5545, 5546)]
    return all(p.exists() for p in need) and (REAL_HIST / "races.csv.gz").exists()


@pytest.mark.skipif(not _real_ok(), reason="2025 NASCAR feed cache / history are local-only (data/.devcache, data/nas)")
@pytest.mark.parametrize("now_et", [datetime(2025, 2, 10, 16, 0), datetime(2025, 2, 12, 22, 0),
                                    datetime(2025, 2, 13, 21, 0)])
def test_real_2025_daytona_500_group_models_5546(small, monkeypatch, now_et):
    from pipeline.sports import get
    from pipeline.sports.nas import data as D
    # Monday 16:00 ET is 142 h before the 500; DK's NAS lobby window is 120 h, so it is widened
    # here to exercise the Critic's Monday clock (the matching itself has no window but +-12 h)
    monkeypatch.setitem(get("NAS")["lobby"], "lookahead_hours", 168)
    now = now_et.replace(tzinfo=ET).astimezone(timezone.utc)
    hist, races = D.load_history(REAL_HIST)
    D.save_history(hist, races)
    race_list = json.loads((FEEDS / "race_list" / "2025.json").read_text())
    wk = {i: json.loads((FEEDS / "weekend" / f"2025_{i}.json").read_text()) for i in (5544, 5545, 5546)}
    final500 = wk[5546]["weekend_race"][0]["results"]
    pre = copy.deepcopy(wk[5546])                         # 5546 before its lineup posts
    for x in pre["weekend_race"][0]["results"]:
        x.update(starting_position=0, finishing_position=0, laps_completed=0, laps_led=0, finishing_status="")
    pre["weekend_runs"] = [run for run in pre.get("weekend_runs") or []
                           if datetime.fromisoformat(run["run_date"]).replace(tzinfo=ET) <= now]
    dg, start = 990546, datetime(2025, 2, 16, 14, 30, tzinfo=ET)
    lines = ["Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame"]
    for k, x in enumerate(final500):
        lines.append(f"D,{x['driver_fullname']} ({96000000 + k}),{x['driver_fullname']},{96000000 + k},D,"
                     f"{5000 + 150 * (k % 40)},DAYTONA 500,Nasca,30.00")
    used = []

    def get_json(url):
        used.append(url)
        if "lobby" in url:
            return {"DraftGroups": [{"DraftGroupId": dg, "ContestTypeId": 173, "GameTypeId": 173,
                                     "DraftGroupTag": "Featured", "GameCount": 1,
                                     "StartDate": start.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")}]}
        if "race_list_basic" in url:
            return race_list
        if "weekend-feed" in url:
            rid = int(url.rstrip("/").split("/")[-2])
            return pre if rid == 5546 else wk[rid]
        if "open-meteo" in url:
            return {"hourly": {"time": [], "precipitation": []}}
        raise ValueError(url)

    r = R.NASRunner(get_json=get_json, get_text=lambda url: "\n".join(lines) + "\n")
    drive(r, now)
    assert r.group_race[str(dg)] == 5546
    ctx = r.ctxs["5546"]
    assert ctx["laps"] == 200 and not ctx["grid"]
    rows = r.rows[dg]
    joined = [x for x in rows if x["modelled"]]
    assert len(joined) >= 36
    assert not [x for x in rows if x.get("note") == "Not starting"]
    assert led_total(joined) == pytest.approx(200, abs=0.5)
    assert not any("/5544/" in u or "/5545/" in u for u in used)
    assert slate_meta(r, dg)["nas"]["race_name"] == "DAYTONA 500"
    print(f"C1 real {now_et:%a %H:%M} ET: race {r.group_race[str(dg)]} laps {ctx['laps']} joined {len(joined)}/{len(rows)}"
          f" not-starting 0 sum E[led] {led_total(joined):.1f} phase {r.phase(now)}")


# ── retest-2 N3: same-time ties go to the entry list holding the group's drivers ─
def test_same_time_tie_breaks_on_entry_overlap():
    rows = H.daytona_race_list()
    rows[1]["race_date"] = rows[0]["race_date"]                     # the 2024 form: both Duels at 19:00
    g = H.DUEL2_START.astimezone(timezone.utc)
    ent = {rid: {R.norm_name(H.name(i)) for i in H.daytona_members(rid)} for rid in (H.DUEL1, H.DUEL2)}
    d2 = {R.norm_name(H.name(i)) for i in H.daytona_members(H.DUEL2)}
    assert R.match_race(rows, g, "NASCAR Cup Series")["race_id"] == H.DUEL1          # no drivers: lowest id
    assert R.match_race(rows, g, "NASCAR Cup Series", d2, ent)["race_id"] == H.DUEL2


def test_same_time_tie_in_the_runner(small, monkeypatch):
    rows = H.daytona_race_list()
    rows[1]["race_date"] = rows[0]["race_date"]
    monkeypatch.setitem(H.DAYTONA_INFO, H.DG_DUEL1, "NASCAR Cup Series")
    monkeypatch.setitem(H.DAYTONA_INFO, H.DG_DUEL2, "NASCAR Cup Series")
    now = datetime(2027, 2, 17, 12, 0, tzinfo=ET).astimezone(timezone.utc)
    r, _ = daytona({H.DG_DUEL1: H.DUEL1_START, H.DG_DUEL2: H.DUEL2_START}, rows=rows)
    drive(r, now)
    assert r.group_race == {str(H.DG_DUEL1): H.DUEL1, str(H.DG_DUEL2): H.DUEL2}
    assert all(x["modelled"] for x in r.rows[H.DG_DUEL2])


# ── retest-2 N1: date_scheduled; a locked group keeps its race ─────────────────
def test_postponed_race_matches_on_date_scheduled():
    rows = H.daytona_race_list()
    rows[2]["date_scheduled"] = rows[2]["race_date"]
    rows[2]["race_date"] = "2027-02-22T16:00:00"                    # run Monday after rain
    assert R.match_race(rows, H.D500_START.astimezone(timezone.utc), "DAYTONA 500")["race_id"] == H.D500


# ── W4.4.2 (lead decision): P(qualify) for open entries before the lineup ──────
def test_sim_open_entries_take_the_open_spots_only():
    from pipeline.sports.nas import sim as NS
    rng = np.random.default_rng(3)
    field = [{"driver_id": i, "u": 1.0 - 0.05 * i, "q_u": 1.0 - 0.05 * i, "team": f"t{i // 3}",
              "open": i >= 36, "p_solo": 0.02, "p_mech": 0.01} for i in range(44)]
    res = NS.simulate(field, 2000, rng, 200, "superspeedway", open_spots=4)
    q = res["qualified"]
    assert (q.sum(axis=1) == 40).all() and q[:, :36].all()             # charters always start; 4 of 8 open
    assert ((q[:, 36:].sum(axis=1)) == 4).all()
    assert (res["led"].sum(axis=1) == res["laps_run"]).all()           # laps led among starters only
    assert (res["points"][~q] == 0).all() and (res["led"][~q] == 0).all()
    p = q.mean(axis=0)
    assert (p[36:] < 1).all() and p[36] > p[43]                       # stronger open entries start more often


def test_field_status_marks_open_entries():
    import pandas as pd
    hist = pd.DataFrame([{"race_id": k, "date": f"2026-0{1 + k // 10}-{1 + k % 10:02d}", "car": str(c),
                          "driver_id": 100 + c} for k in range(26) for c in range(36)])
    entry = [{"driver_id": 100 + c, "car": str(c)} for c in range(36)] + \
            [{"driver_id": 500 + k, "car": str(80 + k)} for k in range(6)]
    field = [{"driver_id": e["driver_id"], "car": e["car"]} for e in entry]
    fs = R.field_status({"entry": entry, "grid": {}}, field, hist, "2027-02-21")
    assert fs == {"entrants": 42, "field_size": 40, "charters": 36, "open_spots": 4}
    assert [f["open"] for f in field] == [False] * 36 + [True] * 6
    assert R.field_status({"entry": entry, "grid": {"1": 1}}, field, hist, "2027-02-21") is None
    assert R.field_status({"entry": entry[:40], "grid": {}}, field[:40], hist, "2027-02-21") is None


@pytest.mark.skipif(not _real_ok(), reason="2025 NASCAR feed cache / history are local-only (data/.devcache, data/nas)")
def test_real_2025_daytona_500_open_entries_before_the_lineup(small, monkeypatch):
    """Thu 21:00 ET: 45 entrants for 40 spots. Non-qualifiers get P(start) < 1; laps led
    among the 41 actual starters is close to 200 (186 when all 45 were simulated as starters)."""
    from pipeline.sports.nas import data as D
    now = datetime(2025, 2, 13, 21, 0, tzinfo=ET).astimezone(timezone.utc)
    hist, races = D.load_history(REAL_HIST)
    D.save_history(hist, races)
    race_list = json.loads((FEEDS / "race_list" / "2025.json").read_text())
    final = json.loads((FEEDS / "weekend" / "2025_5546.json").read_text())
    res500 = final["weekend_race"][0]["results"]
    starters = {x["driver_fullname"] for x in res500 if (x.get("starting_position") or 0) > 0}
    pre = copy.deepcopy(final)
    for x in pre["weekend_race"][0]["results"]:
        x.update(starting_position=0, finishing_position=0, laps_completed=0, laps_led=0, finishing_status="")
    pre["weekend_runs"] = [run for run in pre["weekend_runs"]
                           if datetime.fromisoformat(run["run_date"]).replace(tzinfo=ET) <= now]
    dg, start = 990546, datetime(2025, 2, 16, 14, 30, tzinfo=ET)
    lines = ["Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame"]
    for k, x in enumerate(res500):
        lines.append(f"D,{x['driver_fullname']} ({96000000 + k}),{x['driver_fullname']},{96000000 + k},D,"
                     f"{5000 + 150 * (k % 40)},DAYTONA 500,Nasca,30.00")

    def get_json(url):
        if "lobby" in url:
            return {"DraftGroups": [{"DraftGroupId": dg, "ContestTypeId": 173, "GameTypeId": 173,
                                     "DraftGroupTag": "Featured", "GameCount": 1,
                                     "StartDate": start.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")}]}
        if "race_list_basic" in url:
            return race_list
        if "weekend-feed" in url:
            return pre
        return {"hourly": {"time": [], "precipitation": []}}

    r = R.NASRunner(get_json=get_json, get_text=lambda url: "\n".join(lines) + "\n")
    drive(r, now)
    rows = r.rows[dg]
    st = [x for x in rows if x["name"] in starters]
    dnq = [x for x in rows if x["name"] not in starters]
    assert len(st) == 41 and len(dnq) == 4
    assert sum(x["e_led"] for x in st) >= 193                        # was 186.2 with every entrant starting
    assert all(x["p_start"] < 1 for x in dnq) and sum(x["p_start"] for x in rows) == pytest.approx(40, abs=0.01)
    m = slate_meta(r, dg)["nas"]
    assert m["entrants"] == 45 and m["field_size"] == 40 and not m["grid_set"]
    print(f"W4.4.2 real Thu 21:00: sum E[led] 41 starters {sum(x['e_led'] for x in st):.1f}; "
          f"DNQ P(start) {[x['p_start'] for x in dnq]}; DNQ own {sum(x.get('own') or 0 for x in dnq):.1f}")
