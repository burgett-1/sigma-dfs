"""Analyst retest 2 (Wave 4a Critic round): independent probes of C1 (per-group
race matching, per-race lifecycle, banks), C2 (verify --corrections) and the
follow-up-6 time parsing. Self-contained: the synthetic Daytona week runs
anywhere; the real-feed probes skip when data/.devcache is absent.

Strict xfails mark defects found in this retest (see team_workflow.md, Wave 4a
Analyst, "Analyst retest 2"); remove the marker when the defect is fixed."""
import copy
import io
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "nas"))
import synthetic_nas as H  # noqa: E402

from pipeline.sports import REGISTRY_PATH, rulecheck, verify  # noqa: E402
from pipeline.sports.nas import runner as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FEEDS = ROOT / "data" / ".devcache" / "cache" / "nas"
ET = H.ET
UTC = timezone.utc


@pytest.fixture
def small(monkeypatch):
    from pipeline.sports import get
    monkeypatch.setitem(get("NAS")["projection"], "S", 2000)


def utc(d):
    return d.astimezone(UTC)


def drive(r, now):
    for j in ("lobby", "salaries", "context"):
        getattr(r, j)(now)
    return r.project(now)


def daytona(groups, rows=None):
    H.seed_history()
    f = H.DaytonaFeed(groups, False, rows)
    return R.NASRunner(get_json=f.get_json, get_text=f.get_text), f


def race_list(year):
    return json.loads((FEEDS / "race_list" / f"{year}.json").read_text())


def have_lists(*years):
    return all((FEEDS / "race_list" / f"{y}.json").exists() for y in years)


# ── matching: odd offsets, explicit offsets, placeholders ───────────────────
def test_window_edges_and_explicit_offsets():
    rows = H.daytona_race_list()
    s = utc(H.D500_START)
    for dt in (timedelta(hours=11, minutes=59), -timedelta(hours=11, minutes=59), timedelta(hours=12)):
        assert R.match_race(rows, s + dt)["race_id"] == H.D500
    for dt in (timedelta(hours=12, seconds=1), -timedelta(hours=12, seconds=1)):
        assert R.match_race(rows, s + dt) is None
    # the same instant written three ways matches the same way
    for raw in ("2027-02-21T14:30:00", "2027-02-21T19:30:00Z", "2027-02-21T11:30:00-08:00"):
        rr = copy.deepcopy(rows)
        rr[2]["race_date"] = raw
        assert R.match_race(rr, s + timedelta(hours=11, minutes=59))["race_id"] == H.D500
        assert R.match_race(rr, s + timedelta(hours=12, minutes=1)) is None
    # a placeholder (00:00) only matches a group on the same Eastern date, at any hour of it
    ph = H.daytona_race_list(placeholder=True)
    late = datetime(2027, 2, 21, 23, 59, tzinfo=ET)
    assert R.match_race(ph, utc(late), "DAYTONA 500")["race_id"] == H.D500
    assert R.match_race(ph, utc(late + timedelta(minutes=2)), "DAYTONA 500") is None


@pytest.mark.skipif(not have_lists(2022, 2023, 2024, 2025, 2026), reason="race lists are local-only")
def test_every_real_race_matches_a_group_at_its_race_date():
    """2022-2026: a group starting at a race's own race_date, with the race name as
    Game Info, gets that race (all 5 seasons; the race list's own time)."""
    for y in range(2022, 2027):
        L = race_list(y)
        for r in L:
            g, _ = R.race_start(r["race_date"])
            assert R.match_race(L, g, r["race_name"])["race_id"] == r["race_id"], (y, r["race_id"])


@pytest.mark.skipif(not have_lists(2025), reason="race lists are local-only")
def test_all_star_open_and_race_get_their_own_groups():
    L = race_list(2025)
    op, ar = (next(r for r in L if r["race_id"] == i) for i in (5561, 5562))
    o, _ = R.race_start(op["race_date"])
    a, _ = R.race_start(ar["race_date"])
    assert (a - o) == timedelta(hours=2, minutes=30)
    assert R.match_race(L, o, "NASCAR All-Star Open")["race_id"] == 5561
    assert R.match_race(L, a, "NASCAR All-Star Race")["race_id"] == 5562
    assert R.match_race(L, o, "")["race_id"] == 5561 and R.match_race(L, a, "")["race_id"] == 5562
    # Game Info beats the nearer start (a group listed at the Open's time but named for the Race)
    assert R.match_race(L, o, "All-Star Race")["race_id"] == 5562


# retest 3 (lead decision): N3 is fixed in context(), which has the group's drivers, so it is
# exercised there: both Duels listed at the same time (the 2024 list), generic Game Info.
def _duels_same_time(monkeypatch, same_group_start):
    rows = H.daytona_race_list()
    rows[1]["race_date"] = rows[0]["race_date"]                      # 2024: both Duels at 19:00
    for dg in (H.DG_DUEL1, H.DG_DUEL2):
        monkeypatch.setitem(H.DAYTONA_INFO, dg, "NASCAR Cup Series")
    g2 = H.DUEL1_START if same_group_start else H.DUEL2_START
    return rows, {H.DG_DUEL2: g2, H.DG_DUEL1: H.DUEL1_START}         # Duel 2's group listed first


@pytest.mark.parametrize("same_group_start", [False, True])
def test_n3_same_time_duels_generic_info_in_context(small, monkeypatch, same_group_start):
    rows, groups = _duels_same_time(monkeypatch, same_group_start)
    r, f = daytona(groups, rows=rows)
    drive(r, utc(datetime(2027, 2, 17, 22, 0, tzinfo=ET)))
    assert r.group_race == {str(H.DG_DUEL1): H.DUEL1, str(H.DG_DUEL2): H.DUEL2}
    for dg, rid in ((H.DG_DUEL1, H.DUEL1), (H.DG_DUEL2, H.DUEL2)):
        rows_ = r.rows[dg]
        assert len(rows_) == 20 and all(x["modelled"] for x in rows_)
        assert sum(x["p_win"] for x in rows_) == pytest.approx(1, abs=0.01)
        assert sum(x["e_led"] for x in rows_) == pytest.approx(60, abs=0.5)
    # a restarted process: context() alone has no slates yet (no drivers), so it saves the lowest race id
    # for Duel 2 until the first project() re-matches with the drivers (a transient; retest 3 nit)
    r2 = R.NASRunner(get_json=f.get_json, get_text=f.get_text)
    later = utc(datetime(2027, 2, 17, 23, 0, tzinfo=ET))
    r2.context(later)
    r2.project(later)
    assert r2.group_race == r.group_race
    assert (r2.state().get("group_race") or {}) == r.group_race


def test_n3_same_time_duels_before_the_entry_lists_post(small, monkeypatch):
    rows, groups = _duels_same_time(monkeypatch, False)
    r, f = daytona(groups, rows=rows)
    base = f.get_json

    def get_json(url):
        doc = base(url)
        if "weekend-feed" in url and int(url.rstrip("/").split("/")[-2]) in (H.DUEL1, H.DUEL2):
            doc = copy.deepcopy(doc)
            doc["weekend_race"][0]["results"] = []
        return doc
    r.get_json = f.get_json = get_json
    drive(r, utc(datetime(2027, 2, 17, 12, 0, tzinfo=ET)))
    d2 = r.rows[H.DG_DUEL2]
    # acceptable outcomes: its own race, or fail closed; never a 40-car sim shared with Duel 1
    assert r.group_race[str(H.DG_DUEL2)] == H.DUEL2 or not any(x["modelled"] for x in d2)


# ── a rain-postponed race ───────────────────────────────────────────────────
@pytest.mark.skipif(not have_lists(2023, 2024, 2025, 2026), reason="race lists are local-only")
def test_real_postponed_races_match_their_dk_group():
    cases = [(2024, 5385, datetime(2024, 2, 18, 14, 30, tzinfo=ET)),   # Daytona 500, run Monday
             (2023, 5287, datetime(2023, 5, 28, 18, 0, tzinfo=ET)),    # Coca-Cola 600, run Monday
             (2023, 5282, datetime(2023, 4, 30, 14, 0, tzinfo=ET)),    # Dover, run Monday
             (2026, 5593, datetime(2026, 2, 1, 20, 0, tzinfo=ET))]     # Clash, run Wednesday
    for y, rid, lock in cases:
        m = R.match_race(race_list(y), utc(lock), next(r for r in race_list(y) if r["race_id"] == rid)["race_name"])
        assert m is not None and m["race_id"] == rid, (y, rid)


def test_postponed_after_lock_keeps_its_race(small):
    pre = datetime(2027, 2, 20, 12, 0, tzinfo=ET)
    rows = H.daytona_race_list()
    r, f = daytona({H.DG_500: H.D500_START}, rows=rows)
    drive(r, utc(pre))
    assert r.group_race[str(H.DG_500)] == H.D500
    # rain: NASCAR moves the 500 to Monday 16:00 ET; DK keeps the contest (locked at 14:30 Sunday)
    rows[2]["race_date"] = "2027-02-22T16:00:00"
    late = utc(H.D500_START) + timedelta(hours=7)
    res = r.context(late)
    assert res["group_race"][str(H.DG_500)] == H.D500                  # reports the race it is still running
    assert (r.state().get("group_race") or {}).get(str(H.DG_500)) == H.D500
    assert r.phase(late) == "postponed"                                 # W4.4.5: health note "postponed"


def test_in_memory_match_agrees_with_saved_state_after_an_unmatch(small):
    pre = datetime(2027, 2, 20, 12, 0, tzinfo=ET)
    rows = H.daytona_race_list()
    r, f = daytona({H.DG_500: H.D500_START}, rows=rows)
    drive(r, utc(pre))
    rows[2]["race_date"] = "2027-02-22T16:00:00"
    res = r.context(utc(pre) + timedelta(hours=1))
    assert res["group_race"] == (r.state().get("group_race") or {})
    assert r.group_race == res["group_race"]


# ── locked races keep their outputs; banks are per group ─────────────────────
def slate_status(r, dg):
    return next(m for m in json.loads((r.P.root / "slates.json").read_text()) if m["id"] == dg)["nas"]["race_status"]


def _final(feed_get, race_ids):
    """Wrap a DaytonaFeed: the given races have run (finishing positions, laps)."""
    def get_json(url):
        doc = feed_get(url)
        if "weekend-feed" in url and int(url.rstrip("/").split("/")[-2]) in race_ids:
            doc = copy.deepcopy(doc)
            res = doc["weekend_race"][0]["results"]
            for k, x in enumerate(res):
                x.update(finishing_position=k + 1, laps_completed=60, finishing_status="Running")
        return doc
    return get_json


def test_banks_hold_only_their_own_groups_drivers(small):
    now = utc(datetime(2027, 2, 17, 12, 0, tzinfo=ET))
    r, f = daytona({H.DG_DUEL1: H.DUEL1_START, H.DG_DUEL2: H.DUEL2_START, H.DG_500: H.D500_START})
    drive(r, now)
    for dg in (H.DG_DUEL1, H.DG_DUEL2, H.DG_500):
        doc = json.loads((r.P.root / "banks" / f"{dg}.json").read_text())
        ids = {int(x) for x in doc["players"]}
        own = {int(x["draftable_id"]) for x in r.rows[dg]}
        assert ids and ids == own, dg
    assert not ({int(x["draftable_id"]) for x in r.rows[H.DG_DUEL1]} &
                {int(x["draftable_id"]) for x in r.rows[H.DG_DUEL2]})


def test_locked_duels_keep_outputs_across_a_restart(small):
    """The Duels lock and run while the 500 is open; the scheduler process restarts
    (a new runner on the same data dir). The Duel slates must not be re-modelled."""
    wed = utc(datetime(2027, 2, 17, 22, 0, tzinfo=ET))
    groups = {H.DG_DUEL1: H.DUEL1_START, H.DG_DUEL2: H.DUEL2_START, H.DG_500: H.D500_START}
    r, f = daytona(groups)
    f.lineups |= {H.DUEL1, H.DUEL2}
    drive(r, wed)
    before = {dg: [(x["name"], x["proj"], x["own"]) for x in r.rows[dg]] for dg in groups}
    bank_before = {dg: json.loads((r.P.root / "banks" / f"{dg}.json").read_text()) for dg in groups}
    # Thu 22:30 ET: both Duels started < 4 h ago (base KEEP_AFTER_LAST_START keeps their groups); Duel 1 has run
    fri = utc(datetime(2027, 2, 18, 22, 30, tzinfo=ET))
    get_json = _final(f.get_json, {H.DUEL1})
    r2 = R.NASRunner(get_json=get_json, get_text=f.get_text)       # restart: no in-memory race cache
    drive(r2, fri)
    assert r2.phase(fri) == "pre_qualifying" and r2.ctxs[str(H.DUEL1)]["final"]
    for dg in (H.DG_DUEL1, H.DG_DUEL2):
        assert [(x["name"], x["proj"], x["own"]) for x in r2.rows[dg]] == before[dg], dg
        assert slate_status(r2, dg) == ("final" if dg == H.DG_DUEL1 else "locked")
        b = json.loads((r2.P.root / "banks" / f"{dg}.json").read_text())
        assert {k: v for k, v in b.items() if k != "generated_at"} == \
               {k: v for k, v in bank_before[dg].items() if k != "generated_at"}
    assert r2.group_race[str(H.DG_500)] == H.D500 and all(x["modelled"] for x in r2.rows[H.DG_500])


# ── C1 acceptance (a) on the real 2025 week, all three DK groups at once ────
def _real_ok():
    need = [FEEDS / "race_list" / "2025.json"] + [FEEDS / "weekend" / f"2025_{i}.json" for i in (5544, 5545, 5546)]
    return all(p.exists() for p in need) and (ROOT / "data" / "nas" / "history" / "races.csv.gz").exists()


@pytest.mark.skipif(not _real_ok(), reason="2025 NASCAR feed cache / history are local-only")
def test_real_2025_three_groups_each_get_their_own_race(small):
    from pipeline.sports.nas import data as D
    now = utc(datetime(2025, 2, 12, 22, 0, tzinfo=ET))
    hist, races = D.load_history(ROOT / "data" / "nas" / "history")
    D.save_history(hist, races)
    L = race_list(2025)
    wk = {i: json.loads((FEEDS / "weekend" / f"2025_{i}.json").read_text()) for i in (5544, 5545, 5546)}
    pre = {}
    for rid, w in wk.items():                      # every race rewound to before it ran (Wed 22:00)
        w = copy.deepcopy(w)
        for x in w["weekend_race"][0]["results"]:
            x.update(finishing_position=0, laps_completed=0, laps_led=0, finishing_status="",
                     **({"starting_position": 0} if rid == 5546 else {}))
        w["weekend_runs"] = [run for run in w.get("weekend_runs") or []
                             if datetime.fromisoformat(run["run_date"]).replace(tzinfo=ET) <= now]
        pre[rid] = w
    groups = {990544: (datetime(2025, 2, 13, 19, 0, tzinfo=ET), 5544, "Duel 1 at DAYTONA"),
              990545: (datetime(2025, 2, 13, 20, 45, tzinfo=ET), 5545, "Duel 2 at DAYTONA"),
              990546: (datetime(2025, 2, 16, 14, 30, tzinfo=ET), 5546, "DAYTONA 500")}

    def csv(dg):
        _, rid, info = groups[dg]
        lines = ["Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame"]
        for k, x in enumerate(wk[rid]["weekend_race"][0]["results"]):
            pid = 97000000 + dg % 1000 * 1000 + k
            lines.append(f"D,{x['driver_fullname']} ({pid}),{x['driver_fullname']},{pid},D,{5000 + 150 * (k % 40)},"
                         f"{info},Nasca,30.00")
        return "\n".join(lines) + "\n"

    def get_json(url):
        if "lobby" in url:
            return {"DraftGroups": [{"DraftGroupId": dg, "ContestTypeId": 173, "GameTypeId": 173,
                                     "DraftGroupTag": "Featured" if dg == 990546 else "", "GameCount": 1,
                                     "StartDate": utc(st).isoformat().replace("+00:00", "Z")}
                                    for dg, (st, _, _) in groups.items()]}
        if "race_list_basic" in url:
            return L
        if "weekend-feed" in url:
            return pre[int(url.rstrip("/").split("/")[-2])]
        if "open-meteo" in url:
            return {"hourly": {"time": [], "precipitation": []}}
        raise ValueError(url)

    r = R.NASRunner(get_json=get_json, get_text=lambda u: csv(int(u.split("draftGroupId=")[1].split("&")[0])))
    drive(r, now)
    assert r.group_race == {"990544": 5544, "990545": 5545, "990546": 5546}
    for dg, (_, rid, _) in groups.items():
        rows = r.rows[dg]
        laps = {5544: 60, 5545: 60, 5546: 200}[rid]
        assert all(x["modelled"] for x in rows), dg
        assert sum(x["e_led"] for x in rows) == pytest.approx(laps, abs=0.5), dg
        assert sum(x["p_win"] for x in rows) == pytest.approx(1, abs=0.01), dg
        ids, scen = r.bank_for(dg)
        assert set(ids) == {int(x["draftable_id"]) for x in rows}
    assert len(r.rows[990544]) == 23 and len(r.rows[990545]) == 22 and len(r.rows[990546]) == 45


# ── C2: more bypass attempts on verify --corrections ─────────────────────────
def _verify(tmp_path, raw_text):
    reg = tmp_path / "registry.json"
    shutil.copy(REGISTRY_PATH, reg)
    before = reg.read_bytes()
    h = rulecheck.hash_of(json.loads(before)["sports"]["NAS"])
    c = tmp_path / "corr.json"
    c.write_text(raw_text, encoding="utf-8")
    out = io.StringIO()
    code = verify.main(["NAS", "--hash", h, "--corrections", str(c), "--registry", str(reg)], out=out)
    return code, out.getvalue(), before, reg.read_bytes()


@pytest.mark.parametrize("corr", [
    {"kinds.classic.cap/../../scoring.verified": True},
    {"scoring.tables.driver.finish_points[-1]": 1},
    {"kinds.classic.verified": True},
    {"game_types.173.verified_hash": "x"},
    {"scoring.verіfied": True},           # Cyrillic i
    {"scoring．verified": True},           # fullwidth dot
    {"scoring.verified​": True},          # zero-width space
    {"kinds.classic.cap.extra": 1},
    [["scoring.verified", True]],
    "scoring.verified",
])
def test_c2_more_bypasses_are_refused(tmp_path, corr):
    code, out, before, after = _verify(tmp_path, json.dumps(corr, ensure_ascii=False))
    assert code == 1 and out.startswith("REFUSED:") and "Traceback" not in out
    assert after == before


@pytest.mark.parametrize("lit", ["NaN", "Infinity", "-Infinity"])
def test_c2_non_finite_values_are_refused_and_nothing_written(tmp_path, lit):
    code, out, before, after = _verify(tmp_path, '{"scoring.tables.driver.per_stat.laps_led": %s}' % lit)
    assert code == 1 and out.startswith("REFUSED:") and after == before


# ── follow-up 6: time parsing in the history path ────────────────────────────
def test_points_races_respects_naive_et_and_offsets():
    from pipeline.sports.nas import data as D
    rows = [{"race_id": 1, "race_type_id": 1, "race_date": "2027-03-07T15:30:00"},        # 20:30 UTC
            {"race_id": 2, "race_type_id": 1, "race_date": "2027-03-07T15:30:00Z"},
            {"race_id": 3, "race_type_id": 1, "race_date": "2027-03-07T15:30:00-08:00"},  # 23:30 UTC
            {"race_id": 4, "race_type_id": 2, "race_date": "2027-03-01T15:30:00"}]        # exhibition: never
    at = datetime(2027, 3, 7, 21, 0, tzinfo=UTC)
    assert {r["race_id"] for r in D.points_races(rows, before=at)} == {1, 2}
    assert {r["race_id"] for r in D.points_races(rows, before=at + timedelta(hours=3))} == {1, 2, 3}


# ── retest 3: N1 on the real 2024 Daytona 500 (rain: run Monday 16:00 instead of Sunday 14:30) ──
def _real24_ok():
    return have_lists(2024) and (FEEDS / "weekend" / "2024_5385.json").exists() and \
        (ROOT / "data" / "nas" / "history" / "races.csv.gz").exists()


@pytest.mark.skipif(not _real24_ok(), reason="2024 NASCAR feed cache / history are local-only")
def test_real_2024_daytona_500_postponed_lifecycle(small):
    from pipeline.sports.nas import data as D
    hist, races = D.load_history(ROOT / "data" / "nas" / "history")
    D.save_history(hist[hist["date"].astype(str) < "2024-02-18"], races)
    L = race_list(2024)
    final = json.loads((FEEDS / "weekend" / "2024_5385.json").read_text())
    pending = copy.deepcopy(final)                # the lineup is set; the race has not run
    for x in pending["weekend_race"][0]["results"]:
        x.update(finishing_position=0, laps_completed=0, laps_led=0, finishing_status="")
    state = {"feed": pending}
    dg, lock = 990385, datetime(2024, 2, 18, 14, 30, tzinfo=ET)      # DK locks at the scheduled time
    lines = ["Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame"]
    for k, x in enumerate(final["weekend_race"][0]["results"]):
        lines.append(f"D,{x['driver_fullname']} ({98000000 + k}),{x['driver_fullname']},{98000000 + k},D,"
                     f"{5000 + 150 * (k % 40)},DAYTONA 500,Nasca,30.00")

    def get_json(url):
        if "lobby" in url:
            return {"DraftGroups": [{"DraftGroupId": dg, "ContestTypeId": 173, "GameTypeId": 173, "GameCount": 1,
                                     "DraftGroupTag": "Featured",
                                     "StartDate": utc(lock).isoformat().replace("+00:00", "Z")}]}
        if "race_list_basic" in url:
            return L
        if "weekend-feed" in url:
            return state["feed"]
        if "open-meteo" in url:
            return {"hourly": {"time": [], "precipitation": []}}
        raise ValueError(url)

    r = R.NASRunner(get_json=get_json, get_text=lambda u: "\n".join(lines) + "\n")
    sun = utc(datetime(2024, 2, 18, 10, 0, tzinfo=ET))
    drive(r, sun)
    assert r.group_race[str(dg)] == 5385 and r.phase(sun) == "grid_set"
    assert all(x["modelled"] for x in r.rows[dg] if x.get("note") != "Not starting")
    before = [(x["name"], x["proj"]) for x in r.rows[dg]]
    night = utc(datetime(2024, 2, 18, 21, 0, tzinfo=ET))           # locked 6.5 h, not run
    r.context(night)
    assert r.group_race[str(dg)] == 5385 and r.phase(night) == "postponed"
    assert r.project(night).get("skipped") == "locked"
    assert [(x["name"], x["proj"]) for x in r.rows[dg]] == before
    # a restarted process on Monday morning keeps the race too (state, not memory)
    mon = utc(datetime(2024, 2, 19, 9, 0, tzinfo=ET))
    r2 = R.NASRunner(get_json=get_json, get_text=lambda u: "\n".join(lines) + "\n")
    r2.context(mon)
    assert r2.group_race[str(dg)] == 5385 and r2.phase(mon) == "postponed"
    state["feed"] = final                          # Monday 16:00 ET: run and official
    eve = utc(datetime(2024, 2, 19, 21, 0, tzinfo=ET))
    r2.context(eve)
    assert r2.phase(eve) == "final"


def test_n4_unmatch_reaches_the_outputs_in_the_same_process(small):
    """Beyond memory == state: the next project() in the same process fails the group closed."""
    pre = utc(datetime(2027, 2, 20, 12, 0, tzinfo=ET))
    rows = H.daytona_race_list()
    r, f = daytona({H.DG_500: H.D500_START}, rows=rows)
    drive(r, pre)
    assert all(x["modelled"] for x in r.rows[H.DG_500])
    rows[2]["race_date"] = rows[2]["date_scheduled"] = "2027-02-23T16:00:00"   # moved 2 days, both times
    later = pre + timedelta(hours=1)
    assert r.context(later)["group_race"] == {str(H.DG_500): None}
    r.project(later)
    assert r.group_race == {str(H.DG_500): None} and r.ctx == {}
    assert all(not x["modelled"] and x["note"] == R.NOT_MATCHED for x in r.rows[H.DG_500])
    assert r.bank_for(H.DG_500) is None


# ── retest 3: W4.4.2 P(qualify) ────────────────────────────────────────────────
def _w442_field(n_charter_runs, n_open):
    import pandas as pd
    hist = pd.DataFrame([{"race_id": k, "date": f"2026-0{1 + k // 10}-{1 + k % 10:02d}", "car": str(c),
                          "driver_id": 100 + c} for k in range(26) for c in range(n_charter_runs)])
    entry = [{"driver_id": 100 + c, "car": str(c)} for c in range(n_charter_runs)] + \
            [{"driver_id": 500 + k, "car": str(80 + k)} for k in range(n_open)]
    field = [{"driver_id": e["driver_id"], "car": e["car"], "u": 1.0 - 0.02 * i, "q_u": 1.0 - 0.02 * i,
              "q_open": 1.0 - 0.02 * i, "team": f"t{i // 3}", "p_solo": 0.03, "p_mech": 0.01}
             for i, e in enumerate(entry)]
    return hist, entry, field


def test_w442_invariants_every_scenario():
    import numpy as np
    from pipeline.sports.nas import sim as NS
    hist, entry, field = _w442_field(36, 9)
    fs = R.field_status({"entry": entry, "grid": {}}, field, hist, "2027-02-21")
    assert fs["open_spots"] == 4
    res = NS.simulate(field, 4000, np.random.default_rng(1), 200, "superspeedway", open_spots=fs["open_spots"])
    q = res["qualified"]
    assert (q.sum(axis=1) == 40).all() and q[:, :36].all()
    out = ~q
    assert (res["points"][out] == 0).all() and (res["led"][out] == 0).all() and (res["fast"][out] == 0).all()
    assert (res["start"][out] == 0).all() and (res["finish"][out] == 0).all()
    assert (res["led"].sum(axis=1) == res["laps_run"]).all() and (res["fast"].sum(axis=1) <= res["green"]).all()
    st = np.sort(np.where(q, res["start"], 0), axis=1)[:, -40:]
    assert (st == np.arange(1, 41)[None, :]).all()                  # starts are 1..40 in every scenario
    ps = q[:, 36:].mean(axis=0)
    assert ps.sum() == pytest.approx(4) and (np.diff(ps) <= 0.03).all()   # stronger open entries start more often


def test_w442_heuristic_overcount_never_starts_more_than_the_field():
    import numpy as np
    from pipeline.sports.nas import sim as NS
    hist, entry, field = _w442_field(42, 1)            # 42 'full-time' cars by history, 1 open: 43 entrants
    fs = R.field_status({"entry": entry, "grid": {}}, field, hist, "2027-02-21")
    res = NS.simulate(field, 500, np.random.default_rng(1), 200, "superspeedway", open_spots=fs["open_spots"])
    assert (res["qualified"].sum(axis=1) <= fs["field_size"]).all()
