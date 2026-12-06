"""Wave 2 framework (W2.12 A6-A8, AC10-12): the NHL/CFB conformance fixture
(Python half; the JS half is web/tests/wave2.test.mjs), registry validation of the
new keys, attribute-scope factors, the multi-sport scheduler and isolation."""
import copy
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from pipeline import config, live, scheduler as S, sports
from pipeline.sports import corr, slots

FIXD = Path(__file__).parent / "fixtures"
FIX = json.loads((FIXD / "nhl" / "conformance_w2.json").read_text())
REG = json.loads((Path(__file__).parent.parent / "web" / "src" / "sports" / "registry.json").read_text())


def test_fixture_sizes():
    el = FIX["eligibility"]
    assert sum(1 for c in el if c["sport"] == "NHL") >= 12 and sum(1 for c in el if c["sport"] == "CFB") >= 8
    assert len(FIX["legality"]) >= 12 and len(FIX["malformed_mutations"]) >= 6


@pytest.mark.parametrize("case", FIX["eligibility"], ids=lambda c: f"{c['sport']}-{c['kind']}-{c['roster_position']}-{c['position']}")
def test_eligibility(case):
    el = slots.eligibility(case["roster_position"], case["position"], slots.spec(case["sport"], case["kind"]))
    assert (el["slots"] if el else None) == case["slots"]


@pytest.mark.parametrize("case", FIX["legality"], ids=lambda c: f"{c['sport']}-{c['label']}")
def test_legality(case):
    sp = slots.spec(case["sport"], case["kind"])
    players = [{**p, "code": slots.pos_code(p["pos"], sp)} for p in case["players"]]
    assert slots.lineup_legal(players, sp) is case["legal"]


@pytest.mark.parametrize("case", FIX["implied_corr"], ids=lambda c: c["label"])
def test_implied_matrices(case):
    got = corr.implied_corr(case["players"], case["sport"])
    assert np.allclose(got, np.array(case["matrix"]), atol=case["tol"], rtol=0)


def test_registry_accepts_new_keys():
    assert sports.validate(REG) == []


def _mutate(case):
    reg = copy.deepcopy(REG)
    node = reg["sports"][case["sport"]]
    for k in case["path"][:-1]:
        node = node.setdefault(k, {}) if isinstance(node, dict) else node[k]
    node[case["path"][-1]] = case["value"]
    return reg


@pytest.mark.parametrize("case", FIX["malformed_mutations"], ids=lambda c: c["label"])
def test_malformed_variants_rejected(case):
    assert sports.validate(_mutate(case)), case["label"]


# ── attribute-scope factors ──────────────────────────────────────────────────
def _nhl_players():
    out = []
    for team, opp, game in (("BOS", "TOR", "g1"), ("TOR", "BOS", "g1"), ("EDM", "SEA", "g2")):
        for i, (pos, line, pp) in enumerate((("C", "F1", "1"), ("W", "F1", "1"), ("W", "F2", "2"), ("D", "D1", "1"),
                                             ("C", "F2", "2"), ("G", "", ""))):
            out.append({"position": pos, "team": team, "opp": opp, "game": game, "line": line, "pp_unit": pp})
    return out


def test_attribute_factor_empirical_rho():
    ps = _nhl_players()
    _, L, idio = corr.instances(ps, "NHL")
    implied = corr.implied_corr(ps, "NHL")
    rng = np.random.default_rng(11)
    n = 60_000
    z = rng.standard_normal((n, L.shape[1])) @ L.T + rng.standard_normal((n, len(ps))) * idio
    emp = np.corrcoef(z.T)
    pairs = {"linemates": (0, 1), "pp mates": (1, 3), "different line": (0, 2), "G vs opposing skater": (5, 6),
             "cross-game": (0, 12)}
    for label, (a, b) in pairs.items():
        assert abs(emp[a, b] - implied[a, b]) <= 0.04, label
    assert implied[0, 1] > implied[0, 2] > 0 and implied[5, 6] < 0 and abs(implied[0, 12]) < 1e-12
    assert np.allclose(z.std(axis=0), 1.0, atol=0.03)            # unit marginals (means of DK points: engine)


def test_fold_into_preserves_sum_of_squares():
    ld = REG["sports"]["NHL"]["corr"]["loadings"]["C"]
    with_line = {"position": "C", "team": "BOS", "opp": "TOR", "game": "g", "line": "F1", "pp_unit": "1"}
    no_line = {"position": "C", "team": "BOS", "opp": "TOR", "game": "g", "line": "", "pp_unit": "1"}
    _, L, _ = corr.instances([with_line, no_line], "NHL")
    ss = (L ** 2).sum(axis=1)
    assert ss[0] == pytest.approx(ss[1], abs=1e-12)
    assert ss[0] == pytest.approx(sum(v * v for v in ld.values()), abs=1e-12)


# ── scheduler, multi-sport ─────────────────────────────────────────────────────
from tests.test_scheduler import Clock, StubRunner  # noqa: E402

SAT = datetime(2026, 11, 28, 15, 0, tzinfo=timezone.utc)
SUN = datetime(2026, 11, 29, 15, 0, tzinfo=timezone.utc)


def _multi(tmp_path, codes, locks):
    clock = Clock()
    runners = {c: StubRunner(clock, {"lobby": 3, "salaries": 4, "context": 5, "project": 6, "opt": 9, "history": 12},
                             {"groups": 2, "next_lock": locks[c], "in_progress": False, "empty_polls": 0, "slates": 2},
                             opt=[1, 2]) for c in codes}
    return clock, runners, S.Scheduler(codes, data_dir=tmp_path, clock=clock, runners=runners)


@pytest.mark.parametrize("day,codes", [(SAT, ["CFB", "NHL"]), (SUN, ["NFL", "NHL"])])
def test_nba_interval_with_three_sports(tmp_path, day, codes):
    clock, runners, sch = _multi(tmp_path, codes, {c: day + timedelta(hours=3 + k) for k, c in enumerate(codes)})
    interval, nba = 60.0, [41, 22, 50, 35, 58, 30, 44, 20, 47, 39]
    starts, now = [], day
    for d in nba * 6:
        t0 = clock.t
        starts.append(t0)
        clock.t += d
        sch.run_due(now, interval - (clock.t - t0) - 5.0)
        clock.t = max(clock.t, t0 + interval)
        now += timedelta(seconds=interval)
    assert max(b - a for a, b in zip(starts, starts[1:])) <= interval + 5.0
    assert all(r.calls for r in runners.values())


def test_one_opt_job_per_loop_and_history_never_near_a_lock(tmp_path):
    lock = SAT + timedelta(hours=2)
    clock, runners, sch = _multi(tmp_path, ["NHL", "CFB"], {"NHL": lock, "CFB": SAT + timedelta(hours=30)})
    for r in runners.values():                         # chunked NHL/CFB history with a backfill pending
        r.chunked_history = True
        r.backfill_pending = lambda: True
    for k in range(60):
        before = {c: len(r.calls) for c, r in runners.items()}
        sch.run_due(SAT + timedelta(minutes=k), 10_000.0)
        opts = sum(1 for c, r in runners.items() for name, _ in r.calls[before[c]:] if name == "opt")
        assert opts <= 1
    assert not any(name == "history" for r in runners.values() for name, _ in r.calls)   # within 3 h of NHL's lock


def test_overdue_job_not_within_10_min_of_another_sports_lock(tmp_path):
    clock, runners, sch = _multi(tmp_path, ["NHL", "CFB"], {"NHL": SAT + timedelta(minutes=8),
                                                            "CFB": SAT + timedelta(hours=10)})
    old = (SAT - timedelta(hours=3)).isoformat()
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "scheduler.json").write_text(json.dumps(
        {"jobs": {f"CFB:{j}": {"ewma": 20.0, "last": old} for j in ("lobby", "salaries", "context", "project")}}))
    sch.run_due(SAT, 1.0)
    assert runners["CFB"].calls == []


def _window(monday_utc, code):
    """Each sport's weekly window opening one week before the simulated week."""
    cad = REG["sports"][code]["cadence"]["audit"]
    local = monday_utc.astimezone(S.ET).replace(hour=int(cad.get("hour_et", 10)), minute=0)
    return (local + timedelta(days=int(cad["weekday"]) - 7)).astimezone(timezone.utc)


def test_three_weekly_audits_each_once(tmp_path):
    clock = Clock()
    runners = {c: StubRunner(clock, {"audit": 30.0}, {"groups": 0, "next_lock": None, "in_progress": False,
                                                       "empty_polls": 3, "slates": 0}) for c in ("NFL", "NHL", "CFB")}
    sch = S.Scheduler(list(runners), data_dir=tmp_path, clock=clock, runners=runners)
    start = datetime(2026, 11, 30, 5, 0, tzinfo=timezone.utc)                 # Monday 00:00 ET
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "scheduler.json").write_text(json.dumps(
        {"jobs": {f"{c}:audit": {"last": _window(start, c).isoformat(), "ewma": 30.0} for c in runners}}))
    now = start
    for minute in range(0, 7 * 24 * 60, 10):
        sch.run_background(now)
        now += timedelta(minutes=10)
    for c, r in runners.items():
        runs = [t for name, t in r.calls if name == "audit"]
        assert len(runs) == 1, c
        cad = REG["sports"][c]["cadence"]["audit"]
        assert runs[0].astimezone(S.ET).weekday() == cad["weekday"]


def test_kill_switch_keeps_nhl_and_cfb_inert(monkeypatch):
    monkeypatch.setenv("SIGMA_SPORTS", "NBA")
    assert live.make_scheduler() is None
    monkeypatch.setenv("SIGMA_SPORTS", "NBA,NFL")
    assert live.make_scheduler().codes == ["NFL"]
    monkeypatch.setenv("SIGMA_SPORTS", "NBA,NFL,NHL,CFB")
    assert set(live.make_scheduler().codes) == {"NFL", "NHL", "CFB"}


# ── mixed NBA + NFL + NHL + CFB process (fake network) ─────────────────────────
def _hashes(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha1(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_mixed_process_writes_only_inside_each_prefix():
    for sub in ("nfl", "nhl", "cfb"):
        sys.path.insert(0, str(FIXD / sub))
    import synthetic_cfb as CF
    import synthetic_nhl as NH
    from pipeline.sports.cfb import runner as CR
    from pipeline.sports.nfl import data as ND
    from pipeline.sports.nfl import runner as FR
    from pipeline.sports.nhl import runner as HR
    from tests.fixtures.nfl import synthetic_nfl as NF
    from tests.test_nfl_runner import _get_json
    ND.save_history(NF.history())
    NH.seed_history()
    CF.seed_history()
    root = Path(config.DATA_DIR)
    (root / "meta.json").write_text(json.dumps({"slates": [{"id": 1}], "sources": {"DraftKings lobby": {"ok": True}}}))
    before = _hashes(root)
    runners = {"NFL": FR.NFLRunner(get_json=_get_json(), get_text=NF.fake_dk_text),
               "NHL": HR.NHLRunner(get_json=NH.fake_get_json, get_text=NH.fake_dk_text),
               "CFB": CR.CFBRunner(get_json=CF.fake_get_json, get_text=CF.fake_dk_text)}
    sch = S.Scheduler(list(runners), data_dir=root, runners=runners)
    res = sch.run_due(NH.NOW, 100_000.0)
    assert {"NHL:project", "CFB:project", "NFL:project"} <= set(res["ran"])
    after = _hashes(root)
    changed = {k for k in after if before.get(k) != after[k]}
    assert all(k.split("/")[0] in ("nfl", "nhl", "cfb") or k in ("sports.json", "state/dg_index.json",
                                                                  "state/scheduler.json") for k in changed), changed
    assert json.loads((root / "meta.json").read_text())["sources"] == {"DraftKings lobby": {"ok": True}}
    nfl_sources = json.loads((root / "nfl" / "meta.json").read_text()).get("sources") or {}
    assert not any("NHL" in k or "CFB" in k for k in nfl_sources)
    # csv_extra only in nhl/ CSVs
    from pipeline.run import CSV_HEADER
    for sub, extra in (("nfl", []), ("cfb", []), ("nhl", ["Line", "PP", "PStart"])):
        for f in (root / sub / "slates").glob("*.csv"):
            assert f.read_text().splitlines()[0].split(",") == CSV_HEADER + extra


# ── F3 (Wave 2 Round 1): paced history chunks with a monotonic deadline ─────────
class FakeTime:
    def __init__(self):
        self.t = 1000.0

    def clock(self):
        return self.t

    def sleep(self, s):
        self.t += s


@pytest.mark.parametrize("latency", [0.05, 1.5])
def test_f3_client_paces_and_stops_before_the_deadline(tmp_path, latency):
    from pipeline.sports.base import CachedClient
    ft = FakeTime()
    starts = []

    def gj(url):
        starts.append(ft.t)
        ft.t += latency
        return {"ok": 1}
    deadline = ft.t + 20.0 - 3.0 - 2.4            # t_left 20, margin 3, rebuild estimate 2.4
    c = CachedClient(tmp_path, get_json=gj, pace=1.0, max_calls=5, deadline=deadline, clock=ft.clock, sleep=ft.sleep)
    k = 0
    while c.budget_left():
        c.fetch("x", k, f"https://host.example/{k}")
        k += 1
    assert 1 <= c.calls <= 5
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert all(g >= 1.0 - 1e-9 for g in gaps) and starts[0] >= 1001.0 - 1e-9
    assert ft.t <= deadline + 1e-9                  # the last call returned before the deadline


def test_f3_tight_budget_makes_no_late_call(tmp_path):
    from pipeline.sports.base import CachedClient
    ft = FakeTime()
    c = CachedClient(tmp_path, get_json=lambda u: (setattr(ft, "t", ft.t + 1.5) or {"ok": 1}), pace=1.0, max_calls=5,
                     deadline=ft.t + 4.0, clock=ft.clock, sleep=ft.sleep)
    while c.budget_left():
        c.fetch("x", c.calls, f"https://host.example/{c.calls}")
    assert ft.t <= 1004.0 + 1e-9 and c.calls == 2      # a third call (ends 1005.5) would be late


def test_f3_scheduler_caps_chunks_at_five_calls_and_passes_t_left(tmp_path):
    clock = Clock()
    seen = []

    class R(StubRunner):
        chunked_history = True

        def backfill_pending(self):
            return True

        def history(self, now, max_calls=None, t_left=None):
            seen.append((max_calls, t_left))
            return {"changed": False}
    r = R(clock, {}, {"groups": 0, "next_lock": None, "in_progress": False, "empty_polls": 3, "slates": 0})
    sch = S.Scheduler(["NHL"], data_dir=tmp_path, clock=clock, runners={"NHL": r})
    sch.run_due(SAT, 50.0)
    assert seen and all(m <= 5 for m, _ in seen) and all(t is not None and t <= 50.0 for _, t in seen)


def test_f3_runner_chunk_respects_budget_and_records_rebuild(monkeypatch):
    sys.path.insert(0, str(FIXD / "nhl"))
    import synthetic_nhl as NH
    from pipeline.sports.nhl import runner as HR
    ft = FakeTime()
    calls = []

    def gj(url):
        calls.append(ft.t)
        ft.t += 1.5
        if "schedule" in url:
            return {"gameWeek": []}
        return NH.fake_get_json(url)
    r = HR.NHLRunner(get_json=gj, get_text=NH.fake_dk_text)
    monkeypatch.setattr(r, "clock", ft.clock)
    monkeypatch.setattr(r, "sleep", ft.sleep)
    t0 = ft.t
    r.history(NH.NOW, max_calls=40, t_left=20.0)
    assert len(calls) <= 5 and ft.t - t0 <= 20.0
    assert all(b - a >= 1.0 - 1e-9 for a, b in zip(calls, calls[1:]))
    assert r.state().get("rebuild_ewma_s") is not None


def test_f3_real_chunks_never_stretch_the_nba_interval(monkeypatch, tmp_path):
    sys.path.insert(0, str(FIXD / "nhl"))
    import synthetic_nhl as NH
    from pipeline.sports.nhl import runner as HR
    ft = FakeTime()

    def gj(url):
        ft.t += 1.5                                    # a slow API
        if "schedule" in url:
            return {"gameWeek": []}
        return NH.fake_get_json(url)
    r = HR.NHLRunner(get_json=gj, get_text=NH.fake_dk_text)
    monkeypatch.setattr(r, "clock", ft.clock)
    monkeypatch.setattr(r, "sleep", ft.sleep)
    sch = S.Scheduler(["NHL"], data_dir=Path(config.DATA_DIR), clock=ft.clock, runners={"NHL": r})
    interval, nba = 60.0, [41, 22, 50, 35, 58, 30, 44]
    starts, now = [], NH.NOW - timedelta(days=3)
    for d in nba * 2:
        t0 = ft.t
        starts.append(t0)
        ft.t += d
        sch.run_due(now, interval - (ft.t - t0) - 5.0)
        ft.t = max(ft.t, t0 + interval)
        now += timedelta(seconds=interval)
    assert max(b - a for a, b in zip(starts, starts[1:])) <= interval + 5.0
    assert r.state().get("backfill") is not None             # chunks did run


def test_r3_missed_window_fallback_waits_for_the_hour(tmp_path):
    sch = S.Scheduler(["NHL"], data_dir=tmp_path, clock=Clock(), runners={"NHL": StubRunner(Clock())})
    cfg = {"weekday": 0, "hour_et": 10}                                  # Monday 10:00 ET
    tue_0300 = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)          # Tuesday 03:00 ET
    st = {"jobs": {"NHL:audit": {"last": (tue_0300 - timedelta(days=8, hours=1)).isoformat()}}}
    assert not sch._audit_due(st, "NHL", tue_0300, cfg)
    assert sch._audit_due(st, "NHL", tue_0300 + timedelta(hours=7), cfg)
