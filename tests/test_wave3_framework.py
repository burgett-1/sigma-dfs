"""Wave 3 framework (W3.14 A8-A10, AC13, AC14, AC16, AC17 rules): the MMA / GOLF
conformance fixture (Python half; JS half web/tests/wave3.test.mjs), validators,
the pre-lock archive, the cache guard, collect-only (publishes nothing), the
scheduler with individual sports, the kill switch and the --should-run probe."""
import copy
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from pipeline import config, live, scheduler as S, sports
from pipeline.sports import slots

FIXD = Path(__file__).parent / "fixtures"
FIX = json.loads((FIXD / "sports" / "conformance_w3.json").read_text())
REG = json.loads((Path(__file__).parent.parent / "web" / "src" / "sports" / "registry.json").read_text())


def test_sizes():
    assert len(FIX["eligibility"]) >= 8 and len(FIX["legality"]) >= 8 and len(FIX["malformed_mutations"]) >= 8


@pytest.mark.parametrize("case", FIX["eligibility"], ids=lambda c: f"{c['sport']}-{c['kind']}-{c['roster_position']}")
def test_eligibility(case):
    el = slots.eligibility(case["roster_position"], case["position"], slots.spec(case["sport"], case["kind"]))
    assert (el["slots"] if el else None) == case["slots"]


@pytest.mark.parametrize("case", FIX["legality"], ids=lambda c: c["label"])
def test_legality(case):
    sp = slots.spec(case["sport"], case["kind"])
    if case["sport"] == "MMA":   # W4.1: W3 build-mode vectors run under legacy_overlay_a6af804 (superseded in conformance_w4.json)
        import dataclasses
        sp = dataclasses.replace(sp, max_per_game=1)
    players = [{**p, "code": slots.pos_code(p["pos"], sp)} for p in case["players"]]
    assert slots.lineup_legal(players, sp) is case["legal"]


def test_registry_valid():
    assert sports.validate(REG) == []


def _mutate(case):
    reg = copy.deepcopy(REG)
    node = reg["sports"][case["sport"]]
    for k in case["path"][:-1]:
        node = node[k] if isinstance(node, list) else node.setdefault(k, {})
    node[case["path"][-1]] = case["value"]
    return reg


@pytest.mark.parametrize("case", FIX["malformed_mutations"], ids=lambda c: c["label"])
def test_malformed_rejected(case):
    assert sports.validate(_mutate(case)), case["label"]


# ── pre-lock archive ─────────────────────────────────────────────────────────
def _nhl_runner():
    sys.path.insert(0, str(FIXD / "nhl"))
    import synthetic_nhl as H
    from pipeline.sports.nhl import runner as R
    H.seed_history()
    return H, R.NHLRunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)


def test_prelock_archive_written_and_frozen_after_lock():
    H, r = _nhl_runner()
    r.lobby(H.NOW)
    r.salaries(H.NOW)
    p = Path(config.DATA_DIR) / "nhl" / "state" / "salaries_prelock" / f"{H.CLASSIC_DG}.csv"
    assert p.exists() and p.read_text() == H.salary_csv("classic")
    before = p.read_bytes()
    r.get_text = lambda u: "Position,Name + ID,Name,ID\n"
    r.salaries(H.NOW, ttl_s=None)                               # header-only body: never replaces it
    assert p.read_bytes() == before
    # after the first lock: a changed (or stripped) body never replaces it
    r.get_text = lambda u: H.salary_csv("classic").replace("Bos C A", "Bos C Z")
    r.salaries(H.KICK[0].astimezone(timezone.utc) + timedelta(minutes=5), ttl_s=None)
    assert p.read_bytes() == before


@pytest.mark.parametrize("sport", ["MMA", "GOLF", "NFL"])
def test_prelock_archive_other_sports(sport):
    if sport == "MMA":
        sys.path.insert(0, str(FIXD / "mma"))
        import synthetic_mma as M
        from pipeline.sports.mma import runner as R
        M.seed_history()
        r, now, dg = R.MMARunner(get_json=M.fake_get_json, get_text=M.fake_dk_text), M.NOW, M.CARD_DG
    elif sport == "GOLF":
        sys.path.insert(0, str(FIXD / "golf"))
        import synthetic_golf as G
        from pipeline.sports.golf import runner as R
        r, now, dg = R.GolfRunner(get_json=G.fake_get_json, get_text=G.fake_dk_text), G.NOW, G.CLASSIC_DG
    else:
        from pipeline.sports.nfl import runner as R
        from tests.fixtures.nfl import synthetic_nfl as N
        from tests.test_nfl_runner import _get_json
        r, now, dg = R.NFLRunner(get_json=_get_json(), get_text=N.fake_dk_text), N.NOW, 900001
    r.lobby(now)
    r.salaries(now)
    assert (Path(config.DATA_DIR) / sport.lower() / "state" / "salaries_prelock" / f"{dg}.csv").exists()


# ── cache guard ──────────────────────────────────────────────────────────────
def test_cache_guard(tmp_path, monkeypatch):
    from pipeline.sports import paths as PP
    data = tmp_path / "pub"
    (data / ".git").mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_DIR", data)
    with pytest.raises(PP.CacheLocationError):
        PP.cache_dir(data / "cache")
    with pytest.raises(PP.CacheLocationError):
        PP.cache_dir(data / ".devcache" / "cache")             # a published worktree: even .devcache refused
    assert PP.cache_dir(tmp_path / "elsewhere") == tmp_path / "elsewhere"
    dev = tmp_path / "repo" / "data"
    dev.mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_DIR", dev)              # dev checkout: data/ is not a worktree
    assert PP.cache_dir(dev / ".devcache" / "cache") == dev / ".devcache" / "cache"


def test_cached_client_writes_manifest_and_never_refetches(tmp_path):
    from pipeline.sports.base import CachedClient
    calls = []
    man = tmp_path / "manifest.jsonl"
    c = CachedClient(tmp_path / "cache", get_json=lambda u: calls.append(u) or {"a": 1}, manifest=man)
    c.fetch("k", 1, "https://example.test/1")
    c.fetch("k", 1, "https://example.test/1")
    assert len(calls) == 1
    line = json.loads(man.read_text().splitlines()[0])
    body = (tmp_path / "cache" / "k" / "1.json").read_bytes()
    assert line["sha256"] == hashlib.sha256(body).hexdigest() and line["url"].endswith("/1")


# ── collect-only (CFB): publishes nothing ──────────────────────────────────────
def _hashes(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha1(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_collect_only_publishes_nothing(monkeypatch):
    sys.path.insert(0, str(FIXD / "cfb"))
    import synthetic_cfb as C
    from pipeline.sports.paths import paths
    root = Path(config.DATA_DIR)
    before = _hashes(root)
    sch = S.Scheduler([], data_dir=root, runners={}, collect=["CFB"])
    from pipeline.sports import base
    monkeypatch.setattr(base, "_Patch", base._Patch)
    res = base.collect_prelock("CFB", C.NOW - timedelta(hours=1), root, get_json=C.fake_get_json, get_text=C.fake_dk_text)
    assert res["archived"] >= 1
    after = _hashes(root)
    assert {k for k in after if before.get(k) != after[k]} == set()          # nothing under data/
    local = paths("CFB").cache
    assert list((local / "salaries_prelock").glob("*.csv")) and (local / "collect.json").exists()
    doc = sch.sports_doc(C.NOW)
    assert all(s["code"] != "CFB" for s in doc["sports"])
    assert sports.get("CFB")["enabled"] is False and sports.get("CFB")["collect_only"] is True


def test_collect_codes_and_kill_switch(monkeypatch):
    assert S.collect_codes("") == ["CFB"]
    assert S.collect_codes("NBA") == [] and S.collect_codes("NBA,NFL,NHL") == []
    monkeypatch.setenv("SIGMA_SPORTS", "NBA")
    assert live.make_scheduler() is None
    monkeypatch.setenv("SIGMA_SPORTS", "NBA,NFL,NHL")
    assert set(live.make_scheduler().codes) == {"NFL", "NHL"}


# ── scheduler with individual sports ────────────────────────────────────────────
from tests.test_scheduler import Clock, StubRunner  # noqa: E402


def test_nba_gap_with_golf_live_and_mma(tmp_path):
    clock = Clock()
    day = datetime(2027, 1, 14, 15, 0, tzinfo=timezone.utc)
    durs = {"lobby": 3, "salaries": 4, "context": 5, "project": 6, "opt": 9, "history": 12, "live": 7}
    runners = {c: StubRunner(clock, durs, {"groups": 2, "next_lock": day + timedelta(hours=k + 2), "in_progress": c == "GOLF",
                                           "empty_polls": 0, "slates": 2}, opt=[1]) for k, c in enumerate(("NHL", "GOLF", "MMA"))}
    runners["GOLF"].in_play_window = lambda now: True
    sch = S.Scheduler(list(runners), data_dir=tmp_path, clock=clock, runners=runners, collect=[])
    starts, now = [], day
    for d in [41, 22, 50, 35, 58, 30, 44, 20] * 4:
        t0 = clock.t
        starts.append(t0)
        clock.t += d
        sch.run_due(now, 60 - (clock.t - t0) - 5.0)
        clock.t = max(clock.t, t0 + 60)
        now += timedelta(seconds=60)
    assert max(b - a for a, b in zip(starts, starts[1:])) <= 65.0
    lives = [t for name, t in runners["GOLF"].calls if name == "live"]
    assert lives and all((b - a).total_seconds() >= 600 for a, b in zip(lives, lives[1:]))


def test_individual_audits_on_their_weekdays(tmp_path):
    clock = Clock()
    runners = {c: StubRunner(clock, {"audit": 30.0}, {"groups": 0, "next_lock": None, "in_progress": False,
                                                       "empty_polls": 3, "slates": 0}) for c in ("MMA", "GOLF")}
    sch = S.Scheduler(list(runners), data_dir=tmp_path, clock=clock, runners=runners, collect=[])
    start = datetime(2026, 12, 14, 5, 0, tzinfo=timezone.utc)          # Monday 00:00 ET
    (tmp_path / "state").mkdir()
    st = {}
    for c in runners:
        cad = REG["sports"][c]["cadence"]["audit"]
        local = start.astimezone(S.ET).replace(hour=cad["hour_et"])
        st[f"{c}:audit"] = {"last": (local + timedelta(days=cad["weekday"] - 7)).astimezone(timezone.utc).isoformat()}
    (tmp_path / "state" / "scheduler.json").write_text(json.dumps({"jobs": st}))
    now = start
    for _ in range(0, 7 * 24 * 6):
        sch.run_background(now)
        now += timedelta(minutes=10)
    for c, r in runners.items():
        runs = [t for name, t in r.calls if name == "audit"]
        assert len(runs) == 1 and runs[0].astimezone(S.ET).weekday() == REG["sports"][c]["cadence"]["audit"]["weekday"]


def test_should_run_probe():
    root = Path(config.DATA_DIR)
    now = datetime(2026, 12, 12, 21, 0, tzinfo=timezone.utc)
    assert live.should_run(now, root) is False
    (root / "meta.json").write_text(json.dumps({"next_lock_utc": (now + timedelta(minutes=60)).isoformat()}))
    assert live.should_run(now, root) is True
    (root / "meta.json").write_text(json.dumps({"next_lock_utc": (now + timedelta(minutes=200)).isoformat()}))
    assert live.should_run(now, root) is False
    assert live.main(["--should-run"]) in (0, 1)


# ── contest structure blocks (aggregate only) and privacy ───────────────────────
def test_individual_structure_blocks():
    import pandas as pd
    from pipeline import contest_history as CH
    hist = pd.DataFrame([{"date": "2026-12-12", "name": "Fighter Aa", "opp_name": "Fighter Ab"},
                         {"date": "2026-12-12", "name": "Fighter Ab", "opp_name": "Fighter Aa"}])
    ctx = CH.individual_context(hist, "MMA")
    c = {"own": {"fighter aa": 40.0, "fighter ab": 30.0, "fighter ba": 20.0}, "file_date": "2026-12-13", "kind": "classic"}
    scored = [{"points": 300.0, "players": [("F", "Fighter Aa"), ("F", "Fighter Ab")]},
              {"points": 250.0, "players": [("F", "Fighter Aa"), ("F", "Fighter Ba")]}]
    out = CH.individual_structure([(c, scored, {"size_bucket": "small"})], ctx, "MMA")
    assert out["opponent_pair_rate"] == 0.5 and out["winning_score"] == 300.0
    assert out["ownership_concentration"]["top1"] == pytest.approx(40 / 90, abs=1e-3)
    g = pd.DataFrame([{"event_id": "1", "date": "2027-01-14", "golfer_id": str(i), "name": f"Golfer {chr(65 + i)}a",
                       "made_cut": int(i < 3)} for i in range(6)])
    gctx = CH.individual_context(g, "GOLF")
    lu = [{"points": 400.0, "players": [("G", f"Golfer {chr(65 + i)}a") for i in range(6)]}]
    out = CH.individual_structure([({"own": {}, "file_date": "2027-01-18", "kind": "classic"}, lu, {"size_bucket": "small"})],
                                  gctx, "GOLF")
    assert out["lineup_made_cut_distribution"]["3"] == 1.0


@pytest.mark.parametrize("sport", ["MMA", "GOLF"])
def test_published_files_carry_no_private_identifiers(sport):
    if sport == "MMA":
        sys.path.insert(0, str(FIXD / "mma"))
        import synthetic_mma as X
        from pipeline.sports.mma import runner as R
        X.seed_history()
        r, now = R.MMARunner(get_json=X.fake_get_json, get_text=X.fake_dk_text), X.NOW
    else:
        sys.path.insert(0, str(FIXD / "golf"))
        import synthetic_golf as X
        from pipeline.sports.golf import runner as R
        X.seed_history()
        r, now = R.GolfRunner(get_json=X.fake_get_json, get_text=X.fake_dk_text), X.NOW
    for j in ("lobby", "salaries", "context", "project"):
        getattr(r, j)(now)
    root = Path(config.DATA_DIR) / sport.lower()
    blob = "".join(p.read_text(errors="ignore") for p in root.rglob("*") if p.is_file() and p.suffix in (".json", ".csv"))
    assert blob and "EntryId" not in blob and "Entry ID" not in blob and "fakeuser" not in blob


def test_f1_collect_via_run_due_leaves_no_cfb_trace(monkeypatch):
    """F1 (W3 Round 1): collect jobs run through Scheduler.run_due without a runner;
    nothing under the data root mentions CFB (owner rule), the CSV lands in the cache."""
    import re
    from pipeline import health
    monkeypatch.setattr(health, "_scoped", {})                 # W3R1-O4: health is process-global;
    monkeypatch.setattr(health, "_status", {})                 # start from clean tables
    sys.path.insert(0, str(FIXD / "cfb"))
    import synthetic_cfb as C
    from pipeline.sources import draftkings
    from pipeline.sports.paths import paths
    monkeypatch.setattr(draftkings, "get_json", C.fake_get_json)
    monkeypatch.setattr(draftkings, "get_text", C.fake_dk_text)
    root = Path(config.DATA_DIR)
    sch = S.Scheduler([], data_dir=root, runners={}, collect=["CFB"])
    t = C.NOW - timedelta(hours=2)
    for k in range(3):                                         # 3 loops; collect runs once (6 h cadence)
        sch.run_due(t + timedelta(minutes=k), 50.0)
    local = paths("CFB").cache
    assert list((local / "salaries_prelock").glob("*.csv"))
    assert json.loads((local / "collect.json").read_text())["last"]
    cfb = re.compile(r"(?<![A-Za-z0-9])cfb(?![A-Za-z0-9])", re.IGNORECASE)
    for p in root.rglob("*"):
        if p.is_file():
            txt = p.read_text(errors="ignore")
            assert not cfb.search(txt), p                      # a word, not a hex substring (…3cfb…)
        assert not cfb.search(str(p.relative_to(root))), p
    monkeypatch.setenv("SIGMA_SPORTS", "NBA")
    assert S.Scheduler(data_dir=root).collect == []


def test_r2_prelock_prune_after_45_days(tmp_path):
    import os
    import time as _t
    from pipeline.sports.base import prune_prelock
    from pipeline.sports.paths import paths
    d = paths("NHL").state / "salaries_prelock"
    d.mkdir(parents=True, exist_ok=True)
    old, new = d / "1.csv", d / "2.csv"
    old.write_text("x")
    new.write_text("y")
    now = datetime.now(timezone.utc)
    os.utime(old, (_t.time(), (now - timedelta(days=46)).timestamp()))
    assert prune_prelock("NHL", now) == ["1.csv"] and new.exists()
