"""Analyst (Phase 3, Wave 3, Retest 1): independent checks of the Critic's F1-F3 fixes.

- F1: CFB collect-only through Scheduler.run_due (default wiring and beside a real
  team-sport runner): archived to the cache, no "CFB"/"cfb" anywhere under the data
  root (contents and paths), errors stay in the cache, the kill switch turns it off.
- F2: bank opt% never silently drops draws: with highspy every MMA/GOLF draw is
  solved exactly; without it a >2% drop raises health "<SPORT> opt%", <=2% does not.
- F3: Python slots.lineup_legal: an MMA opponent pair is DK-legal (stack=False) and
  rejected as a build preference (stack=True).
Synthetic ids only; no network (fake fetchers raise on unexpected URLs).
"""
from __future__ import annotations

import json
import re
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from pipeline import config, health, sim
from pipeline.sports import slots

FIX = Path(__file__).parent / "fixtures"
for _d in ("cfb", "nhl", "mma", "golf"):
    sys.path.insert(0, str(FIX / _d))
import synthetic_cfb as C  # noqa: E402
import synthetic_mma as M  # noqa: E402
import synthetic_golf as G  # noqa: E402


# ── F1 ───────────────────────────────────────────────────────────────────────
_CFB = re.compile(r"(?i)(?<![0-9a-z])cfb(?![0-9a-z])")


@pytest.fixture(autouse=True)
def _fresh_health(monkeypatch):
    """health tables are process-global; earlier tests (e.g. a CFB sim run inside another
    sport's scope) must not leak into the meta.json written here."""
    monkeypatch.setattr(health, "_scoped", {})
    monkeypatch.setattr(health, "_status", {})


def _cfb_trace(root: Path) -> list[str]:
    hits = []
    for p in root.rglob("*"):
        rel = str(p.relative_to(root))
        if "cfb" in rel.lower():
            hits.append("path:" + rel)
        if p.is_file():
            t = p.read_bytes().decode("utf-8", "ignore")
            m = _CFB.search(t)                 # a word, not 3 letters inside a hex hash
            if m:
                k = m.start()
                hits.append("content:" + rel + ": ..." + t[max(0, k - 80):k + 40] + "...")
    return hits


class _Fetch:
    """CFB lobby/CSVs from the frozen CFB fixture; any other URL raises (no network)."""
    def __init__(self, fail_lobby_after=None):
        self.urls, self.lobby_calls, self.fail_after = [], 0, fail_lobby_after

    def get_json(self, url):
        self.urls.append(url)
        if "lobby" in url and "sport=CFB" in url:
            self.lobby_calls += 1
            if self.fail_after is not None and self.lobby_calls > self.fail_after:
                raise RuntimeError("synthetic lobby outage")
            return C.lobby()
        raise AssertionError(f"unexpected request {url}")

    def get_text(self, url):
        self.urls.append(url)
        if "draftGroupId=" in url:
            return C.fake_dk_text(url)
        raise AssertionError(f"unexpected request {url}")


def test_f1_default_wiring_includes_cfb_and_publishes_nothing(monkeypatch):
    from pipeline import scheduler as S
    from pipeline.sources import draftkings
    from pipeline.sports.paths import paths
    monkeypatch.delenv("SIGMA_SPORTS", raising=False)
    f = _Fetch(fail_lobby_after=1)
    monkeypatch.setattr(draftkings, "get_json", f.get_json)
    monkeypatch.setattr(draftkings, "get_text", f.get_text)
    root = Path(config.DATA_DIR)
    sch = S.Scheduler(data_dir=root, runners={})               # production default: collect = collect_codes()
    assert sch.collect == ["CFB"]
    t0 = C.NOW - timedelta(hours=14)
    loops = [t0, t0 + timedelta(minutes=1), t0 + timedelta(hours=6, minutes=1), t0 + timedelta(hours=6, minutes=2)]
    for t in loops:
        sch.run_due(t, 50.0)
    assert f.lobby_calls == 2                                  # 6 h cadence: once per window
    local = paths("CFB").cache
    assert str(local).startswith(str(Path(config.CACHE_DIR)))
    assert not str(local).startswith(str(root))
    got = sorted(p.name for p in (local / "salaries_prelock").glob("*.csv"))
    assert got == sorted(f"{dg}.csv" for dg in (C.CLASSIC_DG, C.SHOWDOWN_DG))
    rec = json.loads((local / "collect.json").read_text())
    assert rec["last"] and "synthetic lobby outage" in rec.get("error", "")   # error kept in the cache
    assert _cfb_trace(root) == []
    st = json.loads((root / "state" / "scheduler.json").read_text())
    assert not any("cfb" in k.lower() for k in st.get("jobs", {}))


def test_f1_beside_a_real_runner_and_kill_switch(monkeypatch):
    """Collect next to a real NHL runner: NHL publishes, CFB still leaves no trace."""
    import synthetic_nhl as N
    from pipeline import scheduler as S
    from pipeline.sources import draftkings
    from pipeline.sports.nhl.runner import NHLRunner
    from pipeline.sports.paths import paths
    monkeypatch.delenv("SIGMA_SPORTS", raising=False)
    f = _Fetch()

    def gj(url):
        if "sport=CFB" in url:
            return f.get_json(url)
        return N.fake_get_json(url)

    def gt(url):
        if any(f"draftGroupId={dg}" in url for dg in (C.CLASSIC_DG, C.SHOWDOWN_DG)):
            return f.get_text(url)
        return N.fake_dk_text(url)
    monkeypatch.setattr(draftkings, "get_json", gj)
    monkeypatch.setattr(draftkings, "get_text", gt)
    root = Path(config.DATA_DIR)
    with health.scope("NHL"):
        N.seed_history()
    nhl = NHLRunner(root, get_json=N.fake_get_json, get_text=N.fake_dk_text)
    sch = S.Scheduler(["NHL"], data_dir=root, runners={"NHL": nhl}, collect=["CFB"])
    t = N.NOW - timedelta(hours=2)
    for k in range(3):
        sch.run_due(t + timedelta(minutes=k), 120.0)
    assert list((paths("CFB").cache / "salaries_prelock").glob("*.csv"))
    assert (root / "sports.json").exists()
    assert "NHL" in (root / "sports.json").read_text()
    assert _cfb_trace(root) == []
    # kill switch: SIGMA_SPORTS=NBA -> no collect job at all
    monkeypatch.setenv("SIGMA_SPORTS", "NBA")
    assert S.collect_codes() == []
    assert S.Scheduler(data_dir=root).collect == []


# ── F2 ───────────────────────────────────────────────────────────────────────
def _bank_case(sport):
    H, mod = (M, "mma") if sport == "MMA" else (G, "golf")
    import importlib
    R = importlib.import_module(f"pipeline.sports.{mod}.runner")
    cls = R.MMARunner if sport == "MMA" else R.GolfRunner
    with health.scope(sport):
        H.seed_history()
        r = cls(get_json=H.fake_get_json, get_text=H.fake_dk_text)
        for job in ("lobby", "salaries", "context"):
            getattr(r, job)(H.NOW)
        r.project(H.NOW)
    dg = list(r.rows)[0]
    return r, dg


@pytest.mark.parametrize("sport", ["MMA", "GOLF"])
@pytest.mark.parametrize("drop_every,warn", [(10, True), (100, False)])
def test_f2_no_highspy_drop_share_warning(sport, drop_every, warn, monkeypatch):
    from pipeline.sports.base import bank_optimal_rates
    r, dg = _bank_case(sport)
    rows = [dict(x) for x in r.rows[dg]]
    real = sim.best_lineup
    n = {"k": 0}

    def flaky(score, pool, rules):
        n["k"] += 1
        return None if n["k"] % drop_every == 0 else real(score, pool, rules)
    monkeypatch.setattr(sim, "have_highs", lambda: False)
    monkeypatch.setattr(sim, "best_lineup", flaky)
    with health.scope(sport):
        health._scoped.get(sport, {}).pop(f"{sport} opt%", None)
        bank_optimal_rates(rows, "classic", r.rules(), r.bank_for(dg), 300, slots.spec(sport, "classic"))
        snap = health.snapshot(sport)
    hit = snap.get(f"{sport} opt%")
    assert (hit is not None and hit["ok"] is False) == warn, snap
    tot = sum(x["opt_pct"] for x in rows)
    assert abs(tot - 600) < 1e-6                              # normalised over solved draws


@pytest.mark.parametrize("sport", ["MMA", "GOLF"])
def test_f2_with_highspy_every_draw_exact(sport, monkeypatch):
    pytest.importorskip("highspy")
    from pipeline.sports.base import bank_optimal_rates
    r, dg = _bank_case(sport)
    rows = [dict(x) for x in r.rows[dg]]
    calls = {"exact": 0, "none": 0}
    real = sim.exact_lineup

    def counted(*a, **k):
        calls["exact"] += 1
        lu = real(*a, **k)
        calls["none"] += lu is None
        return lu
    monkeypatch.setattr(sim, "exact_lineup", counted)
    bank_optimal_rates(rows, "classic", r.rules(), r.bank_for(dg), 200, slots.spec(sport, "classic"))
    assert calls == {"exact": 200, "none": 0}
    assert abs(sum(x["opt_pct"] for x in rows) - 600) < 1e-6


# ── F3 (Python) ──────────────────────────────────────────────────────────────
def test_f3_lineup_legal_mma_pair_is_dk_legal_but_not_a_build():
    sp = slots.spec("MMA", "classic")
    code = sp.bit("F")
    P = [{"id": 900 + i, "code": code, "salary": 8000, "team": "", "opp": "", "game": g}
         for i, g in enumerate([0, 0, 1, 2, 3, 4])]          # fighters 900/901 share bout 0
    assert slots.lineup_legal(P, sp, stack=False) is True     # DK allows opponent pairs
    assert slots.lineup_legal(P, sp, stack=True) is True      # W4.1 (OA-5): pairs allowed in builds too
    P2 = [dict(p, game=i) for i, p in enumerate(P)]
    assert slots.lineup_legal(P2, sp, stack=True) is True
    over = [dict(p, salary=8400) for p in P2]                 # 50,400 > cap even under DK-only rules
    assert slots.lineup_legal(over, sp, stack=False) is False
    dup = P2[:5] + [P2[0]]
    assert slots.lineup_legal(dup, sp, stack=False) is False


# ── R4 ───────────────────────────────────────────────────────────────────────
def _manifest_lines(tmp_path, pace):
    from pipeline.sports.base import CachedClient
    man = tmp_path / "manifest.jsonl"
    c = CachedClient(tmp_path / "c", get_json=lambda u: {"ok": 1}, pace=pace, manifest=man)
    for k in range(3):
        c.fetch("x", k, f"https://example.invalid/{k}")
    return [json.loads(x) for x in man.read_text().splitlines()]


def test_r4_manifest_has_started_at(tmp_path):
    rows = _manifest_lines(tmp_path, 0.0)
    assert len(rows) == 3 and all(r.get("started_at") and r.get("fetched_at") for r in rows)


def test_r4_started_at_can_prove_pacing(tmp_path):
    """Retest 1b: microsecond stamps taken after the pacing wait prove the spacing
    (was a strict xfail for W3R1-O2)."""
    from datetime import datetime
    for pace in (0.4, 1.0):
        rows = _manifest_lines(tmp_path / str(pace), pace)
        assert all("." in r["started_at"] for r in rows)           # sub-second resolution
        t = [datetime.fromisoformat(r["started_at"]) for r in rows]
        gaps = [(b - a).total_seconds() for a, b in zip(t, t[1:])]
        assert all(g >= pace for g in gaps), gaps
        assert all(g < pace + 0.5 for g in gaps), gaps               # stamped at send, not before the wait
