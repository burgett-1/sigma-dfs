"""GOLF contest lifecycle (W3.14 AC30, fake clock): the classic locks at the first
R1 tee with no late swap; during play windows the scheduler runs the live job at
most every 10 minutes, which writes LiveFP / GameProgress and re-banks from the
conditional state; an R2 single-round group becomes its own slate; post-event the
slate is final."""
import json
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from pipeline import config
from pipeline import scheduler as S
from pipeline.sports import get

FIX = Path(__file__).parent / "fixtures" / "golf"
sys.path.insert(0, str(FIX))
import synthetic_golf as H  # noqa: E402

from pipeline.sports.golf import runner as R  # noqa: E402


@pytest.fixture
def runner(monkeypatch):
    H.seed_history()
    monkeypatch.setitem(get("GOLF")["projection"], "S", 800)
    return R.GolfRunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)


def _root():
    return Path(config.DATA_DIR) / "golf"


def test_locks_at_first_r1_tee_without_late_swap(runner):
    for j in ("lobby", "salaries", "context", "project"):
        getattr(runner, j)(H.NOW)
    assert get("GOLF")["kinds"]["classic"]["late_swap"] == "none"
    st = runner.status(H.NOW)
    assert st["next_lock"] == H.FIRST_TEE
    after = H.FIRST_TEE + timedelta(minutes=1)
    assert runner.sim(after, {"slate_id": H.CLASSIC_DG, "phase": "fast"})["sims_ran"] == []
    assert runner.status(after)["in_progress"] is True


def test_live_job_in_play_window_writes_live_fields(runner):
    lb = H.leaderboard("in")

    def gj(url):
        if "leaderboard" in url:
            return lb
        return H.fake_get_json(url)
    runner.get_json = gj
    for j in ("lobby", "salaries"):
        getattr(runner, j)(H.NOW)
    t = H.FIRST_TEE + timedelta(hours=3)
    runner.context(t)
    assert runner.in_play_window(t)
    assert not runner.in_play_window(H.FIRST_TEE - timedelta(hours=2))
    res = runner.live(t)
    assert res.get("skipped") is None
    rows = {r["name"]: r for r in runner.rows[H.CLASSIC_DG]}
    assert rows[H.name(0)]["progress"] == pytest.approx(9 / 72, abs=1e-3)
    assert rows[H.name(1)]["progress"] == pytest.approx(18 / 72, abs=1e-3)
    assert rows[H.name(1)]["live_fp"] is not None
    text = (_root() / "slates" / f"{H.CLASSIC_DG}.csv").read_text().splitlines()
    head = text[0].split(",")
    g1 = next(l.split(",") for l in text[1:] if l.startswith(H.name(1)))
    assert g1[head.index("LiveFP")] != "" and g1[head.index("GameProgress")] != ""
    assert (_root() / "banks" / f"{H.CLASSIC_DG}.json").exists()
    st = runner.ctx["state"][H.gid(1)]
    assert st["done"] == {1: 66.0}


def test_scheduler_runs_live_at_most_every_10_min_in_window(runner, tmp_path):
    lb = H.leaderboard("in")
    runner.get_json = lambda u: lb if "leaderboard" in u else H.fake_get_json(u)
    for j in ("lobby", "salaries"):
        getattr(runner, j)(H.NOW)
    runner.context(H.FIRST_TEE + timedelta(hours=1))
    calls = []
    real = runner.live
    runner.live = lambda now: calls.append(now) or real(now)
    sch = S.Scheduler(["GOLF"], data_dir=Path(config.DATA_DIR), runners={"GOLF": runner}, collect=[])
    t = H.FIRST_TEE + timedelta(hours=1)
    for k in range(30):                                  # 30 one-minute loops
        sch.run_due(t + timedelta(minutes=k), 50.0)
    assert 2 <= len(calls) <= 3
    gaps = [(b - a).total_seconds() for a, b in zip(calls, calls[1:])]
    assert all(g >= 600 for g in gaps)
    calls.clear()
    night = H.FIRST_TEE + timedelta(hours=20)            # overnight: no live job
    for k in range(20):
        sch.run_due(night + timedelta(minutes=10 * k), 50.0)
    assert calls == []


def test_round2_single_round_group_is_its_own_slate(runner):
    runner.get_json = lambda u: H.lobby(single_round=True) if "lobby" in u else H.fake_get_json(u)
    for j in ("lobby", "salaries", "context", "project"):
        getattr(runner, j)(H.NOW)
    assert set(runner.rows) == {H.CLASSIC_DG, H.ROUND2_DG}
    assert runner.slates[H.ROUND2_DG].kind == "single_round"
    lock2 = H.FIRST_TEE + timedelta(days=1)
    assert runner.slates[H.ROUND2_DG].start_utc == lock2
    b = runner.bank_for(H.ROUND2_DG)
    assert b is not None and b[1].shape[1] == 120
    assert (_root() / "banks" / f"{H.ROUND2_DG}.json").exists()


def test_post_event_is_final(runner):
    lb = H.leaderboard("in")
    lb["events"][0]["status"]["type"]["state"] = "post"
    runner.get_json = lambda u: lb if "leaderboard" in u else H.fake_get_json(u)
    for j in ("lobby", "salaries", "context", "project"):
        getattr(runner, j)(H.NOW)
    meta = json.loads((_root() / "meta.json").read_text())
    assert meta["event_status"] == "final"
