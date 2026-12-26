"""W4b-6 (Critic C4B-1, C4B-2): the MLB publish gate, the production self-backfill of the two
prior seasons, and the read-with-care labels. Fake network only: zero real requests."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from pipeline import config
from pipeline import scheduler as SCH
from pipeline.sources import draftkings as DK

FIX = Path(__file__).parent / "fixtures" / "mlb"
sys.path.insert(0, str(FIX))
import synthetic_mlb as S  # noqa: E402

from pipeline.sports.mlb import backtest as B  # noqa: E402
from pipeline.sports.mlb import data as D  # noqa: E402
from pipeline.sports.mlb import runner as R  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
T1 = datetime(2027, 7, 7, 23, 5, tzinfo=timezone.utc)
T2 = datetime(2027, 7, 8, 2, 10, tzinfo=timezone.utc)
NOTE = ("MLB model, first season: read with care. Tested walk-forward on 2025–26 (83,250 hitter games, 9,250 "
        "starts). It beats a trailing-average baseline by about 1% on hitter and pitcher DK-points error, 2.5% on "
        "strikeouts and 1% on team runs, short of its targets. Hitters project about 0.2 pts high. Its outcome "
        "ranges are well calibrated and its postponement risk beats the base rate. No market data was used in the test.")


@pytest.fixture(autouse=True)
def _fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    DK.learned_game_types.clear()
    yield


def _slate_net():
    games = [("NYY", "BOS", T1), ("LAD", "SF", T2)]
    sg = [{"pk": 1001, "away": "NYY", "home": "BOS", "start_utc": T1, "probable": {"NYY": "Nyy SP A", "BOS": "Bos SP B"}},
          {"pk": 1002, "away": "LAD", "home": "SF", "start_utc": T2, "probable": {"LAD": "Lad SP A", "SF": "Sf SP A"}}]
    lobby = S.lobby_doc([{"dg": 501, "gt": 2, "start_utc": T1, "count": 2, "tag": "Featured"}])
    day = {}
    for g in sg:
        day.setdefault(g["start_utc"].astimezone(R.ET).date().isoformat(), []).append(g)
    return S.FakeNet(lobby=lobby, csvs={501: S.salary_csv(games)},
                     schedules={d: S.schedule_doc(v) for d, v in day.items()}, forecast=S.forecast_doc(T1))


def _run(r, now=S.NOW):
    for job in ("lobby", "salaries", "context", "project"):
        getattr(r, job)(now)


def _published(root: Path) -> list[str]:
    out = [p for p in ("projections.csv", "projections.json") if (root / p).exists()]
    out += [f"slates/{p.name}" for p in (root / "slates").glob("*.csv")] if (root / "slates").exists() else []
    out += [f"banks/{p.name}" for p in (root / "banks").glob("*.json")] if (root / "banks").exists() else []
    return out


def _prior_games(n_per_season: int):
    """n Final LAD@MIL games in each of 2025 and 2026 (pks 25xxxx / 26xxxx)."""
    out = {}
    for season in (2025, 2026):
        start = datetime(season, 5, 1, 23, 10, tzinfo=timezone.utc)
        out[season] = [{"pk": season * 1000 + k, "away": "LAD", "home": "MIL", "start_utc": start + timedelta(days=k),
                        "code": "F", "state": "Final"} for k in range(n_per_season)]
    return out


def _seed_cache(r, games: dict) -> None:
    for season, gs in games.items():
        for a, b in D.month_ranges(season):
            doc = S.schedule_doc([g for g in gs if a <= g["start_utc"].strftime("%Y-%m-%d") <= b])
            p = r.P.cache / "schedule" / f"{a}_{b}_R.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(doc))


def _seed_games(r, pks: list[int], backfill_done: bool = True) -> None:
    gm = pd.DataFrame({"game_pk": pks, "season": [pk // 1000 for pk in pks], "date": ["2025-05-01"] * len(pks)})
    D.save_history(pd.DataFrame(columns=D.HISTORY_COLUMNS), gm.reindex(columns=D.GAME_COLUMNS), r.P.history)
    if backfill_done:
        # W4b-7 (A4BS-1): the gate also needs the prior backfill done (people, Savant, p_ppd table)
        st = r.state()
        st["prior_backfill"] = {"seasons": [2025, 2026], "calls": 0, "rows": {}, "failed": {}, "done": True}
        r._save(st)


def _synthetic(r):
    r.S = 1500
    r.hist = S.history()
    r.hands = D.handedness(S.people_doc())
    r.schedule_hist = pd.DataFrame()
    return r


# ── (a) the publish gate ─────────────────────────────────────────────────────
def test_empty_data_dir_publishes_nothing_and_shows_history_building(tmp_path):
    """The Critic's probe: an empty data dir and a 2-game slate. Before the fix every hitter was
    published at 0.33 pts; now nothing is published and the note shows in meta and health."""
    net = _slate_net()
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
    r.S = 1500
    _run(r)
    root = tmp_path / "data" / "mlb"
    assert _published(root) == []
    assert r.rows == {} and not r.opt_needed(501)
    meta = json.loads((root / "meta.json").read_text())
    assert meta["message"] == "Not modelled (history building: 0%)" and meta["modelled"] is False
    assert meta["note"] == meta["message"] and meta["slates"] == [] and meta["history"]["seasons"] == [2025, 2026]
    src = meta["sources"]["MLB history"]
    assert src["ok"] is False and src["detail"].startswith("Not modelled (history building: 0%)")
    assert json.loads((root / "slates.json").read_text()) == []
    assert meta["scoring"]["verified"] is False
    # the audit placeholder carries the C4B-2 note
    assert json.loads((root / "audit.json").read_text())["note"] == NOTE
    # an owner sim / opt has nothing to work on
    assert r.opt_candidates(S.NOW) == [501] and r.rows.get(501) is None


def test_no_slate_off_season_also_carries_the_note(tmp_path):
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=S.FakeNet().get_json)
    r.project(datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc))
    meta = json.loads((tmp_path / "data" / "mlb" / "meta.json").read_text())
    assert meta["message"] == "Returns in March" and meta["modelled"] is False
    assert meta["note"] == "Not modelled (history building: 0%)"


def test_gate_threshold_95_percent_and_full_history_publishes(tmp_path):
    games = _prior_games(10)                                          # 20 prior-season Final games
    pks = [g["pk"] for s in games.values() for g in s]
    net = _slate_net()
    r = _synthetic(R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text))
    _seed_cache(r, games)
    _seed_games(r, pks[:18])                                          # 90%
    cov = r.history_coverage(S.NOW)
    assert (cov["games"], cov["of"], cov["pct"], cov["ready"]) == (18, 20, 90, False)
    _run(r)
    root = tmp_path / "data" / "mlb"
    assert _published(root) == []
    assert json.loads((root / "meta.json").read_text())["message"] == "Not modelled (history building: 90%)"
    _seed_games(r, pks[:19])                                          # 95%: publishes
    assert r.history_coverage(S.NOW)["ready"] is True
    r.project(S.NOW)
    assert "projections.csv" in _published(root) and "slates/501.csv" in _published(root)
    meta = json.loads((root / "meta.json").read_text())
    assert "modelled" not in meta and meta["sources"]["MLB history"]["ok"] is True
    assert len(r.rows[501]) > 0
    # coverage drops (history lost): everything published before is removed again
    (r.P.history / "games.csv.gz").unlink()
    r.project(S.NOW)
    assert _published(root) == [] and r.rows == {}


def test_full_history_gives_the_same_outputs_as_an_open_gate(tmp_path):
    """Real coverage at 100% gives exactly the rows of a runner whose gate is forced open."""
    games = _prior_games(5)
    out = {}
    for tag in ("real", "forced"):
        net = _slate_net()
        r = _synthetic(R.MLBRunner(data_dir=tmp_path / tag, get_json=net.get_json, get_text=net.get_text))
        if tag == "real":
            _seed_cache(r, games)
            _seed_games(r, [g["pk"] for s in games.values() for g in s])
        else:
            S.history_ready(r)
        _run(r)
        out[tag] = (r.P.root / "slates" / "501.csv").read_text()
    assert out["real"] == out["forced"]


def test_2024_season_counts_as_missing_so_2026_dates_fail_closed(tmp_path):
    r = R.MLBRunner(data_dir=tmp_path / "data")
    cov = r.history_coverage(datetime(2026, 7, 8, 15, 0, tzinfo=timezone.utc))
    assert cov["seasons"] == [2024, 2025] and cov["ready"] is False and cov["pct"] == 0


# ── (b) the production self-backfill ─────────────────────────────────────────
class _BackfillNet:
    """StatsAPI month schedules / boxscores / people, the Open-Meteo archive and Savant CSV."""

    def __init__(self, n_per_season=6):
        self.box = json.loads((FIX / "boxscore_777201.json").read_text())
        self.games = _prior_games(n_per_season)
        self.calls: list[str] = []

    def get_json(self, url):
        self.calls.append(url)
        if "boxscore" in url:
            return self.box
        if "startDate=" in url:
            a = url.split("startDate=")[1][:10]
            b = url.split("endDate=")[1][:10]
            return S.schedule_doc([g for gs in self.games.values() for g in gs
                                   if a <= g["start_utc"].strftime("%Y-%m-%d") <= b])
        if "/people?" in url:
            return S.people_doc()
        if "archive-api.open-meteo.com" in url:
            a = url.split("start_date=")[1][:10]
            t0 = datetime.fromisoformat(a)
            times = [(t0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(24 * 12)]
            n = len(times)
            return {"hourly": {"time": times, "temperature_2m": [70.0] * n, "wind_speed_10m": [5.0] * n,
                               "wind_direction_10m": [90.0] * n, "precipitation": [0.0] * n}}
        raise RuntimeError(f"unexpected url {url}")

    def get_text(self, url):
        self.calls.append(url)
        assert "baseballsavant.mlb.com" in url
        if "expected_statistics" in url:
            return "﻿last_name, first_name,player_id,year,pa,est_woba\n\"A, B\",1,2025,300,0.330\n"
        return "last_name, first_name,player_id,brl_percent\n\"A, B\",1,8.0\n"


def _history_hosts(calls):
    return [u for u in calls if "statsapi" in u or "open-meteo" in u or "savant" in u]


def test_backfill_two_prior_seasons_in_chunks_of_5_resumable_never_2024(tmp_path):
    net = _BackfillNet(6)
    now = datetime(2027, 2, 20, 15, 0, tzinfo=timezone.utc)          # pre-season, coverage 0%
    chunks = []
    for i in range(40):
        # a fresh runner every few chunks: all progress is on disk (resumable)
        r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
        r.pace = 0.0
        res = r.history(now, max_calls=5, t_left=50.0)
        chunks.append(res["calls"])
        if not r.backfill_pending() and res["calls"] == 0:
            break
    # 14 month schedules + 2 park-seasons (MIL, retractable) + 8 Savant boards + 12 boxscores + 1 people batch
    assert max(chunks) <= 5 and sum(chunks) == 14 + 2 + 12 + 1 + 8
    assert len(_history_hosts(net.calls)) == sum(chunks)
    assert not any("2024" in u for u in net.calls)
    pg, gm = D.load_history(r.P.history)
    assert sorted(gm["game_pk"]) == sorted(g["pk"] for gs in net.games.values() for g in gs)
    assert pg["dk_fp"].notna().all() and gm["temp_f"].notna().all()     # archive weather joined like the B3 build
    assert (r.P.history / "schedule.csv.gz").exists()
    assert (r.P.cache / "savant" / "expected_statistics_batter_2026.json").exists()
    assert (r.P.cache / "people" / "2025-2026_000.json").exists()
    pb = r.state()["prior_backfill"]
    assert pb["done"] is True and pb["calls"] == sum(chunks) and pb["seasons"] == [2025, 2026]
    assert r.history_coverage(now)["ready"] is True and not r.history_off_season(now)
    n = len(net.calls)
    r.history(now, max_calls=5, t_left=50.0)
    assert len(net.calls) == n                                        # done: 0 calls


def test_backfill_windows_on_0301_include_2025_and_2026(tmp_path):
    net = _BackfillNet(2)
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
    r.pace = 0.0
    now = datetime(2027, 3, 1, 15, 0, tzinfo=timezone.utc)
    assert r.prior_seasons(now) == [2025, 2026]
    for _ in range(6):
        r.history(now, max_calls=5, t_left=50.0)
    starts = {u.split("startDate=")[1][:4] for u in net.calls if "startDate=" in u}
    assert starts == {"2025", "2026"}


def test_backfill_in_2026_never_fetches_2024(tmp_path):
    net = _BackfillNet(3)
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
    r.pace = 0.0
    for _ in range(20):
        r.history(datetime(2026, 7, 8, 15, 0, tzinfo=timezone.utc), max_calls=5, t_left=50.0)
    assert net.calls and not any("2024" in u for u in net.calls)
    assert r.state()["prior_backfill"]["seasons"] == [2025]


def test_backfill_hard_cap_stops_before_a_request(tmp_path):
    net = _BackfillNet(2)
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
    r.pace = 0.0
    st = r.state()
    st["prior_backfill"] = {"seasons": [2025, 2026], "calls": R.PRIOR_BACKFILL_CAP, "rows": {}, "failed": {}, "done": False}
    r._save(st)
    res = r.history(datetime(2027, 2, 20, 15, 0, tzinfo=timezone.utc), max_calls=5, t_left=50.0)
    assert res["calls"] == 0 and net.calls == []


# ── W4b-7 (Analyst A4BS-1, A4BS-2): the gate needs the whole backfill; errors reach health ──
def _until_idle(r_factory, now, n=60):
    r = None
    for _ in range(n):
        r = r_factory()
        res = r.history(now, max_calls=5, t_left=50.0)
        if res["calls"] == 0 and (r.state().get("prior_backfill") or {}).get("calls"):
            break
    return r


def test_w4b7_outage_during_boxscores_exhausts_the_cap_gate_stays_closed(tmp_path, monkeypatch):
    """A network outage during the boxscores: every request sent counts toward the cap (failed ones
    too, no headroom). The cap is reached before people and the p_ppd table, so the gate stays
    closed although >= 95% of the games are in, and meta, health and the chip say so."""
    from pipeline import health
    health._scoped.pop("MLB", None)
    # 40 prior games: a full backfill is 14 + 2 + 8 + 40 + 1 = 65 requests; the test cap is 65 (no headroom)
    monkeypatch.setattr(R, "PRIOR_BACKFILL_CAP", 65)
    net = _BackfillNet(20)
    get, box = net.get_json, {"n": 0}

    def flaky(url):
        if "boxscore" in url:
            box["n"] += 1
            if box["n"] <= 2:                                   # a short outage: 2 failed requests
                net.calls.append(url)
                raise ConnectionError("outage")
        return get(url)
    now = datetime(2027, 2, 20, 15, 0, tzinfo=timezone.utc)
    mk = lambda: _paced0(R.MLBRunner(data_dir=tmp_path / "data", get_json=flaky, get_text=net.get_text))
    r = _until_idle(mk, now)
    pb = r.state()["prior_backfill"]
    assert pb["calls"] == R.PRIOR_BACKFILL_CAP == len(_history_hosts(net.calls))    # every request sent counts
    assert pb["done"] is False
    # Savant came before the boxscores, so the priors are in; people (ids from boxscores) are not
    assert (r.P.cache / "savant" / "statcast_pitcher_2026.json").exists()
    assert not (r.P.cache / "people").exists() and not (r.P.history / "schedule.csv.gz").exists()
    cov = r.history_coverage(now)
    assert cov["share"] >= R.HISTORY_READY and cov["budget_reached"] is True and cov["ready"] is False
    n = len(net.calls)
    r.history(now, max_calls=5, t_left=50.0)
    assert len(net.calls) == n                                          # stopped for good: 0 requests
    src = health.snapshot("MLB")["MLB history backfill"]
    assert src["ok"] is False and src["detail"].startswith(R.HISTORY_BUDGET_REACHED)
    r.project(now)                                                      # pre-season: no slate
    meta = json.loads((r.P.root / "meta.json").read_text())
    assert meta["modelled"] is False and meta["note"] == R.HISTORY_BUDGET_REACHED
    assert R.HISTORY_BUDGET_REACHED == "MLB history incomplete: request budget reached (owner approval needed)"
    hs = health.snapshot("MLB")["MLB history"]
    assert hs["ok"] is False and hs["detail"].startswith(R.HISTORY_BUDGET_REACHED)


def test_w4b7_outage_with_a_slate_publishes_nothing_and_shows_the_budget_message(tmp_path, monkeypatch):
    net = _slate_net()
    r = _synthetic(R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text))
    games = _prior_games(5)
    _seed_cache(r, games)
    _seed_games(r, [g["pk"] for s in games.values() for g in s], backfill_done=False)   # 100% of games
    st = r.state()
    st["prior_backfill"] = {"seasons": [2025, 2026], "calls": R.PRIOR_BACKFILL_CAP, "rows": {}, "failed": {},
                            "done": False}
    r._save(st)
    _run(r)
    root = tmp_path / "data" / "mlb"
    assert _published(root) == []
    meta = json.loads((root / "meta.json").read_text())
    assert meta["message"] == meta["note"] == R.HISTORY_BUDGET_REACHED and meta["slates"] == []
    assert meta["history"]["pct"] == 100
    assert meta["sources"]["MLB history"]["detail"].startswith(R.HISTORY_BUDGET_REACHED)


def test_w4b7_normal_backfill_savant_first_gate_opens_only_when_done(tmp_path):
    # 16 games: the boxscores end at request 40, a chunk boundary, so people come in the next chunk
    net = _BackfillNet(8)
    now = datetime(2027, 2, 20, 15, 0, tzinfo=timezone.utc)
    seen_full_but_closed = False
    for _ in range(40):
        r = _paced0(R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text))
        res = r.history(now, max_calls=5, t_left=50.0)
        cov = r.history_coverage(now)
        if cov["share"] >= R.HISTORY_READY and not r.state()["prior_backfill"]["done"]:
            assert cov["ready"] is False and r.history_note(cov) == "Not modelled (history building: 100%)"
            seen_full_but_closed = True
        if res["calls"] == 0 and r.state()["prior_backfill"]["done"]:
            break
    assert seen_full_but_closed                       # the boxscores were all in before people
    kinds = ["savant" if "savant" in u else "box" if "boxscore" in u else "people" if "/people?" in u else "other"
             for u in _history_hosts(net.calls)]
    assert max(i for i, k in enumerate(kinds) if k == "savant") < kinds.index("box")
    assert kinds.index("people") > max(i for i, k in enumerate(kinds) if k == "box")
    cov = r.history_coverage(now)
    assert cov["ready"] is True and cov["backfill_done"] is True and cov["budget_reached"] is False
    assert r.state()["prior_backfill"]["calls"] == len(net.calls) == 14 + 2 + 8 + 16 + 1


def test_w4b7_backfill_and_savant_errors_reach_health_scrubbed(tmp_path, monkeypatch):
    """A4BS-2: errors of the prior-backfill client and of the Savant client are in health (scrubbed)."""
    from pipeline import health
    health._scoped.pop("MLB", None)
    secret = "SEKRETkey123456"
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", secret)
    net = _BackfillNet(2)
    now = datetime(2027, 2, 20, 15, 0, tzinfo=timezone.utc)

    def bad_text(url):
        net.calls.append(url)
        raise RuntimeError(f"savant down apiKey={secret} {secret}")
    r = _paced0(R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=bad_text))
    for _ in range(4):                                  # 14 schedules, 2 archives, then Savant fails
        r.history(now, max_calls=5, t_left=50.0)
    src = health.snapshot("MLB")["MLB history backfill"]
    assert src["ok"] is False and "errors" in src["detail"] and "savant" in src["detail"]
    assert secret not in json.dumps(health.snapshot("MLB"))
    # the prior-backfill (StatsAPI) client's own errors too
    health._scoped.pop("MLB", None)
    get = net.get_json

    def bad_box(url):
        if "boxscore" in url:
            net.calls.append(url)
            raise ConnectionError(f"box down api_key={secret}")
        return get(url)
    r2 = _paced0(R.MLBRunner(data_dir=tmp_path / "data2", get_json=bad_box, get_text=net.get_text))
    for _ in range(6):
        r2.history(now, max_calls=5, t_left=50.0)
    src = health.snapshot("MLB")["MLB history backfill"]
    assert src["ok"] is False and "boxscore" in src["detail"] and secret not in src["detail"]


def _paced0(r):
    r.pace = 0.0
    return r


def test_budget_arithmetic_inside_w48():
    # B3 actuals for 2025-26: schedules 14 (+2 for 2027-03/04, not part of this backfill), boxscores 4,859,
    # people 8, Savant 8, Open-Meteo 59 -> 4,948 <= the cap (the W4.8 ~4,960 row)
    assert 14 + 4859 + 8 + 8 + 59 <= R.PRIOR_BACKFILL_CAP == 4960
    assert R.MLBRunner.HISTORY_MAX_CALLS == 5 and R.MLBRunner.pace >= 1.0     # <= 5 per chunk, <= 1 req/s
    from pipeline.config import USER_AGENT
    assert "sigma" not in USER_AGENT.lower()


# ── scheduler: nothing in December and January; pre-season from 02-15 ──────
def _sched(tmp_path, net):
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
    r.pace = 0.0
    return r, SCH.Scheduler(["MLB"], data_dir=tmp_path / "data", runners={"MLB": r}, collect=[])


@pytest.mark.parametrize("when", [datetime(2026, 12, 24, 17, 0, tzinfo=timezone.utc),
                                  datetime(2027, 1, 20, 17, 0, tzinfo=timezone.utc),
                                  datetime(2027, 2, 14, 17, 0, tzinfo=timezone.utc)])
def test_scheduler_no_mlb_history_calls_in_december_and_january(tmp_path, when):
    net = _BackfillNet(2)
    net.lobby = {"DraftGroups": []}
    get = net.get_json
    net.get_json = lambda url: {"DraftGroups": [], "GameTypes": []} if "draftkings" in url else get(url)
    r, sch = _sched(tmp_path, net)
    for k in range(6):                                                # an hour of 10-minute loops
        res = sch.run_due(when + timedelta(minutes=10 * k), 100_000.0)
        assert "MLB:history" not in res["ran"]
    assert _history_hosts(net.calls) == []
    assert r.history(when, max_calls=5, t_left=50.0)["calls"] == 0 and _history_hosts(net.calls) == []


def test_scheduler_runs_the_backfill_pre_season_from_0215(tmp_path):
    net = _BackfillNet(2)
    get = net.get_json
    net.get_json = lambda url: {"DraftGroups": [], "GameTypes": []} if "draftkings" in url else get(url)
    r, sch = _sched(tmp_path, net)
    when = datetime(2027, 2, 15, 17, 0, tzinfo=timezone.utc)
    res = sch.run_due(when, 100_000.0)
    assert "MLB:history" in res["ran"]
    assert 0 < len(_history_hosts(net.calls)) <= 5
    # 10 minutes later the next chunk (the existing 10-minute history cadence)
    n = len(net.calls)
    assert "MLB:history" not in sch.run_due(when + timedelta(minutes=5), 100_000.0)["ran"]
    assert "MLB:history" in sch.run_due(when + timedelta(minutes=10), 100_000.0)["ran"]
    assert len(net.calls) - n <= 5


# ── C4B-2: labels ────────────────────────────────────────────────────────────
def test_registry_badges_and_audit_note_verbatim():
    reg = json.loads((REPO / "web" / "src" / "sports" / "registry.json").read_text())["sports"]["MLB"]
    assert reg["ui"]["badges"] == ["First season: small edge over trailing averages",
                                   "Ownership in-sample: recalibrate on March exports"]
    assert reg["scoring"]["verified"] is False
    assert B.READ_WITH_CARE == NOTE
    src = (REPO / "pipeline" / "sports" / "mlb" / "backtest.py").read_text()
    assert '"note": READ_WITH_CARE' in src


def test_run_all_writes_the_note(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "walk_forward", lambda *a, **k: [])
    monkeypatch.setattr(B, "metrics", lambda rec: {})
    monkeypatch.setattr(B, "ppd_metrics", lambda sch: {})
    gm = pd.DataFrame({"date": ["2026-07-01"], "season": [2026], "game_pk": [1]})
    doc = B.run_all(pd.DataFrame(), out_root=tmp_path, games=gm, schedule=pd.DataFrame())
    assert doc["note"] == NOTE and doc["label"].startswith("no market data")
    assert json.loads((tmp_path / "mlb" / "audit.json").read_text())["note"] == NOTE
