"""MLB runner (B5): game types by name (AC5), per-group games (AC5b), lineups (AC8),
postponement and lifecycle. Fake network only (FakeNet counts every call); the real-mode
test reads the owner's 07-07 CSV copies, the cached 2025-07 schedule and boxscores and
the local history (all read-only, skip if absent) and publishes nothing outside tmp."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from pipeline import config, health
from pipeline.sources import draftkings as DK

FIX = Path(__file__).parent / "fixtures" / "mlb"
sys.path.insert(0, str(FIX))
import synthetic_mlb as S  # noqa: E402

from pipeline.sports.mlb import data as D  # noqa: E402
from pipeline.sports.mlb import model as M  # noqa: E402
from pipeline.sports.mlb import runner as R  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OWNER = REPO / "data" / ".devcache" / "dk" / "mlb"
CACHE = REPO / "data" / ".devcache" / "cache" / "mlb"
HIST = REPO / "data" / "mlb" / "history"
T1 = datetime(2027, 7, 7, 23, 5, tzinfo=timezone.utc)     # 7:05 PM ET
T2 = datetime(2027, 7, 8, 2, 10, tzinfo=timezone.utc)     # 10:10 PM ET


@pytest.fixture(autouse=True)
def _fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    DK.learned_game_types.clear()
    yield


def _root(tmp_path):
    return tmp_path / "data" / "mlb"


def _runner(net, tmp_path, hist=None):
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
    r.S = 1500
    r.hist = S.history() if hist is None else hist
    r.hands = D.handedness(S.people_doc())
    r.schedule_hist = pd.DataFrame()
    return S.history_ready(r)          # W4b-6: injected history opens the C4B-1 gate


def _sched(games):
    return {g["start_utc"].astimezone(R.ET).date().isoformat(): S.schedule_doc(games) for g in games} if games else {}


def _two_game_setup(probable=True, lineups=None, games=None, sched_games=None):
    games = games or [("NYY", "BOS", T1), ("LAD", "SF", T2)]
    sg = sched_games if sched_games is not None else [
        {"pk": 1001, "away": "NYY", "home": "BOS", "start_utc": T1,
         "probable": {"NYY": "Nyy SP A", "BOS": "Bos SP B"} if probable else {}, "lineups": lineups or {}},
        {"pk": 1002, "away": "LAD", "home": "SF", "start_utc": T2,
         "probable": {"LAD": "Lad SP A", "SF": "Sf SP A"} if probable else {}}]
    lobby = S.lobby_doc([{"dg": 501, "gt": 2, "start_utc": T1, "count": len(games), "tag": "Featured"}])
    day = {}
    for g in sg:
        day.setdefault(g["start_utc"].astimezone(R.ET).date().isoformat(), []).append(g)
    net = S.FakeNet(lobby=lobby, csvs={501: S.salary_csv(games)},
                    schedules={d: S.schedule_doc(v) for d, v in day.items()}, forecast=S.forecast_doc(T1))
    return net


def _run(r, now=S.NOW):
    for job in ("lobby", "salaries", "context", "project"):
        getattr(r, job)(now)


# ── AC5: game types learned by name ──────────────────────────────────────────
def test_game_types_learned_by_name_and_others_ignored(tmp_path):
    lobby = S.lobby_doc([{"dg": 501, "gt": 2, "start_utc": T1, "count": 2, "tag": "Featured"},
                         {"dg": 502, "gt": 96, "start_utc": T1, "count": 1},
                         {"dg": 503, "gt": 135, "start_utc": T1, "count": 2}])
    net = S.FakeNet(lobby=lobby, csvs={501: S.salary_csv([("NYY", "BOS", T1), ("LAD", "SF", T2)])},
                    schedules=_two_game_setup().schedules, forecast=S.forecast_doc(T1))
    r = _runner(net, tmp_path)
    with health.scope("MLB"):
        r.lobby(S.NOW)
        r.lobby(S.NOW)                                             # a second poll: still one note per group
    groups = r.state()["groups"]
    assert list(groups) == ["501"] and groups["501"]["kind"] == "classic"
    r.salaries(S.NOW)
    csv_calls = [u for u in net.calls if "getavailableplayerscsv" in u]
    assert len(csv_calls) == 1 and "draftGroupId=501" in csv_calls[0]        # 0 CSV requests for 502 / 503
    learned = DK.learned_game_types["MLB"]
    assert learned[2]["kind"] == "classic" and learned[96]["kind"] is None and learned[135]["kind"] is None
    assert learned[96]["groups"] == [502]
    snap = health.snapshot("MLB")
    assert "learned (unverified)" in json.dumps(snap) and "Showdown Captain Mode not modelled" in json.dumps(snap)


def test_slot_set_mismatch_fails_closed(tmp_path):
    net = _two_game_setup()
    text = S.salary_csv([("NYY", "BOS", T1), ("LAD", "SF", T2)])
    rows = text.splitlines()
    cpt = [x.replace(",P,", ",CPT,", 1).replace("(7100", "(7200").replace(",7100", ",7200") for x in rows[1:4]]
    net.csvs[501] = "\n".join(rows + cpt) + "\n"                              # CPT rows: not a classic slot set
    r = _runner(net, tmp_path)
    _run(r)
    st = r.state()
    # either the CSV is refused outright (no classic spec for CPT rows) or mapped as a slot-set mismatch
    assert st["groups"]["501"].get("skipped") or st["group_games"]["501"]["status"] == "slot_set"
    assert not (_root(tmp_path) / "slates" / "501.csv").exists() and 501 not in r.rows
    # a CSV whose roster positions are not the classic set (Tiers-like T1..): every player fails
    # eligibility -> the group is not modelled
    net.csvs[501] = S.salary_csv([("NYY", "BOS", T1), ("LAD", "SF", T2)],
                                 extra_roster={p["name"]: "T1" for t in ("NYY", "BOS", "LAD", "SF") for p in S.roster(t)})
    for f in tmp_path.rglob("salaries/501.csv"):
        f.unlink()
    r = _runner(net, tmp_path)
    for job in ("salaries", "context", "project"):
        getattr(r, job)(S.NOW + timedelta(minutes=30))
    assert any("draftGroupId=501" in u for u in net.calls[-6:])
    st = r.state()
    assert st["groups"]["501"].get("skipped") or st["group_games"]["501"]["status"] == "slot_set"
    assert not (_root(tmp_path) / "slates" / "501.csv").exists()


# ── AC5b: per-group games ────────────────────────────────────────────────────
def test_map_games_window_tie_and_rain_delay():
    dk = [{"competition_id": "NYY@BOS", "away": "NYY", "home": "BOS", "start_utc": T1}]
    near = {"game_pk": 1, "away": "NYY", "home": "BOS", "date": "2027-07-07", "game_number": 1,
            "game_date_utc": T1 + timedelta(minutes=30)}
    far = dict(near, game_pk=2, game_date_utc=T1 + timedelta(minutes=95))
    key = R.game_key("NYY@BOS", T1)
    assert key == "NYY@BOS 07/07/2027 07:05PM ET"
    assert R.map_games(dk, [near, far]) == {key: 1}
    assert R.map_games(dk, [far]) == {key: None}                                    # outside +-90 min
    other_day = dict(near, date="2027-07-08")
    assert R.map_games(dk, [other_day]) == {key: None}
    twin = dict(near, game_pk=3)
    assert R.map_games(dk, [near, twin]) == {key: None}                             # a tie: unmatched
    flipped = dict(near, away="BOS", home="NYY")
    assert R.map_games(dk, [flipped]) == {key: None}


def test_doubleheader_groups_get_their_own_game(tmp_path):
    g1, g2 = datetime(2027, 7, 7, 17, 5, tzinfo=timezone.utc), datetime(2027, 7, 7, 22, 40, tzinfo=timezone.utc)
    lu1 = [p["name"] for p in S.roster("NYY") if p["hitter"]][:9]
    lu2 = [p["name"] for p in S.roster("NYY") if p["hitter"]][2:11]
    sched = [{"pk": 2001, "away": "NYY", "home": "BOS", "start_utc": g1, "game_number": 1, "double_header": "S",
              "probable": {"NYY": "Nyy SP A", "BOS": "Bos SP A"}, "lineups": {"NYY": lu1}},
             {"pk": 2002, "away": "NYY", "home": "BOS", "start_utc": g2, "game_number": 2, "double_header": "S",
              "probable": {"NYY": "Nyy SP B", "BOS": "Bos SP B"}, "lineups": {"NYY": lu2}},
             {"pk": 2003, "away": "LAD", "home": "SF", "start_utc": T2, "probable": {"LAD": "Lad SP A", "SF": "Sf SP A"}}]
    lobby = S.lobby_doc([{"dg": 601, "gt": 2, "start_utc": g1, "count": 2},
                         {"dg": 602, "gt": 2, "start_utc": g2, "count": 2}])
    net = S.FakeNet(lobby=lobby, csvs={601: S.salary_csv([("NYY", "BOS", g1), ("LAD", "SF", T2)]),
                                       602: S.salary_csv([("NYY", "BOS", g2), ("LAD", "SF", T2)])},
                    schedules={"2027-07-07": S.schedule_doc(sched)}, forecast=S.forecast_doc(g1))
    r = _runner(net, tmp_path)
    _run(r, now=datetime(2027, 7, 7, 15, 0, tzinfo=timezone.utc))
    gg = r.state()["group_games"]
    assert set(gg["601"]["map"].values()) == {2001, 2003} and set(gg["602"]["map"].values()) == {2002, 2003}
    rows1 = {x["name"]: x for x in r.rows[601]}
    rows2 = {x["name"]: x for x in r.rows[602]}
    assert rows1["Bos C D"]["opp_sp"] == "Nyy SP A" and rows2["Bos C D"]["opp_sp"] == "Nyy SP B"
    assert rows1["Nyy SP A"]["p_start"] == 1.0 and rows2["Nyy SP A"]["p_start"] == 0.0
    assert rows2["Nyy SP B"]["p_start"] == 1.0 and rows1["Nyy SP B"]["p_start"] == 0.0
    # each group's own confirmed lineup: G1 starts hitters 1-9, G2 starts 3-11
    assert rows1[lu1[0]]["p_start"] == 1.0 and rows2[lu1[0]]["p_start"] == 0.0
    assert rows2[lu2[-1]]["p_start"] == 1.0 and rows1[lu2[-1]]["p_start"] == 0.0
    assert rows1[lu1[0]]["order"] == 1 and rows2[lu2[0]]["order"] == 1
    # a player in both groups keeps both rows (one per game)
    pub = json.loads((_root(tmp_path) / "projections.json").read_text())["players"]
    both = [p for p in pub if p["name"] == "Nyy SP A"]
    assert sorted(p["game_pk"] for p in both) == [2001, 2002]
    assert rows1["Lad SP A"]["proj"] == rows2["Lad SP A"]["proj"]                  # the shared game: same row


def test_unmatched_game_excluded_and_threshold(tmp_path, monkeypatch):
    games = [("NYY", "BOS", T1), ("LAD", "SF", T2)]
    sg = [{"pk": 1001, "away": "NYY", "home": "BOS", "start_utc": T1, "probable": {"NYY": "Nyy SP A"}}]
    net = _two_game_setup(games=games, sched_games=sg)
    r = _runner(net, tmp_path)
    _run(r)
    rec = r.state()["group_games"]["501"]
    assert rec["status"] == "not_matched"                                    # 1/2 matched < 90%
    assert not (_root(tmp_path) / "slates" / "501.csv").exists()
    assert r.state()["groups"]["501"]["note"] == "Not modelled (games not matched)"
    # 10 games, one missing: 90% matched -> modelled, the missing game's players excluded + named
    teams = S.TEAMS[:20]
    games = [(teams[2 * i], teams[2 * i + 1], T1 + timedelta(minutes=5 * i)) for i in range(10)]
    sg = [{"pk": 3000 + i, "away": a, "home": h, "start_utc": t} for i, (a, h, t) in enumerate(games) if i != 4]
    net = _two_game_setup(games=games, sched_games=sg)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "b" / "data")       # a fresh salary cache
    r = _runner(net, tmp_path / "b")
    with health.scope("MLB"):
        _run(r)
    rec = r.state()["group_games"]["501"]
    assert rec["status"] == "ok" and list(r.state()["groups"]["501"]["unmatched"]) == [R.game_key(f"{games[4][0]}@{games[4][1]}", games[4][2])]
    assert not {x["team"] for x in r.rows[501]} & {games[4][0], games[4][1]}
    assert "games not matched" in json.dumps(health.snapshot("MLB"))


def test_spring_training_group_not_modelled(tmp_path):
    sg = [{"pk": 1001, "away": "NYY", "home": "BOS", "start_utc": T1, "game_type": "S"},
          {"pk": 1002, "away": "LAD", "home": "SF", "start_utc": T2, "game_type": "S"}]
    r = _runner(_two_game_setup(sched_games=sg), tmp_path)
    _run(r)
    assert r.state()["group_games"]["501"]["status"] == "spring"
    assert r.state()["groups"]["501"]["note"] == "Not modelled (spring training)"
    assert not (_root(tmp_path) / "slates" / "501.csv").exists()
    assert json.loads((_root(tmp_path) / "slates.json").read_text()) == []


def test_rain_delay_after_lock_changes_neither_mapping_nor_lock(tmp_path):
    net = _two_game_setup()
    r = _runner(net, tmp_path)
    _run(r)
    before = json.loads(json.dumps(r.state()["group_games"]["501"]))
    lock_before = [g["start_utc"] for g in r.slates[501].games]
    after = T1 + timedelta(minutes=10)
    delayed = [{"pk": 1001, "away": "NYY", "home": "BOS", "start_utc": T1 + timedelta(hours=2), "code": "P",
                "probable": {"NYY": "Nyy SP A", "BOS": "Bos SP B"}},
               {"pk": 1002, "away": "LAD", "home": "SF", "start_utc": T2}]
    net.schedules = {"2027-07-07": S.schedule_doc(delayed)}
    r2 = _runner(net, tmp_path)
    for job in ("salaries", "context", "project"):
        getattr(r2, job)(after)
    assert r2.state()["group_games"]["501"]["map"] == before["map"]
    assert r2.state()["group_games"]["501"]["sig"] == before["sig"]
    assert [g["start_utc"] for g in r2.slates[501].games] == lock_before
    assert r2.ctx["1001"]["dk_start_utc"] == T1.isoformat()                   # DK's time drives lock


# ── AC8: lineups ─────────────────────────────────────────────────────────────
def test_lineups_before_and_after_confirmation(tmp_path):
    r = _runner(_two_game_setup(), tmp_path)
    _run(r)
    rows = {x["name"]: x for x in r.rows[501]}
    hit = [x for x in rows.values() if x["team"] == "NYY" and x["role"] == "H"]
    assert all(not x["lineup_confirmed"] for x in hit)
    ps = sorted(x["p_start"] for x in hit)
    assert 0 < ps[0] < 1 and ps[-1] <= 1 and 7.0 < sum(ps) < 10.5                    # shares of 9 spots
    assert all(1 <= x["order"] <= 9 for x in hit if x["p_start"] > 0)
    # confirmation: the nine listed are fixed (PStart 1, order = position), anyone else 0 and proj 0
    lu = [p["name"] for p in S.roster("NYY") if p["hitter"]][:9]
    r = _runner(_two_game_setup(lineups={"NYY": lu}), tmp_path)
    _run(r)
    rows = {x["name"]: x for x in r.rows[501]}
    assert [rows[n]["order"] for n in lu] == list(range(1, 10)) and all(rows[n]["p_start"] == 1.0 for n in lu)
    for n in (p["name"] for p in S.roster("NYY") if p["hitter"] and p["name"] not in lu):
        assert rows[n]["p_start"] == 0.0 and rows[n]["proj"] == 0.0 and rows[n]["own"] == 0.0
    assert all(rows[n]["lineup_confirmed"] for n in lu)
    meta = json.loads((_root(tmp_path) / "meta.json").read_text())
    assert meta["lineups_confirmed"] == {"teams": 1, "of": 4}
    assert meta["market"] == "model totals (no market)"


def test_late_scratch_dk_out_excluded(tmp_path):
    net = _two_game_setup()
    net.csvs[501] = S.salary_csv([("NYY", "BOS", T1), ("LAD", "SF", T2)], status={"Nyy C D": "O"})
    r = _runner(net, tmp_path)
    _run(r)
    row = next(x for x in r.rows[501] if x["name"] == "Nyy C D")
    assert row["status"] == "OUT" and row["proj"] == 0.0 and row["own"] == 0.0


def test_postponed_before_lock_is_out_with_ppd_one(tmp_path):
    sg = [{"pk": 1001, "away": "NYY", "home": "BOS", "start_utc": T1, "code": "D", "state": "Postponed"},
          {"pk": 1002, "away": "LAD", "home": "SF", "start_utc": T2}]
    r = _runner(_two_game_setup(sched_games=sg), tmp_path)
    _run(r)
    rows = [x for x in r.rows[501] if x["team"] in ("NYY", "BOS")]
    assert rows and all(x["status"] == "OUT" and x["p_ppd"] == 1.0 and x["proj"] == 0.0 for x in rows)
    other = [x for x in r.rows[501] if x["team"] == "LAD"]
    assert all(x["p_ppd"] < 0.2 for x in other)
    import csv as _csv
    with (_root(tmp_path) / "slates" / "501.csv").open() as f:
        rd = list(_csv.reader(f))
    head = rd[0]
    extra = ["Order", "PStart", "PPD", "LineupConfirmed", "OppSP", "OppHand", "PHR", "Park", "Roof", "Weather", "RunsProj"]
    assert head[-len(extra):] == extra                                     # W4.14.8 chips (B11)
    by = {c: head.index(c) for c in extra}
    lad = [x for x in rd[1:] if x[3] == "LAD"]
    assert lad and all(x[by["PPD"]] and x[by["RunsProj"]] for x in lad)
    assert all(len(x) == len(head) for x in rd[1:])


def test_weather_text():
    from pipeline.sports.mlb.runner import weather_text
    assert weather_text({"temp_f": 80.0}, "dome", None) == "dome"
    t = weather_text({"temp_f": 77.4, "wind_mph": 10.0, "wind_dir": 0.0}, "open", None)
    assert t.startswith("77F") and "," not in t
    assert "roof TBD" in weather_text({"temp_f": 70.0}, "retractable", None)


def test_ppd_model_roof_and_feature():
    sch = pd.DataFrame({"date": ["2025-05-01"] * 2000, "roof": ["open"] * 1800 + ["dome"] * 200,
                        "precip_mm": [0.0] * 1700 + [12.0] * 100 + [20.0] * 200,
                        "postponed": [0] * 1700 + [1] * 30 + [0] * 70 + [0] * 200})
    fit = M.PPD.fit(sch)
    assert fit.n == 1800 and fit.predict(0.0, "open") < 0.01 and fit.predict(12.0, "open") > 0.1
    assert fit.predict(30.0, "dome") < 0.001 and fit.predict(30.0, "retractable") < 0.001
    assert fit.predict(30.0, "open", roof_text="closed") < 0.001
    assert fit.predict(5.0, "open") < fit.predict(10.0, "open")                     # monotone in mm


def test_runner_zero_unexpected_calls(tmp_path):
    net = _two_game_setup()
    r = _runner(net, tmp_path)
    _run(r)
    hosts = {u.split("/")[2] for u in net.calls}
    assert hosts <= {"www.draftkings.com", "statsapi.mlb.com", "api.open-meteo.com"}
    assert sum("schedule" in u for u in net.calls) <= 3


# ── AC5b.1: the real 07-07 main (9 games) and late (3 games) groups ──────────
def _real_schedule(day):
    doc = json.loads((CACHE / "schedule" / "2025-07-01_2025-07-31_R.json").read_text())
    keep = {"dates": [d for d in doc["dates"] if d["date"] == day]}
    for d in keep["dates"]:
        for g in d["games"]:
            box = CACHE / "boxscore" / f"{g['gamePk']}.json"
            if box.exists():
                b = json.loads(box.read_text())
                for side in ("away", "home"):
                    pit = b["teams"][side].get("pitchers") or []
                    if pit:
                        pl = b["teams"][side]["players"][f"ID{pit[0]}"]["person"]
                        g["teams"][side]["probablePitcher"] = {"id": pl["id"], "fullName": pl["fullName"]}
    return keep


@pytest.mark.skipif(not (OWNER / "mlb_2025-07-07.csv").exists() or not (CACHE / "schedule").exists()
                    or not (HIST / "player_games.csv.gz").exists(), reason="owner CSV copies / cache are local-only")
def test_real_0707_main_and_late_map_9_and_3(tmp_path):
    now = datetime(2025, 7, 7, 16, 0, tzinfo=timezone.utc)
    main, late = (OWNER / "mlb_2025-07-07.csv").read_text(), (OWNER / "mlb_2025-07-07_late.csv").read_text()
    lobby = S.lobby_doc([{"dg": 130001, "gt": 2, "start_utc": datetime(2025, 7, 7, 22, 40, tzinfo=timezone.utc),
                          "count": 9, "tag": "Featured"},
                         {"dg": 130002, "gt": 2, "start_utc": datetime(2025, 7, 8, 1, 38, tzinfo=timezone.utc),
                          "count": 3}])
    net = S.FakeNet(lobby=lobby, csvs={130001: main, 130002: late},
                    schedules={"2025-07-07": _real_schedule("2025-07-07")},
                    forecast=S.forecast_doc(datetime(2025, 7, 7, 23, 0, tzinfo=timezone.utc)))
    pg, _ = D.load_history(HIST)
    r = S.history_ready(R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text))  # W4b-6
    r.hist = pg
    r.hands = M.load_hands(CACHE)
    r.schedule_hist = pd.read_csv(HIST / "schedule.csv.gz")
    _run(r, now=now)
    gg = r.state()["group_games"]
    m_pks, l_pks = set(gg["130001"]["map"].values()), set(gg["130002"]["map"].values())
    assert None not in m_pks and None not in l_pks
    assert len(m_pks) == 9 and len(l_pks) == 3 and l_pks < m_pks
    main_rows = {x["dk_player_id"]: x for x in r.rows[130001]}
    n = 0
    for x in r.rows[130002]:
        y = main_rows[x["dk_player_id"]]
        assert (x["game_pk"], x["opp_sp"], x["park"], x["weather"], x["p_ppd"]) == \
            (y["game_pk"], y["opp_sp"], y["park"], y["weather"], y["p_ppd"])
        assert x["proj"] == y["proj"]
        n += 1
    assert n == len(r.slates[130002].players) > 200
    assert sum(1 for x in r.rows[130001] if x["role"] == "SP") == 18                # both probables of 9 games
    assert not [u for u in net.calls if "boxscore" in u]


# ── B10: scheduler, cadence, history chunks, audit, mixed process, kill switch ──
from pipeline import scheduler as SCH  # noqa: E402
from pipeline import sports as SP  # noqa: E402


def test_scheduler_make_runner_and_cadence_rows(tmp_path):
    assert isinstance(SCH.make_runner("MLB", tmp_path / "data"), R.MLBRunner)
    net = _two_game_setup()
    r = _runner(net, tmp_path)
    r.lobby(S.NOW)                                                     # NOW 16:00Z; lock T1 23:05Z (7 h)
    cfg = SP.get("MLB")
    st = r.status(S.NOW)
    assert st["cadence_state"] == "lock_gt_4h"
    row = SCH.cadence_row(cfg, st, S.NOW, True)
    assert (row["context"], row["project"], row["opt"]) == (60, 60, 120)
    near = T1 - timedelta(hours=3)
    row = SCH.cadence_row(cfg, r.status(near), near, True)
    assert r.status(near)["cadence_state"] == "lock_lt_4h" and (row["context"], row["opt"]) == (10, 30)
    late = T2 + timedelta(minutes=30)
    assert r.status(late)["cadence_state"] == "in_progress"
    assert cfg["cadence"]["history"] == 10 and cfg["cadence"]["audit"] == {"weekday": 0, "hour_et": 10}


def test_scheduler_project_on_change_else_15_min_and_weather_ttl(tmp_path):
    net = _two_game_setup()
    r = _runner(net, tmp_path)
    t = T1 - timedelta(hours=3)
    _run(r, now=t)
    assert r.state().get("project_sig")
    r.context(t + timedelta(minutes=10))
    assert r.project(t + timedelta(minutes=10)).get("skipped") == "inputs unchanged"
    assert not r.project(t + timedelta(minutes=16)).get("skipped")             # 15 min passed
    meteo = len([u for u in net.calls if "open-meteo" in u])
    r.context(t + timedelta(minutes=30))
    assert len([u for u in net.calls if "open-meteo" in u]) == meteo           # 60-min TTL near lock
    r.context(t + timedelta(minutes=80))
    assert len([u for u in net.calls if "open-meteo" in u]) > meteo
    # farther than 4 h: weather every 120 min
    r2 = _runner(_two_game_setup(), tmp_path / "far")
    far = S.NOW - timedelta(hours=1)
    r2._weather("BOS", R.D.park_info("BOS"), T1, far)
    n0 = len([u for u in r2.get_json.__self__.calls if "open-meteo" in u])
    r2._weather("BOS", R.D.park_info("BOS"), T1, far + timedelta(minutes=90))
    assert len([u for u in r2.get_json.__self__.calls if "open-meteo" in u]) == n0


class _HistNet:
    """Month schedules (startDate/endDate) with final games, boxscores (one trimmed real sample)."""

    def __init__(self, n_games=8):
        box = json.loads((FIX / "boxscore_777201.json").read_text())
        self.box = box
        self.calls = []
        start = datetime(2025, 7, 1, 23, 10, tzinfo=timezone.utc)
        self.games = [{"pk": 777201 + k, "away": "LAD", "home": "MIL", "start_utc": start + timedelta(days=k % 6),
                       "code": "F", "state": "Final"} for k in range(n_games)]

    def get_json(self, url):
        self.calls.append(url)
        if "boxscore" in url:
            return self.box
        if "startDate=" in url:
            a = url.split("startDate=")[1][:10]
            return S.schedule_doc([g for g in self.games if g["start_utc"].strftime("%Y-%m") == a[:7]])
        raise RuntimeError(f"unexpected url {url}")


def test_scheduler_history_chunks_resume_and_append(tmp_path):
    net = _HistNet()
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=None)
    r.pace = 0.0
    now = datetime(2025, 7, 8, 15, 0, tzinfo=timezone.utc)
    chunks = []
    for _ in range(10):
        res = r.history(now, max_calls=5, t_left=50.0)
        chunks.append(res["calls"])
        if not r.backfill_pending() and res["calls"] == 0:
            break
    assert max(chunks) <= 5 and sum(chunks) == 5 + 8                 # 5 month schedules (Mar-Jul), 8 boxscores
    pg, gm = D.load_history(r.P.history)
    assert len(gm) == 8 and set(gm["game_pk"]) == {777201 + k for k in range(8)}
    assert pg["dk_fp"].notna().all() and not r.backfill_pending()
    assert all("2024" not in u for u in net.calls)                     # 2024 backfill deferred
    n = len(net.calls)
    r.history(now, max_calls=5, t_left=50.0)                           # nothing new: 0 calls
    assert len(net.calls) == n


def test_scheduler_mlb_audit_mondays_1000_et(tmp_path):
    from tests.test_scheduler import Clock, StubRunner
    clock = Clock()
    r = StubRunner(clock, {"audit": 30.0}, {"groups": 0, "next_lock": None, "in_progress": False, "empty_polls": 3,
                                             "slates": 0})
    sch = SCH.Scheduler(["MLB"], data_dir=tmp_path, clock=clock, runners={"MLB": r}, collect=[])
    start = datetime(2027, 5, 4, 4, 0, tzinfo=timezone.utc)            # Tue 00:00 ET, in season
    (tmp_path / "state").mkdir()
    last = datetime(2027, 5, 3, 14, 0, tzinfo=timezone.utc)            # the previous Monday 10:00 ET
    (tmp_path / "state" / "scheduler.json").write_text(json.dumps({"jobs": {"MLB:audit": {"last": last.isoformat()}}}))
    now = start
    for _ in range(7 * 24 * 6):
        sch.run_background(now)
        now += timedelta(minutes=10)
    runs = [t.astimezone(R.ET) for name, t in r.calls if name == "audit"]
    assert len(runs) == 1 and runs[0].weekday() == 0 and runs[0].hour == 10


def test_scheduler_mixed_april_saturday_nba_gap(tmp_path):
    """AC10: NBA + NHL + GOLF live + MMA + MLB (15-game main, 2 classic subsets) on a fake clock;
    MLB durations from the measured runner (project ~13 s for 15 games)."""
    from tests.test_scheduler import Clock, StubRunner
    clock = Clock()
    day = datetime(2027, 4, 10, 16, 0, tzinfo=timezone.utc)            # Saturday
    durs = {"lobby": 3, "salaries": 4, "context": 5, "project": 6, "opt": 9, "history": 12, "live": 7}
    mlb_durs = {"lobby": 3, "salaries": 6, "context": 8, "project": 13, "opt": 18, "history": 5}
    runners = {c: StubRunner(clock, durs, {"groups": 2, "next_lock": day + timedelta(hours=k + 2),
                                           "in_progress": c == "GOLF", "empty_polls": 0, "slates": 2}, opt=[1])
               for k, c in enumerate(("NHL", "GOLF", "MMA"))}
    runners["GOLF"].in_play_window = lambda now: True
    runners["MLB"] = StubRunner(clock, mlb_durs, {"groups": 3, "next_lock": day + timedelta(hours=3),
                                                  "cadence_state": "lock_lt_4h", "in_progress": False,
                                                  "empty_polls": 0, "slates": 3}, opt=[1, 2, 3])
    sch = SCH.Scheduler(list(runners), data_dir=tmp_path, clock=clock, runners=runners, collect=[])
    starts, now = [], day
    for d in [41, 22, 50, 35, 58, 30, 44, 20] * 8:
        t0 = clock.t
        starts.append(t0)
        clock.t += d
        sch.run_due(now, 60 - (clock.t - t0) - 5.0, nba_next_lock=day + timedelta(hours=1))
        clock.t = max(clock.t, t0 + 60)
        now += timedelta(seconds=60)
    gap = max(b - a for a, b in zip(starts, starts[1:]))
    mlb = [n for n, _ in runners["MLB"].calls]
    print("\nAC10 max NBA gap", gap, "MLB jobs", {k: mlb.count(k) for k in set(mlb)})
    assert gap <= 65.0
    assert {"lobby", "salaries", "context", "project", "opt"} <= set(mlb)


def _fifteen_game_lobby():
    teams = S.TEAMS[:30]
    base = datetime(2027, 4, 10, 23, 5, tzinfo=timezone.utc)
    games = [(teams[2 * k], teams[2 * k + 1], base + timedelta(minutes=30 * (k // 5) * 3)) for k in range(15)]
    early, late = games[:5], games[10:]
    groups = [{"dg": 601, "gt": 2, "start_utc": games[0][2], "count": 15, "tag": "Featured"},
              {"dg": 602, "gt": 2, "start_utc": early[0][2], "count": 5, "suffix": " (Early)"},
              {"dg": 603, "gt": 2, "start_utc": late[0][2], "count": 5, "suffix": " (Late)"}]
    groups += [{"dg": 610 + k, "gt": 96, "start_utc": games[k][2], "count": 1} for k in range(6)]
    groups += [{"dg": 620 + k, "gt": 135, "start_utc": games[0][2], "count": 15} for k in range(2)]
    sched = [{"pk": 2000 + k, "away": a, "home": h, "start_utc": t,
              "probable": {a: next(x["name"] for x in S.roster(a) if x["sp"]),
                           h: next(x["name"] for x in S.roster(h) if x["sp"])}}
             for k, (a, h, t) in enumerate(games)]
    net = S.FakeNet(lobby=S.lobby_doc(groups), csvs={601: S.salary_csv(games), 602: S.salary_csv(early),
                                                     603: S.salary_csv(late)},
                    schedules={"2027-04-10": S.schedule_doc(sched)}, forecast=S.forecast_doc(base))
    return net


def test_scheduler_mixed_fifteen_game_subsets_and_eight_nonclassic_zero_csv(tmp_path):
    net = _fifteen_game_lobby()
    r = _runner(net, tmp_path)
    r.S = 300
    sch = SCH.Scheduler(["MLB"], data_dir=tmp_path / "data", runners={"MLB": r}, collect=[])
    now = datetime(2027, 4, 10, 18, 0, tzinfo=timezone.utc)
    res = sch.run_due(now, 100_000.0)
    assert {"MLB:lobby", "MLB:salaries", "MLB:context", "MLB:project"} <= set(res["ran"])
    csv_calls = sorted(int(u.split("draftGroupId=")[1].split("&")[0]) for u in net.calls if "getavailableplayerscsv" in u)
    assert csv_calls == [601, 602, 603]                                 # 8 non-classic groups: 0 CSV requests
    assert set(r.state()["groups"]) == {"601", "602", "603"}
    main = {x["dk_player_id"]: x for x in r.rows[601]}
    for dg in (602, 603):
        assert r.rows[dg] and all(main[x["dk_player_id"]]["proj"] == x["proj"] for x in r.rows[dg])
    assert len({x["game_pk"] for x in r.rows[601] if x.get("game_pk")}) == 15


def test_kill_switch_and_mixed_include_mlb(monkeypatch, tmp_path):
    from pipeline import live
    assert "MLB" not in SP.enabled(env="NBA")
    assert "MLB" in SP.enabled(env="NBA,MLB") and "MLB" not in SP.enabled(env="NBA,NFL,NHL,MMA,GOLF,NAS")
    monkeypatch.setenv("SIGMA_SPORTS", "NBA")
    assert live.make_scheduler() is None
    monkeypatch.setenv("SIGMA_SPORTS", "NBA,MLB,CFB")
    sch = live.make_scheduler()
    assert set(sch.codes) == {"MLB", "CFB"} and isinstance(sch.runners["MLB"], R.MLBRunner)
    doc = sch.sports_doc(S.NOW)
    assert all(s["code"] != "CFB" for s in doc["sports"])               # CFB never on the site
