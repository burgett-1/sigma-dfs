"""MLB data layer (B2) and lineups. `-k parse`: DK salary CSVs in both layouts (the owner's
9-column 2025 files, no Status/Starting; DK's API layout with Status), StatsAPI schedule /
boxscore / people, Open-Meteo, Savant shape checks, parks and teams. No live network:
a fake client proves the parsers and the history build make 0 calls."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from pipeline.sources import draftkings as DK
from pipeline.sources.draftkings import Slate
from pipeline.sports import scoring, slots
from pipeline.sports.mlb import data as D
from pipeline.sports.mlb import teams as T

FIX = Path(__file__).parent / "fixtures" / "mlb"
OWNER_CSVS = Path(__file__).resolve().parents[1] / "data" / ".devcache" / "dk" / "mlb"


def _slate():
    return Slate(draft_group_id=1, name="MLB main", kind="classic", start_utc=None, games=[], game_count=0,
                 featured=True)


def _parse(text):
    return DK.load_salary_csv(_slate(), text, "MLB")


# ── DK salary CSVs ───────────────────────────────────────────────────────────
def test_parse_nine_column_layout():
    s = _parse((FIX / "dk_classic.csv").read_text())
    assert len(s.players) == 84 and not s.excluded and s.kind == "classic"
    assert len(s.games) == 3 and {g["competition_id"] for g in s.games} == {"NYY@BOS", "LAD@SF", "ARI@CWS"}
    p = {x["name"]: x for x in s.players}
    assert p["Nyy SP A"]["position"] == "P" and p["Nyy 1BOF L"]["position"] == "1B/OF"
    assert p["Nyy 1BOF L"]["dk_avg"] is not None and "start_flag" not in p["Nyy 1BOF L"]
    assert all(x["dk_status"] == "" for x in s.players)                      # no Status column: nothing assumed
    assert p["Ari SP A"]["opp"] == "CWS" and not p["Ari SP A"]["home"]
    g = next(g for g in s.games if g["competition_id"] == "LAD@SF")
    assert g["start_utc"] == datetime(2027, 7, 8, 2, 15, tzinfo=timezone.utc)   # 10:15 PM ET


def test_parse_api_layout_with_status():
    s = _parse((FIX / "dk_classic_api.csv").read_text())
    assert len(s.players) == 84
    out = [x for x in s.players if x["dk_status"] == "OUT"]
    assert [x["name"] for x in out] == ["Bos C1B N"]                         # DK "O" -> OUT (not_playing)


def test_parse_rp_listed_as_p_and_multi_eligibility():
    sp = slots.spec("MLB", "classic")
    s = _parse((FIX / "dk_classic.csv").read_text())
    rp = next(x for x in s.players if x["name"] == "Nyy RP C")
    assert rp["position"] == "P" and rp["pos_code"] == sp.bit("P")
    c1b = next(x for x in s.players if x["name"] == "Nyy C1B N")
    assert c1b["pos_code"] == sp.bit("C") | sp.bit("1B")


@pytest.mark.skipif(not OWNER_CSVS.exists(), reason="owner's 2025 MLB CSV copies are local-only")
def test_parse_owner_csvs_nine_column():
    """AC4 (W4b.5): the 4 owner CSVs parse in the 9-column layout. Aggregates only."""
    want = {"mlb_2025-07-07.csv": 9, "mlb_2025-07-07_late.csv": 3, "mlb_2025-07-08.csv": 13, "mlb_2025-07-09.csv": 11}
    for f, n_games in want.items():
        text = (OWNER_CSVS / f).read_text()
        assert "Status" not in text.splitlines()[0]
        s = _parse(text)
        assert len(s.games) == n_games, f
        assert not s.excluded, (f, s.excluded)
        assert all(x["team"] in T.TEAMS for x in s.players), f
        assert {x["position"].split("/")[0] for x in s.players} <= {"P", "C", "1B", "2B", "3B", "SS", "OF"}
    late = {g["competition_id"] for g in _parse((OWNER_CSVS / "mlb_2025-07-07_late.csv").read_text()).games}
    main = {g["competition_id"] for g in _parse((OWNER_CSVS / "mlb_2025-07-07.csv").read_text()).games}
    assert late < main                                                        # W4b.1: the late group is a subset


# ── teams and parks ──────────────────────────────────────────────────────────
def test_parse_teams_map_all_30():
    assert len(T.TEAMS) == 30 and len(T.BY_ID) == 30
    assert T.dk_code("AZ") == "ARI" and T.from_statsapi_id(109) == "ARI" and T.statsapi_id("ATH") == 133
    assert T.dk_code("XXX") is None and T.from_statsapi_id("x") is None


def test_parse_parks_30_with_roofs():
    doc = D.parks()
    assert len(doc["parks"]) == 30 and set(doc["parks"]) == set(T.TEAMS)
    for k, p in doc["parks"].items():
        assert p["roof"] in ("open", "retractable", "dome") and -90 < p["lat"] < 90 and 0 <= p["cf_bearing"] < 360, k
    assert D.park_for("American Family Field", "MIL") == "MIL"
    assert D.park_for("Minute Maid Park", "HOU") == "HOU"                       # alias (rename)
    assert D.park_for("George M. Steinbrenner Field", "TB") == "TB_2025"
    assert D.park_for("Tokyo Dome", "CHC") is None                              # neutral site: no park


# ── StatsAPI boxscore (trimmed real-format sample, 2025-07-07 LAD@MIL) ───────
def _box():
    return json.loads((FIX / "boxscore_777201.json").read_text())


GAME = {"game_pk": 777201, "season": 2025, "date": "2025-07-07", "game_type": "R", "status_code": "F",
        "venue": "American Family Field", "venue_id": 32, "away": "LAD", "home": "MIL", "game_number": 1}


def test_parse_boxscore_rows():
    rows = D.boxscore_rows(_box(), GAME)
    df = pd.DataFrame(rows)
    hit = df[df.role == "H"]
    assert set(hit.team) == {"LAD", "MIL"}
    for team in ("LAD", "MIL"):
        st = hit[(hit.team == team) & (hit.starter == 1)]
        assert sorted(st.order) == list(range(1, 10))                        # 9 starters, slots 1-9
    assert ((hit["1b"] + hit["2b"] + hit["3b"] + hit["hr"]) == hit["h"]).all()
    pit = df[df.role == "P"]
    assert pit.groupby("team").starter.sum().to_dict() == {"LAD": 1, "MIL": 1}
    assert pit.w.sum() == 1 and (pit.nh == 0).all()
    assert df.park.eq("MIL").all() and df.roof_text.eq("open").all() and df.temp_f_text.eq(68).all()
    runs = {t: int(df[df.team == t].team_runs.iloc[0]) for t in ("LAD", "MIL")}
    assert sum(hit[hit.team == "LAD"].r) == runs["LAD"] and sum(hit[hit.team == "MIL"].r) == runs["MIL"]
    # pitching outs = the opponent's innings at bat
    assert pit[pit.team == "MIL"].outs.sum() >= 24


def test_parse_boxscore_dk_points_by_role():
    df = pd.DataFrame(D.boxscore_rows(_box(), GAME))
    fp = D.dk_points(df, scoring.table_for("MLB", "OF"), scoring.table_for("MLB", "P"))
    h = df.role == "H"
    want_h = 3 * df["1b"] + 5 * df["2b"] + 8 * df["3b"] + 10 * df["hr"] + 2 * (df.r + df.rbi + df.bb + df.hbp) + 5 * df.sb
    assert (fp[h] - want_h[h]).abs().max() < 1e-9
    p = ~h
    want_p = (0.75 * df.outs + 2 * df.k + 4 * df.w - 2 * df.er - 0.6 * (df.h_allowed + df.bb_allowed + df.hbp_allowed)
              + 2.5 * (df.cg > 0) + 2.5 * (df.sho > 0) + 5 * (df.nh > 0))
    assert (fp[p] - want_p[p]).abs().max() < 1e-6


def test_parse_no_hitter_derived_and_two_way():
    box = _box()
    side = box["teams"]["home"]
    starter = side["pitchers"][0]
    pl = side["players"][f"ID{starter}"]
    pl["stats"]["pitching"].update(hits=0, completeGames=1, shutouts=1, outs=27, earnedRuns=0, runs=0)
    pl["battingOrder"] = "100"                                                 # a two-way starter who also bats
    pl["stats"]["batting"].update(plateAppearances=4, hits=1, doubles=1, triples=0, homeRuns=0)
    rows = [r for r in D.boxscore_rows(box, GAME) if r["player_id"] == starter]
    assert sorted(r["role"] for r in rows) == ["H", "P"]
    p = next(r for r in rows if r["role"] == "P")
    assert p["nh"] == 1 and p["cg"] == 1 and p["sho"] == 1
    df = pd.DataFrame(rows)
    fp = D.dk_points(df, scoring.table_for("MLB", "OF"), scoring.table_for("MLB", "P"))
    hr = next(r for r in rows if r["role"] == "H")
    assert hr["1b"] == 0 and hr["2b"] == 1
    assert fp[df.role == "H"].iloc[0] == pytest.approx(5 + 2 * (hr["r"] + hr["rbi"] + hr["bb"] + hr["hbp"]) + 5 * hr["sb"])
    assert fp[df.role == "P"].iloc[0] >= 20.25 + 10                            # CG + CGSO + NH bonuses counted


def test_parse_boxscore_shape_change_fails_closed():
    with pytest.raises(D.FeedChanged):
        D.boxscore_rows({"teams": {"away": {}, "home": {}}}, GAME)
    assert not D.valid_boxscore({"teams": {}})


def test_parse_weather_text():
    assert D.weather_text([{"label": "Weather", "value": "72 degrees, Roof Closed."}])["roof_text"] == "closed"
    assert D.weather_text([{"label": "Weather", "value": "72 degrees, Dome."}])["roof_text"] == "dome"
    w = D.weather_text([{"label": "Weather", "value": "68 degrees, Partly Cloudy."}, {"label": "Wind", "value": "8 mph, L To R."}])
    assert w["temp_f_text"] == 68 and w["roof_text"] == "open" and w["wind_text"].startswith("8 mph")
    assert D.weather_text([])["roof_text"] == ""


# ── schedule ─────────────────────────────────────────────────────────────────
def _sched():
    def g(pk, day, code, state, gn=1, dh="N", gd="2025-07-07T23:40:00Z"):
        return {"gamePk": pk, "gameType": "R", "season": "2025", "gameDate": gd, "officialDate": day,
                "status": {"codedGameState": code, "detailedState": state},
                "teams": {"away": {"team": {"id": 119}, "score": 3}, "home": {"team": {"id": 158}, "score": 2}},
                "venue": {"id": 32, "name": "American Family Field"}, "doubleHeader": dh, "gameNumber": gn}
    return {"dates": [
        {"date": "2025-07-07", "games": [g(1, "2025-07-07", "F", "Final"), g(2, "2025-07-07", "D", "Postponed"),
                                         g(3, "2025-07-07", "T", "Suspended")]},
        {"date": "2025-07-08", "games": [g(2, "2025-07-08", "F", "Final", 1, "S", "2025-07-08T17:10:00Z"),
                                         g(4, "2025-07-08", "O", "Game Over", 2, "S", "2025-07-08T23:10:00Z"),
                                         g(3, "2025-07-08", "F", "Final")]}]}


def test_parse_schedule_final_dedupe_and_postponements():
    games = D.schedule_games(_sched())
    assert len(games) == 6 and games[0]["away"] == "LAD" and games[0]["home"] == "MIL"
    fin = D.final_games(games)
    assert [g["game_pk"] for g in fin] == [1, 2, 3, 4]                          # suspended + made-up games once each
    assert next(g for g in fin if g["game_pk"] == 3)["date"] == "2025-07-08"
    dh = [g for g in games if g["double_header"] == "S"]
    assert sorted(g["game_number"] for g in dh) == [1, 2]
    lab = D.postponement_rows(games)
    assert sum(r["postponed"] for r in lab) == 1
    assert D.month_ranges(2025)[0] == ("2025-03-01", "2025-03-31") and D.month_ranges(2025)[-1][1] == "2025-10-05"


# ── people, Savant, Open-Meteo ───────────────────────────────────────────────
def test_parse_people_handedness():
    h = D.handedness(json.loads((FIX / "people_min.json").read_text()))
    assert h[660271]["bats"] == "L" and h[660271]["throws"] == "R" and h[592450]["bats"] == "R"


def test_parse_savant_shape_check():
    good = {"csv": '"last_name, first_name","player_id","year","pa","bip","ba","est_ba","woba","est_woba"\n'
                   '"Doe, John",123,2025,600,450,.280,.275,.350,.345\n'}
    assert D.valid_savant("expected_statistics")(good)
    assert not D.valid_savant("expected_statistics")({"csv": "<html>blocked</html>"})
    assert not D.valid_savant("statcast")(good)                                # no brl_percent: fail closed
    df = D.savant_frame(good)
    assert list(df.player_id) == [123] and "est_woba" in df


def test_parse_meteo_and_weather_at():
    doc = json.loads((FIX / "meteo_mil_20250707.json").read_text())
    assert D.valid_meteo(doc)
    fr = D.meteo_frame(doc)
    w = D.weather_at(fr, datetime(2025, 7, 7, 23, 40, tzinfo=timezone.utc))
    assert abs(w["temp_f"] - 69.6) < 1.5 and w["precip_mm"] is not None and w["precip_mm"] >= 0
    assert D.weather_at(fr, None)["temp_f"] is None


# ── 0 live calls ─────────────────────────────────────────────────────────────
class _NoNet:
    calls = 0

    def __call__(self, url):
        _NoNet.calls += 1
        raise AssertionError(f"live call attempted: {url}")


def test_parse_history_build_makes_zero_calls(tmp_path):
    c = D.Client(tmp_path / "cache", get_json=_NoNet(), max_calls=0)
    sched = _sched()
    a, b = D.month_ranges(2025)[4]                                              # July
    (tmp_path / "cache" / "schedule").mkdir(parents=True)
    (tmp_path / "cache" / "schedule" / f"{a}_{b}_R.json").write_text(json.dumps(sched))
    (tmp_path / "cache" / "boxscore").mkdir()
    (tmp_path / "cache" / "boxscore" / "1.json").write_text(json.dumps(_box()))
    df, games, missing = D.build_history(c, [2025], scoring.table_for("MLB", "OF"), scoring.table_for("MLB", "P"))
    assert _NoNet.calls == 0 and c.calls == 0
    assert sorted(missing) == [2, 3, 4] and len(games) == 1 and df.game_pk.eq(1).all()
    assert list(df.columns) == D.HISTORY_COLUMNS and df.dk_fp.notna().all()
    # a fetch with max_calls=0 never reaches the network either
    assert D.boxscore(c, 999) is None and _NoNet.calls == 0
    out = D.save_history(df, games, tmp_path / "hist")
    df2, g2 = D.load_history(tmp_path / "hist")
    assert len(df2) == len(df) and [p.name for p in out] == ["player_games.csv.gz", "games.csv.gz"]


def test_parse_fetch_uses_cache_and_validates(tmp_path):
    seen = []

    def fake(url):
        seen.append(url)
        return {"dates": []} if "schedule" in url else {"bad": 1}
    c = D.Client(tmp_path, get_json=fake)
    assert D.schedule(c, "2025-07-01", "2025-07-31") == {"dates": []}
    assert D.schedule(c, "2025-07-01", "2025-07-31") == {"dates": []} and len(seen) == 1   # cached
    assert D.boxscore(c, 5) is None and c.errors                               # invalid shape: not cached
    assert not (tmp_path / "boxscore" / "5.json").exists()
    assert seen[0] == D.SCHEDULE_URL.format(start="2025-07-01", end="2025-07-31", gt="R")


def test_parse_schedule_table_with_precip_feature(tmp_path):
    c = D.Client(tmp_path, get_json=_NoNet(), max_calls=0)
    a, b = D.month_ranges(2025)[4]
    (tmp_path / "schedule").mkdir()
    (tmp_path / "schedule" / f"{a}_{b}_R.json").write_text(json.dumps(_sched()))
    (tmp_path / "meteo").mkdir()
    (tmp_path / "meteo" / "MIL_2025-07-07_2025-07-07.json").write_text((FIX / "meteo_mil_20250707.json").read_text())
    sch = D.schedule_rows(c, [2025])
    assert list(sch.columns) == D.SCHEDULE_COLUMNS and len(sch) == 6 and sch.postponed.sum() == 1
    assert sch.park.eq("MIL").all() and sch.roof.eq("retractable").all()
    first = sch[sch.date == "2025-07-07"].iloc[0]
    assert first.precip_mm is not None and abs(first.temp_f - 69.6) < 1.5          # weather at first pitch (mm feature)
    assert _NoNet.calls == 0
