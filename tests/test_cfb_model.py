"""CFB model reuse and team join (W2.12 AC35, AC38 smoke): the NFL football model
with CFB parameters, the post-season opt-out guard, DK <-> ESPN game matching
(with and without the alias table), and the walk-forward backtest on the
synthetic league."""
import json
import sys
from pathlib import Path

import pytest

from pipeline.sports import get
from pipeline.sports.cfb import backtest as B
from pipeline.sports.cfb import data as D
from pipeline.sports.cfb import model as CM
from pipeline.sports.cfb import teams as T

FIX = Path(__file__).parent / "fixtures" / "cfb"
sys.path.insert(0, str(FIX))
import synthetic_cfb as C  # noqa: E402


@pytest.fixture(scope="module")
def hist():
    return D.frame(C.history_rows())


def _players(hist, week=13):
    last = hist.drop_duplicates("player_id", keep="last")
    return [{"dk_player_id": str(r.player_id), "name": r.name, "team": r.team, "opp": C.TEAMS[C.TEAMS.index(r.team) ^ 1],
             "position": r.position, "status": "", "dk_avg": 10.0, "player_id": str(r.player_id), "salary": 5000}
            for r in last.itertuples() if r.position != "K"]


def test_registry_parameters():
    p = get("CFB")["projection"]
    assert p["half_life"] == 3 and p["default_implied"] == 27.5


def test_project_uses_cfb_defaults(hist):
    rows = CM.project(_players(hist), hist, {}, 2026, 13)
    assert rows and all(r["mean"] >= 0 for r in rows)
    qbs = sorted((r for r in rows if r["position"] == "QB"), key=lambda r: -r["mean"])
    assert qbs[0]["mean"] > 10
    with_ctx = CM.project(_players(hist), hist, {t: {"implied": 40.0, "opp": ""} for t in C.TEAMS}, 2026, 13)
    a = {r["dk_player_id"]: r["mean"] for r in rows}
    b = {r["dk_player_id"]: r["mean"] for r in with_ctx}
    assert sum(b.values()) > sum(a.values())


def test_opt_out_guard_in_postseason(hist):
    h = hist.copy()
    star = h[(h["position"] == "WR")].sort_values("dk_fp").iloc[-1]
    last_week = int(h["week"].max())
    h = h[~((h["player_id"] == star["player_id"]) & (h["week"] == last_week))]
    ps = _players(h)
    reg = {r["dk_player_id"]: r for r in CM.project(ps, h, {}, 2026, last_week + 1)}
    post = {r["dk_player_id"]: r for r in CM.project(ps, h, {}, 2026, last_week + 1, postseason=True)}
    k = str(star["player_id"])
    assert post[k].get("opt_out_risk") is True
    assert post[k]["mean"] == pytest.approx(reg[k]["mean"] * CM.OPT_OUT_MULT, rel=1e-6)
    assert sum(1 for r in post.values() if r.get("opt_out_risk")) < len(post) / 4


def _dk_games():
    return [{"key": f"{a}@{h}", "away": a, "home": h, "date": C.KICK[i].date().isoformat(),
             "time": C.KICK[i].strftime("%H:%M")} for i, (a, h, *_) in enumerate(C.GAMES)]


def test_team_join_synthetic():
    m = T.match_games(_dk_games(), D.events(C.scoreboard()))
    assert len(m) == 4
    assert m["ALPST@BETA"]["away"] == "ALP" and m["EPS@ZETU"]["home"] == "ZET"


def test_team_join_without_alias_table(monkeypatch):
    monkeypatch.setattr(T, "ALIASES", {})
    m = T.match_games(_dk_games(), D.events(C.scoreboard()))
    assert len(m) == 4


def test_team_join_real_scoreboard_sample():
    evs = D.events(json.loads((FIX / "espn_scoreboard_w13.json").read_text()))
    assert evs
    e = evs[0]
    g = {"key": "X@Y", "away": e["away"]["abbreviation"], "home": e["home"]["abbreviation"], "date": e["date"],
         "time": e.get("time")}
    assert T.match_games([g], evs)["X@Y"]["event_id"] == e["id"]


def test_ambiguous_or_unknown_game_unmatched():
    g = {"key": "QQQ@ZZZ", "away": "QQQ", "home": "ZZZ", "date": C.KICK[0].date().isoformat(), "time": "01:00"}
    assert T.match_games([g], D.events(C.scoreboard())) == {}


def test_backtest_runs_on_synthetic(hist):
    rep = B.run_all(hist, [2026], write=False)
    assert rep["sport"] == "CFB" and rep["scoring"]["verified"] is False
    assert rep["population"]["rows"] > 0
    assert "availability oracle" in rep["method"]
    assert rep["vegas_mode"]
    sb = rep["distribution"]["held_out"]["share_below"]
    assert 0.0 <= sb["0.1"] <= sb["0.9"] <= 1.0
