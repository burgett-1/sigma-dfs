"""Analyst, Wave 4b (MLB classic): independent checks, written from DK's rules and the plan,
not from the code under test. Fake network only; the local-only checks (owner CSV copies,
the history, the cache) read files and skip if absent; nothing is written outside tmp.

Bugs found are strict xfails: each marker goes when the bug is fixed (the test then passes).
Env-gated: SIGMA_A4B_BT=1 re-runs the full AC18 walk-forward (about 9 min)."""
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline import config, health, sim
from pipeline.sports import slots as SL

REPO = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures" / "mlb"
OWNER = REPO / "data" / ".devcache" / "dk" / "mlb"
HIST = REPO / "data" / "mlb" / "history"
CACHE = REPO / "data" / ".devcache" / "cache" / "mlb"
sys.path.insert(0, str(FIX))
sys.path.insert(0, str(Path(__file__).parent))

_hist_ok = pytest.mark.skipif(not (HIST / "player_games.csv.gz").exists(), reason="local history only")
_csv_ok = pytest.mark.skipif(not (OWNER / "mlb_2025-07-07.csv").exists(), reason="owner CSV copies are local-only")


# ── 1. Scoring: DK MLB classic rules, written out independently ──────────────
# DK client -> Help -> Rules & Scoring -> MLB (classic):
DK_HIT = {"single": 3, "double": 5, "triple": 8, "home_run": 10, "rbi": 2, "run": 2, "walk": 2, "hbp": 2, "sb": 5}
DK_PIT = {"ip": 2.25, "k": 2, "win": 4, "er": -2, "hit": -0.6, "walk": -0.6, "hbp": -0.6,
          "cg": 2.5, "cgso": 2.5, "no_hitter": 5}


def dk_hitter(b: dict) -> float:
    """From a raw StatsAPI `stats.batting` block (IBB are inside baseOnBalls)."""
    h, d, t, hr = (int(b.get(k, 0) or 0) for k in ("hits", "doubles", "triples", "homeRuns"))
    return (DK_HIT["single"] * (h - d - t - hr) + DK_HIT["double"] * d + DK_HIT["triple"] * t + DK_HIT["home_run"] * hr
            + DK_HIT["rbi"] * int(b.get("rbi", 0) or 0) + DK_HIT["run"] * int(b.get("runs", 0) or 0)
            + DK_HIT["walk"] * int(b.get("baseOnBalls", 0) or 0) + DK_HIT["hbp"] * int(b.get("hitByPitch", 0) or 0)
            + DK_HIT["sb"] * int(b.get("stolenBases", 0) or 0))


def dk_pitcher(p: dict) -> float:
    """From a raw StatsAPI `stats.pitching` block."""
    g = lambda k: int(p.get(k, 0) or 0)          # noqa: E731
    cg = g("completeGames") > 0
    pts = (DK_PIT["ip"] * g("outs") / 3 + DK_PIT["k"] * g("strikeOuts") + DK_PIT["win"] * g("wins")
           + DK_PIT["er"] * g("earnedRuns") + DK_PIT["hit"] * g("hits") + DK_PIT["walk"] * g("baseOnBalls")
           + DK_PIT["hbp"] * g("hitBatsmen"))
    if cg:
        pts += DK_PIT["cg"] + (DK_PIT["cgso"] if g("shutouts") > 0 else 0) + (DK_PIT["no_hitter"] if g("hits") == 0 else 0)
    return round(pts, 2)


def test_registry_mlb_v1_equals_dk_rules():
    from pipeline import sports
    sc = sports.get("MLB")["scoring"]
    h, p = sc["tables"]["hitter"]["per_stat"], sc["tables"]["pitcher"]["per_stat"]
    assert h == {"1b": 3, "2b": 5, "3b": 8, "hr": 10, "r": 2, "rbi": 2, "bb": 2, "hbp": 2, "sb": 5}
    assert abs(p["outs"] * 3 - DK_PIT["ip"]) < 1e-9 and p["k"] == 2 and p["w"] == 4 and p["er"] == -2
    assert p["h_allowed"] == p["bb_allowed"] == p["hbp_allowed"] == -0.6
    thr = {t["stat"]: (t["gte"], t["pts"]) for t in sc["tables"]["pitcher"]["thresholds"]}
    assert thr == {"cg": (1, 2.5), "sho": (1, 2.5), "nh": (1, 5)}
    assert sc["position_tables"] == {"P": "pitcher"} and sc["default_table"] == "hitter"
    assert sc["verified"] is False                                        # the owner flips it after the rules check
    k = sports.get("MLB")["kinds"]["classic"]
    assert [s["label"] for s in k["slots"]] == ["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF"]
    assert k["cap"] == 50000 and k["min_games"] == 2 and k["max_hitters_per_team"] == 5


def test_boxscore_scoring_matches_raw_statsapi_by_hand():
    """Every player of the real-format 777201 boxscore: our pipeline rows -> dk_points vs my own
    DK formula on the raw StatsAPI JSON (no shared code)."""
    from pipeline.sports import scoring
    from pipeline.sports.mlb import data as D
    doc = json.loads((FIX / "boxscore_777201.json").read_text())
    rows = pd.DataFrame(D.boxscore_rows(doc, {"game_pk": 777201, "season": 2025, "date": "2025-07-07",
                                               "status_code": "F", "venue": "American Family Field", "home": "MIL"}))
    rows["dk_fp"] = D.dk_points(rows, scoring.table_for("MLB", "OF"), scoring.table_for("MLB", "P"))
    n = 0
    for side in ("away", "home"):
        t = doc["teams"][side]
        for key, pl in t["players"].items():
            pid = int(pl["person"]["id"])
            st = pl.get("stats") or {}
            mine = rows[(rows.player_id == pid)]
            hr = mine[mine.role == "H"]
            if len(hr):
                assert abs(float(hr.dk_fp.iloc[0]) - dk_hitter(st.get("batting") or {})) < 0.005, (key, "H")
                n += 1
            pr = mine[mine.role == "P"]
            if len(pr):
                assert abs(float(pr.dk_fp.iloc[0]) - dk_pitcher(st.get("pitching") or {})) < 0.005, (key, "P")
                n += 1
            if pid in [int(x) for x in t.get("pitchers") or []]:
                assert len(pr) == 1                                       # every pitcher who appeared has a P row
    assert n >= 27


@pytest.mark.parametrize("stats,want", [
    ({"outs": 27, "strikeOuts": 9, "wins": 1, "hits": 0, "baseOnBalls": 1, "completeGames": 1, "shutouts": 1}, 20.25 + 18 + 4 - 0.6 + 10),
    ({"outs": 27, "strikeOuts": 5, "hits": 2, "earnedRuns": 0, "completeGames": 1, "shutouts": 1, "wins": 1}, 20.25 + 10 + 4 - 1.2 + 5),
    ({"outs": 17, "strikeOuts": 6, "hits": 4, "earnedRuns": 3, "baseOnBalls": 2, "hitBatsmen": 1}, 12.75 + 12 - 6 - 4.2),
])
def test_pitcher_lines_by_hand(stats, want):
    from pipeline.sports import scoring
    row = {"outs": stats.get("outs", 0), "k": stats.get("strikeOuts", 0), "w": stats.get("wins", 0),
           "er": stats.get("earnedRuns", 0), "h_allowed": stats.get("hits", 0), "bb_allowed": stats.get("baseOnBalls", 0),
           "hbp_allowed": stats.get("hitBatsmen", 0), "cg": stats.get("completeGames", 0), "sho": stats.get("shutouts", 0),
           "nh": int(stats.get("completeGames", 0) > 0 and stats.get("hits", 0) == 0)}
    assert abs(scoring.score(row, scoring.table_for("MLB", "P")) - want) < 1e-6
    assert abs(dk_pitcher(stats) - want) < 1e-6


def _norm(s):
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    for x in (".", "'", "-", ","):
        s = s.replace(x, " ")
    toks = [t for t in s.split() if t not in ("jr", "sr", "ii", "iii", "iv")]
    return " ".join(toks)


@_hist_ok
@_csv_ok
def test_independent_reconcile_avg_points_per_game():
    """My own join (not reconcile.py): each owner CSV's AvgPointsPerGame vs our 2025 mean of
    dk_fp over games played strictly before the CSV date, role from Roster Position (P = pitcher),
    names normalised, ambiguous names dropped. Aggregates only."""
    pg = pd.read_csv(HIST / "player_games.csv.gz", usecols=["season", "date", "player_id", "name", "role", "dk_fp"])
    pg = pg[pg.season == 2025]
    pg["key"] = pg["name"].map(_norm)
    amb = pg.groupby(["role", "key"]).player_id.nunique()
    amb = set(amb[amb > 1].index)
    rep = {}
    for f in ("mlb_2025-07-07.csv", "mlb_2025-07-08.csv", "mlb_2025-07-09.csv", "mlb_2025-07-07_late.csv"):
        day = f[4:14]
        d = pd.read_csv(OWNER / f)
        before = pg[pg.date.astype(str) < day]
        means = before.groupby(["role", "key"]).dk_fp.mean()
        gaps = []
        for _, r in d.iterrows():
            role = "P" if r["Roster Position"] == "P" else "H"
            k = (role, _norm(r["Name"]))
            if k in amb or k not in means.index:
                continue
            gaps.append(float(r["AvgPointsPerGame"]) - float(means[k]))
        g = np.abs(np.array(gaps))
        rep[f] = {"n": len(gaps), "within_0.25": round(float((g <= 0.25).mean()), 4), "mean_gap": round(float(np.mean(gaps)), 4)}
    tot_n = sum(v["n"] for v in rep.values())
    share = sum(v["within_0.25"] * v["n"] for v in rep.values()) / tot_n
    print("\nA4B reconcile", json.dumps(rep), "overall", round(share, 4))
    assert share >= 0.90 and tot_n > 2000


# ── 2. DK legality, adversarial (5 hitters per team, >= 2 games, cap, slots) ─
MLB_SLOTS = ["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF"]


def dk_legal(ps) -> tuple[bool, str]:
    """ps: [{id, positions, team, game, salary}]; returns (legal, reason)."""
    if len(ps) != 10 or len({p["id"] for p in ps}) != 10:
        return False, "size/dup"
    if sum(p["salary"] for p in ps) > 50000:
        return False, "cap"
    if len({p["game"] for p in ps}) < 2:
        return False, "games"
    if len({p["team"] for p in ps}) < 2:
        return False, "teams"
    c = {}
    for p in ps:
        if "P" not in p["positions"].split("/"):
            c[p["team"]] = c.get(p["team"], 0) + 1
    if c and max(c.values()) > 5:
        return False, "hitters"
    el = [set(p["positions"].split("/")) for p in ps]

    def fill(i, used):
        return i == 10 or any(j not in used and lab in el[i] and fill(i + 1, used | {j}) for j, lab in enumerate(MLB_SLOTS))
    return (True, "") if fill(0, frozenset()) else (False, "slots")


RULES = {"max_per_team": 10, "max_per_game": 10, "min_salary": 0, "field_min_salary": 0, "stack_rules": None}


def _rows_from_csv(path: Path, boost_team: str | None = None, boost_game: str | None = None, mult=3.0):
    d = pd.read_csv(path)
    rows = []
    for _, r in d.iterrows():
        gi = str(r["Game Info"])
        aw, rest = gi.split("@", 1)
        hm = rest.split(" ")[0]
        team = r["TeamAbbrev"]
        proj = max(float(r["AvgPointsPerGame"]), 0.5)
        hit = r["Roster Position"] != "P"
        if (boost_team and team == boost_team and hit) or (boost_game and f"{aw}@{hm}" == boost_game):
            proj *= mult
        rows.append({"draftable_id": int(r["ID"]), "name": f"x{int(r['ID'])}", "position": r["Roster Position"],
                     "team_dk": team, "opp_dk": hm if team == aw else aw, "competition_id": f"{aw}@{hm}",
                     "salary": int(r["Salary"]), "proj": proj, "mean": proj, "std_dev": proj * 0.9,
                     "own": 0.05 if (not hit and float(r["AvgPointsPerGame"]) < 8) else
                     float(r["Salary"]) / 500 + int(r["ID"]) % 7, "status": ""})       # as mlb_golden.mjs
    return rows


def _conv(pool, rows):
    pos = {r["draftable_id"]: r["position"] for r in rows}
    return lambda lu: [{"id": int(pool.ids[i]), "positions": pos[int(pool.ids[i])], "team": int(pool.team[i]),
                        "game": int(pool.game[i]), "salary": int(pool.sal[i])} for i in lu]


def _check_paths(rows, n_scores=25, field_n=400, seed=1):
    sp = SL.spec("MLB", "classic")
    pool = sim.build_pool(rows, "classic", sp)
    conv = _conv(pool, rows)
    scores = sim.sample_scores(pool, n_scores, np.random.default_rng(seed), {}).astype(np.float64)
    bad = []
    for sc in scores:
        lu = sim.best_lineup(sc, pool, RULES)
        assert lu is not None
        ok, why = dk_legal(conv(lu))
        if not ok:
            bad.append(("greedy", why))
        if sim.have_highs():
            ex = sim.exact_lineup(sc, pool, RULES, lu)
            ok, why = dk_legal(conv(ex))
            if not ok:
                bad.append(("milp", why))
    field = sim.sample_field(pool, field_n, np.random.default_rng(seed + 1), RULES)
    bad += [("field", dk_legal(conv(lu))[1]) for lu in field if not dk_legal(conv(lu))[0]]
    return bad, len(field), pool


def _two_game_rows(seed=3, dominate_game=0):
    """A 2-game slate where game 0 projects far above game 1: a single-game lineup (5 + 3 hitters
    and 2 pitchers of one game) is the unconstrained optimum, so >= 2 games must bind."""
    rng = np.random.default_rng(seed)
    rows, did = [], 5000
    for g in range(2):
        a, h = f"G{g}A", f"G{g}H"
        for team, opp in ((a, h), (h, a)):
            for pos in ["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF", "OF", "1B/OF"]:
                did += 1
                hit = pos != "P"
                proj = (12 if hit else 16) * (4.0 if g == dominate_game else 1.0) * rng.uniform(0.8, 1.2)
                rows.append({"draftable_id": did, "name": f"n{did}", "position": pos, "team_dk": team, "opp_dk": opp,
                             "competition_id": f"{a}@{h}", "salary": 4500 if hit else 7000, "proj": proj, "mean": proj,
                             "std_dev": proj * 0.3, "own": float(rng.uniform(1, 20)), "status": ""})
    return rows


def test_two_game_slate_single_game_temptation_greedy_milp_field():
    bad, nf, _ = _check_paths(_two_game_rows(), n_scores=30, field_n=300)
    assert bad == [], bad[:5]
    assert nf >= 285


def test_five_hitters_plus_two_pitchers_same_team_is_allowed():
    """DK counts hitters only: 2 P + 5 hitters from one team is legal and must not be blocked
    (over-constraint check) when it is the optimum."""
    rows = _two_game_rows(seed=4)
    sp = SL.spec("MLB", "classic")
    pool = sim.build_pool(rows, "classic", sp)
    pb = sp.bit("P")
    t = int(pool.team[0])
    sc = np.array([(100.0 if int(pool.team[i]) == t else 1.0) + (0 if pool.code[i] & pb else 0) for i in range(len(pool.mu))])
    lu = sim.exact_lineup(sc, pool, RULES, sim.best_lineup(sc, pool, RULES)) if sim.have_highs() else sim.best_lineup(sc, pool, RULES)
    same = [i for i in lu if int(pool.team[i]) == t]
    assert len(same) == 7 and sum(1 for i in same if not pool.code[i] & pb) == 5
    assert sim.rules_ok(list(lu), pool) and sim.rules_ok(list(lu), pool, stack=False)


@_csv_ok
@pytest.mark.parametrize("f,boost", [("mlb_2025-07-07_late.csv", "team"), ("mlb_2025-07-07.csv", "team"),
                                     ("mlb_2025-07-07_late.csv", "game")])
def test_real_csv_adversarial_paths_legal(f, boost):
    rows0 = _rows_from_csv(OWNER / f)
    t = sorted({r["team_dk"] for r in rows0})[0]
    g = sorted({r["competition_id"] for r in rows0})[0]
    rows = _rows_from_csv(OWNER / f, boost_team=t if boost == "team" else None, boost_game=g if boost == "game" else None)
    bad, nf, _ = _check_paths(rows, n_scores=15, field_n=300)
    assert bad == [], bad[:5]
    print(f"\nA4B {f} {boost}: field {nf}/300")


# ── 3. AC16 on a real slate: the template field with the runner's own rows ───
@_hist_ok
@_csv_ok
@pytest.mark.skipif(not (CACHE / "schedule").exists(), reason="cache is local-only")
def test_ac16_field_fill_and_templates_on_real_0707_main(tmp_path, monkeypatch):
    """The plan's AC16 (fill >= 95%, 100% legal, template shares within 3 points) on the real 07-07
    main slate with the runner's real projections and ownership (fake network, cached schedule)."""
    import synthetic_mlb as S
    from test_mlb_runner import _real_schedule, _run
    from pipeline import sports
    from pipeline.sports.mlb import data as D, model as M, runner as R
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    now = datetime(2025, 7, 7, 16, 0, tzinfo=timezone.utc)
    lobby = S.lobby_doc([{"dg": 130001, "gt": 2, "start_utc": datetime(2025, 7, 7, 22, 40, tzinfo=timezone.utc),
                          "count": 9, "tag": "Featured"}])
    net = S.FakeNet(lobby=lobby, csvs={130001: (OWNER / "mlb_2025-07-07.csv").read_text()},
                    schedules={"2025-07-07": _real_schedule("2025-07-07")},
                    forecast=S.forecast_doc(datetime(2025, 7, 7, 23, 0, tzinfo=timezone.utc)))
    pg, _ = D.load_history(HIST)
    r = S.history_ready(R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text))  # W4b-6: C4B-1 gate open (injected history)
    r.hist, r.hands = pg, M.load_hands(CACHE)
    r.schedule_hist = pd.read_csv(HIST / "schedule.csv.gz")
    r.S = 2000
    _run(r, now=now)
    rows = r.rows[130001]
    sp = SL.spec("MLB", "classic")
    pool = sim.build_pool(rows, "classic", sp)
    n = 2000
    rules = {**RULES, "field_min_salary": sp.field_min_salary}
    field = sim.sample_field(pool, n, np.random.default_rng(11), rules)
    pos = {int(x["draftable_id"]): x["position"] for x in rows}
    conv = lambda lu: [{"id": int(pool.ids[i]), "positions": pos[int(pool.ids[i])], "team": int(pool.team[i]),   # noqa: E731
                        "game": int(pool.game[i]), "salary": int(pool.sal[i])} for i in lu]
    legal = sum(dk_legal(conv(lu))[0] for lu in field)
    tpl = sports.get("MLB")["field_stack_templates"]
    got = {}
    for lu in field:
        k = sim.template_signature(lu, pool)
        got[k] = got.get(k, 0) + 1 / max(len(field), 1)
    worst = max(abs(got.get(k, 0) - v) for k, v in tpl.items())
    print(f"\nA4B AC16 real 07-07: fill {len(field)}/{n}, legal {legal}, worst template diff {worst:.4f}")
    # AC17 on the same real slate: builds (registry stack rules) vs late-swap-style DK-only fills
    pb = sp.bit("P")
    lus = sim._gen_chunk((pool, {**rules, "stack_rules": sp.stack_rules}, {}, 60, 17, sim.have_highs(), 0.0, 0.0))
    st4 = vs_own = 0
    for lu in lus:
        hit = [i for i in lu if not (int(pool.code[i]) & pb)]
        ps = [i for i in lu if int(pool.code[i]) & pb]
        st4 += int(max(np.bincount(pool.team[hit])) >= 4)
        vs_own += int(any(int(pool.opp[h]) == int(pool.team[q]) for h in hit for q in ps))
    print(f"A4B AC17 real 07-07: builds {len(lus)}, stack>=4 {st4}, hitter vs own P {vs_own}, "
          f"legal {sum(dk_legal(conv(lu))[0] for lu in lus)}")
    assert legal == len(field)
    assert len(field) >= 0.95 * n
    assert worst <= 0.03
    assert len(lus) >= 50 and st4 >= 0.9 * len(lus) and vs_own == 0 and all(dk_legal(conv(lu))[0] for lu in lus)


# ── 4. AC18 no-leak: a day's model inputs do not depend on anything on or after that day ──
def _sides_for_day(pg, gm, day, hands, scramble_day=False):
    from pipeline.sports.mlb import backtest as B, model as M
    B._BASE_CACHE.clear()                # retest (A4BR-3): the cache key is (day, len(h)), the same for the
    h = pg.copy()                        # scrambled history, so without this the baseline check is vacuous
    g = gm.copy()
    if scramble_day:                     # the day's and later outcomes are scrambled (lineups / starters kept)
        fut = h["date"].astype(str) >= day
        for c in ("pa", "h", "1b", "2b", "3b", "hr", "r", "rbi", "bb", "hbp", "sb", "so", "outs", "h_allowed",
                  "er", "bb_allowed", "k", "w", "dk_fp", "bf", "team_runs"):
            if c in h:
                h.loc[fut, c] = h.loc[fut, c].sample(frac=1.0, random_state=1).to_numpy()
        gf = g["date"].astype(str) >= day
        for c in ("away_runs", "home_runs", "temp_f", "wind_mph", "precip_mm"):
            if c in g:
                g.loc[gf, c] = g.loc[gf, c].sample(frac=1.0, random_state=2).to_numpy()
    F = M.Features(h, day, hands)
    R = M.Rates(F, M.savant_priors(CACHE, int(day[:4])), int(day[:4]))
    R.set_weather_norm(g)
    todays = gm[gm["date"].astype(str) == day]            # today's context (weather, park) from the real games
    st = pg[(pg.role == "H") & (pg.starter == 1) & pg.order.between(1, 9)]
    spr = pg[(pg.role == "P") & (pg.starter == 1)]
    out = {}
    for gg in todays.to_dict("records")[:6]:
        pk = int(gg["game_pk"])
        hs, ps = st[st.game_pk == pk], spr[spr.game_pk == pk]
        lu = {t: [int(x) for x in grp.sort_values("order")["player_id"]] for t, grp in hs.groupby("team")}
        sps = {t: int(grp["player_id"].iloc[0]) for t, grp in ps.groupby("team")}
        if len(sps) != 2 or any(len(lu.get(t, [])) != 9 for t in (gg["away"], gg["home"])):
            continue
        sd = B._sides(R, F, B.game_context(gg), lu, sps, gg["away"], gg["home"])
        out[pk] = {t: [np.asarray(x, float) for x in v] for t, v in sd.items()}
        out[pk]["base"] = [B._base_h(F, p, i + 1) for t in (gg["away"], gg["home"]) for i, p in enumerate(lu[t])]
        out[pk]["base_p"] = [B._base_p(F, sps[t]) for t in (gg["away"], gg["home"])]
    return out, R


@_hist_ok
@pytest.mark.parametrize("day", ["2025-08-12", "2026-06-02"])
def test_ac18_walk_forward_inputs_ignore_the_day_and_future(day):
    from pipeline.sports.mlb import data as D, model as M
    pg, gm = D.load_history(HIST)
    hands = M.load_hands(CACHE)
    a, Ra = _sides_for_day(pg, gm, day, hands)
    b, Rb = _sides_for_day(pg, gm, day, hands, scramble_day=True)
    assert a and set(a) == set(b)
    for pk in a:
        for k in a[pk]:
            if k in ("base", "base_p"):
                assert np.allclose(a[pk][k], b[pk][k]), (pk, k)
                continue
            for x, y in zip(a[pk][k], b[pk][k]):
                assert np.allclose(x, y), (pk, k)
    assert np.allclose(Ra.wx_norm, Rb.wx_norm) and np.allclose(Ra.sub_q, Rb.sub_q)
    assert {k: tuple(v) for k, v in Ra.parks.items()} == {k: tuple(v) for k, v in Rb.parks.items()}


def test_savant_priors_are_prior_season_only(tmp_path):
    from pipeline.sports.mlb import model as M
    (tmp_path / "savant").mkdir()
    doc = lambda xw: {"rows": [{"player_id": 1, "est_woba": xw, "pa": 400}, {"player_id": 2, "est_woba": 0.3, "pa": 400}]}   # noqa: E731
    src = (CACHE / "savant" / "expected_statistics_batter_2025.json")
    if not src.exists():
        pytest.skip("savant cache local-only")
    (tmp_path / "savant" / "expected_statistics_batter_2026.json").write_text(src.read_text())
    assert M.savant_priors(tmp_path, 2026) == {}                         # the current season's board is never used
    (tmp_path / "savant" / "expected_statistics_batter_2025.json").write_text(src.read_text())
    assert len(M.savant_priors(tmp_path, 2026)) > 100
    del doc


@_hist_ok
@pytest.mark.skipif(os.environ.get("SIGMA_A4B_BT") != "1", reason="full AC18 re-run: SIGMA_A4B_BT=1 (about 9 min)")
def test_ac18_full_rerun_and_my_own_metrics():
    """Re-runs the full walk-forward (seed 17, S = 300), recomputes every ratio with my own code
    from the per-row records, compares them with the Builder's audit_after.json, and recomputes
    the hitter / pitcher / K baselines independently (my own trailing means)."""
    from pipeline.sports.mlb import backtest as B, data as D, model as M
    pg, gm = D.load_history(HIST)
    cache = os.environ.get("SIGMA_A4B_REC")                      # a scratch pickle of the records (outside the repo)
    if cache and Path(cache).exists():
        rec = pd.read_pickle(cache)
    else:
        rec = B.walk_forward(pg, gm, seasons=(2025, 2026), n=300, hands=M.load_hands(CACHE), cache_dir=CACHE)
        if cache:
            pd.to_pickle(rec, cache)
    H, P, T = rec["H"], rec["P"], rec["T"]
    rm = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))   # noqa: E731
    ma = lambda a, b: float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))           # noqa: E731
    mine = {"n": [len(H), len(P), len(T)], "hitter": rm(H.pred, H.y) / rm(H.base, H.y), "pitcher": rm(P.pred, P.y) / rm(P.base, P.y),
            "k": ma(P.k_pred, P.k) / ma(P.k_base, P.k), "runs": ma(T.pred, T.y) / ma(T.base, T.y),
            "h_bias": float((H.pred - H.y).mean())}
    for s in (2025, 2026):
        h, p, t = H[H.season == s], P[P.season == s], T[T.season == s]
        mine[str(s)] = {"hitter": rm(h.pred, h.y) / rm(h.base, h.y), "pitcher": rm(p.pred, p.y) / rm(p.base, p.y),
                        "k": ma(p.k_pred, p.k) / ma(p.k_base, p.k), "runs": ma(t.pred, t.y) / ma(t.base, t.y)}
    # truth check: y is the DK starter's own line from the history
    st = pg[(pg.role == "H") & (pg.starter == 1)]
    truth = st.groupby([st.date.astype(str), st.player_id]).dk_fp.apply(lambda v: sorted(round(float(x), 2) for x in v))
    smp = H.sample(500, random_state=3)
    assert all(round(y, 2) in truth.loc[(str(d), int(p))] for d, p, y in zip(smp.date, smp.pid, smp.y))
    # my own baseline: last 30 starts before the day, shrunk (k=10) to the league starter mean
    hs = pg[(pg.role == "H") & (pg.starter == 1)].sort_values(["date", "game_pk"])
    mb = []
    for day, grp in H.groupby("date"):
        prev = hs[hs.date.astype(str) < day]
        lg = prev.dk_fp.mean()
        tail = prev.groupby("player_id").dk_fp.apply(lambda s: (s.tail(30).sum() + 10 * lg) / (min(len(s), 30) + 10))
        mb.append(grp.pid.map(tail).fillna(lg))
    mine["hitter_unadjusted_base_rmse"] = rm(pd.concat(mb).loc[H.index], H.y)
    aud = json.loads((REPO / "data" / ".devcache" / "w4b" / "B9d" / "audit_after.json").read_text())["metrics"]["all"]
    print("\nA4B AC18", json.dumps(mine, default=float), "builder", json.dumps({k: aud[k].get("ratio") for k in aud}))
    out = os.environ.get("SIGMA_A4B_OUT")
    if out:
        Path(out).write_text(json.dumps(mine, default=float, indent=1))
    assert abs(mine["hitter"] - aud["hitter"]["ratio"]) < 0.0005 and abs(mine["pitcher"] - aud["pitcher"]["ratio"]) < 0.0005
    assert abs(mine["k"] - aud["pitcher"]["k_ratio"]) < 0.0005 and abs(mine["runs"] - aud["team_runs"]["ratio"]) < 0.0005


# ── 5. Odds (OA-2m): key isolation, no real calls, labels, the market join ────
def test_mlb_code_never_reads_odds_api_key():
    import re
    for p in list((REPO / "pipeline" / "sports" / "mlb").glob("*.py")) + [REPO / "pipeline" / "odds_budget.py"]:
        code = "\n".join(ln for ln in p.read_text().splitlines() if not ln.strip().startswith("#"))
        code = re.sub(r'"""[\s\S]*?"""', "", code)
        assert "ODDS_API_KEY" not in code, p.name


def test_nba_key_alone_sends_no_mlb_odds_request(tmp_path, monkeypatch):
    from pipeline import odds_budget as OB
    from test_mlb_runner import _two_game_setup, _runner, _run
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("ODDS_API_KEY", "nba-only-key")
    monkeypatch.delenv("SIGMA_ODDS_KEY_MLB", raising=False)
    calls = []
    r = _runner(_two_game_setup(), tmp_path)
    r.odds_get = lambda url: calls.append(url) or ([], {})
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("real request")))
    _run(r)
    assert calls == [] and not list((tmp_path / "data").rglob("odds_ledger.json"))
    meta = json.loads((tmp_path / "data" / "mlb" / "meta.json").read_text())
    assert meta["market"] == OB.NO_MARKET == "model totals (no market)"


def _series_events(today, tomorrow):
    mk = lambda i, d, tot: {"id": i, "home_team": "Boston Red Sox", "away_team": "New York Yankees",   # noqa: E731
                            "commence_time": d, "bookmakers": [{"markets": [{"key": "totals", "outcomes": [
                                {"name": "Over", "point": tot}]}]}]}
    return [mk("today", today, 9.5), mk("tomorrow", tomorrow, 2.5)]


def _series_runner(tmp_path, monkeypatch):
    from test_mlb_runner import _two_game_setup, _runner, _run, T1
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", "k")
    calls = []
    ev = _series_events(T1.isoformat(), (T1 + timedelta(days=1)).isoformat())

    def fake(url):
        calls.append(url)
        if "/events/" in url:
            return {"bookmakers": []}, {"x-requests-last": "1"}
        return ev, {"x-requests-last": "2"}
    r = _runner(_two_game_setup(), tmp_path)
    r.odds_get = fake
    _run(r)
    return r, calls


def test_market_line_is_todays_game_in_a_series(tmp_path, monkeypatch):
    r, _ = _series_runner(tmp_path, monkeypatch)
    mk = [c["market"] for c in r.ctx.values() if c.get("market")]
    assert mk and all(m["total"] == 9.5 for m in mk), [m["total"] for m in mk]


def test_k_props_only_for_slate_games(tmp_path, monkeypatch):
    _, calls = _series_runner(tmp_path, monkeypatch)
    props = [u for u in calls if "/events/" in u]
    assert props and all("/events/today/" in u for u in props), props


def test_odds_http_error_never_puts_the_key_in_health(tmp_path, monkeypatch):
    import requests
    from pipeline.sports.mlb import runner as R
    from test_mlb_runner import _two_game_setup, _runner, _run
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    key = "abcdef0123456789abcdef0123456789"
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", key)

    def fake_get(url, **kw):
        resp = requests.Response()
        resp.status_code, resp.url, resp.reason = 401, url, "Unauthorized"
        return resp
    monkeypatch.setattr(requests, "get", fake_get)
    r = _runner(_two_game_setup(), tmp_path)
    r.odds_get = R._odds_get
    _run(r)
    published = "".join(p.read_text() for p in (tmp_path / "data").rglob("*.json"))   # the files the site serves
    assert "apiKey=" in json.dumps(health.snapshot("MLB")) or "apiKey=" in published   # the error did happen
    assert key[:4] not in published and key[:4] not in json.dumps(health.snapshot("MLB"))


# ── 6. draftkings.py: the learned-game-type path is MLB-only ────────────────
@pytest.mark.parametrize("sport", ["NBA", "NFL", "NHL", "GOLF", "MMA", "NAS", "CFB"])
def test_no_other_sport_learns_game_types(sport):
    from pipeline import sports
    assert not sports.get(sport).get("game_type_names")
    src = (REPO / "pipeline" / "sources" / "draftkings.py").read_text()
    assert src.count("_learn_game_type(") == 2 and "if gcfg is None and names_map:" in src


# ── 7. Privacy: nothing written to the owner's folders by these tests ────────
def test_mlb_fixtures_hold_no_real_dk_ids():
    owner_ids = set()
    for f in OWNER.glob("mlb_*.csv") if OWNER.exists() else []:
        owner_ids |= set(pd.read_csv(f)["ID"].astype(str))
    if not owner_ids:
        pytest.skip("owner CSV copies local-only")
    for p in list(FIX.rglob("*")) + [REPO / "tests" / "fixtures" / "sports" / "conformance_w4b.json"]:
        if p.is_file():
            txt = p.read_text(errors="ignore")
            import re
            toks = set(re.findall(r"(?<![0-9])[0-9]{8}(?![0-9])", txt))
            hits = toks & owner_ids
            assert not hits, (p.name, len(hits))


# ── 8. AC11 opt% timing and AC10 with the post-B9d MLB project duration ──────
def test_ac11_fifteen_game_opt_under_20s(tmp_path, monkeypatch):
    """AC11's second clause (opt% < 20 s at opt_sims 600), not reported by the Builder."""
    import time
    import synthetic_mlb as SY
    from test_mlb_runner import _two_game_setup, _runner
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    teams = SY.TEAMS
    t0 = SY.NOW + timedelta(hours=7)
    games = [(teams[2 * i], teams[2 * i + 1], t0 + timedelta(minutes=10 * i)) for i in range(15)]
    sg = [{"pk": 5000 + i, "away": a, "home": h, "start_utc": t,
           "probable": {a: f"{a[0] + a[1:].lower()} SP A", h: f"{h[0] + h[1:].lower()} SP B"}}
          for i, (a, h, t) in enumerate(games)]
    r = _runner(_two_game_setup(games=games, sched_games=sg), tmp_path, hist=SY.history(teams=tuple(SY.TEAMS)))
    r.S = 10000
    for job in ("lobby", "salaries", "context", "project"):
        getattr(r, job)(SY.NOW)
    from test_mlb_sim import best_of        # A4B-1 fix: at most 3 runs while >= 20 s (shared-machine load)
    res = []
    times = best_of(lambda: res.append(r.opt(SY.NOW, 501)))
    assert isinstance(res[-1], dict)
    print(f"\nA4B AC11 15-game opt: {', '.join(f'{t:.1f}' for t in times)} s")
    assert min(times) < 20.0


@pytest.mark.parametrize("project_s", [13, 22])
def test_ac10_nba_gap_with_measured_mlb_project(tmp_path, project_s):
    """The Builder's AC10 stub gives MLB project 13 s (pre-B9d); the measured 15-game project is
    17-22 s. The NBA gap must still be <= interval + 5 s."""
    from pipeline import scheduler as SCH
    from tests.test_scheduler import Clock, StubRunner
    clock = Clock()
    day = datetime(2027, 4, 10, 16, 0, tzinfo=timezone.utc)
    durs = {"lobby": 3, "salaries": 4, "context": 5, "project": 6, "opt": 9, "history": 12, "live": 7}
    mlb_durs = {"lobby": 3, "salaries": 6, "context": 8, "project": project_s, "opt": 18, "history": 5}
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
    print(f"\nA4B AC10 project {project_s}s: max NBA gap {gap}, MLB project runs {mlb.count('project')}")
    assert gap <= 65.0 and "project" in mlb


# ═════════════════════════════════════════════════════════════════════════════
# Analyst retest (Wave 4b rework, Builder-4b-4). Fake network only, tmp only.
# ═════════════════════════════════════════════════════════════════════════════
RT_KEY = "5f0e9c2a7b3d41e8a6c90b1d2e3f4a5b"          # a made-up 32-hex key


def _key_frags(text: str, key: str = RT_KEY, n: int = 6) -> list[str]:
    """Every n-character piece of the key that occurs in text (none may)."""
    return sorted({key[i:i + n] for i in range(len(key) - n + 1) if key[i:i + n] in text})


def _odds_errors(url: str):
    """The request failures the odds paths can see, built the way requests builds them, so their
    text holds the URL (and the key) exactly as in production."""
    import requests
    from urllib3.exceptions import MaxRetryError, NewConnectionError, ConnectTimeoutError
    path = url.split("the-odds-api.com", 1)[-1]
    resp = requests.Response()
    resp.status_code, resp.url, resp.reason = 401, url, "Unauthorized"
    try:
        resp.raise_for_status()
    except requests.HTTPError as e:
        http = e
    mre = lambda why: MaxRetryError(None, path, why)                               # noqa: E731
    conn = requests.ConnectionError(mre(NewConnectionError(None, "Failed to establish a new connection")), request=None)
    tout = requests.ConnectTimeout(mre(ConnectTimeoutError(None, f"Connection to host timed out. url={url}")))
    retry = requests.exceptions.RetryError(mre(OSError("too many 429 error responses")))
    try:
        try:
            raise http
        except requests.HTTPError as inner:
            raise RuntimeError(f"wrapped {inner!r}") from inner                    # chained, repr inside
    except RuntimeError as e:
        chained = e
    return {"http401": http, "conn": conn, "timeout": tout, "retry": retry, "chained": chained,
            "read_timeout": requests.ReadTimeout(f"HTTPSConnectionPool(host='api.the-odds-api.com', port=443): "
                                                 f"Read timed out. (read timeout=20) {path}")}


def _all_text(exc) -> str:
    import traceback
    return " ".join([str(exc), repr(exc), "".join(traceback.format_exception(exc))])


@pytest.mark.parametrize("kind", ["http401", "conn", "timeout", "retry", "chained", "read_timeout", "json"])
def test_retest_nba_odds_errors_never_carry_the_key(kind, monkeypatch, caplog):
    """A4B-4 (NBA security exception): odds_api._get on every failure kind: the raised error's
    str / repr / formatted traceback, the published health and every log record hold no 6-char
    piece of the key."""
    import logging
    import requests
    from pipeline import markets
    from pipeline.sources import odds_api

    class Sess:
        def get(self, url, params=None, timeout=None):
            full = requests.Request("GET", url, params=params).prepare().url
            if kind == "json":
                resp = requests.Response()
                resp.status_code, resp.url, resp._content = 200, full, b"<html>not json</html>"
                return resp
            raise _odds_errors(full)[kind]
    monkeypatch.setattr(odds_api, "session", lambda: Sess())
    caplog.set_level(logging.DEBUG)
    with pytest.raises(Exception) as ei:
        odds_api.game_lines(RT_KEY)
    assert not _key_frags(_all_text(ei.value)), _all_text(ei.value)
    monkeypatch.setenv("ODDS_API_KEY", RT_KEY)
    now = datetime(2027, 1, 10, 18, 0, tzinfo=timezone.utc)
    st = {"markets": {"day": now.date().isoformat(), "games": [{"event_id": "ev1", "home": "BOS", "away": "NYY"}]}}
    markets.refresh(st, now, {"BOS", "NYY"}, lambda *a: True)
    snap = json.dumps(health.snapshot())
    assert "Sharp lines" in snap and not _key_frags(snap), snap
    logs = " ".join(r.getMessage() for r in caplog.records)
    assert not _key_frags(logs) and not _key_frags(json.dumps(st, default=str))


@pytest.mark.parametrize("kind", ["http401", "conn", "timeout", "retry", "chained", "read_timeout"])
def test_retest_mlb_odds_errors_never_reach_published_files(kind, tmp_path, monkeypatch, caplog):
    """A4B-4 (MLB): the runner's real `_odds_get` with requests failing every way; nothing under
    the data dir (meta, state, ledger: the whole dir is pushed), health or the log holds a piece
    of SIGMA_ODDS_KEY_MLB. Also the raised OddsError itself."""
    import logging
    import requests
    from pipeline.sports.mlb import runner as R
    from pipeline import odds_budget as OB
    from test_mlb_runner import _two_game_setup, _runner, _run
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", RT_KEY)
    sent = []

    def boom(url, **kw):
        sent.append(url)
        raise _odds_errors(url)[kind]
    monkeypatch.setattr(requests, "get", boom)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(OB.OddsError) as ei:
        R._odds_get(f"{OB.BASE}/sports/baseball_mlb/odds?regions=us&apiKey={RT_KEY}")
    assert not _key_frags(_all_text(ei.value))
    r = _runner(_two_game_setup(), tmp_path)
    r.odds_get = R._odds_get
    _run(r)
    assert sent and RT_KEY in sent[-1]                                    # the failure really happened
    files = " ".join(p.read_text(errors="ignore") for p in tmp_path.rglob("*") if p.is_file())
    snap = json.dumps(health.snapshot("MLB"))
    assert "Odds API (MLB)" in snap and not _key_frags(snap), snap
    assert not _key_frags(files) and not _key_frags(" ".join(r.getMessage() for r in caplog.records))


@pytest.mark.parametrize("kind", ["http401", "conn", "timeout", "retry", "chained"])
def test_retest_mma_odds_errors_scrubbed_by_health(kind, tmp_path, monkeypatch):
    """A4B-4 (MMA, frozen code): `_odds_api` passes the raw exception to health.fail; the
    central scrub must remove every piece of SIGMA_ODDS_KEY_INDIVIDUAL from health and from
    the published files."""
    from pipeline.sports.mma import runner as MR
    from pipeline.sports.mma import data as MD
    monkeypatch.setenv("SIGMA_ODDS_KEY_INDIVIDUAL", RT_KEY)

    def boom(url, **kw):
        raise _odds_errors(url)[kind]
    r = MR.MMARunner(data_dir=tmp_path / "data", get_json=boom, get_text=lambda u: "")
    assert MD.ODDS_API_URL.format(key=RT_KEY).endswith(RT_KEY)
    with health.scope("MMA"):
        assert r._odds_api(datetime(2027, 1, 10, 18, 0, tzinfo=timezone.utc)) == {}
        snap = json.dumps(health.snapshot("MMA"))
    files = " ".join(p.read_text(errors="ignore") for p in tmp_path.rglob("*") if p.is_file())
    assert "Odds API (MMA)" in snap and not _key_frags(snap) and not _key_frags(files), snap


def test_retest_health_scrub_is_neutral_without_keys(monkeypatch):
    """The scrub changes nothing in text that holds no key (with every odds-key env var set to a
    value that is not in the text), and the 160-char cut is the same as before."""
    for env in ("ODDS_API_KEY", "SIGMA_ODDS_KEY_MLB", "SIGMA_ODDS_KEY_INDIVIDUAL"):
        monkeypatch.setenv(env, RT_KEY[::-1] + env)
    rng = np.random.default_rng(4)
    alphabet = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-.:/?&=%#'\"()[]{},;+*")
    texts = ["", "12 bouts", "lineups confirmed 1/8 teams", "1209/1800 credits this month", "x" * 400,
             "429 Client Error: Too Many Requests for url: https://statsapi.mlb.com/api/v1/schedule?date=2027-07-07",
             "key=value&other=1", "monkey=3", "turnkey=on"]
    texts += ["".join(rng.choice(alphabet, size=int(rng.integers(1, 300)))) for _ in range(3000)]
    texts = [t for t in texts if "apikey=" not in t.lower() and "api_key=" not in t.lower()]
    with health.scope("RT"):
        for i, t in enumerate(texts):
            health.ok(f"s{i}", t)
            health.fail(f"f{i}", t)
        snap = health.snapshot("RT")
    for i, t in enumerate(texts):
        assert snap[f"s{i}"]["detail"] == str(t)[:160] == snap[f"f{i}"]["detail"]


def test_retest_nba_retry_warning_puts_the_key_in_the_log(monkeypatch, caplog):
    """NEW (A4BR-1, pre-existing, local log only): the shared session's urllib3 Retry logs
    'Retrying (...) after connection broken by ...: <url>' at WARNING (not DEBUG) on a broken
    connection, and the URL holds apiKey. run.py / live.py log at INFO into
    ~/Library/Logs/sigma-dfs.log, so a dropped connection writes the NBA key (and the MMA key,
    same session) into that local log. No socket is opened: the pool's request is faked."""
    import logging
    import socket
    import urllib3
    from urllib3 import connectionpool
    from urllib3.exceptions import ProtocolError
    from pipeline import http as H
    from pipeline.sources import odds_api
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: (_ for _ in ()).throw(AssertionError("socket")))
    monkeypatch.setattr(urllib3.util.connection, "create_connection",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("socket")))
    monkeypatch.setattr(connectionpool.HTTPConnectionPool, "_make_request",
                        lambda self, conn, method, url, **kw: (_ for _ in ()).throw(
                            ProtocolError("Connection aborted.", ConnectionResetError(54, "reset"))))
    monkeypatch.setattr(urllib3.util.retry.Retry, "sleep", lambda self, response=None: None)
    monkeypatch.setattr(odds_api, "BASE", "https://127.0.0.1:9/v4/sports/basketball_nba")
    monkeypatch.setattr(H, "_session", None)
    caplog.set_level(logging.INFO)
    with pytest.raises(odds_api.OddsAPIError) as ei:
        odds_api.game_lines(RT_KEY)
    monkeypatch.setattr(H, "_session", None)
    assert not _key_frags(str(ei.value))                         # the raised error is clean (A4B-4 holds)
    warn = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING and r.name.startswith("urllib3")]
    assert warn, "no retry warning"
    # W4b-5 (Builder edit, logged): was pytest.xfail on a key fragment; A4BR-1 fixed (health.ScrubFilter)
    assert not any(_key_frags(m) for m in warn), warn


def test_retest_mlb_odds_get_has_no_retry_log(monkeypatch, caplog):
    """MLB's `_odds_get` uses a plain requests.get (no Retry adapter): a broken connection is
    not retried and nothing with the key is logged."""
    import logging
    import socket
    import urllib3
    from urllib3 import connectionpool
    from urllib3.exceptions import ProtocolError
    from pipeline.sports.mlb import runner as R
    from pipeline import odds_budget as OB
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: (_ for _ in ()).throw(AssertionError("socket")))
    monkeypatch.setattr(urllib3.util.connection, "create_connection",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("socket")))
    monkeypatch.setattr(connectionpool.HTTPConnectionPool, "_make_request",
                        lambda self, conn, method, url, **kw: (_ for _ in ()).throw(
                            ProtocolError("Connection aborted.", ConnectionResetError(54, "reset"))))
    caplog.set_level(logging.DEBUG)
    with pytest.raises(OB.OddsError) as ei:
        R._odds_get(f"https://127.0.0.1:9/v4/sports/baseball_mlb/odds?regions=us&apiKey={RT_KEY}")
    assert not _key_frags(_all_text(ei.value))
    assert not [r for r in caplog.records if r.levelno >= logging.INFO and _key_frags(r.getMessage())]


def _ctx_game(pk, away, home, start, gdate=None):
    g = {"game_pk": pk, "away": away, "home": home, "dk_start_utc": start.isoformat() if start else None}
    if gdate:
        g["game_date_utc"] = gdate.isoformat()
    return g


def _ev(eid, away, home, t, total=8.5):
    from pipeline.sports.mlb import runner as R
    return {"id": eid, "away": R._TEAM_NAMES[away], "home": R._TEAM_NAMES[home], "commence": t.isoformat(),
            "total": total, "away_runs": total / 2, "home_runs": total / 2}


def test_retest_match_lines_doubleheader_series_and_window():
    """A4B-2: a doubleheader's two games each get their own event (whatever the listing order);
    a lone game 2 gets game 2's event; tomorrow's game of the series, the reverse fixture, an
    event without a total and an event 3 h + 1 s away never match; StatsAPI gameDate is the
    fallback start; each event serves one game."""
    from pipeline.sports.mlb.runner import match_lines
    d = datetime(2027, 7, 10, 17, 5, tzinfo=timezone.utc)          # 1:05 PM ET game 1
    g2 = d + timedelta(hours=5, minutes=35)                          # 6:40 PM ET game 2
    ev = [_ev("tomorrow", "NYY", "BOS", d + timedelta(days=1), 2.5), _ev("g2", "NYY", "BOS", g2, 7.5),
          _ev("rev", "BOS", "NYY", d, 1.5), _ev("g1", "NYY", "BOS", d, 9.5)]
    ctx = {"1": _ctx_game(1, "NYY", "BOS", d), "2": _ctx_game(2, "NYY", "BOS", g2)}
    m = match_lines(ctx, ev)
    assert {c: ln["id"] for c, ln in m.items()} == {"1": "g1", "2": "g2"}
    assert {c: ln["id"] for c, ln in match_lines(ctx, ev[::-1]).items()} == {"1": "g1", "2": "g2"}
    assert {c: ln["id"] for c, ln in match_lines({"2": ctx["2"]}, ev).items()} == {"2": "g2"}
    # game 2 delayed by rain: DK start unchanged, the event's commence moved 2 h later: still game 2's
    late = [_ev("g1", "NYY", "BOS", d), _ev("g2", "NYY", "BOS", g2 + timedelta(hours=2))]
    assert {c: ln["id"] for c, ln in match_lines(ctx, late).items()} == {"1": "g1", "2": "g2"}
    # only tomorrow's game listed: no line for today
    assert match_lines({"1": ctx["1"]}, [ev[0]]) == {}
    # the 3 h window, both sides
    edge = lambda s: _ev("e", "NYY", "BOS", d + timedelta(seconds=s))   # noqa: E731
    assert match_lines({"1": ctx["1"]}, [edge(3 * 3600)]) and match_lines({"1": ctx["1"]}, [edge(-3 * 3600)])
    assert not match_lines({"1": ctx["1"]}, [edge(3 * 3600 + 1)]) and not match_lines({"1": ctx["1"]}, [edge(-3 * 3600 - 1)])
    # no total: skipped, the next nearest (inside the window) is used
    nt = dict(_ev("nt", "NYY", "BOS", d), total=None)
    assert match_lines({"1": ctx["1"]}, [nt, _ev("ok", "NYY", "BOS", d + timedelta(hours=1))])["1"]["id"] == "ok"
    # gameDate fallback when the DK start is absent
    fb = {"1": _ctx_game(1, "NYY", "BOS", None, gdate=g2)}
    assert match_lines(fb, ev)["1"]["id"] == "g2"
    # one event, two slate games of the same teams 1 h apart (bad data): one game only
    two = {"1": _ctx_game(1, "NYY", "BOS", d), "2": _ctx_game(2, "NYY", "BOS", d + timedelta(hours=1))}
    assert list(match_lines(two, [_ev("g1", "NYY", "BOS", d)])) == ["1"]


def test_retest_market_month_with_doubleheaders_and_failures(tmp_path, monkeypatch):
    """A4B-3 under a harder month than the Builder's: 16 slate games a day with a doubleheader
    every day, a week of events listed, the context job every 5 minutes, and every 9th call
    failing (HTTP error; a failed call still costs its estimate). Credits stay <= 1,800 with
    margin; props never exceed one call per slate game per day; no call for a game that has
    started or starts on another day."""
    from pipeline import odds_budget as OB
    from pipeline.sports.mlb import runner as R
    from test_mlb_runner import _two_game_setup, _runner
    import synthetic_mlb as SY
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", "k")
    teams = SY.TEAMS
    r = _runner(_two_game_setup(), tmp_path)
    led = OB.Ledger(r.P.state / "odds_ledger.json", "MLB")
    calls = {"lines": 0, "props": 0, "n": 0}
    props_ids: dict = {}
    clock = {}

    def slate(day0):
        g = [(teams[2 * i], teams[2 * i + 1], day0 + timedelta(minutes=10 * i)) for i in range(15)]
        g.append((teams[0], teams[1], day0 - timedelta(hours=6)))              # doubleheader: game 1 at 1:05 PM ET
        return g

    def fake(url):
        calls["n"] += 1
        now = clock["now"]
        if "/events/" in url:
            calls["props"] += 1
            eid = url.split("/events/")[1].split("/")[0]
            props_ids.setdefault((now.astimezone(R.ET).date(), eid), 0)
            props_ids[(now.astimezone(R.ET).date(), eid)] += 1
            start = clock["starts"][eid]
            assert start > now and start.astimezone(R.ET).date() == now.astimezone(R.ET).date(), (eid, now)
            if calls["n"] % 9 == 0:
                raise OB.OddsError("500 Server Error for url: x?apiKey=***")
            return {"bookmakers": []}, {"x-requests-last": "1"}
        calls["lines"] += 1
        if calls["n"] % 9 == 0:
            raise OB.OddsError("500 Server Error for url: x?apiKey=***")
        ev = []
        for dd in range(-1, 6):
            for i, (a, h, t) in enumerate(slate(clock["day0"] + timedelta(days=dd))):
                eid = f"{(t.date())}-{i}"
                clock["starts"][eid] = t
                ev.append({"id": eid, "home_team": R._TEAM_NAMES[h], "away_team": R._TEAM_NAMES[a],
                           "commence_time": t.isoformat(),
                           "bookmakers": [{"markets": [{"key": "totals", "outcomes": [{"name": "Over", "point": 8.5}]}]}]})
        return ev, {"x-requests-last": "2"}
    r.odds_get = fake
    clock["starts"] = {}
    t0 = datetime(2027, 7, 1, 23, 5, tzinfo=timezone.utc)
    start = datetime(2027, 7, 1, 4, 0, tzinfo=timezone.utc)                  # midnight ET, July 1
    for day in range(31):
        clock["day0"] = t0 + timedelta(days=day)
        ctx = {f"{day}-{i}": {"game_pk": i, "away": a, "home": h, "dk_start_utc": t.isoformat()}
               for i, (a, h, t) in enumerate(slate(clock["day0"]))}
        for m in range(0, 24 * 60, 5):
            clock["now"] = start + timedelta(days=day, minutes=m)
            if clock["now"].month != 7:
                continue
            r._market(json.loads(json.dumps(ctx)), clock["now"])
    used = led.used(datetime(2027, 7, 31, 23, 0, tzinfo=timezone.utc))
    print(f"\nA4BR month: lines {calls['lines']}, props {calls['props']}, credits {used}")
    assert max(props_ids.values()) == 1                                     # once per game per day, failed or not
    assert calls["lines"] <= 12 * 31 and calls["props"] <= 16 * 31
    assert used == 2 * calls["lines"] + calls["props"] <= 1800 - 400


@pytest.mark.parametrize("doc,why", [("{not json", "unreadable"), ('{"month": "2027-07"}', "unreadable"),
                                     ('{"month": "2027-07", "used": -1}', "unreadable"),
                                     ('{"used": 5}', "unreadable"), ('{"month": "2099-01", "used": 0}', "future"),
                                     ('{"month": "2027-07", "used": 1799}', "monthly cap"),
                                     ('{"month": "2027-07", "used": 0, "provider_remaining": 1}', "remaining")])
def test_retest_ledger_fails_closed_before_sending(doc, why, tmp_path, monkeypatch):
    """A4B-3 / OA-2m: every bad ledger state refuses the lines call (cost 2) before anything is sent."""
    from pipeline import odds_budget as OB
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", RT_KEY)
    p = tmp_path / "odds_ledger.json"
    p.write_text(doc)
    sent = []
    with pytest.raises(OB.BudgetRefused) as ei:
        OB.mlb_game_lines(OB.Ledger(p, "MLB"), lambda url: sent.append(url) or ([], {}),
                          datetime(2027, 7, 15, tzinfo=timezone.utc))
    assert sent == [] and why in str(ei.value) and not _key_frags(str(ei.value))
    assert p.read_text() == doc                                              # nothing recorded


def test_retest_ledger_exact_cap_and_rollover(tmp_path, monkeypatch):
    """1,798 used: a cost-2 call is allowed (1,800), the next cost-1 is refused; a new month starts at 0."""
    from pipeline import odds_budget as OB
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", RT_KEY)
    p = tmp_path / "odds_ledger.json"
    p.write_text('{"month": "2027-07", "used": 1798, "log": []}')
    led, sent = OB.Ledger(p, "MLB"), []
    get = lambda url: sent.append(url) or ([], {"x-requests-last": "2"})      # noqa: E731
    now = datetime(2027, 7, 31, 23, 59, tzinfo=timezone.utc)
    OB.mlb_game_lines(led, get, now)
    assert led.used(now) == 1800 and len(sent) == 1
    with pytest.raises(OB.BudgetRefused):
        OB.mlb_k_props(led, "e1", get, now)
    assert len(sent) == 1 and RT_KEY not in p.read_text()
    aug = datetime(2027, 8, 1, 0, 1, tzinfo=timezone.utc)
    OB.mlb_k_props(led, "e1", get, aug)
    assert led.used(aug) == 2 and json.loads(p.read_text())["previous"] == {"2027-07": 1800}


def test_retest_fast_paths_are_mlb_only():
    """A4B-1: the MLB fast rules / pair swaps switch on only for a spec with max_hitters_per_team,
    and only MLB's registry kinds set it; the generic code is otherwise unchanged."""
    from pipeline import sports
    from pipeline.sports import slots as S2
    users = []
    for sp in ("NBA", "NFL", "NHL", "GOLF", "MMA", "NAS", "CFB", "MLB"):
        cfg = sports.get(sp)
        for kind in (cfg.get("kinds") or {}):
            try:
                s = S2.spec(sp, kind)
            except Exception:  # noqa: BLE001
                continue
            if s.max_hitters_per_team:
                users.append((sp, kind))
    assert users and {sp for sp, _ in users} == {"MLB"}, users
    src = (REPO / "pipeline" / "sim.py").read_text()
    assert "if spec.max_hitters_per_team and _MLB_FAST:" in src and "if pool.spec.max_hitters_per_team and _MLB_FAST:" in src


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_retest_fast_search_matches_generic_on_big_and_negative_scores(seed, monkeypatch):
    """A4B-1, beyond the Builder's cases: 15-game pools, heavy-tailed draws with many negative
    scores (pitcher blowups), one team boosted; best lineups and pair swaps from random worsened
    lineups are identical with and without the fast paths."""
    from pipeline import sim
    from pipeline.sports import slots as S2
    from test_wave4b_framework import _mlb_rows
    rows = _mlb_rows(seed=seed, n_games=15, big_team="T3")
    pool = sim.build_pool(rows, "classic", S2.spec("MLB", "classic"))
    rng = np.random.default_rng(seed)
    scores = sim.sample_scores(pool, 25, rng, {}).astype(np.float64)
    scores = scores - rng.exponential(6.0, scores.shape) * (rng.random(scores.shape) < 0.3)
    rules = {"max_per_team": 9, "min_salary": 0}
    got = {}
    for fast in (True, False):
        monkeypatch.setattr(sim, "_MLB_FAST", fast)
        got[fast] = [sim.best_lineup(sc, pool, rules) for sc in scores]
    assert got[True] == got[False] and all(lu is not None for lu in got[True])
    ok = lambda lu: sim.rules_ok(lu, pool)                     # noqa: E731
    for sc in scores[:12]:
        lu0 = [int(x) for x in rng.permutation(list(got[True][0]))]
        out = {}
        for fast in (True, False):
            monkeypatch.setattr(sim, "_MLB_FAST", fast)
            lu = [int(x) for x in lu0]
            out[fast] = (sim._pair_swaps(lu, sc, pool, 9, rule_ok=ok), lu)
        assert out[True] == out[False]


# W4b-5 (Builder edit, logged): strict xfail removed, A4BR-2 fixed (sim._apply_pair + the pair-fit check)
@pytest.mark.parametrize("fast", [True, False])
def test_retest_pair_swap_never_breaks_the_cap(fast, monkeypatch):
    """A lineup pair that scores below -1 in a draw (a pitcher blow-up) and no affordable outside
    pair among the 24 best: no swap may push the lineup over $50,000."""
    from dataclasses import replace
    from pipeline import sim
    from pipeline.sports import slots as S2
    from test_wave4b_framework import _mlb_rows
    pool = sim.build_pool(_mlb_rows(seed=3, n_games=6), "classic", S2.spec("MLB", "classic"))
    sc = sim.sample_scores(pool, 1, np.random.default_rng(1), {}).astype(np.float64)[0]
    lu = list(sim.best_lineup(sc, pool, {"max_per_team": 9, "min_salary": 0}))
    pb = pool.spec.bit("P")
    a = [k for k in range(10) if pool.code[lu[k]] & pb][0]
    b = [k for k in range(10) if not pool.code[lu[k]] & pb][0]
    sal = pool.sal.copy()
    budget = pool.spec.cap - int(sal[lu].sum()) + sal[lu[a]] + sal[lu[b]]
    out = np.ones(len(sal), bool)
    out[lu] = False
    sal[out] = int(budget // 2 + 100)                  # each fits alone, no two together
    cheap = np.nonzero(out)[0][:4]
    sal[cheap] = 2000
    p2 = replace(pool, sal=sal)
    sc2 = sc.copy()
    sc2[lu[a]], sc2[lu[b]] = -30.0, -5.0
    sc2[out] = 20.0
    sc2[cheap] = 0.1
    monkeypatch.setattr(sim, "_MLB_FAST", fast)
    sim._pair_swaps(lu, sc2, p2, 9, rule_ok=lambda x: sim.rules_ok(x, p2))
    assert int(p2.sal[lu].sum()) <= p2.spec.cap


# W4b-5 (Builder edit, logged): strict xfail removed, A4BR-3 fixed (backtest._history_key content hash)
def test_retest_baseline_cache_tells_same_size_histories_apart():
    from pipeline.sports.mlb import backtest as B, model as M
    import synthetic_mlb as SY
    h = SY.history(teams=tuple(SY.TEAMS[:4]))
    h = h[0] if isinstance(h, tuple) else h
    day = "2027-07-01"
    h = h[h["date"].astype(str) < day]
    h2 = h.copy()
    h2["dk_fp"] = h2["dk_fp"] + 3.0                    # another history: same day, same length
    B._BASE_CACHE.clear()
    a = B._starts(M.Features(h, day, {}))["lg_h"]
    b = B._starts(M.Features(h2, day, {}))["lg_h"]
    assert abs(b - a - 3.0) < 1e-9, (a, b)


# ═════════════════════════════════════════════════════════════════════════════
# Analyst spot-check (W4b-6: Critic C4B-1, C4B-2). Fake network only, tmp only.
# ═════════════════════════════════════════════════════════════════════════════
def _sc_mods(tmp_path, monkeypatch):
    from pipeline.sources import draftkings as DKS
    from tests import test_mlb_history_gate as G
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    DKS.learned_game_types.clear()
    return G


def _sc_files(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and not str(p.relative_to(root)).startswith("state")}


def test_spot_empty_history_publishes_nothing_even_after_opt_and_owner_sim(tmp_path, monkeypatch):
    G = _sc_mods(tmp_path, monkeypatch)
    from pipeline.sports.mlb import runner as R
    net = G._slate_net()
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
    r.S = 1500
    G._run(r)
    assert r.opt(G.S.NOW, 501) == {"changed": False}
    assert r.sim(G.S.NOW, {"slate_id": 501, "phase": "fast"})["sims_ran"] == []
    root = tmp_path / "data" / "mlb"
    files = _sc_files(root)
    assert files <= {"meta.json", "slates.json", "audit.json", "injury_log.json"}, files
    blob = "".join((root / f).read_text() for f in files)
    assert "opt_pct" not in blob and '"proj"' not in blob
    meta = json.loads((root / "meta.json").read_text())
    assert meta["message"] == "Not modelled (history building: 0%)" and meta["slates"] == []
    assert meta["sources"]["MLB history"]["ok"] is False


def test_spot_stale_outputs_removed_when_coverage_drops(tmp_path, monkeypatch):
    G = _sc_mods(tmp_path, monkeypatch)
    from pipeline.sports.mlb import runner as R
    games = G._prior_games(5)
    net = G._slate_net()
    r = G._synthetic(R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text))
    G._seed_cache(r, games)
    G._seed_games(r, [g["pk"] for s in games.values() for g in s])
    G._run(r)
    r.opt(G.S.NOW, 501)
    r.sim(G.S.NOW, {"slate_id": 501, "phase": "fast"})
    root = tmp_path / "data" / "mlb"
    before = _sc_files(root)
    assert {"projections.csv", "slates/501.csv"} <= before and any(f.startswith("banks/") for f in before)
    (r.P.history / "games.csv.gz").unlink()
    r.project(G.S.NOW)
    after = _sc_files(root)
    assert not {f for f in after if f.startswith(("projections", "slates/", "banks/"))}, after
    assert json.loads((root / "slates.json").read_text()) == []
    # A4BS-3 (Wave 4c): the owner-sim lineups files are removed on the drop too
    assert any(f.startswith("lineups/") for f in before) and not {f for f in after if f.startswith("lineups/")}, after


@pytest.mark.parametrize("got,ready,pct", [(949, False, 94), (950, True, 95)])
def test_spot_gate_edge_949_vs_950_per_mille(tmp_path, monkeypatch, got, ready, pct):
    G = _sc_mods(tmp_path, monkeypatch)
    from pipeline.sports.mlb import runner as R
    games = {season: [{"pk": season * 1000 + k, "away": "LAD", "home": "MIL", "code": "F", "state": "Final",
                       "start_utc": datetime(season, 4, 1, 23, 10, tzinfo=timezone.utc) + timedelta(days=k % 150)}
                      for k in range(500)] for season in (2025, 2026)}  # 1,000 prior Final games, in season
    r = R.MLBRunner(data_dir=tmp_path / "data")
    G._seed_cache(r, games)
    pks = [g["pk"] for s in games.values() for g in s]
    G._seed_games(r, pks[:got])
    cov = r.history_coverage(G.S.NOW)
    assert (cov["games"], cov["of"], cov["ready"], cov["pct"]) == (got, 1000, ready, pct)


def test_spot_a_missing_month_schedule_keeps_the_gate_closed(tmp_path, monkeypatch):
    G = _sc_mods(tmp_path, monkeypatch)
    from pipeline.sports.mlb import runner as R, data as D
    games = G._prior_games(5)
    r = R.MLBRunner(data_dir=tmp_path / "data")
    G._seed_cache(r, games)
    G._seed_games(r, [g["pk"] for s in games.values() for g in s])   # every game in history
    a, b = D.month_ranges(2026)[-1]
    (r.P.cache / "schedule" / f"{a}_{b}_R.json").unlink()
    cov = r.history_coverage(G.S.NOW)
    assert cov["ready"] is False and cov["pct"] == 0


def test_spot_2026_date_closed_even_with_2025_complete(tmp_path, monkeypatch):
    G = _sc_mods(tmp_path, monkeypatch)
    from pipeline.sports.mlb import runner as R
    games = G._prior_games(5)
    r = R.MLBRunner(data_dir=tmp_path / "data")
    G._seed_cache(r, {2025: games[2025]})
    G._seed_games(r, [g["pk"] for g in games[2025]])
    cov = r.history_coverage(datetime(2026, 7, 8, 15, 0, tzinfo=timezone.utc))
    assert cov["seasons"] == [2024, 2025] and cov["ready"] is False and cov["pct"] == 0


@pytest.mark.parametrize("when,calls", [
    (datetime(2027, 2, 15, 4, 59, tzinfo=timezone.utc), False),     # 02-14 23:59 ET
    (datetime(2027, 2, 15, 5, 1, tzinfo=timezone.utc), True),       # 02-15 00:01 ET
    (datetime(2026, 12, 1, 5, 1, tzinfo=timezone.utc), False),      # 12-01 00:01 ET
    (datetime(2027, 1, 31, 17, 0, tzinfo=timezone.utc), False)])
def test_spot_history_et_boundaries(tmp_path, monkeypatch, when, calls):
    G = _sc_mods(tmp_path, monkeypatch)
    from pipeline.sports.mlb import runner as R
    net = G._BackfillNet(2)
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
    r.pace = 0.0
    r.history(when, max_calls=5, t_left=50.0)
    assert bool(G._history_hosts(net.calls)) is calls
    assert len(net.calls) <= 5


def test_spot_pace_one_per_second_across_all_clients_in_season(tmp_path, monkeypatch):
    """In season (current-season client + prior backfill client + Savant client in one chunk):
    every request >= 1.0 s after the previous one, on a fake clock; <= 5 per chunk."""
    G = _sc_mods(tmp_path, monkeypatch)
    from pipeline.sports.mlb import runner as R
    clk = {"t": 1000.0}
    stamps = []
    net = G._BackfillNet(2)
    gj, gt = net.get_json, net.get_text

    def tj(url):
        stamps.append(clk["t"])
        clk["t"] += 0.05
        return gj(url)

    def tt(url):
        stamps.append(clk["t"])
        clk["t"] += 0.05
        return gt(url)
    per = []
    for _ in range(15):
        r = R.MLBRunner(data_dir=tmp_path / "data", get_json=tj, get_text=tt)
        r.clock = lambda: clk["t"]
        r.sleep = lambda s: clk.__setitem__("t", clk["t"] + s)
        n = len(stamps)
        r.history(datetime(2027, 4, 2, 15, 0, tzinfo=timezone.utc), max_calls=5, t_left=50.0)
        per.append(len(stamps) - n)
        clk["t"] += 600.0
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert sum(per) > 20 and max(per) <= 5 and min(gaps) >= 1.0 - 1e-9, (per, min(gaps))
    assert r.state()["prior_backfill"]["done"] is True


def test_spot_cap_partial_chunk_then_zero(tmp_path, monkeypatch):
    G = _sc_mods(tmp_path, monkeypatch)
    from pipeline.sports.mlb import runner as R
    net = G._BackfillNet(2)
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
    r.pace = 0.0
    st = r.state()
    st["prior_backfill"] = {"seasons": [2025, 2026], "calls": R.PRIOR_BACKFILL_CAP - 3, "rows": {}, "failed": {}, "done": False}
    r._save(st)
    now = datetime(2027, 2, 20, 15, 0, tzinfo=timezone.utc)
    assert r.history(now, max_calls=5, t_left=50.0)["calls"] == 3
    for _ in range(3):
        assert r.history(now, max_calls=5, t_left=50.0)["calls"] == 0
    assert r.state()["prior_backfill"]["calls"] == R.PRIOR_BACKFILL_CAP and len(net.calls) == 3


# W4b-7: strict xfail removed (A4BS-1 fixed: the gate also needs prior_backfill.done)
def test_spot_gate_requires_the_whole_backfill_not_only_boxscores(tmp_path, monkeypatch):
    """An outage during the backfill: every failed call counts toward the 4,960 cap (margin ~12
    over the ~4,948 estimate). Here the cap is reached during the boxscore phase with 39/40 games
    in: coverage 97.5% opens the gate although people (handedness), Savant priors and the
    schedule.csv.gz p_ppd table were never fetched (the model then runs on empty defaults)."""
    G = _sc_mods(tmp_path, monkeypatch)
    from pipeline.sports.mlb import runner as R
    net = G._BackfillNet(20)
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
    r.pace = 0.0
    st = r.state()
    # W4b-7: + 8 for the Savant boards, now fetched before the boxscores (A4BS-1 order), and 2 Open-Meteo
    # park-seasons (MIL 2025, MIL 2026), not 1: with "+ 1" only 38 games got in and the xfail tripped on
    # the games == 39 line, not on the gate line
    st["prior_backfill"] = {"seasons": [2025, 2026], "calls": R.PRIOR_BACKFILL_CAP - (14 + 2 + 8 + 39), "rows": {},
                            "failed": {}, "done": False}
    r._save(st)
    now = datetime(2027, 2, 20, 15, 0, tzinfo=timezone.utc)
    for _ in range(30):
        r.history(now, max_calls=5, t_left=50.0)
    cov = r.history_coverage(now)
    assert cov["games"] == 39 and r.state()["prior_backfill"]["done"] is False
    assert not (r.P.cache / "people").exists()
    assert cov["ready"] is False                      # expected: closed until people/Savant are in too


def test_spot_february_chunk_with_full_size_history_fits_t_left(tmp_path, monkeypatch):
    """AC10-style, real runner, real clock, pace 1 s: with a dev-size history on disk (4 MB
    player_games), a February backfill chunk via run_due ends within t_left + 1 s."""
    import shutil
    import time
    if not (HIST / "player_games.csv.gz").exists():
        pytest.skip("local history only")
    G = _sc_mods(tmp_path, monkeypatch)
    from pipeline import scheduler as SCH
    from pipeline.sports.mlb import runner as R
    net = G._BackfillNet(20)
    get = net.get_json
    net.get_json = lambda url: {"DraftGroups": [], "GameTypes": []} if "draftkings" in url else get(url)
    r = R.MLBRunner(data_dir=tmp_path / "data", get_json=net.get_json, get_text=net.get_text)
    r.P.history.mkdir(parents=True, exist_ok=True)
    for f in ("player_games.csv.gz", "games.csv.gz"):
        shutil.copy(HIST / f, r.P.history / f)
    sch = SCH.Scheduler(["MLB"], data_dir=tmp_path / "data", runners={"MLB": r}, collect=[])
    when = datetime(2027, 2, 16, 17, 0, tzinfo=timezone.utc)
    over = []
    for k, t_left in enumerate([15.0, 8.0, 15.0, 12.0, 6.0, 15.0, 15.0, 15.0]):
        t0 = time.monotonic()
        res = sch.run_due(when + timedelta(minutes=10 * k), t_left)
        dur = time.monotonic() - t0
        over.append(round(dur - t_left, 2))
        print(f"\nspot Feb chunk {k}: t_left {t_left} dur {dur:.2f} ran {res['ran']} "
              f"rebuild_ewma {r.state().get('rebuild_ewma_s')}")
    assert max(over) <= 1.0, over
