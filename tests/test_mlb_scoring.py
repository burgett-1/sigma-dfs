"""MLB DK scoring `mlb-v1` (W4.14.2, AC6): hand-computed cases from DK's published
classic rules. Hitters: 1B 3, 2B 5, 3B 8, HR 10, R 2, RBI 2, BB 2, HBP 2, SB 5.
Pitchers: 0.75 per out (2.25 per IP), K 2, W 4, ER -2, H -0.6, BB -0.6, HBP -0.6,
CG +2.5, CG shutout +2.5 (on top), no-hitter +5 (an individual CG with 0 hits)."""
import pandas as pd
import pytest

from pipeline import sports
from pipeline.sports import scoring

H = lambda: scoring.table_for("MLB", "OF")      # noqa: E731  (any non-P position -> hitter table)
P = lambda: scoring.table_for("MLB", "P")       # noqa: E731

HITTER = [
    ("single", {"1b": 1}, 3.0),
    ("double", {"2b": 1}, 5.0),
    ("triple", {"3b": 1}, 8.0),
    ("solo home run (HR + R + RBI)", {"hr": 1, "r": 1, "rbi": 1}, 14.0),
    ("grand slam", {"hr": 1, "r": 1, "rbi": 4}, 20.0),
    ("walk", {"bb": 1}, 2.0),
    ("BB includes intentional walks (IBB not scored again)", {"bb": 2, "ibb": 1}, 4.0),
    ("hit by pitch", {"hbp": 1}, 2.0),
    ("stolen base", {"sb": 1}, 5.0),
    ("caught stealing scores 0", {"cs": 1}, 0.0),
    ("strikeouts score 0 for hitters", {"so": 3}, 0.0),
    ("0-for-4", {"pa": 4, "ab": 4}, 0.0),
    ("sacrifice-fly RBI", {"rbi": 1, "pa": 1}, 2.0),
    ("single, two steals, run", {"1b": 1, "sb": 2, "r": 1}, 15.0),
    ("the cycle", {"1b": 1, "2b": 1, "3b": 1, "hr": 1, "r": 2, "rbi": 3}, 36.0),
    ("two singles, BB, HBP, R, 2 RBI", {"1b": 2, "bb": 1, "hbp": 1, "r": 1, "rbi": 2}, 16.0),
    ("pinch runner: run only", {"r": 1}, 2.0),
    ("hitter table ignores pitching stats", {"1b": 1, "k": 5, "outs": 3, "w": 1}, 3.0),
]
PITCHER = [
    ("quality start win: 6.0 IP 7 K 2 ER 5 H 1 BB", {"outs": 18, "k": 7, "er": 2, "h_allowed": 5, "bb_allowed": 1,
                                                     "w": 1}, 23.9),
    ("partial innings: 5.1 IP", {"outs": 16}, 12.0),
    ("0.2 IP", {"outs": 2}, 1.5),
    ("one out", {"outs": 1}, 0.75),
    ("no outs, 3 ER, 2 H, 1 BB", {"outs": 0, "er": 3, "h_allowed": 2, "bb_allowed": 1}, -7.8),
    ("two hit batsmen", {"hbp_allowed": 2}, -1.2),
    ("complete game win: 9 IP 1 ER 4 H 8 K", {"outs": 27, "er": 1, "h_allowed": 4, "k": 8, "w": 1, "cg": 1}, 38.35),
    ("complete-game shutout (CG + CGSO)", {"outs": 27, "h_allowed": 3, "k": 10, "w": 1, "cg": 1, "sho": 1}, 47.45),
    ("no-hitter, shutout (CG + CGSO + NH)", {"outs": 27, "h_allowed": 0, "bb_allowed": 2, "k": 11, "w": 1, "cg": 1,
                                             "sho": 1, "nh": 1}, 55.05),
    ("no-hitter in an 8-inning road loss (CG + NH, no CGSO)", {"outs": 24, "h_allowed": 0, "er": 1, "bb_allowed": 4,
                                                                "k": 6, "cg": 1, "nh": 1}, 33.1),
    ("combined no-hitter: no CG, no bonus", {"outs": 21, "h_allowed": 0, "k": 9}, 33.75),
    ("rain-shortened 5-inning complete game", {"outs": 15, "cg": 1, "w": 1, "er": 1, "h_allowed": 3, "k": 4}, 21.95),
    ("save: no save points", {"outs": 3, "k": 2, "sv": 1}, 6.25),
    ("pitcher table ignores batting stats", {"outs": 3, "hr": 1, "1b": 2}, 2.25),
    ("loss scores 0 extra", {"outs": 9, "l": 1}, 6.75),
]


@pytest.mark.parametrize("name,stats,want", HITTER, ids=[c[0] for c in HITTER])
def test_hitter_hand_cases(name, stats, want):
    assert scoring.score(stats, H()) == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize("name,stats,want", PITCHER, ids=[c[0] for c in PITCHER])
def test_pitcher_hand_cases(name, stats, want):
    assert scoring.score(stats, P()) == pytest.approx(want, abs=1e-9)


def test_hand_case_count():
    assert len(HITTER) + len(PITCHER) >= 30


def test_postponed_game_scores_zero():
    assert scoring.score({}, H()) == 0.0 and scoring.score({}, P()) == 0.0


def test_dataframe_matches_dict_scoring():
    cases = [c for c in HITTER]
    df = pd.DataFrame([c[1] for c in cases]).fillna(0)
    assert list(scoring.score(df, H())) == pytest.approx([c[2] for c in cases])
    dfp = pd.DataFrame([c[1] for c in PITCHER]).fillna(0)
    assert list(scoring.score(dfp, P())) == pytest.approx([c[2] for c in PITCHER])


def test_registry_scoring_entry():
    s = sports.get("MLB")
    sc = s["scoring"]
    assert sc["id"] == "mlb-v1" and sc["verified"] is False
    assert sc["position_tables"] == {"P": "pitcher"} and sc["default_table"] == "hitter"
    assert list(s["kinds"]) == ["classic"]                           # LD-1: classic only, never assume a showdown
    assert s["game_type_names"] == {"Classic": "classic"}
    assert s["kinds"]["classic"]["max_hitters_per_team"] == 5


# ── B4 / AC6: the real FPTS check and the AvgPointsPerGame reconcile (local data only) ──
# Run: SIGMA_W4B_AC6=1 SIGMA_W4B_HISTORY=data/mlb/history SIGMA_W4B_REPORT=<json> pytest -k ac6
# Reads the owner's exports (~/SigmaDFS-Private/contests, read-only) and the owner's CSV copies
# (data/.devcache/dk/mlb); the report holds aggregates only (no names, usernames, entry or contest ids).
import csv as _csv                                                        # noqa: E402
import glob as _glob                                                      # noqa: E402
import json as _json                                                      # noqa: E402
import os as _os                                                          # noqa: E402
import re as _re                                                          # noqa: E402
from pathlib import Path as _Path                                         # noqa: E402

from pipeline.names import norm_name as _norm                             # noqa: E402

_AC6 = _os.environ.get("SIGMA_W4B_AC6") == "1"
_REPO = _Path(__file__).resolve().parents[1]
_EXPORTS = _Path(_os.environ.get("SIGMA_W4B_EXPORTS", str(_Path.home() / "SigmaDFS-Private" / "contests")))
_MLB_TOK = _re.compile(r"(?:^| )(P|C|1B|2B|3B|SS|OF)(?= )")


def _mlb_exports():
    out = []
    for f in sorted(_glob.glob(str(_EXPORTS / "contest-standings-*.csv"))):
        rows = list(_csv.reader(open(f, encoding="utf-8-sig")))
        h = rows[0]
        if "Player" not in h or "Lineup" not in h:
            continue
        lu = next((r[h.index("Lineup")] for r in rows[1:] if len(r) > h.index("Lineup") and r[h.index("Lineup")]), "")
        if not {"P", "1B", "SS"} <= set(_MLB_TOK.findall(lu)):
            continue
        ip = h.index("Player")
        players = {}
        for r in rows[1:]:
            if len(r) > ip + 3 and r[ip].strip():
                try:
                    players[r[ip].strip()] = {"rp": r[ip + 1].strip(), "fpts": float(r[ip + 3])}
                except ValueError:
                    continue
        out.append(players)
    return out


def _hist_index(pg):
    idx = {}
    for d, role, key, pid, fp in zip(pg.date, pg.role, pg.key, pg.player_id, pg.dk_fp):
        idx.setdefault((d, role, key), []).append((pid, fp))
    return idx


ATTR = [("H", 2.0, "R/RBI/BB/HBP (x2)"), ("H", 3.0, "1B (x3)"), ("H", 5.0, "2B or SB (x5)"),
        ("P", 0.6, "H/BB/HBP allowed (x0.6)"), ("P", 0.75, "outs (x0.75)"), ("P", 2.5, "CG/CGSO bonus (x2.5)"),
        ("P", 5.0, "no-hitter bonus (x5)"), ("P", 4.0, "W (x4)"), ("P", 2.0, "K or ER (x2)")]


def _attribute(role, diff):
    for r, w, name in ATTR:
        if r == role and abs(diff / w - round(diff / w)) < 1e-6:
            return name
    return "other"


@pytest.mark.skipif(not _AC6, reason="AC6 real-data check: set SIGMA_W4B_AC6=1 (local owner data)")
def test_ac6_real_fpts_and_reconcile():
    hist = _Path(_os.environ["SIGMA_W4B_HISTORY"])
    pg = pd.read_csv(hist / "player_games.csv.gz", usecols=["season", "date", "game_pk", "player_id", "name", "role",
                                                            "team", "dk_fp"])
    pg["key"] = pg["name"].map(_norm)
    pg25 = pg[pg.season == 2025]
    idx = _hist_index(pg25)
    dates = sorted(pg25.date.unique())
    exports = _mlb_exports()
    rep = {"exports": [], "n_exports": len(exports)}
    tot = {"joined": 0, "exact": 0, "within1": 0, "dnp_zero": 0, "unjoined": 0, "ambiguous": 0}
    attr = {}
    for k, players in enumerate(exports, 1):
        def score(d):
            c = 0
            for name, p in players.items():
                hit = idx.get((d, "P" if p["rp"] == "P" else "H", _norm(name)))
                c += bool(hit and len(hit) == 1 and abs(hit[0][1] - p["fpts"]) < 0.005)
            return c
        ranked = sorted(((score(d), d) for d in dates), reverse=True)
        (best, day), (second, _) = ranked[0], ranked[1]
        e = {"export": k, "date": day, "players": len(players), "best_exact": best, "runner_up_exact": second,
             "joined": 0, "exact": 0, "within1": 0, "dnp_zero": 0, "unjoined": 0, "ambiguous": 0}
        for name, p in players.items():
            role = "P" if p["rp"] == "P" else "H"
            hit = idx.get((day, role, _norm(name)))
            if not hit:
                e["dnp_zero" if p["fpts"] == 0 else "unjoined"] += 1
                continue
            if len(hit) > 1:
                e["ambiguous"] += 1                   # doubleheader or a shared name: skipped
                continue
            e["joined"] += 1
            diff = round(p["fpts"] - hit[0][1], 2)
            if abs(diff) < 0.005:
                e["exact"] += 1
            else:
                a = _attribute(role, diff)
                attr[f"{role} {a}"] = attr.get(f"{role} {a}", 0) + 1
                attr.setdefault("_diffs", []).append(diff)
            e["within1"] += abs(diff) <= 1.0
        for x in tot:
            tot[x] += e[x]
        rep["exports"].append(e)
    rep["total"] = {**tot, "exact_share": round(tot["exact"] / max(tot["joined"], 1), 4),
                    "within1_share": round(tot["within1"] / max(tot["joined"], 1), 4)}
    diffs = attr.pop("_diffs", [])
    rep["mismatch_attribution"] = attr
    rep["mismatch_diff_hist"] = {str(d): diffs.count(d) for d in sorted(set(diffs))[:40]}
    # reconcile: the 4 owner CSVs' AvgPointsPerGame vs our 2025 season-to-date means (role-split, name join)
    from pipeline.sports import reconcile as R
    from datetime import datetime as _dt
    rec = {}
    amb_keys = pg25.groupby(["role", "key"]).player_id.nunique()
    amb_keys = set(amb_keys[amb_keys > 1].index)
    for f in ("mlb_2025-07-07.csv", "mlb_2025-07-08.csv", "mlb_2025-07-09.csv", "mlb_2025-07-07_late.csv"):
        p = _REPO / "data" / ".devcache" / "dk" / "mlb" / f
        if not p.exists():
            continue
        when = _dt.strptime(f[4:14], "%Y-%m-%d")
        rows = R.read_csv_rows(p.read_text())
        parts = []
        for role in ("H", "P"):
            rr = [r for r in rows if (r["position"] in ("SP", "RP")) == (role == "P")
                  and (role, _norm(r["name"])) not in amb_keys]
            h = pg25[pg25.role == role][["season", "date", "name", "dk_fp"]]
            m = R.compare(rr, h, when, team_sport=False)
            if len(m):
                parts.append(m.assign(role=role))
        m = pd.concat(parts) if parts else pd.DataFrame()
        rec[f[4:-4]] = {**R.summarize(m), **{f"{r}_within_0.25": round(float((m[m.role == r].gap.abs() <= 0.25).mean()), 4)
                                            for r in ("H", "P") if len(m) and (m.role == r).any()}}
    rep["reconcile"] = rec
    allm = [v for v in rec.values() if v.get("n")]
    rep["reconcile_overall_within_0.25"] = round(sum(v["within_0.25"] * v["n"] for v in allm) / max(sum(v["n"] for v in allm), 1), 4)
    out = _os.environ.get("SIGMA_W4B_REPORT")
    if out:
        _Path(out).write_text(_json.dumps(rep, indent=1))
    assert len(exports) == 10
    assert rep["total"]["exact_share"] >= 0.95 and rep["total"]["within1_share"] >= 0.99, rep["total"]
    assert rep["reconcile_overall_within_0.25"] >= 0.90, rec
