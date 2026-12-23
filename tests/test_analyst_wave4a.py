"""Analyst, Wave 4a: independent checks of the Builder's Wave 4a work.

- NAS scoring nas-v1: hand-computed DK points for real 2025 races (the arithmetic is in
  each case, from the public NASCAR results), through the production scorer; the
  owner's side-by-side lives in team_workflow.md P3-4 "Wave 4a Analyst".
- NAS history: every starter's dk_fp re-scored by an independent scorer (skip without
  the local data/nas/history); non-starter rows (W4a-B3); the 4-significant-digit
  history write (W4a-B4).
- NAS backtest: no lookahead (every outcome of the predicted race scrambled leaves its
  predictions unchanged); the _FEATS cache serving stale rows (W4a-B5).
- NAS model: a qualifying speed of 0 ("no time") treated as a real speed (W4a-B2).
- AC22: the Sonoma reconcile re-derived with an independent parser (skip without the
  dev cache).
- Rules check: hash parity edges with the JS twin (reference strings from
  web/tests/analyst_wave4a.test.mjs), verify on a temp registry (refusals, the flip
  changes exactly three keys), self-invalidation through sports.load.
Strict xfails document open bugs (house style): fixing the bug turns them into failures,
so the Builder removes the marker with the fix. No network; writes only to tmp_path."""
from __future__ import annotations

import csv
import io
import json
import os
import re
import statistics
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.sports import rulecheck as RC
from pipeline.sports import scoring, verify
from pipeline.sports.nas import data as ND
from pipeline.sports.nas import model as NM

ROOT = Path(__file__).resolve().parent.parent
REG_PATH = ROOT / "web" / "src" / "sports" / "registry.json"
HIST = ROOT / "data" / "nas" / "history"
DEV = Path(os.environ.get("SIGMA_TEST_DEVCACHE", ROOT / "data" / ".devcache"))
FEEDS = DEV / "cache" / "nas"
SONOMA = DEV / "dk" / "nas" / "sonoma_2025-07-13.csv"

# ── independent DK NASCAR scorer (the nas-v1 table as written in W4.3) ─────
FIN = {1: 45, 2: 42, 3: 41, 4: 40, 5: 39, 6: 38, 7: 37, 8: 36, 9: 35, 10: 34}
FIN.update({p: 32 - (p - 11) for p in range(11, 21)})      # 11 -> 32 ... 20 -> 23
FIN.update({p: 21 - (p - 21) for p in range(21, 31)})      # 21 -> 21 ... 30 -> 12
FIN.update({p: 10 - (p - 31) for p in range(31, 41)})      # 31 -> 10 ... 40 -> 1


def my_points(finish, start, led, fast):
    return FIN.get(finish, 0) + (start - finish) + 0.25 * led + 0.45 * fast


def test_independent_table_equals_registry():
    t = scoring.table_for("NAS")
    rows = t["finish_points"]
    assert {lo: pts for lo, hi, pts in rows} == FIN and all(lo == hi for lo, hi, _ in rows)
    assert t["per_stat"] == {"place_diff": 1, "laps_led": 0.25, "fastest_laps": 0.45}


# (who, start, official finish, on-track finish, dq, laps led, fastest laps (loop data), DK points by hand)
REAL_CASES = [
    # 2025-04-27 Talladega (Jack Link's 500)
    ("Cindric, winner", 7, 1, 1, 0, 7, 1, 45 + 6 + 1.75 + 0.45),                 # 53.20
    ("Larson, 25th to 2nd", 25, 2, 3, 0, 3, 1, 42 + 23 + 0.75 + 0.45),          # 66.20
    ("Byron, 3rd", 16, 3, 4, 0, 10, 6, 41 + 13 + 2.5 + 2.7),                      # 59.20
    ("Preece, DQ after 2nd on track", 4, 38, 2, 1, 6, 7, 42 + 2 + 1.5 + 3.15),   # 48.65 (scored on track)
    ("Logano, DQ after 5th on track", 3, 39, 5, 1, 24, 2, 39 - 2 + 6 + 0.9),     # 43.90
    # 2025-07-13 Sonoma (Toyota / Save Mart 350)
    ("Van Gisbergen, pole and win", 1, 1, 1, 0, 97, 39, 45 + 0 + 24.25 + 17.55),  # 86.80
    ("Elliott, 13th to 3rd", 13, 3, 8, 0, 0, 6, 41 + 10 + 0 + 2.7),              # 53.70 (no DQ: official finish)
    ("Gragson, crash 37th", 32, 37, 37, 0, 0, 0, 4 - 5),                          # -1.00
    # 2025-02-16 Daytona 500
    ("Allmendinger, engine 41st", 13, 41, 41, 0, 0, 1, 0 - 28 + 0.45),            # -27.55 (41st: 0 finish pts)
]


@pytest.mark.parametrize("case", REAL_CASES, ids=[c[0] for c in REAL_CASES])
def test_real_race_hand_scores(case):
    _, start, fin, trk, dq, led, fast, want = case
    row = {"start": start, "finish": fin, "finish_track": trk, "dq": dq, "laps_led": led, "fastest_laps": fast}
    assert ND.dk_points(row, scoring.table_for("NAS")) == pytest.approx(want, abs=0.005)
    assert my_points(trk if dq else fin, start, led, fast) == pytest.approx(want, abs=0.005)


# ── history (local, gitignored) ─────────────────────────────────────────────
def _hist():
    if not (HIST / "races.csv.gz").exists():
        pytest.skip("no local NAS history (data/nas/history)")
    return pd.read_csv(HIST / "races.csv.gz")


def test_history_dk_fp_matches_independent_scorer():
    h = _hist()
    s = h[h["finish"] > 0]
    fin = np.where(s["dq"].astype(bool) & (s["finish_track"] > 0), s["finish_track"], s["finish"])
    mine = [my_points(int(f), int(st), int(l), float(fl)) for f, st, l, fl in
            zip(fin, s["start"], s["laps_led"], s["fastest_laps"].fillna(0))]
    d = np.abs(np.array(mine) - s["dk_fp"].to_numpy(float))
    assert len(s) > 6000 and d.max() <= 0.05 + 1e-9, d.max()        # 0.05: the %.4g write (W4a-B4)


def test_history_keeps_dk_fp_to_the_cent():
    h = _hist()
    s = h[h["finish"] > 0]
    fin = np.where(s["dq"].astype(bool) & (s["finish_track"] > 0), s["finish_track"], s["finish"])
    mine = np.array([my_points(int(f), int(st), int(l), float(fl)) for f, st, l, fl in
                     zip(fin, s["start"], s["laps_led"], s["fastest_laps"].fillna(0))])
    assert np.abs(mine - s["dk_fp"].to_numpy(float)).max() < 0.005


def test_history_has_no_non_starter_rows():
    h = _hist()
    assert int(((h["finish"] <= 0) | (h["start"] <= 0)).sum()) == 0


def test_save_history_round_trip_precision(tmp_path):
    """Self-contained repro of W4a-B4 through the production writer."""
    df = pd.DataFrame([{c: 0 for c in ND.HISTORY_COLUMNS}])
    df["dk_fp"], df["qual_speed"], df["date"], df["race_id"], df["finish"] = 151.25, 181.432, "2025-04-27", 1, 1
    ND.save_history(df, pd.DataFrame(columns=ND.RACE_COLUMNS), tmp_path)
    back = pd.read_csv(tmp_path / "races.csv.gz").iloc[0]
    lost = (round(float(back["dk_fp"]), 2) != 151.25, round(float(back["qual_speed"]), 3) != 181.432)
    if any(lost):
        pytest.xfail(f"W4a-B4 open: dk_fp read back {back['dk_fp']}, qual_speed {back['qual_speed']}")


# ── model: qualifying speed 0 = no time, not 0 mph ──────────────────────────
def test_zero_qual_speed_does_not_flatten_the_signal():
    rows = pd.DataFrame({"driver_id": range(1, 38), "start": range(1, 38),
                         "qual_speed": [180.0 - 0.1 * i for i in range(36)] + [0.0], "practice_speed": np.nan})
    f = NM.race_features(rows, {}, "superspeedway", None)
    z = f["z_qual"].to_numpy()[:36]
    assert z.max() - z.min() > 2.0          # 36 timed cars spread over 3.5 mph should span several SDs


# ── backtest: no lookahead ──────────────────────────────────────────────────
OUTCOMES = ["finish", "status", "laps_completed", "laps_led", "fastest_laps", "fast_laps_loop", "fast_laps_green",
            "finish_track", "avg_ps", "rating", "dq", "dnf", "dk_fp"]
RACE_OUT = ["laps_run", "cautions", "caution_laps", "green_laps", "lead_changes", "leaders"]
PRED = ["pred_fp", "q10", "q50", "q90", "pred_finish", "p_led20", "pred_fast", "pred_fast_med", "p_dnf",
        "base_fp", "base_finish", "base_led20", "base_fast", "base_fast_med", "base_dnf"]


def _scrambled(hist, races, rid, seed=3):
    rng = np.random.default_rng(seed)
    h2, r2 = hist.copy(), races.copy()
    m = h2["race_id"] == rid
    for c in OUTCOMES:
        h2.loc[m, c] = rng.permutation(h2.loc[m, c].to_numpy())
    h2.loc[m, "laps_led"] = rng.integers(0, 300, int(m.sum()))
    h2.loc[m, "dk_fp"] = rng.normal(0, 99, int(m.sum()))
    rm = r2["race_id"] == rid
    for c in RACE_OUT:
        r2.loc[rm, c] = r2.loc[rm, c] * 3 + 7
    return h2, r2


@pytest.fixture(scope="module")
def nas_history():
    if not (HIST / "races.csv.gz").exists():
        pytest.skip("no local NAS history (data/nas/history)")
    return ND.load_history(HIST)


def test_backtest_predictions_ignore_the_race_outcome(nas_history):
    from pipeline.sports.nas import backtest as B
    hist, races = nas_history
    rid = int(sorted(hist[hist["season"] == 2025]["race_id"].unique())[12])
    B._FEATS.clear()
    a = B.walk(hist, races, [2025], S=200, race_ids=[rid], keep_sims=False)["rows"]
    h2, r2 = _scrambled(hist, races, rid)
    B._FEATS.clear()
    b = B.walk(h2, r2, [2025], S=200, race_ids=[rid], keep_sims=False)["rows"]
    B._FEATS.clear()
    assert len(a) > 30 and not np.allclose(a["actual_fp"], b["actual_fp"])
    for c in PRED:
        assert np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True), c


def test_blend_uses_earlier_dates_only():
    """The stacked blend for a race is fitted on strictly earlier dates: changing a race's
    actual points leaves that race's and every earlier race's projection unchanged."""
    from pipeline.sports.nas import backtest as B
    rng = np.random.default_rng(1)
    rows = []
    for r in range(30):
        for d in range(10):
            p = rng.normal(30, 10)
            rows.append({"race_id": 1000 + r, "date": f"2024-{1 + r // 28:02d}-{1 + r % 28:02d}", "season": 2024,
                         "pred_fp": p, "base_fp": p + rng.normal(0, 5), "actual_fp": p + rng.normal(0, 20),
                         "p_led20": 0.1, "base_led20": 0.1, "actual_led": int(rng.integers(0, 40)),
                         "q10": p - 20, "q50": p, "q90": p + 20})
    d = pd.DataFrame(rows)
    a, _ = B.stack(d)
    d2 = d.copy()
    d2.loc[d2["race_id"] == 1020, "actual_fp"] += 500
    b, _ = B.stack(d2)
    upto = a["date"].astype(str) <= str(d.loc[d["race_id"] == 1020, "date"].iloc[0])
    assert np.allclose(a.loc[upto, "proj_fp"], b.loc[upto, "proj_fp"])
    assert not np.allclose(a.loc[~upto, "proj_fp"], b.loc[~upto, "proj_fp"])


def test_feature_cache_follows_the_history(nas_history):
    from pipeline.sports.nas import backtest as B
    hist, races = nas_history
    rid = int(sorted(hist[hist["season"] == 2025]["race_id"].unique())[12])
    B._FEATS.clear()
    try:
        B.walk(hist, races, [2025], S=50, race_ids=[rid], keep_sims=False)
        h2, r2 = _scrambled(hist, races, rid)
        b = B.walk(h2, r2, [2025], S=50, race_ids=[rid], keep_sims=False)["rows"]
    finally:
        B._FEATS.clear()
    assert np.allclose(np.sort(b["actual_fp"].to_numpy(float)),
                       np.sort(h2.loc[h2["race_id"] == rid, "dk_fp"].to_numpy(float)))


# ── AC22, independent parser ────────────────────────────────────────────────
def _norm(n):
    import unicodedata
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode().lower().replace(".", "").replace(",", "")
    return re.sub(r"\s+", " ", re.sub(r"\b(jr|sr|ii|iii)\b", "", n)).strip()


def _feed(kind, rid):
    p = FEEDS / kind / f"2025_{rid}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _race_points(rid):
    w = _feed("weekend", rid)["weekend_race"][0]
    laps, loop = _feed("laps", rid), _feed("loopstats", rid)
    track = {d["NASCARDriverID"]: d["RunningPos"] for d in laps["laps"]} if laps else {}
    lf = {d["driver_id"]: d["fast_laps"] for d in loop[0]["drivers"]} if loop else None
    green = {}
    if laps and lf is None:            # no loop data (Duels, All-Star Open): fastest green-flag lap per lap
        flags = {f["LapsCompleted"]: f["FlagState"] for f in laps["flags"]}
        best = {}
        for d in laps["laps"]:
            for lp in d["Laps"]:
                if lp["LapTime"] is None or lp["Lap"] <= 0:
                    continue
                k = (lp["LapTime"], lp["RunningPos"] or 99)
                if lp["Lap"] not in best or k < best[lp["Lap"]][0]:
                    best[lp["Lap"]] = (k, d["NASCARDriverID"])
        for lap, (_, did) in best.items():
            if flags.get(lap) == 1:
                green[did] = green.get(did, 0) + 1
    out = {}
    for r in w["results"]:
        fin = r["finishing_position"]
        if fin <= 0:                   # did not start: not a DK game
            continue
        if r["disqualified"] and track.get(r["driver_id"]):
            fin = track[r["driver_id"]]
        fast = lf.get(r["driver_id"], 0) if lf is not None else green.get(r["driver_id"], 0)
        out[_norm(r["driver_fullname"])] = my_points(fin, r["starting_position"], r["laps_led"], fast)
    return out


def test_ac22_sonoma_reconcile_independent():
    if not (SONOMA.exists() and (FEEDS / "race_list" / "2025.json").exists()):
        pytest.skip("no dev cache (Sonoma CSV / NASCAR feeds)")
    races = [r["race_id"] for r in json.loads((FEEDS / "race_list" / "2025.json").read_text())
             if str(r["race_date"])[:10] < "2025-07-13"]
    games: dict = {}
    for rid in races:
        for n, p in _race_points(rid).items():
            games.setdefault(n, []).append(p)
    gaps = []
    for row in csv.DictReader(open(SONOMA, encoding="utf-8-sig")):
        g = games.get(_norm(row["Name"]))
        if g and len(g) >= 5:
            gaps.append(abs(statistics.mean(g) - float(row["AvgPointsPerGame"])))
    assert len(gaps) >= 35
    assert sum(x <= 1.0 for x in gaps) / len(gaps) >= 0.9            # AC22
    assert statistics.median(gaps) < 0.3 and max(gaps) < 0.5          # measured: median 0.19, max 0.33


# ── rules check ─────────────────────────────────────────────────────────────
def test_hash_parity_common_values():
    # JS reference strings (web/src/rulescheck.js canonical, Node 20)
    assert RC.canonical(1e-7) == "1e-7" and RC.canonical(1.0) == "1" and RC.canonical(1e21) == "1e+21"
    assert RC.canonical(-0.0) == "0" and RC.canonical(0.1) == "0.1" and RC.canonical(3.941559749845361e-88) == "3.941559749845361e-88"
    assert RC.canonical({"b": 1, "a": [True, None, "é"]}) == '{"a":[true,null,"é"],"b":1}'


def test_hash_parity_large_integral_float():
    assert RC.canonical(123456789012345680000.0) == "123456789012345680000"


def test_hash_parity_key_order():
    assert RC.canonical({"\U0001F600": 1, "€": 2, "！": 3}) == '{"€":2,"😀":1,"！":3}'


def _run_verify(args, reg):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = verify.main(args + ["--registry", str(reg)], out=buf)
    return rc, buf.getvalue()


def test_verify_refusals_and_flip_changes_exactly_three_keys(tmp_path):
    reg = tmp_path / "registry.json"
    reg.write_text(REG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    before = reg.read_text(encoding="utf-8")
    h = RC.hash_of(json.loads(before)["sports"]["NAS"])
    rc, out = _run_verify(["NAS", "--hash", "0" * 64], reg)
    assert rc == 1 and "REFUSED" in out and reg.read_text(encoding="utf-8") == before
    corr = tmp_path / "c.json"
    corr.write_text(json.dumps({"scoring.tables.driver.per_stat.laps_led": None}))
    rc, out = _run_verify(["NAS", "--hash", h, "--corrections", str(corr)], reg)
    assert rc == 1 and "open" in out and reg.read_text(encoding="utf-8") == before
    rc, out = _run_verify(["NAS", "--hash", h], reg)
    assert rc == 0
    a, b = json.loads(before), json.loads(reg.read_text(encoding="utf-8"))
    sc = b["sports"]["NAS"]["scoring"]
    assert sc["verified"] is True and sc["verified_hash"] == h and re.match(r"\d{4}-\d{2}-\d{2}$", sc["verified_at"])
    for k in ("verified", "verified_at", "verified_hash"):
        a["sports"]["NAS"]["scoring"].pop(k, None)
        b["sports"]["NAS"]["scoring"].pop(k, None)
    assert a == b                                                    # nothing else changed
    changed = [ln for ln in before.splitlines() if ln not in reg.read_text(encoding="utf-8").splitlines()]
    assert len(changed) <= 2                                         # the layout is kept (in-place edit)
    # self-invalidation: any rules edit after the flip makes NAS unverified everywhere Python reads it
    from pipeline import sports
    assert sports.load(reg)["sports"]["NAS"]["scoring"]["verified"] is True
    reg.write_text(reg.read_text(encoding="utf-8").replace('"laps_led": 0.25', '"laps_led": 0.3', 1), encoding="utf-8")
    assert sports.load(reg)["sports"]["NAS"]["scoring"]["verified"] is False
    rc, out = _run_verify(["--status"], reg)
    assert rc == 0 and re.search(r"^NAS\s+stale", out, re.M) and len(out.strip().splitlines()) == 1 + len(a["sports"])
