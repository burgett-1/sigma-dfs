"""Production reconciliation (W3.14 AC15): on fixtures with known DK averages,
reconcile.json reports the right n, gap and shares; it uses only games before
the CSV's archive date, goalies only when toi > 0, and never touches audit.json."""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from pipeline import config
from pipeline.sports import reconcile as RC


def _hist():
    rows = []
    for d, fp in (("2026-11-01", 10.0), ("2026-11-05", 20.0), ("2026-12-20", 99.0)):   # last game is after the CSV date
        rows.append({"season": 2026, "date": d, "name": "Alpha Skater", "team": "BOS", "position": "C", "toi_s": 900,
                     "dk_fp": fp, "g": 1})
    for d, fp, toi in (("2026-11-02", 12.0, 3600), ("2026-11-03", 0.0, 0)):            # a dressed backup: toi 0
        rows.append({"season": 2026, "date": d, "name": "Beta Goalie", "team": "BOS", "position": "G", "toi_s": toi,
                     "dk_fp": fp, "g": 0})
    return pd.DataFrame(rows)


CSV = ("Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame,Status\n"
       "C,Alpha Skater (1),Alpha Skater,1,C/UTIL,5000,TOR@BOS 12/10/2026 07:00PM ET,BOS,15.1,\n"
       "G,Beta Goalie (2),Beta Goalie,2,G,8000,TOR@BOS 12/10/2026 07:00PM ET,BOS,12.0,\n"
       "C,Gamma Missing (3),Gamma Missing,3,C/UTIL,3000,TOR@BOS 12/10/2026 07:00PM ET,BOS,4.0,\n")


def test_compare_uses_prior_games_and_goalie_toi():
    m = RC.compare(RC.read_csv_rows(CSV), _hist(), datetime(2026, 12, 10, tzinfo=timezone.utc))
    by = {r["name"]: r for _, r in m.iterrows()}
    assert set(by) == {"Alpha Skater", "Beta Goalie"}
    assert by["Alpha Skater"]["ours"] == pytest.approx(15.0) and by["Alpha Skater"]["n"] == 2
    assert by["Beta Goalie"]["ours"] == pytest.approx(12.0) and by["Beta Goalie"]["n"] == 1
    s = RC.summarize(m)
    assert s["n"] == 2 and s["mean_gap"] == pytest.approx((-0.1 + 0.0) / 2)
    assert s["within_0.15"] == 1.0 and s["within_0.25"] == 1.0


def test_run_writes_reconcile_only():
    root = Path(config.DATA_DIR)
    pre = root / "nhl" / "state" / "salaries_prelock"
    pre.mkdir(parents=True)
    (pre / "777.csv").write_text(CSV)
    os.utime(pre / "777.csv", (time.time(), datetime(2026, 12, 10, 12, tzinfo=timezone.utc).timestamp()))
    (root / "nhl" / "audit.json").write_text('{"keep": 1}')
    doc = RC.run("NHL", _hist(), now=datetime(2026, 12, 11, tzinfo=timezone.utc))
    assert doc["overall"]["n"] == 2 and doc["slates"][0]["dg"] == "777"
    assert json.loads((root / "nhl" / "reconcile.json").read_text())["overall"]["n"] == 2
    assert json.loads((root / "nhl" / "audit.json").read_text()) == {"keep": 1}


def test_old_archives_are_ignored():
    root = Path(config.DATA_DIR)
    pre = root / "nfl" / "state" / "salaries_prelock"
    pre.mkdir(parents=True)
    (pre / "1.csv").write_text(CSV)
    os.utime(pre / "1.csv", (time.time(), datetime(2026, 10, 1, tzinfo=timezone.utc).timestamp()))
    doc = RC.run("NFL", _hist(), now=datetime(2026, 12, 11, tzinfo=timezone.utc))
    assert doc["overall"] == {"n": 0} and doc["slates"] == []
