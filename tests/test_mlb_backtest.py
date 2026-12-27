"""MLB backtest (B9, W4.14.7 / AC18): walk-forward over 2025 + 2026 on the local history
(read-only; skip if absent). The full run is a dev step (SIGMA_W4B_BT=1) writing
<data>/mlb/audit.json; the default test runs a short slice and checks the audit shape."""
import json
import os
import time
from pathlib import Path

import pandas as pd
import pytest

from pipeline.sports.mlb import backtest as B
from pipeline.sports.mlb import data as D
from pipeline.sports.mlb import model as M

REPO = Path(__file__).resolve().parents[1]
HIST = REPO / "data" / "mlb" / "history"
CACHE = REPO / "data" / ".devcache" / "cache" / "mlb"
_ok = pytest.mark.skipif(not (HIST / "player_games.csv.gz").exists(), reason="local history only")


def _load():
    pg, gm = D.load_history(HIST)
    sch = pd.read_csv(HIST / "schedule.csv.gz") if (HIST / "schedule.csv.gz").exists() else pd.DataFrame()
    return pg, gm, sch, M.load_hands(CACHE)


@_ok
def test_walk_forward_slice_shape():
    pg, gm, sch, hands = _load()
    t0 = time.time()
    rec = B.walk_forward(pg, gm, seasons=(2025,), n=200, hands=hands, cache_dir=CACHE, max_days=2, every=30)
    print("\nslice", {k: len(v) for k, v in rec.items()}, round(time.time() - t0, 1), "s")
    assert len(rec["H"]) == 18 * len(rec["P"]) // 2 and len(rec["T"]) == len(rec["P"]) > 10
    assert (rec["H"]["date"] < "2026").all()
    m = B.metrics(rec)
    assert {"hitter", "pitcher", "team_runs"} <= set(m["all"])


@_ok
@pytest.mark.skipif(os.environ.get("SIGMA_W4B_BT") != "1", reason="full backtest: set SIGMA_W4B_BT=1")
def test_full_walk_forward_audit():
    pg, gm, sch, hands = _load()
    t0 = time.time()
    doc = B.run_all(pg, out_root=REPO / "data", games=gm, schedule=sch, n=int(os.environ.get("SIGMA_W4B_BT_N", "300")),
                    last_days=None, hands=hands, cache_dir=CACHE)
    doc["design"]["runtime_s"] = round(time.time() - t0, 1)
    out = REPO / "data" / ".devcache" / "w4b" / "B9"
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit_full.json").write_text(json.dumps(doc, indent=1))
    print("\nAUDIT", json.dumps({"metrics": doc["metrics"]["all"], "verdicts": doc["verdicts"], "ppd": {
        k: doc["ppd"].get(k) for k in ("n", "postponed", "brier", "brier_base")}}, indent=1))
    assert (REPO / "data" / "mlb" / "audit.json").exists()


def test_baseline_cache_is_keyed_by_day_not_object_id():
    """A4B-6: the trailing-mean baselines are cached per walk-forward day; a new Features object
    for another day (even one that reuses a freed object's id) gets its own baselines."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "mlb"))
    import synthetic_mlb as SY
    h = SY.history().assign(dk_fp=lambda d: d["dk_fp"] if "dk_fp" in d else 0.0)
    days = sorted(h["date"].astype(str).unique())
    want = {}
    for day in (days[10], days[30]):
        B._BASE_CACHE.clear()
        want[day] = B._starts(M.Features(h[h["date"].astype(str) < day], day, {}))
    assert want[days[10]]["lg_h"] != want[days[30]]["lg_h"]
    B._BASE_CACHE.clear()
    for day in (days[10], days[30], days[10]):            # objects freed between days: ids may repeat
        F = M.Features(h[h["date"].astype(str) < day], day, {})
        assert B._starts(F) == want[day]
        assert B._starts(F) is B._starts(F)               # cached within the day
        del F
