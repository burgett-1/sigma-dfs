"""W4.4.2: NAS strength model pieces (PL fit, features, hazards, tracks)."""
import json
from pathlib import Path

import numpy as np

from pipeline.sports.nas import model as M


def test_pl_recovers_order():
    rng = np.random.default_rng(1)
    true = np.linspace(1.5, -1.5, 12)
    orders = [np.argsort(-(true + rng.gumbel(size=12))) for _ in range(300)]
    th = M.pl_fit(orders, np.ones(300), 12)
    assert np.corrcoef(th, true)[0, 1] > 0.95


def test_strength_uses_only_prior_races():
    import sys
    sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "nas"))
    import synthetic_nas as H
    df, _ = H.history()
    a = M.strength(df, before="2026-05-01")
    b = M.strength(df[df["date"] < "2026-05-01"], before="2026-05-01")
    assert a.keys() == b.keys() and all(abs(a[k]["theta"] - b[k]["theta"]) < 1e-9 for k in a)
    hz = M.hazards(df)
    assert set(hz["types"]) == set(M.TYPES)


def test_tracks_table():
    doc = json.loads((Path(M.__file__).with_name("tracks.json")).read_text())
    t = doc["tracks"]
    assert {t[k]["type"] for k in t} <= set(M.TYPES)
    assert t["105"]["type"] == t["82"]["type"] == t["111"]["type"] == "superspeedway"
    assert M.track_type(99999, t) == "intermediate"
    assert all(-90 <= v["lat"] <= 90 and -180 <= v["lon"] <= 180 for v in t.values())


def test_params_from_registry():
    p = M.load_params()
    assert set(M.TYPES) <= set(p) and all(len(v) == len(M.FEATURES) for v in p["coefs"].values())
