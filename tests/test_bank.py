"""Scenario banks (W3.14 AC12): int16/base64 round trip within 0.05 points, the
shared fixture vector, resampling, pruning, the bank-vs-structural-sim summary
and pair / wave correlation checks, and the sim.py dispatch."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from pipeline.sports import bank as BK

FIX = json.loads((Path(__file__).parent / "fixtures" / "sports" / "conformance_w3.json").read_text())


def test_round_trip_error():
    rng = np.random.default_rng(1)
    scen = (rng.gamma(2.0, 30.0, size=(300, 40)) - 5).astype(np.float32)
    d = BK.doc(7, list(range(100, 140)), scen, 300, rng)
    ids, back = BK.load(d)
    assert ids == list(range(100, 140)) and np.abs(back - scen).max() <= 0.05 + 1e-6


def test_fixture_vector_decodes_exactly():
    v = FIX["bank"]
    ids, rows = BK.load(v["doc"])
    assert ids == v["doc"]["players"]
    assert [[round(float(x), 1) for x in r] for r in rows] == v["expected"]
    assert np.abs(rows - np.array(v["source"])).max() <= 0.05 + 1e-6


def test_doc_subsamples_to_k_and_rejects_bad_sizes():
    scen = np.arange(50 * 3, dtype=np.float32).reshape(50, 3)
    d = BK.doc(1, [1, 2, 3], scen, 10, np.random.default_rng(0))
    assert d["K"] == 10
    with pytest.raises(ValueError):
        BK.decode(d["data"], 11, 3)
    with pytest.raises(ValueError):
        BK.load({**d, "version": 2})


def test_resample_and_columns():
    scen = np.arange(20, dtype=np.float32).reshape(10, 2)
    x = BK.resample(scen, 1000, np.random.default_rng(2))
    assert x.shape == (1000, 2) and set(x[:, 0].tolist()) <= set(scen[:, 0].tolist())
    assert BK.columns([5, 6, 7], [7, 9, 5]).tolist() == [2, -1, 0]


def test_prune_keeps_current_slates(tmp_path):
    for dg in (1, 2):
        BK.write(tmp_path / f"{dg}.json", {"x": dg})
    now = datetime.now(timezone.utc) + timedelta(days=10)
    gone = BK.prune(tmp_path, now=now, keep={2})
    assert gone == ["1.json"] and (tmp_path / "2.json").exists()


def test_bank_summary_matches_structural_mma_sim():
    from pipeline.sports.mma import sim as MS
    rate = {"strikes": 7.0, "sig_strikes": 4.0, "td": 0.15, "control_s": 20.0, "rev": 0.01, "kd": 0.03}
    par = {"p_a": 0.6, "method_a": [0.35, 0.15, 0.5], "method_b": [0.3, 0.2, 0.5], "round_share": [0.5, 0.3, 0.2],
           "sched_rounds": 3, "r1_times": None, "rate_a": rate, "rate_b": dict(rate)}
    full = MS.simulate_bout(par, 20000, np.random.default_rng(3))["points"]
    d = BK.doc(1, [1, 2], full, 2000, np.random.default_rng(4))
    _, bank = BK.load(d)
    s_full, s_bank = BK.summary(full), BK.summary(bank)
    for k in ("mean", "q10", "q50", "q90"):
        tol = np.maximum(0.02 * np.abs(s_full[k]), 0.5)
        if k == "q50":
            tol = np.maximum(tol, 0.06 * np.abs(s_full[k]))       # the median sits in the bonus gap (bimodal)
        assert (np.abs(s_full[k] - s_bank[k]) <= tol + 1.5).all()
    c_full = np.corrcoef(full.T)[0, 1]
    c_bank = np.corrcoef(bank.T)[0, 1]
    assert abs(c_full - c_bank) <= 0.03 + 0.03


def test_sim_dispatch_uses_bank_rows():
    from pipeline import sim
    from pipeline.sports import slots
    rows = [{"name": f"F{i}", "team_dk": f"F{i}", "opp_dk": "", "proj": 50.0, "mean": 50.0, "std_dev": 10.0, "salary": 8000,
             "position": "F", "draftable_id": 100 + i, "competition_id": f"B{i // 2}", "own": 25.0, "q": None}
            for i in range(8)]
    scen = np.tile(np.arange(8, dtype=np.float32), (5, 1)) + np.arange(5, dtype=np.float32)[:, None] * 100
    pool = sim.build_pool(rows, "classic", slots.spec("MMA", "classic"), bank=([100 + i for i in range(8)], scen))
    x = sim.sample_scores(pool, 50, np.random.default_rng(1), {})
    assert set((x[:, 0] // 100).astype(int).tolist()) <= {0, 1, 2, 3, 4}
    assert (x[:, 3] - x[:, 0] == 3).all()                          # a whole row each draw
