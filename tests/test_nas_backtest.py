"""W4.4.7: the NAS walk-forward backtest runs on pre-race information only and
reports every W4.4.7 metric per track type with n (synthetic league, small S)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "nas"))
import synthetic_nas as H  # noqa: E402

from pipeline.sports.nas import backtest as B  # noqa: E402


def test_walk_forward_report(tmp_path):
    df, rt = H.history()
    df["season"] = [2025 if d < "2026-06-01" else 2026 for d in df["date"]]
    rt["season"] = [2025 if d < "2026-06-01" else 2026 for d in rt["date"]]
    rep = B.run_all(df, rt, seasons=[2026], write=True, out_root=tmp_path, S=300)
    o = rep["overall"]
    for k in ("rmse", "rmse_base", "corr", "corr_base", "finish_spearman", "finish_spearman_base", "led20_brier",
              "led20_brier_base", "fast_mae", "fast_mae_base", "dnf_brier", "dnf_brier_base", "cov_q10", "cov_q50",
              "cov_q90", "n", "races"):
        assert k in o
    assert set(o["targets"]) == {"rmse_le_0.97_base", "corr_ge_base", "finish_spearman_ge_base_plus_0.02",
                                 "led20_brier_le_0.95_base", "fast_mae_le_base", "dnf_brier_le_base",
                                 "coverage_within_0.06"}
    assert all("n" in m for m in rep["by_track_type"].values())
    assert set(rep["fidelity"]) == {"corr", "hhi"}
    assert (tmp_path / "nas" / "audit.json").exists()
    assert o["finish_spearman"] > 0.3            # the synthetic league is skill-driven


def test_no_lookahead():
    """Features of a race come from races strictly before its date."""
    df, rt = H.history()
    B._FEATS.clear()
    B.walk(df, rt, [2026], S=50, race_ids=[df["race_id"].max()])
    for (_, rid, n_prior), _ in B._FEATS.items():
        d = df.loc[df["race_id"] == rid, "date"].iloc[0]
        assert n_prior == int((df["date"] < d).sum())


def test_blend_is_walk_forward():
    """W4a round 2: a race's blended projection and led-20 calibration use only
    earlier races; changing a later race's outcome leaves earlier rows unchanged."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(0)
    rows = []
    for k in range(30):
        for j in range(20):
            b = rng.normal(30, 8)
            rows.append({"race_id": k, "date": f"2026-{1 + k // 28:02d}-{1 + k % 28:02d}", "season": 2026, "tt": "short",
                         "pred_fp": b + rng.normal(0, 4), "base_fp": b + rng.normal(0, 4), "actual_fp": b + rng.normal(0, 10),
                         "p_led20": rng.uniform(0.01, 0.3), "base_led20": rng.uniform(0.01, 0.3),
                         "actual_led": int(rng.integers(0, 60)), "q10": 0.0, "q50": 0.0, "q90": 0.0})
    d = pd.DataFrame(rows)
    a, full = B.stack(d, min_races=10)
    d2 = d.copy()
    d2.loc[d2["race_id"] == 29, ["actual_fp", "actual_led"]] = [500.0, 200]
    b, _ = B.stack(d2, min_races=10)
    early = a["race_id"] < 29
    assert np.allclose(a.loc[early, "proj_fp"], b.loc[early, "proj_fp"])
    assert np.allclose(a.loc[early, "p_led20_cal"], b.loc[early, "p_led20_cal"])
    assert not np.allclose(a.loc[a["race_id"] >= 10, "proj_fp"], 0.5 * (a["pred_fp"] + a["base_fp"])[a["race_id"] >= 10])
    assert len(full["fp"]) == 3 and len(full["led20"]) == 3
