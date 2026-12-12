"""Walk-forward GOLF backtest (W3.5.6) -> data/golf/audit.json.

Every PGA TOUR event in the requested seasons is predicted from rounds before it
(skills from model.fit, cut / finish from the tournament simulation, S = 1000).
Metrics against trailing baselines:
- round-score RMSE: the model's -skill vs the trailing 24-round adjusted mean,
  scored on strokes relative to the event-round field mean;
- made-cut Brier vs the trailing make-cut rate (events with a cut);
- top-10 and win log loss; finish-rank Spearman (cut-makers) vs the baseline's rank;
- cut-line strokes MAE (simulated median cut vs ESPN's cut score, to par);
- quantile coverage of round scores (q10 / q50 / q90 of N(-skill, sigma)).
DK points are not scored: ESPN has no hole-by-hole data, so hole components can
only be estimated ("hole components estimated"). The DataGolf-less limits are stated.

    python -m pipeline.sports.golf.backtest --history DIR [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import get
from ..paths import paths
from . import model as M
from . import sim as GS

MIN_PRIOR_ROUNDS = 400
S_BT = 1000
LIMITS = ("Free ESPN-based model (OA-3 DataGolf not approved): total strokes only, no strokes-gained categories "
          "or course fit; thin coverage of non-PGA-TOUR golfers; no per-hole data, so DK hole points are estimated "
          "and not backtested.")


def _rank(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank().to_numpy()


def _spearman(a, b) -> float | None:
    if len(a) < 5:
        return None
    return float(np.corrcoef(_rank(np.asarray(a)), _rank(np.asarray(b)))[0, 1])


def run(hist: pd.DataFrame, seasons: list[int]) -> dict:
    hist = hist.copy()
    hist["date"] = hist["date"].astype(str)
    events = (hist[hist["season"].isin(seasons)].drop_duplicates("event_id")
              .sort_values("date")[["event_id", "event", "date", "par", "n_field", "cut_score", "major"]])
    rr, ev_rows = [], []
    for _, e in events.iterrows():
        prior = hist[hist["date"] < e["date"]]
        if len(prior) < MIN_PRIOR_ROUNDS:
            continue
        ed = hist[hist["event_id"] == e["event_id"]]
        skills = M.fit(prior)
        base = M.trailing_baseline(prior, e["date"])
        mk = prior.drop_duplicates(["event_id", "golfer_id"])
        cut_rate = mk.groupby("golfer_id")["made_cut"].agg(["sum", "count"])
        golfers = ed.drop_duplicates("golfer_id")
        field = M.field_skills([{"golfer_id": g, "salary": 0, "wave_r1": ""} for g in golfers["golfer_id"]], skills)
        # round scores relative to the event-round field mean
        m = ed.groupby("round")["strokes"].transform("mean")
        rel = (ed["strokes"] - m).to_numpy()
        sk = {f["golfer_id"]: f for f in field}
        for (_, r), y in zip(ed.iterrows(), rel):
            f = sk[r["golfer_id"]]
            rr.append({"y": y, "model": -f["skill"], "sigma": f["sigma"], "base": -base.get(r["golfer_id"], 0.0),
                       "low": f["low_history"]})
        course = str(ed["course"].iloc[0]) if len(ed) else ""
        level, _ = M.course_level(prior, course, e["date"], skills)
        seed = int(e["event_id"][-6:])
        sim = GS.simulate(field, S_BT, np.random.default_rng(seed), par_total=int(e["par"]), event_name=e["event"],
                          level=level)
        rule0 = GS.cut_rule(e["event"], len(field))
        pc, pc_src = M.prior_cut(prior, e["event"], e["date"])
        sc = M.sim_cut(sim["strokes"], rule0, int(e["par"]))
        if pc is not None and sc is not None:
            # F5: move the scoring level so the simulated cut meets the blend with the prior cut
            level += (1 - M.CUT_BLEND) * (pc - sc) / 2.0
            sim = GS.simulate(field, S_BT, np.random.default_rng(seed), par_total=int(e["par"]), event_name=e["event"],
                              level=level)
        live_cut = None
        if rule0 is not None:
            # live projection after R1: R1 strokes fixed, R2 simulated
            r1 = ed[ed["round"] == 1].set_index("golfer_id")["strokes"]
            state = {f["golfer_id"]: {"done": {1: float(r1[f["golfer_id"]])}, "cur": None, "cut": None}
                     for f in field if f["golfer_id"] in r1.index}
            # R1 shows the course's scoring level: re-centre R2 on it (field-adjusted)
            sk_of = {f["golfer_id"]: f["skill"] for f in field}
            r1_adj = [r1[g] - int(e["par"]) + sk_of[g] for g in r1.index if g in sk_of]
            lvl_live = M.LIVE_LEVEL_W * float(np.mean(r1_adj)) + (1 - M.LIVE_LEVEL_W) * level if r1_adj else level
            live = GS.simulate(field, 400, np.random.default_rng(seed + 1), par_total=int(e["par"]),
                               event_name=e["event"], level=lvl_live, state=state, rounds=(1, 2))
            live_cut = M.sim_cut(live["strokes"], rule0, int(e["par"]))
        actual = golfers.set_index("golfer_id")
        cut_line = None
        rule = GS.cut_rule(e["event"], len(field))
        if rule is not None:
            r2 = sim["strokes"][:, :, :2].sum(axis=2)
            kth = np.sort(r2, axis=1)[:, min(int(rule["top"]), len(field)) - 1]
            cut_line = float(np.median(kth) - 2 * int(e["par"]))
        exp_fin = np.where(sim["finish"] > 0, sim["finish"], len(field)).mean(axis=0)
        for j, f in enumerate(field):
            a = actual.loc[f["golfer_id"]]
            cr = cut_rate.loc[f["golfer_id"]] if f["golfer_id"] in cut_rate.index else None
            ev_rows.append({"event_id": e["event_id"], "has_cut": rule is not None, "made_cut": int(a["made_cut"]),
                            "p_cut": float(sim["p_cut"][j]),
                            "base_cut": float((cr["sum"] + 5 * 0.55) / (cr["count"] + 5)) if cr is not None else 0.55,
                            "top10": int(0 < a["finish_pos"] <= 10), "p_top10": float(sim["p_top10"][j]),
                            "win": int(a["finish_pos"] == 1), "p_win": float(sim["p_win"][j]),
                            "finish": int(a["finish_pos"]), "exp_finish": float(exp_fin[j]),
                            "base_score": base.get(f["golfer_id"], 0.0), "cut_line": cut_line,
                            "cut_actual": e["cut_score"], "cut_live": live_cut, "cut_prior": pc, "cut_prior_src": pc_src})
    return {"rounds": pd.DataFrame(rr), "golfers": pd.DataFrame(ev_rows)}


def _ll(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, dtype=float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def report(res: dict) -> dict:
    r, g = res["rounds"], res["golfers"]
    out = {"version": 1, "sport": "GOLF", "generated_at": datetime.now(timezone.utc).isoformat(),
           "method": "walk-forward by event, rounds before each event only; ESPN round scores", "limits": LIMITS,
           "dk_points": "hole components estimated (no ESPN hole-by-hole data): not backtested",
           "scoring": {k: get("GOLF")["scoring"].get(k) for k in ("id", "verified", "source")}}
    if r.empty:
        return out
    rmse = lambda a: float(np.sqrt(((r["y"] - a) ** 2).mean()))   # noqa: E731
    out["round_score"] = {"n": int(len(r)), "model_rmse": round(rmse(r["model"]), 4), "baseline_rmse": round(rmse(r["base"]), 4),
                          "zero_rmse": round(rmse(0.0), 4)}
    out["round_score"]["ratio"] = round(out["round_score"]["model_rmse"] / out["round_score"]["baseline_rmse"], 4)
    from math import erf
    cdf = np.array([0.5 * (1 + erf((y - mu) / (s * math.sqrt(2)))) for y, mu, s in zip(r["y"], r["model"], r["sigma"])])
    out["coverage"] = {q: round(float((cdf < float(q)).mean()), 4) for q in ("0.1", "0.5", "0.9")}
    gc = g[g["has_cut"]]
    if len(gc):
        out["made_cut"] = {"n": int(len(gc)), "brier": round(float(((gc["p_cut"] - gc["made_cut"]) ** 2).mean()), 4),
                           "baseline_brier": round(float(((gc["base_cut"] - gc["made_cut"]) ** 2).mean()), 4)}
        out["made_cut"]["ratio"] = round(out["made_cut"]["brier"] / out["made_cut"]["baseline_brier"], 4)
    out["top10_logloss"] = round(_ll(g["top10"], g["p_top10"]), 4)
    out["win_logloss"] = round(_ll(g["win"], g["p_win"]), 4)
    sp_m, sp_b = [], []
    for _, e in g[g["finish"] > 0].groupby("event_id"):
        a = _spearman(-e["finish"], -e["exp_finish"])
        b = _spearman(-e["finish"], e["base_score"])
        if a is not None and b is not None:
            sp_m.append(a)
            sp_b.append(b)
    out["finish_spearman"] = {"events": len(sp_m), "model": round(float(np.mean(sp_m)), 4) if sp_m else None,
                              "baseline": round(float(np.mean(sp_b)), 4) if sp_b else None}
    cl = g.drop_duplicates("event_id")
    cl = cl[cl["cut_line"].notna() & cl["cut_actual"].notna() & (cl["has_cut"])]
    same = cl[cl["cut_prior_src"] == "same event, last year"]
    mae = lambda a, b: round(float((a - b).abs().mean()), 3) if len(a) else None      # noqa: E731
    out["cut_line_mae"] = {
        "events": int(len(cl)), "mae": mae(cl["cut_line"], cl["cut_actual"]),
        "same_event_events": int(len(same)), "mae_same_event": mae(same["cut_line"], same["cut_actual"]),
        "baseline_same_event_last_year": mae(same["cut_prior"], same["cut_actual"]),
        "baseline_all_prior_cuts": mae(cl["cut_prior"].fillna(cl["cut_actual"].mean()), cl["cut_actual"]),
        "live_after_r1_mae": mae(cl["cut_live"].dropna(), cl.loc[cl["cut_live"].notna(), "cut_actual"]),
        "blend_weight_on_sim": M.CUT_BLEND}
    return out


def run_all(hist: pd.DataFrame, seasons: list[int] | None = None, write: bool = True, out_root: Path | None = None) -> dict:
    t0 = time.time()
    seasons = seasons or sorted(int(s) for s in hist["season"].unique())
    rep = report(run(hist, seasons))
    rep["runtime_s"] = round(time.time() - t0, 1)
    if write:
        P = paths("GOLF", out_root)
        P.root.mkdir(parents=True, exist_ok=True)
        (P.root / "audit.json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GOLF walk-forward backtest")
    ap.add_argument("--history", required=True)
    ap.add_argument("--out")
    ap.add_argument("--seasons", type=int, nargs="+")
    a = ap.parse_args(argv)
    from . import data as D
    hist = D.load_history(Path(a.history))
    rep = run_all(hist, a.seasons, write=bool(a.out), out_root=Path(a.out) if a.out else None)
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
