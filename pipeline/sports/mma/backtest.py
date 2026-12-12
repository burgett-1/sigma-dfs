"""Walk-forward MMA backtest (W3.4) -> data/mma/audit.json.

Every UFC card in the history is predicted from fights before its date. Win
probability comes from the Elo rating (labelled: no historical odds are free).
Metrics:
- win Brier and log loss vs 50/50;
- method log loss (KO / SUB / DEC of the actual winner) vs the weight-class base rates;
- finish-round calibration (predicted vs actual share of R1 finishes);
- DK points MAE, RMSE and correlation vs the career-mean baseline (shrunk to the
  weight class with k = 3 fights);
- quantile coverage of DK points (q10 / q50 / q90).

    python -m pipeline.sports.mma.backtest --history DIR [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import get
from ..paths import paths
from . import data as D
from . import model as M
from . import sim as MS

S_BT = 2000
MIN_PRIOR_FIGHTS = 200
BASE_K = 3.0
METHODS = ("KO", "SUB", "DEC")


def run(hist: pd.DataFrame) -> pd.DataFrame:
    hist = hist.copy()
    hist["date"] = hist["date"].astype(str)
    out = []
    rng = np.random.default_rng(5)
    first = hist.groupby("event_id")["date"].min()
    for eid in first.sort_values().index:                 # a card can span two UTC dates: group by event
        card, date = hist[hist["event_id"] == eid], first[eid]
        prior = hist[hist["date"] < date]
        if len(prior) < MIN_PRIOR_FIGHTS:
            continue
        F = M.Features(prior, date)
        pw = prior[prior["win"] + prior["result"].eq("L").astype(int) > 0]
        lead = pw.drop_duplicates("bout_id", keep="first")               # the bout's first-listed fighter
        prior_a_rate = float(lead["win"].mean()) if len(lead) else 0.5
        cls_mean = prior.groupby("weight_class")["dk_fp"].mean().to_dict()
        all_mean = float(prior["dk_fp"].mean())
        g = prior.groupby("fighter_id")["dk_fp"].agg(["sum", "count"])
        for bid, b in card.groupby("bout_id"):
            if len(b) != 2:
                continue
            a, o = b.iloc[0], b.iloc[1]
            p_a = M.elo_p(F, a["fighter_id"], o["fighter_id"])
            par = M.bout_params(F, {"fighter_id": a["fighter_id"]}, {"fighter_id": o["fighter_id"]}, p_a,
                                int(a["sched_rounds"]), a["weight_class"])
            res = MS.simulate_bout(par, S_BT, rng)
            wc = a["weight_class"]
            base_m = [(F.cls_finish.get(wc) or M.DEFAULT_FINISH).get("KO", 0.3),
                      (F.cls_finish.get(wc) or M.DEFAULT_FINISH).get("SUB", 0.18)]
            base_m = [max(x, 0.01) for x in base_m]
            base_m.append(max(1 - sum(base_m), 0.05))
            del base_m
            for j, r in enumerate((a, o)):
                pts = res["points"][:, j]
                cm = cls_mean.get(wc, all_mean)
                s = g.loc[r["fighter_id"]] if r["fighter_id"] in g.index else None
                base = float((s["sum"] + BASE_K * cm) / (s["count"] + BASE_K)) if s is not None else cm
                q = np.quantile(pts, [0.1, 0.5, 0.9])
                row = {"date": date, "bout_id": bid, "fighter_id": r["fighter_id"], "actual": float(r["dk_fp"]),
                       "model": float(pts.mean()), "base": base, "below10": float(r["dk_fp"] < q[0]),
                       "below50": float(r["dk_fp"] < q[1]), "below90": float(r["dk_fp"] < q[2]),
                       "has_stats": int(r["has_stats"])}
                if j == 0:
                    row.update({"p_win": float(res["win"][:, 0].mean()), "won": int(a["win"]), "decided": int(a["win"] or o["win"]),
                                "experienced": int(F.n_fights(a["fighter_id"]) >= 3 and F.n_fights(o["fighter_id"]) >= 3),
                                "base_p": float(prior_a_rate)})
                    if a["win"] or o["win"]:
                        winner = 0 if a["win"] else 1
                        meth = (a if a["win"] else o)["method"]
                        mi = {"KO": 0, "SUB": 1, "DQ": 0}.get(meth, 2)
                        sel = res["win"][:, winner]
                        raw = par["method_raw_a" if winner == 0 else "method_raw_b"]
                        prod = par["method_a" if winner == 0 else "method_b"]
                        row.update({"method_ll": float(-np.log(max(prod[mi], 1e-6))),
                                    "method_base_ll": float(-np.log(max(par["method_base"][mi], 1e-6))),
                                    "m_raw": float(raw[mi]), "m_base": float(par["method_base"][mi]), "card": eid,
                                    "p_r1": float(((res["finish_round"] == 1) & sel).sum() / max(sel.sum(), 1)),
                                    "r1": int((a if a["win"] else o)["finish_round"] == 1)})
                out.append(row)
    return pd.DataFrame(out)


WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def _ll_w(m: pd.DataFrame, w: float) -> float:
    return float(-np.log(np.clip(w * m["m_raw"] + (1 - w) * m["m_base"], 1e-6, 1)).mean())


def method_crossfit(m: pd.DataFrame) -> dict:
    """F4: the fighter-term weight chosen on alternate cards and scored on the others
    (both ways), against the base rate on the same bouts."""
    cards = sorted(m["card"].unique())
    half = {c: k % 2 for k, c in enumerate(cards)}
    fold = m["card"].map(half)
    out, picks = [], []
    for f in (0, 1):
        tr, te = m[fold != f], m[fold == f]
        w = min(WEIGHTS, key=lambda x: _ll_w(tr, x))
        picks.append(w)
        out.append((len(te), _ll_w(te, w), _ll_w(te, 0.0)))
    n = sum(o[0] for o in out)
    return {"weights": picks, "logloss": round(sum(o[0] * o[1] for o in out) / n, 4),
            "base_logloss": round(sum(o[0] * o[2] for o in out) / n, 4),
            "grid_full_sample": {str(w): round(_ll_w(m, w), 4) for w in WEIGHTS}}


def report(df: pd.DataFrame) -> dict:
    sc = get("MMA")["scoring"]
    rep = {"version": 1, "sport": "MMA", "generated_at": datetime.now(timezone.utc).isoformat(),
           "method": "walk-forward by card, fights before each card only; win probability from an Elo rating "
                     "(no historical odds are free)",
           "win_prob_source": "rating", "scoring": {"id": sc["id"], "verified": bool(sc.get("verified")), "source": sc.get("source")}}
    if df.empty:
        return rep
    w = df[df["decided"] == 1] if "decided" in df else df.iloc[0:0]
    if len(w):
        p = np.clip(w["p_win"].to_numpy(), 1e-4, 1 - 1e-4)
        y = w["won"].to_numpy()
        bp = w["base_p"].to_numpy()
        ex = w[w["experienced"] == 1]
        pe = np.clip(ex["p_win"].to_numpy(), 1e-4, 1 - 1e-4)
        rep["win_restated"] = {"base_rate_brier": round(float(((bp - y) ** 2).mean()), 4),
                               "experienced_n": int(len(ex)),
                               "experienced_brier": round(float(((pe - ex["won"].to_numpy()) ** 2).mean()), 4) if len(ex) else None}
        rep["win"] = {"n": int(len(w)), "brier": round(float(((p - y) ** 2).mean()), 4),
                      "logloss": round(float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), 4),
                      "logloss_5050": round(float(np.log(2)), 4)}
    m = df[df["method_ll"].notna()] if "method_ll" in df else df.iloc[0:0]
    if len(m):
        cf = method_crossfit(m)
        rep["method"] = {"n": int(len(m)), "logloss": round(float(m["method_ll"].mean()), 4),
                         "base_logloss": round(float(m["method_base_ll"].mean()), 4),
                         "shrink_weight": M.METHOD_WEIGHT, "crossfit": cf,
                         "r1_pred": round(float(m["p_r1"].mean()), 4), "r1_actual": round(float(m["r1"].mean()), 4)}
    d = df[df["has_stats"] == 1]
    err = lambda a: {"mae": round(float((d[a] - d["actual"]).abs().mean()), 3),            # noqa: E731
                     "rmse": round(float(np.sqrt(((d[a] - d["actual"]) ** 2).mean())), 3),
                     "corr": round(float(np.corrcoef(d[a], d["actual"])[0, 1]), 3) if len(d) > 2 else None,
                     "bias": round(float((d[a] - d["actual"]).mean()), 3)}
    rep["dk_points"] = {"n": int(len(d)), "model": err("model"), "career_mean": err("base")}
    rep["coverage"] = {"0.1": round(float(d["below10"].mean()), 4), "0.5": round(float(d["below50"].mean()), 4),
                       "0.9": round(float(d["below90"].mean()), 4)}
    rep["population"] = {"fights": int(len(df) // 2), "cards": int(df["date"].nunique()),
                         "from": str(df["date"].min()), "to": str(df["date"].max())}
    return rep


def run_all(hist: pd.DataFrame, write: bool = True, out_root: Path | None = None) -> dict:
    t0 = time.time()
    rep = report(run(hist))
    rep["runtime_s"] = round(time.time() - t0, 1)
    if write:
        P = paths("MMA", out_root)
        P.root.mkdir(parents=True, exist_ok=True)
        (P.root / "audit.json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MMA walk-forward backtest")
    ap.add_argument("--history", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rep = run_all(D.load_history(Path(a.history)), write=bool(a.out), out_root=Path(a.out) if a.out else None)
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
