"""Walk-forward NHL backtest (W2.3.7) -> data/nhl/audit.json and the outcome
curves (nhl/state/dist.json).

Each game day is projected from games before it only. Vegas: historical ESPN
lines are not cached, so the backtest runs in "ratings" mode (team goal ratings),
labelled as such. Goalies are scored two ways: an "oracle" that knows the actual
starter, and the honest P(start)-weighted projection scored against actual DK
points (0 when he did not start). Baselines: season-to-date mean and last-5 mean.

    python -m pipeline.sports.nhl.backtest --history DIR [--out DIR] [--days N]
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ...distribution import U_SAMPLE
from .. import get
from ..paths import paths
from . import model as M

log = logging.getLogger(__name__)
FIRST_DAY = 15
MIN_PRIOR = 5
MIN_TOI_S = 600
SHARES = ("0.1", "0.25", "0.5", "0.75", "0.9")


def _players_for(day_rows: pd.DataFrame, oracle: bool) -> list[dict]:
    out = []
    for _, r in day_rows.iterrows():
        p = {"dk_player_id": str(r["player_id"]), "name": r["name"], "team": r["team"], "opp": r["opp"],
             "position": r["position"], "status": "", "dk_avg": None, "player_id": r["player_id"], "salary": 0,
             "start_flag": None}
        if r["position"] == "G" and oracle:
            p["start_flag"] = bool(r["starter"])
        out.append(p)
    return out


def run(hist: pd.DataFrame, days: list[str] | None = None, dist: dict | None = None) -> pd.DataFrame:
    hist = hist.copy()
    hist["date"] = hist["date"].astype(str)
    all_days = sorted(hist["date"].unique())
    if days is None:
        by_season = {}
        for d in all_days:
            by_season.setdefault(int(hist.loc[hist["date"] == d, "season"].iloc[0]), []).append(d)
        days = [d for s, ds in by_season.items() for d in ds[FIRST_DAY:]]
    out = []
    for day in days:
        rows = hist[hist["date"] == day]
        if rows.empty:
            continue
        season = int(rows["season"].iloc[0])
        prior = hist[(hist["date"] < day) & (hist["season"] == season)]
        g = prior.groupby("player_id")["dk_fp"]
        base = pd.DataFrame({"n": g.size(), "mean": g.mean(), "last5": g.apply(lambda s: s.tail(5).mean())})
        honest = {r["dk_player_id"]: r for r in M.project(_players_for(rows, False), hist, {}, day, season, dist)}
        oracle = {r["dk_player_id"]: r for r in M.project(_players_for(rows, True), hist, {}, day, season, dist)}
        for _, a in rows.iterrows():
            pid = a["player_id"]
            h, o = honest[str(pid)], oracle[str(pid)]
            b = base.loc[pid] if pid in base.index else None
            ps = h.get("p_start")
            out.append({"date": day, "season": season, "player_id": pid, "group": M.group(a["position"]),
                        "toi_s": a["toi_s"], "starter": bool(a.get("starter")), "actual": float(a["dk_fp"]),
                        "mean": h["mean"] * (ps if ps is not None else 1.0), "mean_cond": h["mean"], "oracle": o["mean"],
                        "proj": h["proj"], "q": h["q"], "p_start": ps, "n_prior": int(b["n"]) if b is not None else 0,
                        "std_mean": float(b["mean"]) if b is not None else np.nan,
                        "last5": float(b["last5"]) if b is not None else np.nan, "env_source": h["env_source"]})
    df = pd.DataFrame(out)
    if df.empty:
        return df
    sk = (df["group"] != "G") & (df["n_prior"] >= MIN_PRIOR) & (df["toi_s"] >= MIN_TOI_S)
    return df[sk | (df["group"] == "G")].reset_index(drop=True)


def _err(pred: pd.Series, act: pd.Series) -> dict:
    ok = pred.notna() & act.notna()
    if not ok.any():
        return {"n": 0, "mae": None, "rmse": None, "bias": None, "corr": None}
    d = pred[ok] - act[ok]
    c = float(np.corrcoef(pred[ok], act[ok])[0, 1]) if ok.sum() > 2 and pred[ok].std() > 0 else None
    return {"n": int(ok.sum()), "mae": round(float(d.abs().mean()), 3), "rmse": round(float(np.sqrt((d * d).mean())), 3),
            "bias": round(float(d.mean()), 3), "corr": round(c, 3) if c is not None else None}


def fit_dist(df: pd.DataFrame) -> dict:
    """Ratio quantiles (actual / projected mean | dressed or started) by group x tercile."""
    curves, terciles = {}, {}
    sel = df[(df["mean_cond"] > 0) & ((df["group"] != "G") | df["starter"])]
    for grp, g in sel.groupby("group"):
        cuts = list(np.quantile(g["mean_cond"], [1 / 3, 2 / 3]))
        terciles[grp] = [round(float(c), 3) for c in cuts]
        t = np.where(g["mean_cond"] < cuts[0], 0, np.where(g["mean_cond"] < cuts[1], 1, 2))
        for k in range(3):
            sub = g[t == k]
            if len(sub) < 60:
                continue
            ratio = (sub["actual"] / sub["mean_cond"]).clip(lower=0)
            qs = np.quantile(ratio, U_SAMPLE)
            qs[0] = max(0.0, float(ratio.min()))
            curves[f"{grp}|{k}"] = [round(float(v), 4) for v in np.maximum.accumulate(qs)]
    return {"version": 1, "fitted_at": datetime.now(timezone.utc).isoformat(), "u": list(U_SAMPLE),
            "curves": curves, "terciles": terciles}


def _coverage(df: pd.DataFrame) -> dict:
    d = df[(df["group"] != "G") | df["starter"]]
    shares = {}
    for u in SHARES:
        j = U_SAMPLE.index(float(u))
        shares[u] = round(float((d["actual"] < d["q"].map(lambda q: q[j])).mean()), 4) if len(d) else None
    return {"share_below": shares, "n": int(len(d))}


def report(df: pd.DataFrame, held: pd.DataFrame | None = None) -> dict:
    sc = get("NHL")["scoring"]
    res = {"version": 1, "sport": "NHL", "generated_at": datetime.now(timezone.utc).isoformat(),
           "method": "walk-forward by game day, data before each day only",
           "vegas_mode": "ratings (historical ESPN lines not cached)",
           "scoring": {"id": sc["id"], "verified": bool(sc.get("verified")), "source": sc.get("source")},
           "population": {"rows": int(len(df)), "days": int(df["date"].nunique()) if len(df) else 0}}
    if df.empty:
        return res
    sk, g = df[df["group"] != "G"], df[df["group"] == "G"]
    res["dk_points"] = {
        "skaters": {"model": _err(sk["mean"], sk["actual"]),
                    "model_median": _err(sk["q"].map(lambda q: q[U_SAMPLE.index(0.5)]), sk["actual"]),
                    "season_mean": _err(sk["std_mean"], sk["actual"]),
                    "last5": _err(sk["last5"], sk["actual"])},
        "by_group": {grp: {"model": _err(x["mean"], x["actual"]), "season_mean": _err(x["std_mean"], x["actual"])}
                     for grp, x in sk.groupby("group")},
        "goalies": {"p_start_weighted": _err(g["mean"], g["actual"]), "oracle": _err(g["oracle"], g["actual"]),
                    "season_mean": _err(g["std_mean"], g["actual"])},
        "overall": {"model": _err(df["mean"], df["actual"])},
    }
    gp = g[g["p_start"].notna()]
    res["goalie_start_brier"] = round(float(((gp["p_start"] - gp["starter"].astype(float)) ** 2).mean()), 4) if len(gp) else None
    res["distribution"] = {"held_out": _coverage(held if held is not None else df),
                           "held_out_def": "curves fitted on the other season" if held is not None else "in-sample"}
    return res


def run_all(hist: pd.DataFrame, write: bool = True, out_root: Path | None = None, last_days: int | None = None) -> dict:
    """Backtest; curves fitted on one season are tested on the other (both ways)."""
    t0 = time.time()
    days = None
    if last_days:
        d = sorted(hist["date"].astype(str).unique())
        days = d[-last_days:]
    base = run(hist, days)
    held = []
    seasons = sorted(base["season"].unique()) if len(base) else []
    if len(seasons) >= 2:
        for s in seasons:
            held.append(run(hist, sorted(base.loc[base["season"] == s, "date"].unique()),
                            fit_dist(base[base["season"] != s])))
    rep = report(base, pd.concat(held, ignore_index=True) if held else None)
    rep["corr_fit"] = {"used": False, "reason": "NHL role-pair fit needs historical line assignments; registry defaults"}
    rep["runtime_s"] = round(time.time() - t0, 1)
    if write:
        P = paths("NHL", out_root)
        P.state.mkdir(parents=True, exist_ok=True)
        _write(P.state / "dist.json", fit_dist(base))
        _write(P.root / "audit.json", rep)
    return rep


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: None if isinstance(o, float) and math.isnan(o) else str(o)))
    tmp.replace(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NHL walk-forward backtest")
    ap.add_argument("--history", required=True, help="folder with nhl history {season}.csv.gz")
    ap.add_argument("--out", help="data root to write nhl/audit.json and nhl/state/dist.json")
    ap.add_argument("--days", type=int)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    from . import data as D
    hist = D.load_history(Path(a.history))
    rep = run_all(hist, write=bool(a.out), out_root=Path(a.out) if a.out else None, last_days=a.days)
    print(json.dumps(rep, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
