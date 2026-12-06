"""Walk-forward CFB backtest -> data/cfb/audit.json (and cfb/state/dist.json).

Weeks 4-13 of 2026 (plus 2025 when cached), each projected from earlier weeks
only, with ESPN pickcenter lines when present (else the default implied total,
labelled) and the players who actually played (an availability oracle).
Baselines: season-to-date mean and last-3 mean.

    python -m pipeline.sports.cfb.backtest --history DIR [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import get
from ..nfl import backtest as NB
from ..paths import paths
from . import model as CM

FIRST_WEEK, LAST_WEEK = 4, 15
MIN_PRIOR, MIN_BASELINE = 2, 5.0


def run(hist: pd.DataFrame, seasons: list[int], dist: dict | None = None) -> pd.DataFrame:
    out = []
    for season in seasons:
        weeks = sorted(hist.loc[hist["season"] == season, "week"].unique())
        for week in (w for w in weeks if FIRST_WEEK <= w <= LAST_WEEK):
            wk = hist[(hist["season"] == season) & (hist["week"] == week) & (hist["position"] != "K")]
            ctx = {}
            for _, r in wk.drop_duplicates("team").iterrows():
                imp = (float(r["total"]) - float(r["spread"])) / 2.0 if pd.notna(r["total"]) and pd.notna(r["spread"]) else None
                ctx[r["team"]] = {"implied": imp, "spread": r["spread"], "opp": r["opp"]}
            players = [{"dk_player_id": str(r["player_id"]), "name": r["name"], "team": r["team"], "opp": r["opp"],
                        "position": r["position"], "status": "", "dk_avg": None, "player_id": str(r["player_id"]),
                        "salary": 0} for _, r in wk.iterrows()]
            rows = CM.project(players, hist, ctx, season, int(week), dist)
            prior = hist[(hist["season"] == season) & (hist["week"] < week)]
            g = prior.sort_values("week").groupby("player_id")["dk_fp"]
            base = pd.DataFrame({"n": g.size(), "mean": g.mean(), "last3": g.apply(lambda s: s.tail(3).mean())})
            base.index = base.index.astype(str)
            for r, (_, a) in zip(rows, wk.iterrows()):
                b = base.loc[str(a["player_id"])] if str(a["player_id"]) in base.index else None
                out.append({"season": season, "week": int(week), "position": r["position"], "mean": r["mean"],
                            "proj": r["proj"], "q": r["q"], "actual": float(a["dk_fp"]),
                            "n_prior": int(b["n"]) if b is not None else 0,
                            "std_mean": float(b["mean"]) if b is not None else np.nan,
                            "last3": float(b["last3"]) if b is not None else np.nan,
                            "env_source": r["env_source"], "pass_yds": float(a["pass_yds"]),
                            "rush_yds": float(a["rush_yds"]), "rec_yds": float(a["rec_yds"]),
                            "pass_yds_mu": r["components"].get("pass_yds"), "rush_yds_mu": r["components"].get("rush_yds"),
                            "rec_yds_mu": r["components"].get("rec_yds"), "points_allowed": np.nan, "opp_implied": None})
    df = pd.DataFrame(out)
    if df.empty:
        return df
    return df[(df["n_prior"] >= MIN_PRIOR) & (df["std_mean"] >= MIN_BASELINE)].reset_index(drop=True)


def run_all(hist: pd.DataFrame, seasons: list[int] | None = None, write: bool = True, out_root: Path | None = None) -> dict:
    t0 = time.time()
    seasons = seasons or sorted(int(s) for s in hist["season"].unique())
    base = run(hist, seasons)
    held = None
    if len(seasons) >= 2:
        held = pd.concat([run(hist, [s], NB.fit_dist(base[base["season"] != s])) for s in seasons], ignore_index=True)
    elif len(base):
        # one season: fit curves on the first half of the weeks, test on the second half
        cut = int(np.median(base["week"]))
        held = run(hist, seasons, NB.fit_dist(base[base["week"] <= cut]))
        held = held[held["week"] > cut]
    rep = NB.report(base, held)
    sc = get("CFB")["scoring"]
    rep.update(sport="CFB", scoring={"id": sc["id"], "verified": False, "source": sc["source"]},
               vegas_mode={k: int(v) for k, v in base["env_source"].value_counts().items()} if len(base) else {},
               method="walk-forward by week; ESPN pickcenter lines when present; availability oracle",
               runtime_s=round(time.time() - t0, 1))
    if held is not None and len(seasons) < 2:
        rep["distribution"]["held_out_def"] = "curves fitted on the earlier weeks, tested on the later weeks"
    if write:
        P = paths("CFB", out_root)
        NB._write(P.state / "dist.json", NB.fit_dist(base))
        NB._write(P.root / "audit.json", rep)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CFB walk-forward backtest")
    ap.add_argument("--history", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    from . import data as D
    rep = run_all(D.load_history(Path(a.history)), write=bool(a.out), out_root=Path(a.out) if a.out else None)
    print(json.dumps({k: rep.get(k) for k in ("population", "dk_points", "distribution", "vegas_mode", "runtime_s")},
                     indent=1, default=str)[:5000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
