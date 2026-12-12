"""Production reconciliation (W3.3.6): our season-mean DK points vs DraftKings'
`AvgPointsPerGame`, on the pre-lock salary archives of the last 28 days.

For each archived CSV (state/salaries_prelock/{dg}.csv), each player is joined to
the sport's history by normalised name (and team, for team sports). Our mean uses
the current season's games before the archive date only, on a games-played basis
(NHL goalies only when toi > 0). Output: <sport>/reconcile.json with n, the mean
gap, the share within 0.15 / 0.25, and the stats that move with the gap (the
largest absolute correlations between the per-player gap and per-game stat means).
It never touches audit.json.
"""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..names import norm_name
from . import get
from .paths import paths

WINDOW = timedelta(days=28)
STAT_COLS = ("g", "a", "sog", "blk", "sv", "ga", "pass_yds", "pass_td", "rush_yds", "rush_td", "rec", "rec_yds",
             "rec_td", "strikes", "sig_strikes", "td", "control_s", "kd")


def _season_of(df: pd.DataFrame, when: datetime) -> int:
    if "season" not in df or df.empty:
        return when.year
    return int(df["season"].max())


def _prior(hist: pd.DataFrame, when: datetime) -> pd.DataFrame:
    """Current-season games strictly before the archive date."""
    h = hist
    if "season" in h and len(h):
        h = h[h["season"] == _season_of(h, when)]
    if "date" in h:
        h = h[h["date"].astype(str) < when.date().isoformat()]
    if "toi_s" in h and "position" in h:                       # NHL goalies: games played = toi > 0
        h = h[(h["position"] != "G") | (h["toi_s"] > 0)]
    return h


def read_csv_rows(text: str) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    out = []
    for r in rows:
        try:
            avg = float(r.get("AvgPointsPerGame") or "")
        except ValueError:
            continue
        out.append({"name": r.get("Name", ""), "team": (r.get("TeamAbbrev") or "").upper(), "avg": avg,
                    "position": r.get("Position", "")})
    seen, uniq = set(), []
    for r in out:                                            # showdown: CPT and FLEX rows -> one player
        k = (r["name"], r["team"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq


def compare(rows: list[dict], hist: pd.DataFrame, when: datetime, team_sport: bool = True) -> pd.DataFrame:
    h = _prior(hist, when)
    if h.empty:
        return pd.DataFrame()
    h = h.assign(key=h["name"].map(lambda x: norm_name(str(x))))
    keys = ["key", "team"] if team_sport and "team" in h else ["key"]
    stats = [c for c in STAT_COLS if c in h]
    agg = h.groupby(keys).agg(n=("dk_fp", "size"), ours=("dk_fp", "mean"),
                              **{s: (s, "mean") for s in stats}).reset_index()
    dk = pd.DataFrame(rows)
    if dk.empty:
        return dk
    dk["key"] = dk["name"].map(norm_name)
    m = dk.merge(agg, on=keys, how="inner")
    m["gap"] = m["ours"] - m["avg"]
    return m


def summarize(m: pd.DataFrame) -> dict:
    if m is None or m.empty:
        return {"n": 0}
    out = {"n": int(len(m)), "mean_gap": round(float(m["gap"].mean()), 3),
           "within_0.15": round(float((m["gap"].abs() <= 0.15).mean()), 4),
           "within_0.25": round(float((m["gap"].abs() <= 0.25).mean()), 4)}
    drivers = []
    for s in STAT_COLS:
        if s in m and m[s].std() > 0 and len(m) > 5:
            c = float(np.corrcoef(m[s], m["gap"])[0, 1])
            if np.isfinite(c):
                drivers.append((abs(c), s, c))
    out["gap_drivers"] = [{"stat": s, "corr": round(c, 3)} for _, s, c in sorted(drivers, reverse=True)[:3]]
    return out


def run(sport: str, hist: pd.DataFrame, now: datetime | None = None, data_dir=None) -> dict:
    """Write <sport>/reconcile.json from the last 28 days of pre-lock archives."""
    now = now or datetime.now(timezone.utc)
    P = paths(sport, data_dir)
    folder = P.state / "salaries_prelock"
    team_sport = get(sport).get("team_sport", True) is not False
    per, allm = [], []
    for f in sorted(folder.glob("*.csv")) if folder.exists() else []:
        when = datetime.fromtimestamp(f.stat().st_mtime, timezone.utc)
        if now - when > WINDOW:
            continue
        m = compare(read_csv_rows(f.read_text(errors="replace")), hist, when, team_sport)
        per.append({"dg": f.stem, "archived_at": when.isoformat(timespec="seconds"), **summarize(m)})
        if not m.empty:
            allm.append(m)
    doc = {"version": 1, "sport": sport, "generated_at": now.isoformat(timespec="seconds"),
           "method": "season-mean DK points (games before the archive date, games-played basis) vs DK AvgPointsPerGame",
           "overall": summarize(pd.concat(allm, ignore_index=True)) if allm else {"n": 0}, "slates": per}
    P.root.mkdir(parents=True, exist_ok=True)
    tmp = P.root / "reconcile.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(P.root / "reconcile.json")
    return doc
