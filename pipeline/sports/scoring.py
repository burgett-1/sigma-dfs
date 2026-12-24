"""Table-driven DraftKings scoring (registry `scoring.tables`).

A table has any of:
  per_stat   {stat: points per unit}
  thresholds [{stat, gte, pts}]                 bonus when stat >= gte (independent)
  buckets    [{stat, ranges: [[lo, hi, pts]]}]  points by range (hi null = open)
  multi_cat  [{stats, gte, min_count, pts}]     e.g. NBA double/triple double
Wave 3 (individual sports):
  win_bonus           {r1..r5, decision}     MMA: points for a win (stats win, decision,
                                             finish_round); none for a loss, draw or NC
  quick_win           {seconds, pts}         MMA: extra when a finish comes at <= seconds
                                             (stat finish_time_s, fight clock)
  hole_outcomes       {dbl_eagle, eagle, birdie, par, bogey, dbl_bogey, hole_in_one}
                                             GOLF: points per hole outcome count
  round_bonuses       {streak3, bogey_free}  GOLF: per round (stats streak_rounds,
                                             bogey_free_rounds: rounds with the bonus)
  tournament_bonuses  {all_under_70}         GOLF: stat all_under_70 (0/1)
  finish_points       [[lo, hi, pts]]        GOLF: by finish position (stats finish_pos,
                                             finish_ties), tie_rule "full" | "average"
Wave 4 (NAS): finish_points (no ties) + per_stat place_diff, a derived stat
(start_pos - finish_pos) computed when the table weights it and it is absent.
Missing stats count as 0. Results are rounded to 2 dp.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import get


HOLE_OUTCOMES = ("dbl_eagle", "eagle", "birdie", "par", "bogey", "dbl_bogey", "hole_in_one")


def table_for(sport: str, position: str | None = None, reg: dict | None = None, kind: str | None = None) -> dict:
    sc = get(sport, reg)["scoring"]
    tables = sc.get("tables") or {}
    name = (sc.get("kind_tables") or {}).get(kind or "") or \
        (sc.get("position_tables") or {}).get((position or "").upper(), sc.get("default_table"))
    if name not in tables:
        raise KeyError(f"{sport} has no scoring table {name!r}")
    return tables[name]


def _col(stats, k):
    if isinstance(stats, pd.DataFrame):
        return stats[k].astype(float).fillna(0.0) if k in stats else pd.Series(0.0, index=stats.index)
    v = stats.get(k, 0) if isinstance(stats, dict) else 0
    return float(v or 0)


def score(stats, table: dict):
    """DK points for one stat line (dict -> float) or many (DataFrame -> Series)."""
    frame = isinstance(stats, pd.DataFrame)
    if "place_diff" in (table.get("per_stat") or {}) and "place_diff" not in stats:
        stats = _with_place_diff(stats, frame)
    total = pd.Series(0.0, index=stats.index) if frame else 0.0
    for k, w in (table.get("per_stat") or {}).items():
        total = total + _col(stats, k) * float(w)
    for t in table.get("thresholds") or []:
        v = _col(stats, t["stat"])
        total = total + ((v >= t["gte"]) * float(t["pts"]) if frame else (float(t["pts"]) if v >= t["gte"] else 0.0))
    for b in table.get("buckets") or []:
        v = _col(stats, b["stat"])
        if frame:
            add = pd.Series(0.0, index=stats.index)
            for lo, hi, pts in b["ranges"]:
                sel = (v >= lo) & ((v <= hi) if hi is not None else True)
                add = add.where(~sel, float(pts))
            total = total + add
        else:
            for lo, hi, pts in b["ranges"]:
                if v >= lo and (hi is None or v <= hi):
                    total += float(pts)
                    break
    for m in table.get("multi_cat") or []:
        if frame:
            cnt = sum((_col(stats, k) >= m["gte"]).astype(int) for k in m["stats"])
            total = total + (cnt >= m["min_count"]) * float(m["pts"])
        else:
            cnt = sum(1 for k in m["stats"] if _col(stats, k) >= m["gte"])
            total += float(m["pts"]) if cnt >= m["min_count"] else 0.0
    total = total + _individual(stats, table, frame)
    if frame:
        return total.round(2)
    return round(float(total), 2)


def _with_place_diff(stats, frame: bool):
    """W4.3 derived stat (NAS): place_diff = start_pos - finish_pos (negative when
    a driver loses spots); 0 when either is missing."""
    if frame:
        out = stats.copy()
        ok = (_col(stats, "start_pos") > 0) & (_col(stats, "finish_pos") > 0)
        out["place_diff"] = (_col(stats, "start_pos") - _col(stats, "finish_pos")).where(ok, 0.0)
        return out
    st, fi = _col(stats, "start_pos"), _col(stats, "finish_pos")
    return {**stats, "place_diff": (st - fi) if st > 0 and fi > 0 else 0.0}


def finish_points(pos, ties, table: dict) -> float:
    """Finish points for a (possibly tied) position. tie_rule "full": every tied
    golfer gets the position's points; "average": the mean over the positions the
    tie covers (pos .. pos + ties - 1)."""
    rows = table.get("finish_points") or []

    def at(p):
        for lo, hi, pts in rows:
            if lo <= p <= hi:
                return float(pts)
        return 0.0
    pos, ties = int(pos or 0), max(1, int(ties or 1))
    if pos <= 0:
        return 0.0
    if table.get("tie_rule", "full") == "average" and ties > 1:
        return sum(at(p) for p in range(pos, pos + ties)) / ties
    return at(pos)


def _individual(stats, table: dict, frame: bool):
    """Win bonus / quick win (MMA) and golf hole, round, tournament and finish points."""
    out = pd.Series(0.0, index=stats.index) if frame else 0.0
    wb = table.get("win_bonus")
    if wb:
        win, dec, rnd = _col(stats, "win"), _col(stats, "decision"), _col(stats, "finish_round")
        if frame:
            pts = pd.Series(0.0, index=stats.index)
            for r in range(1, 6):
                pts = pts.where(~((dec == 0) & (rnd == r)), float(wb.get(f"r{r}", 0)))
            pts = pts.where(dec == 0, float(wb.get("decision", 0)))
            out = out + pts * (win > 0)
        elif win > 0:
            out += float(wb.get("decision", 0)) if dec else float(wb.get(f"r{int(rnd)}", 0))
        qw = table.get("quick_win")
        if qw:
            t = _col(stats, "finish_time_s")
            hit = (win > 0) & (dec == 0) & (t > 0) & (t <= float(qw["seconds"]))
            out = out + (hit * float(qw["pts"]) if frame else (float(qw["pts"]) if hit else 0.0))
    for k, w in (table.get("hole_outcomes") or {}).items():
        out = out + _col(stats, k) * float(w)
    rb = table.get("round_bonuses") or {}
    if rb:
        out = out + _col(stats, "streak_rounds") * float(rb.get("streak3", 0)) + \
            _col(stats, "bogey_free_rounds") * float(rb.get("bogey_free", 0))
    tb = table.get("tournament_bonuses") or {}
    if tb:
        out = out + _col(stats, "all_under_70") * float(tb.get("all_under_70", 0))
    if table.get("finish_points"):
        if frame:
            pos = stats["finish_pos"] if "finish_pos" in stats else pd.Series(0, index=stats.index)
            ties = stats["finish_ties"] if "finish_ties" in stats else pd.Series(1, index=stats.index)
            out = out + pd.Series([finish_points(p, t, table) for p, t in zip(pos.fillna(0), ties.fillna(1))],
                                  index=stats.index)
        else:
            out += finish_points(_col(stats, "finish_pos"), _col(stats, "finish_ties") or 1, table)
    return out


def round_flags(seq: str) -> dict:
    """Hole outcome counts and round-bonus flags for one round, from a hole sequence
    of outcome codes: A = double eagle or better, E eagle, B birdie, P par, O bogey,
    D double bogey or worse; a lowercase letter marks a hole-in-one."""
    code = {"a": "dbl_eagle", "e": "eagle", "b": "birdie", "p": "par", "o": "bogey", "d": "dbl_bogey"}
    out = {k: 0 for k in HOLE_OUTCOMES}
    run = best = 0
    for ch in seq:
        k = code[ch.lower()]
        out[k] += 1
        if ch.islower():
            out["hole_in_one"] += 1
        run = run + 1 if k in ("dbl_eagle", "eagle", "birdie") else 0
        best = max(best, run)
    out["streak"] = int(best >= 3)
    out["bogey_free"] = int(len(seq) == 18 and out["bogey"] == 0 and out["dbl_bogey"] == 0)
    return out


def bucket_points(value: float, table: dict, stat: str) -> float:
    """Points for one bucketed stat (e.g. DST points allowed)."""
    for b in table.get("buckets") or []:
        if b["stat"] != stat:
            continue
        for lo, hi, pts in b["ranges"]:
            if value >= lo and (hi is None or value <= hi):
                return float(pts)
    return 0.0


def expected_bucket_points(mu: float, sd: float, table: dict, stat: str) -> float:
    """E[bucket points] for an integer stat ~ Normal(mu, sd), integrated per integer
    value (continuity-corrected) over 0..max(80, mu + 6 sd)."""
    hi = int(max(80, mu + 6 * sd))
    x = np.arange(0, hi + 1)
    from math import erf, sqrt
    cdf = np.array([0.5 * (1 + erf((v + 0.5 - mu) / (sd * sqrt(2)))) for v in x])
    p = np.diff(np.concatenate([[0.0], cdf]))
    p[-1] += 1.0 - cdf[-1]
    pts = np.array([bucket_points(float(v), table, stat) for v in x])
    return float((p * pts).sum())
