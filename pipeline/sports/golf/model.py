"""GOLF skill model (W3.5.2): round-level fixed effects on ESPN round scores.

    strokes_{g,r} = c_{event, round, wave} - skill_g + e,   e ~ N(0, sigma_g)

Solved by alternating means: c = mean(strokes + skill) within each event-round
(-wave, when tee times give waves); skill = weighted mean(c - strokes) per golfer
with ridge shrinkage toward 0 (k = 10 rounds) and recency weights (half-life 30 of
the golfer's own rounds). sigma_g is the weighted residual SD shrunk to a pooled
2.8 (k = 20 rounds).

Free substitute for DataGolf (OA-3 not approved): total strokes only, no
strokes-gained categories or course fit, and thin coverage of golfers with little
PGA TOUR history. Golfers with < 12 rounds get skill = -0.5 + 0.6 x a salary-rank
prediction fitted within the field on golfers with known skills (low_history).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RIDGE_K = 10.0
HALF_LIFE = 30.0
SIGMA_POOLED = 2.8
SIGMA_K = 20.0
MIN_ROUNDS = 12
ITERS = 12


def fit(hist: pd.DataFrame, before: str | None = None) -> dict:
    """{golfer_id: {"skill", "sigma", "n"}} from rounds dated before `before`."""
    h = hist if before is None else hist[hist["date"].astype(str) < before]
    h = h[(h["strokes"] > 55) & (h["strokes"] < 95)]
    if h.empty:
        return {}
    h = h.sort_values(["date", "round"])
    grp = (h["event_id"].astype(str) + "|" + h["round"].astype(str) + "|" +
           np.where(h["round"] <= 2, h["wave"].fillna("").astype(str), "")).to_numpy()
    gid = h["golfer_id"].astype(str).to_numpy()
    y = h["strokes"].to_numpy(dtype=float)
    # recency: rank of each round among the golfer's rounds, newest = 0
    age = h.groupby("golfer_id").cumcount(ascending=False).to_numpy()
    w = 0.5 ** (age / HALF_LIFE)
    g_codes, g_idx = np.unique(gid, return_inverse=True)
    c_codes, c_idx = np.unique(grp, return_inverse=True)
    skill = np.zeros(len(g_codes))
    for _ in range(ITERS):
        c = np.bincount(c_idx, weights=y + skill[g_idx]) / np.bincount(c_idx)
        resid = c[c_idx] - y
        skill = np.bincount(g_idx, weights=w * resid, minlength=len(g_codes)) / \
            (np.bincount(g_idx, weights=w, minlength=len(g_codes)) + RIDGE_K)
    c = np.bincount(c_idx, weights=y + skill[g_idx]) / np.bincount(c_idx)
    e = c[c_idx] - skill[g_idx] - y
    sw = np.bincount(g_idx, weights=w, minlength=len(g_codes))
    var = (np.bincount(g_idx, weights=w * e * e, minlength=len(g_codes)) + SIGMA_K * SIGMA_POOLED ** 2) / (sw + SIGMA_K)
    n = np.bincount(g_idx, minlength=len(g_codes))
    return {g: {"skill": float(skill[i]), "sigma": float(np.sqrt(var[i])), "n": int(n[i])}
            for i, g in enumerate(g_codes)}


def field_skills(field: list[dict], skills: dict) -> list[dict]:
    """Attach skill / sigma to each golfer of a field ({golfer_id, salary, ...});
    thin golfers get the salary-rank prior and low_history."""
    sal = np.array([float(f.get("salary") or 0) for f in field])
    rank = (pd.Series(-sal).rank(method="average").to_numpy() - 1) / max(len(field) - 1, 1)  # 0 = priciest
    known = [i for i, f in enumerate(field) if (skills.get(str(f.get("golfer_id"))) or {}).get("n", 0) >= MIN_ROUNDS]
    a, b = 1.5, -3.0                      # default: priciest +1.5, cheapest -1.5 strokes
    if len(known) >= 10 and np.ptp(rank[known]) > 0:
        b, a = np.polyfit(rank[known], [skills[str(field[i]["golfer_id"])]["skill"] for i in known], 1)
    out = []
    for i, f in enumerate(field):
        s = skills.get(str(f.get("golfer_id"))) or {}
        prior = float(a + b * rank[i])
        if s.get("n", 0) >= MIN_ROUNDS:
            out.append({**f, "skill": s["skill"], "sigma": s["sigma"], "n_rounds": s["n"], "low_history": False})
        else:
            out.append({**f, "skill": -0.5 + 0.6 * prior, "sigma": SIGMA_POOLED, "n_rounds": int(s.get("n", 0)),
                        "low_history": True})
    return out


def trailing_baseline(hist: pd.DataFrame, before: str, n: int = 24) -> dict:
    """Trailing n-round adjusted mean (strokes vs the event-round mean) per golfer:
    the baseline for round-score RMSE (W3.5.6)."""
    h = hist[hist["date"].astype(str) < before]
    if h.empty:
        return {}
    m = h.groupby(["event_id", "round"])["strokes"].transform("mean")
    h = h.assign(adj=m - h["strokes"]).sort_values(["date", "round"])
    return h.groupby("golfer_id")["adj"].apply(lambda s: float(s.tail(n).mean())).to_dict()


def course_level(hist: pd.DataFrame, course: str, before: str | None, skills: dict) -> tuple[float, str]:
    """Expected strokes over par for an average (skill 0) golfer at `course`:
    mean(strokes + skill - par) over earlier rounds there, else over all earlier
    rounds (labelled). Sets the simulation's absolute scoring level (cut line,
    sub-70 rounds, birdie volume)."""
    h = hist if before is None else hist[hist["date"].astype(str) < before]
    if h.empty:
        return 0.5, "default"
    adj = h["strokes"] + h["golfer_id"].astype(str).map(lambda g: (skills.get(g) or {}).get("skill", 0.0)) - h["par"]
    at = adj[h["course"] == course] if course else adj.iloc[0:0]
    if len(at) >= 100:
        return float(at.mean()), "course history"
    return float(adj.mean()), "tour average"


CUT_BLEND = 0.25         # F5: weight on the simulated cut line vs the event's prior cut (backtest grid 0.5 / 0.25 / 0)
LIVE_LEVEL_W = 0.8       # F5 (grid 0.5 / 0.8): weight of completed rounds' field-adjusted scoring in the live level


def prior_cut(hist: pd.DataFrame, event_name: str, before: str | None) -> tuple[float | None, str]:
    """The event's most recent earlier cut line (36 holes, to par), else the mean of
    all earlier cut lines, else None."""
    h = hist if before is None else hist[hist["date"].astype(str) < before]
    ev = h.drop_duplicates("event_id")
    ev = ev[ev["cut_score"].notna() & (ev["cut_count"].fillna(0) > 0)]
    if ev.empty:
        return None, "none"
    same = ev[ev["event"] == event_name].sort_values("date")
    if len(same):
        return float(same["cut_score"].iloc[-1]), "same event, last year"
    return float(ev["cut_score"].mean()), "all prior cuts"


def sim_cut(strokes: np.ndarray, rule: dict | None, par: int) -> float | None:
    """Median simulated 36-hole cut line to par (strokes: S x G x 4)."""
    if rule is None:
        return None
    r2 = strokes[:, :, 0] + strokes[:, :, 1]
    kth = np.sort(r2, axis=1)[:, min(int(rule["top"]), r2.shape[1]) - 1]
    return float(np.median(kth) - 2 * par)
