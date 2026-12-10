"""NHL projected ownership (W2.3.6).

Classic: a logit per position group (value, projection, implied team goals, a
goalie's start probability, a PP1 bump, Questionable), each group normalised to
its slot total: C 200 + 100 u_C, W 300 + 100 u_W, D 200 + 100 u_D, G 100 (900).
The UTIL split u is a default flagged uncalibrated (no owner NHL exports yet).
Showdown: one logit, total 600. 80% cap re-spread inside each group. A goalie
with no chance to start, and OUT players, own 0.
"""
from __future__ import annotations

import numpy as np

from ...ownership import _z, cap_spread
from .. import get

GROUPS = ("C", "W", "D", "G")
BASE = {"C": 2, "W": 3, "D": 2, "G": 1}


def group_totals(util: dict | None = None) -> dict[str, float]:
    u = util or get("NHL")["ownership"]["util_split"]
    return {g: 100.0 * (BASE[g] + float(u.get(g, 0.0))) for g in GROUPS}


def _logit(rows: list[dict], coef: dict) -> np.ndarray:
    f = lambda k: np.array([float(r.get(k) or 0.0) for r in rows])   # noqa: E731
    gs = np.array([(float(r["p_start"]) - 0.5) if r.get("p_start") is not None else 0.0 for r in rows])
    pp1 = np.array([1.0 if str(r.get("pp_unit") or "") == "1" else 0.0 for r in rows])
    q = np.array([1.0 if r.get("status") == "QUESTIONABLE" else 0.0 for r in rows])
    return (coef["value"] * _z(f("value")) + coef["proj"] * _z(f("proj")) + coef.get("implied", 0.0) * _z(f("implied_total"))
            + coef.get("goalie_start", 0.0) * gs + coef.get("pp1", 0.0) * pp1 + coef["bump"] * f("bump") + coef["q"] * q)


def _live(r: dict) -> bool:
    if (r.get("proj") or 0) <= 0:
        return False
    return not (r.get("p_start") is not None and float(r["p_start"]) <= 0)


def estimate(rows: list[dict], kind: str = "classic") -> None:
    cfg = get("NHL")["ownership"]
    coef, cap = cfg["coef"], float(cfg.get("cap", 80))
    for r in rows:
        r["own"] = 0.0
    live = [r for r in rows if _live(r)]
    if not live:
        return
    if kind == "showdown":
        w = np.exp(_logit(live, coef))
        for r, o in zip(live, cap_spread(w / w.sum() * 600.0, cap)):
            r["own"] = float(o)
        return
    totals = group_totals()
    for g in GROUPS:
        grp = [r for r in live if str(r.get("position", "")).split("/")[0] == g]
        if not grp:
            continue
        w = np.exp(_logit(grp, coef))
        for r, o in zip(grp, cap_spread(w / w.sum() * totals[g], cap)):
            r["own"] = float(o)
