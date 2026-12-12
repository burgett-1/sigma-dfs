"""GOLF projected ownership (W3.5.5): one logit over the field,
1.2 z(value) + 1.1 z(proj) + 0.5 z(recent form) + 0.4 [top-10 salary] + 0.3 z(p_win),
normalised to 600 with a 60% safety cap (golf chalk rarely tops ~40%). Withdrawn
or unmodelled golfers own 0. Shape uncalibrated until owner GOLF exports (OA-8)."""
from __future__ import annotations

import numpy as np

from ...ownership import _z, cap_spread
from .. import get


def estimate(rows: list[dict], kind: str = "classic") -> None:
    cfg = get("GOLF")["ownership"]
    coef, cap = cfg["coef"], float(cfg.get("cap", 60))
    for r in rows:
        r["own"] = 0.0
    live = [r for r in rows if (r.get("proj") or 0) > 0 and r.get("status") != "OUT"]
    if not live:
        return
    f = lambda k: np.array([float(r.get(k) or 0.0) for r in live])   # noqa: E731
    sal = f("salary")
    top10 = (sal >= np.sort(sal)[-min(10, len(sal))]).astype(float)
    logit = (coef["value"] * _z(f("value")) + coef["proj"] * _z(f("mean")) + coef.get("form", 0) * _z(f("form"))
             + coef.get("top10_salary", 0) * top10 + coef.get("p_win", 0) * _z(f("p_win")))
    w = np.exp(logit)
    for r, o in zip(live, cap_spread(w / w.sum() * 600.0, cap)):
        r["own"] = float(o)
