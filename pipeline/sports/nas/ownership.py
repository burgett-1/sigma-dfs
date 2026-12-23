"""NAS projected ownership (W4.4.6): one logit over the drivers,
1.2 z(value) + 1.0 z(proj) + 0.6 z(PD upside: E[finish] - start, for starts
beyond 20th) + 0.5 [front-5 start] z(e_led + e_fast) + 0.3 [salary >= $10,000],
normalised to 600 with a 70% cap, then tilted by exp(gamma * salary) so the
ownership-weighted spend of a lineup is BUDGET (the public spends close to the
$50,000 cap; without it the value terms alone pile ownership onto cheap back-of-
grid drivers whose lineups cannot reach the field's $48,000 floor). **Uncalibrated**: there are no NAS contest
exports (registry ownership.calibrated false; labelled in the UI). Drivers not in
the race (OUT, non-starters, unmodelled) own 0."""
from __future__ import annotations

import numpy as np

from ...ownership import _z, cap_spread
from .. import get

BUDGET = 49000.0


def estimate(rows: list[dict], kind: str = "classic") -> None:
    cfg = get("NAS")["ownership"]
    coef, cap, total = cfg["coef"], float(cfg.get("cap", 70)), float(cfg.get("total", 600))
    for r in rows:
        r["own"] = 0.0
    live = [r for r in rows if (r.get("proj") or 0) > 0 and r.get("status") != "OUT"]
    if not live:
        return
    f = lambda k: np.array([float(r.get(k) or 0.0) for r in live])   # noqa: E731
    start = f("start")
    e_fin = np.array([float(r.get("e_finish") or r.get("start") or 0.0) for r in live])
    pd_up = np.where(start > 20, start - e_fin, 0.0)
    front5 = ((start >= 1) & (start <= 5)).astype(float)
    logit = (coef["value"] * _z(f("value")) + coef["proj"] * _z(f("mean")) + coef.get("pd_upside", 0) * _z(pd_up)
             + coef.get("dominator_front5", 0) * front5 * _z(f("e_led") + f("e_fast"))
             + coef.get("salary_10k", 0) * (f("salary") >= 10000))
    w = np.exp(logit - logit.max())
    sal = f("salary")
    slots = total / 100.0

    def own_at(g):
        x = w * np.exp(g * (sal - sal.mean()) / 1000.0)
        return cap_spread(x / x.sum() * total, cap)

    lo, hi = -5.0, 5.0
    spend = lambda o: float((o * sal).sum() / 100.0)      # noqa: E731  ownership-weighted lineup spend
    if len(live) > slots and spend(own_at(lo)) < BUDGET < spend(own_at(hi)):
        for _ in range(60):
            mid = (lo + hi) / 2
            if spend(own_at(mid)) < BUDGET:
                lo = mid
            else:
                hi = mid
        own = own_at((lo + hi) / 2)
    else:
        own = own_at(0.0)
    for r, o in zip(live, own):
        r["own"] = float(o)
