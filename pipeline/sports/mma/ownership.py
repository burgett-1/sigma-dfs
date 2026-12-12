"""MMA projected ownership (W3.4): one logit over the card,
1.3 z(value) + 1.0 z(proj) + 0.8 (p_win - 0.5) + 0.4 [main or co-main] + 0.3 [favourite >= -250],
normalised to 600 with an 80% cap. Opponents' combined ownership is kept <= 100
(the field can't roster both while max_per_game is 1) by a joint re-spread.
Withdrawn fighters own 0. Shape uncalibrated (one owner export; OA-8)."""
from __future__ import annotations

import numpy as np

from ...ownership import _z, cap_spread
from .. import get

PAIR_CAP = 100.0


def estimate(rows: list[dict], kind: str = "classic") -> None:
    cfg = get("MMA")["ownership"]
    coef, cap = cfg["coef"], float(cfg.get("cap", 80))
    for r in rows:
        r["own"] = 0.0
    live = [r for r in rows if (r.get("proj") or 0) > 0 and r.get("status") != "OUT"]
    if not live:
        return
    f = lambda k: np.array([float(r.get(k) or 0.0) for r in live])   # noqa: E731
    pw = f("p_win")
    logit = (coef["value"] * _z(f("value")) + coef["proj"] * _z(f("mean")) + coef.get("p_win", 0) * (pw - 0.5)
             + coef.get("main_event", 0) * f("main_event") + coef.get("favourite", 0) * (pw >= 0.714))
    w = np.exp(logit)
    own = cap_spread(w / w.sum() * 600.0, cap)
    own = pair_cap(own, [r.get("competition_id") for r in live], cap)
    for r, o in zip(live, own):
        r["own"] = float(o)


def pair_cap(own: np.ndarray, bouts: list, cap: float, pair_cap_: float = PAIR_CAP) -> np.ndarray:
    """Scale down any bout whose two fighters own > pair_cap_ together and re-spread
    the excess over fighters in bouts with room (total and the per-player cap kept)."""
    own = own.astype(float).copy()
    idx: dict = {}
    for i, b in enumerate(bouts):
        if b:
            idx.setdefault(b, []).append(i)
    pairs = [v for v in idx.values() if len(v) == 2]
    for _ in range(50):
        excess, full = 0.0, np.zeros(len(own), dtype=bool)
        for a, b in pairs:
            t = own[a] + own[b]
            if t > pair_cap_ + 1e-9:
                k = pair_cap_ / t
                excess += t - pair_cap_
                own[a], own[b] = own[a] * k, own[b] * k
                full[[a, b]] = True
            elif t > pair_cap_ - 1e-9:
                full[[a, b]] = True
        full |= own >= cap - 1e-9
        if excess <= 1e-9:
            break
        room = ~full
        if not room.any():
            break
        own[room] += excess * own[room] / own[room].sum()
        own = cap_spread(own, cap)
    return own
