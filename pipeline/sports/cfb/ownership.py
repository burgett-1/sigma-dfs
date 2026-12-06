"""CFB projected ownership: the NFL per-position logit (nfl/ownership.py) with CFB
slot totals: QB 100 + 100 s_QB, RB 200 + 100 f_RB + 100 s_RB, WR 300 + 100 f_WR +
100 s_WR (800 in all), FLEX / S-FLEX splits from the registry (defaults, flagged
uncalibrated: no owner CFB exports). Showdown: 600. 80% cap re-spread per group."""
from __future__ import annotations

import numpy as np

from ...ownership import cap_spread
from .. import get
from ..nfl.ownership import _logit

BASE = {"QB": 1, "RB": 2, "WR": 3}


def group_totals() -> dict[str, float]:
    o = get("CFB")["ownership"]
    f, s = o["flex_split"], o["sflex_split"]
    return {p: 100.0 * (n + float(f.get(p, 0.0)) + float(s.get(p, 0.0))) for p, n in BASE.items()}


def estimate(rows: list[dict], kind: str = "classic") -> None:
    cfg = get("CFB")["ownership"]
    coef, cap = cfg["coef"], float(cfg.get("cap", 80))
    for r in rows:
        r["own"] = 0.0
    live = [r for r in rows if (r.get("proj") or 0) > 0]
    if not live:
        return
    if kind == "showdown":
        w = np.exp(_logit(live, coef))
        for r, o in zip(live, cap_spread(w / w.sum() * 600.0, cap)):
            r["own"] = float(o)
        return
    totals = group_totals()
    for pos, tot in totals.items():
        grp = [r for r in live if str(r.get("position", "")).split("/")[0] == pos]
        if not grp:
            continue
        w = np.exp(_logit(grp, coef))
        for r, o in zip(grp, cap_spread(w / w.sum() * tot, cap)):
            r["own"] = float(o)
