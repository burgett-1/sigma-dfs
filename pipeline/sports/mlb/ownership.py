"""MLB projected ownership (W4.14.5). Classic total 1,000 (10 slots x 100%):
pitchers 200 (2 P slots), hitters 800. B5: a plain logit on value and projection per
group (placeholder); B8 adds the calibrated features (team runs_proj, order <= 5,
confirmed lineup, salary tier, the pitcher's k_proj) and the export calibration."""
from __future__ import annotations

import numpy as np

from ...ownership import _z, cap_spread
from .. import get

TOTALS = {"P": 200.0, "H": 800.0}
FEATURES = {"H": ("value", "proj", "runs", "order5", "salary", "confirmed"), "P": ("value", "proj", "k", "salary")}
DEFAULT_COEF = {"H": {"value": 0.6, "proj": 0.6, "runs": 0.3, "order5": 0.3, "salary": 0.0, "confirmed": 0.0},
                "P": {"value": 0.8, "proj": 0.8, "k": 0.3, "salary": 0.0}}


def _live(r: dict) -> bool:
    return (r.get("proj") or 0) > 0 and r.get("status") != "OUT" and float(r.get("p_start") or 0) > 0


def group(r: dict) -> str:
    return "P" if str(r.get("position", "")).split("/")[0] == "P" else "H"


def _feat(grp: list[dict], g: str) -> dict[str, np.ndarray]:
    f = lambda k: np.array([float(r.get(k) or 0.0) for r in grp])   # noqa: E731
    out = {"value": _z(f("value")), "proj": _z(f("proj")), "salary": _z(f("salary"))}
    if g == "H":
        out["runs"] = _z(f("runs_proj"))
        out["order5"] = np.array([1.0 if 1 <= int(r.get("order") or 0) <= 5 else 0.0 for r in grp])
        out["confirmed"] = np.array([1.0 if r.get("lineup_confirmed") else 0.0 for r in grp])
    else:
        out["k"] = _z(f("k_proj"))
    return out


def coefs() -> dict:
    cfg = get("MLB").get("ownership") or {}
    c = cfg.get("coef_mlb") or {}
    return {g: {**DEFAULT_COEF[g], **(c.get(g) or {})} for g in DEFAULT_COEF}


def estimate(rows: list[dict], kind: str = "classic", coef: dict | None = None) -> None:
    """Classic: a logit per group (pitchers 200, hitters 800) on value, projection, the team's
    runs_proj (stack popularity), order slot <= 5, confirmed lineup, salary tier and the
    pitcher's k_proj; 80% cap re-spread inside the group. Not live (OUT, no start) -> 0."""
    cfg = (get("MLB").get("ownership") or {})
    coef = coef or coefs()
    cap = float(cfg.get("cap", 80))
    for r in rows:
        r["own"] = 0.0
    for g, total in TOTALS.items():
        grp = [r for r in rows if _live(r) and group(r) == g]
        if not grp:
            continue
        ft = _feat(grp, g)
        x = sum(float(coef[g].get(k, 0.0)) * ft[k] for k in FEATURES[g])
        x = x - x.max()
        w = np.exp(x) * np.array([float(r.get("p_start") or 0) for r in grp])
        for r, o in zip(grp, cap_spread(w / w.sum() * total, cap)):
            r["own"] = float(o)


def shape_error(rows: list[dict], target: dict) -> dict:
    """Relative errors of our aggregates vs the export's (top1/3/5/10 and HHI per group)."""
    a = aggregates([{"own": r.get("own", 0.0), "pitcher": group(r) == "P"} for r in rows if r.get("own", 0) > 0])
    return {g: {k: round(a[g][k] / target[g][k] - 1, 4) for k in ("top1", "top3", "top5", "top10", "hhi")}
            for g in ("P", "H") if g in a and g in target}


def calibrate(slates: list[list[dict]], targets: list[dict], rounds=(0.4, 0.2, 0.1, 0.05)) -> tuple[dict, float]:
    """Coordinate search of the logit coefficients so the ownership shape matches the
    export aggregates (squared relative errors summed over slates, groups and stats)."""
    coef = {g: dict(v) for g, v in DEFAULT_COEF.items()}

    def loss(c):
        tot = 0.0
        for rows, t in zip(slates, targets):
            work = [dict(r) for r in rows]
            estimate(work, "classic", c)
            for g, e in shape_error(work, t).items():
                tot += sum(v * v for v in e.values())
        return tot
    best = loss(coef)
    for step in rounds:
        improved = True
        while improved:
            improved = False
            for g in coef:
                for k in coef[g]:
                    for d in (step, -step):
                        c = {h: dict(v) for h, v in coef.items()}
                        c[g][k] = round(c[g][k] + d, 4)
                        v = loss(c)
                        if v < best - 1e-9:
                            best, coef, improved = v, c, True
    return coef, best


def aggregates(rows: list[dict]) -> dict:
    """Ownership shape (aggregate only): per group (pitchers / hitters) the top-1/3/5/10
    share of the group's total, the HHI of shares, and the group total (percent points)."""
    out = {}
    for g, sel in (("P", lambda r: r["pitcher"]), ("H", lambda r: not r["pitcher"])):
        v = np.sort(np.array([float(r["own"]) for r in rows if sel(r)]))[::-1]
        tot = float(v.sum())
        if tot <= 0:
            continue
        s = v / tot
        out[g] = {"total": round(tot, 2), "top1": round(float(s[:1].sum()), 4), "top3": round(float(s[:3].sum()), 4),
                  "top5": round(float(s[:5].sum()), 4), "top10": round(float(s[:10].sum()), 4),
                  "hhi": round(float((s ** 2).sum()), 5), "n": int(len(v))}
    return out
