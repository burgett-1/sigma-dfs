"""GOLF tournament simulation (W3.5.3), hole by hole and vectorised.

Per hole, an ordered logit over {double eagle or better, eagle, birdie, par,
bogey, double bogey or worse} by par type. The latent location is
    base(par type) + (course_day + wave_shock(R1, R2) + round shock_g,r - skill_g / 18) / slope
where `slope` converts strokes to latent units. Lower = better.

ESPN gives no per-hole scores, so the base cut-points are defaults fitted to
approximate PGA TOUR outcome rates (flagged). Round shocks: idiosyncratic with SD
sqrt(sigma_g^2 - hole noise^2), a per-wave shock (R1/R2) and a course-day shock
shared by everyone. Cut after R2 (top N and ties; none for small fields), R3-R4
for cut-makers, a skill-weighted playoff for a 1st-place tie, finish points by the
registry tie rule, plus streak / bogey-free / all-under-70 bonuses.

Live conditioning: completed rounds (strokes) and the current round's to-par and
holes played are fixed; only the remaining holes are simulated. Without ESPN hole
sequences, completed holes' outcome points are estimated from their strokes
(flagged) and streak / bogey-free bonuses can't carry across the boundary.
"""
from __future__ import annotations

import math
import re

import numpy as np

from .. import get, scoring

CATS = ("dbl_eagle", "eagle", "birdie", "par", "bogey", "dbl_bogey")
REL = np.array([-3, -2, -1, 0, 1, 2], dtype=np.int8)
# default outcome rates by par type (approximate PGA TOUR averages; flagged)
BASE_RATES = {3: [0.0, 0.003, 0.135, 0.665, 0.170, 0.027],
              4: [0.0, 0.002, 0.170, 0.620, 0.180, 0.028],
              5: [0.0005, 0.030, 0.420, 0.440, 0.090, 0.0195]}
DEFAULT_PARS_72 = [4, 4, 3, 4, 5, 4, 3, 4, 4, 4, 4, 3, 4, 5, 4, 3, 5, 5]
SIGMA_DAY = 1.0
SIGMA_WAVE = 0.6


def _cuts(p: list[float]) -> np.ndarray:
    c = np.cumsum(np.maximum(np.asarray(p, dtype=float), 1e-9))
    c = np.clip(c[:-1] / c[-1], 1e-9, 1 - 1e-9)
    return np.log(c / (1 - c))


CUTS = {k: _cuts(v) for k, v in BASE_RATES.items()}


def _expected(par: int, loc: float) -> float:
    cdf = 1 / (1 + np.exp(-(CUTS[par] - loc)))
    p = np.diff(np.concatenate([[0.0], cdf, [1.0]]))
    return float(p @ REL)


def _hole_var(par: int) -> float:
    cdf = 1 / (1 + np.exp(-CUTS[par]))
    p = np.diff(np.concatenate([[0.0], cdf, [1.0]]))
    m = p @ REL
    return float(p @ (REL - m) ** 2)


SLOPE = {k: (_expected(k, 0.05) - _expected(k, -0.05)) / 0.1 for k in CUTS}      # strokes per latent unit


def hole_pars(par_total: int, pars: list[int] | None = None) -> list[int]:
    if pars and len(pars) == 18:
        return [int(p) if int(p) in (3, 4, 5) else 4 for p in pars]
    base = list(DEFAULT_PARS_72)
    diff = int(par_total) - 72
    i = 0
    while diff != 0 and i < 36:                  # par 70/71: turn par 5s into 4s; 73: a 4 into a 5
        j = i % 18
        if diff < 0 and base[j] == 5:
            base[j], diff = 4, diff + 1
        elif diff > 0 and base[j] == 4:
            base[j], diff = 5, diff - 1
        i += 1
    return base


def cut_rule(event_name: str, n_field: int, reg: dict | None = None) -> dict | None:
    cr = get("GOLF", reg).get("cut_rules") or {}
    for e in cr.get("events") or []:
        if re.search(e["match"], event_name or "", re.I):
            return e
    d = cr.get("default") or {}
    if n_field < int(d.get("min_field", 81)):
        return None
    return d


def simulate(field: list[dict], S: int, rng: np.random.Generator, par_total: int = 72, pars: list[int] | None = None,
             event_name: str = "", kind: str = "classic", rounds: tuple = (1, 2, 3, 4), state: dict | None = None,
             table: dict | None = None, chunk: int = 1000, sigma_wave: float = SIGMA_WAVE,
             level: float | None = None) -> dict:
    """field: [{golfer_id, skill, sigma, wave_r1 ("AM"/"PM"/"")}]. kind "single_round"
    simulates only rounds[0] with holes + round bonuses. state: {golfer_id: {"done":
    {round: strokes}, "cur": (round, holes_played, to_par), "cut": bool | None}} for
    live conditioning. Returns {"points" (S x G float32), "strokes" (S x G x 4),
    "made_cut" (S x G bool), "finish" (S x G int, 0 = none), plus per-golfer
    p_cut / p_top10 / p_top20 / p_win}."""
    G = len(field)
    pars = hole_pars(par_total, pars)
    table = table or scoring.table_for("GOLF", kind=kind)
    skill = np.array([float(f.get("skill", 0.0)) for f in field])
    sigma = np.array([float(f.get("sigma", 2.8)) for f in field])
    hole_sd = math.sqrt(sum(_hole_var(p) for p in pars))
    # absolute level: shift every round so an average golfer averages `level` over par
    base_rel = sum(_expected(p, 0.0) for p in pars)
    level_shift = 0.0 if level is None else float(level) - base_rel
    shock_sd = np.sqrt(np.maximum(sigma ** 2 - hole_sd ** 2, 0.25))
    wave = np.array([1 if (f.get("wave_r1") or "") == "PM" else 0 for f in field])
    unknown = np.array([not f.get("wave_r1") for f in field])
    state = state or {}
    ho = table.get("hole_outcomes") or {}
    pts_cat = np.array([float(ho.get(c, 0.0)) for c in CATS], dtype=np.float32)
    hio_pts = float(ho.get("hole_in_one", 0.0))
    rb = table.get("round_bonuses") or {}
    tb = table.get("tournament_bonuses") or {}
    pars_arr = np.array(pars)
    slope = np.array([SLOPE[p] for p in pars])
    cuts = np.stack([CUTS[p] for p in pars])                    # 18 x 5
    rounds = tuple(rounds) if kind == "classic" else (rounds[0],)
    out_pts = np.zeros((S, G), dtype=np.float32)
    out_strokes = np.zeros((S, G, 4), dtype=np.float32)
    out_cut = np.ones((S, G), dtype=bool)
    out_fin = np.zeros((S, G), dtype=np.int32)
    gidx = {str(f.get("golfer_id")): i for i, f in enumerate(field)}
    for s0 in range(0, S, chunk):
        n = min(chunk, S - s0)
        w = np.where(unknown[None, :], rng.random((n, G)) < 0.5, wave[None, :].astype(bool))
        pts = np.zeros((n, G), dtype=np.float32)
        strokes = np.zeros((n, G, 4), dtype=np.float32)
        alive = np.ones((n, G), dtype=bool)
        for r in (1, 2, 3, 4):
            if r not in rounds and not any(r in (st.get("done") or {}) for st in state.values()):
                continue
            if kind == "classic" and r == 3:
                alive = _apply_cut(strokes, alive, event_name, G, state, gidx)
            day = rng.normal(0, SIGMA_DAY, size=(n, 1))
            wshock = rng.normal(0, sigma_wave, size=(n, 2)) if r <= 2 else np.zeros((n, 2))
            in_pm = w if r == 1 else ~w
            shock = level_shift + day + np.where(in_pm, wshock[:, 1:2], wshock[:, 0:1]) + rng.normal(0, 1, (n, G)) * shock_sd
            shift = shock - skill[None, :]                       # strokes over the round (+ = worse)
            loc = (shift[:, :, None] / 18.0) / slope[None, None, :]
            lat = loc + rng.logistic(size=(n, G, 18))
            cat = (lat[..., None] > cuts[None, None, :, :]).sum(axis=-1).astype(np.int8)   # 0..5
            # fixed (live) parts
            hole_from = np.zeros(G, dtype=int)
            known_to_par = np.zeros(G)
            for g, st in state.items():
                i = gidx.get(str(g))
                if i is None:
                    continue
                if r in (st.get("done") or {}):
                    hole_from[i] = 18
                    known_to_par[i] = float(st["done"][r]) - sum(pars)
                elif (st.get("cur") or (0,))[0] == r:
                    hole_from[i] = int(st["cur"][1])
                    known_to_par[i] = float(st["cur"][2])
            sim_mask = np.arange(18)[None, :] >= hole_from[:, None]          # G x 18
            rel = REL[cat] * sim_mask[None, :, :]
            to_par = rel.sum(axis=2) + known_to_par[None, :]
            strokes[:, :, r - 1] = np.where(alive, sum(pars) + to_par, 0)
            hp = (pts_cat[cat] * sim_mask[None, :, :]).sum(axis=2)
            hp += hio_pts * ((cat == 1) & (pars_arr[None, None, :] == 3) & sim_mask[None, :, :]).sum(axis=2)
            # completed holes without sequences: estimate their outcome points from strokes
            known_holes = np.minimum(hole_from, 18)
            hp += _est_points(known_to_par, known_holes, pts_cat)[None, :]
            good = (cat <= 2) & sim_mask[None, :, :]
            streak = (good[:, :, :-2] & good[:, :, 1:-1] & good[:, :, 2:]).any(axis=2)
            bfree = ((cat <= 3) | ~sim_mask[None, :, :]).all(axis=2) & (hole_from == 0)[None, :]
            rpts = hp + float(rb.get("streak3", 0)) * streak + float(rb.get("bogey_free", 0)) * bfree
            pts += np.where(alive, rpts, 0).astype(np.float32)
        if kind == "classic":
            under = np.all((strokes > 0) & (strokes < 70), axis=2)
            pts += float(tb.get("all_under_70", 0)) * under
            fin, ties = _finish(strokes, alive, skill, rng)
            fp = np.vectorize(lambda p, t: scoring.finish_points(p, t, table), otypes=[np.float32])(fin, ties)
            pts += np.where(fin > 0, fp, 0).astype(np.float32)
            out_fin[s0:s0 + n] = fin
        out_pts[s0:s0 + n] = pts
        out_strokes[s0:s0 + n] = strokes
        out_cut[s0:s0 + n] = alive
    res = {"points": out_pts, "strokes": out_strokes, "made_cut": out_cut, "finish": out_fin,
           "p_cut": out_cut.mean(axis=0), "p_win": (out_fin == 1).mean(axis=0),
           "p_top10": ((out_fin > 0) & (out_fin <= 10)).mean(axis=0),
           "p_top20": ((out_fin > 0) & (out_fin <= 20)).mean(axis=0)}
    return res


def _est_points(to_par: np.ndarray, holes: np.ndarray, pts_cat: np.ndarray) -> np.ndarray:
    """Outcome points for `holes` completed holes at `to_par`: pars for the rest,
    birdies (or bogeys) for the strokes under (over) par. Approximate."""
    b = np.clip(-to_par, 0, holes)
    o = np.clip(to_par, 0, holes)
    p = np.clip(holes - b - o, 0, None)
    return b * pts_cat[2] + o * pts_cat[4] + p * pts_cat[3]


def _apply_cut(strokes, alive, event_name, G, state, gidx):
    rule = cut_rule(event_name, G)
    fixed = {gidx[str(g)]: st.get("cut") for g, st in state.items() if str(g) in gidx and st.get("cut") is not None}
    if rule is None and not fixed:
        return alive
    tot = strokes[:, :, 0] + strokes[:, :, 1]
    tot = np.where(alive, tot, np.inf)
    made = alive.copy()
    if rule is not None:
        top = int(rule["top"])
        kth = np.sort(tot, axis=1)[:, min(top, G) - 1:min(top, G)]
        made = tot <= kth if rule.get("ties", True) else (np.argsort(np.argsort(tot, axis=1), axis=1) < top)
    for i, v in fixed.items():
        made[:, i] = bool(v)
    return made & alive


def _finish(strokes, alive, skill, rng):
    """Finish position (1 = winner) and the number tied at it, for cut-makers."""
    n, G = alive.shape
    tot = np.where(alive, strokes.sum(axis=2), np.inf)
    order = np.sort(tot, axis=1)
    fin = np.zeros((n, G), dtype=np.int32)
    ties = np.zeros((n, G), dtype=np.int32)
    for s in range(n):
        t = tot[s]
        ok = np.isfinite(t)
        if not ok.any():
            continue
        srt = order[s]
        rank = np.searchsorted(srt, t, side="left") + 1             # min rank among equals
        cnt = np.searchsorted(srt, t, side="right") - (rank - 1)
        lead = np.nonzero(ok & (rank == 1))[0]
        if len(lead) > 1:                                          # sudden-death playoff, skill-weighted
            wts = np.exp(skill[lead] / 2.0)
            win = rng.choice(lead, p=wts / wts.sum())
            rank[lead] = 2
            cnt[lead] = len(lead) - 1
            rank[win], cnt[win] = 1, 1
        fin[s] = np.where(ok, rank, 0)
        ties[s] = np.where(ok, cnt, 0)
    return fin, ties


def golfer_summary(points: np.ndarray, u_sample) -> dict:
    return {"mean": points.mean(axis=0), "q": np.quantile(points, u_sample, axis=0).T, "sd": points.std(axis=0)}
