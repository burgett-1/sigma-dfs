"""NAS race simulation (W4.4.3): S joint scenarios, vectorised, exact constraints.

Per scenario:
1. length: the scheduled laps L (with p_short, a random end lap in [0.5L, L]);
   cautions ~ negative binomial by track type, each a run of laps placed at a
   uniform lap; green laps G = laps run - caution laps.
2. start: fixed (grid set) or sampled from the qualifying utilities (pre-
   qualifying); an entrant who fails to qualify scores 0.
3. performance: perf_i = u_i + beta_tt * g(start_i) + team shock + Gumbel noise
   (Plackett-Luce); the running order is perf.
4. incidents: independent solo / mechanical DNFs on each driver's hazard; multi-car
   wrecks (Poisson lambda_tt) take out a contiguous block of 1 + Geometric(p_tt)
   cars of the running order around a uniform position.
5. finish: running drivers by perf, then DNFs by DNF lap (later is better).
6. laps led (zero-sum, exact): the race is cut into NCH chunks; each chunk's laps
   go to one leader among drivers running through the chunk, drawn
   prop. exp(lam_lead * perf + rho * [led the previous chunk] + kappa * [pole, chunk 1]).
7. fastest laps (zero-sum, exact): each chunk's counted laps (green laps x fast_frac) are shared by a
   multinomial over drivers running through the chunk, prop. exp(lam_fast * perf).
8. DK points: finish table + place differential + 0.25 led + 0.45 fastest.

A driver who DNFs inside a chunk is not eligible in that chunk, so he never
leads or sets a fastest lap after his DNF lap.
"""
from __future__ import annotations

import numpy as np

NCH = 40
OPEN_NOISE = 1.0             # Gumbel scale for open entries racing for the last spots (Duels: extra noise)
MAX_WRECK = 12               # cars in one multi-car wreck (the largest Next Gen pile-ups)
DEFAULT_PARAMS = {
    "superspeedway": {"cautions_mean": 7.0, "cautions_var": 9.0, "caution_len": 5.0, "wreck_lambda": 1.3,
                      "wreck_p": 0.22, "lam_lead": 0.9, "rho_lead": 1.2, "kappa": 0.5, "lam_fast": 0.35,
                      "sigma_team": 0.25, "beta": 0.15},
    "intermediate": {"cautions_mean": 7.0, "cautions_var": 8.0, "caution_len": 5.5, "wreck_lambda": 0.35,
                     "wreck_p": 0.5, "lam_lead": 1.4, "rho_lead": 1.6, "kappa": 0.8, "lam_fast": 0.6,
                     "sigma_team": 0.25, "beta": 0.5},
    "short": {"cautions_mean": 8.0, "cautions_var": 9.0, "caution_len": 7.0, "wreck_lambda": 0.3,
              "wreck_p": 0.55, "lam_lead": 1.5, "rho_lead": 1.8, "kappa": 1.0, "lam_fast": 0.6,
              "sigma_team": 0.25, "beta": 0.8},
    "road": {"cautions_mean": 4.0, "cautions_var": 5.0, "caution_len": 3.5, "wreck_lambda": 0.2,
             "wreck_p": 0.6, "lam_lead": 1.3, "rho_lead": 1.4, "kappa": 0.8, "lam_fast": 0.5,
             "sigma_team": 0.25, "beta": 0.5},
}


def finish_table(table: dict, n: int = 60) -> np.ndarray:
    """pts[pos] for pos 0..n (index 0 unused = 0)."""
    from .. import scoring
    return np.array([0.0] + [scoring.finish_points(p, 1, table) for p in range(1, n + 1)])


def _nb(rng, mean, var, S):
    mean = max(mean, 0.01)
    var = max(var, mean + 1e-6)
    p = mean / var
    r = mean * p / (1 - p)
    return rng.negative_binomial(r, p, size=S)


def _rank_desc(x: np.ndarray) -> np.ndarray:
    """1-based rank, largest first, per row."""
    order = np.argsort(-x, axis=1, kind="stable")
    rk = np.empty_like(order)
    rows = np.arange(x.shape[0])[:, None]
    rk[rows, order] = np.arange(1, x.shape[1] + 1)[None, :]
    return rk


def simulate(field: list[dict], S: int, rng: np.random.Generator, laps: int, track_type: str = "intermediate",
             params: dict | None = None, table: dict | None = None, p_short: float = 0.0,
             nch: int = NCH, open_spots: int | None = None) -> dict:
    """field rows: u (strength utility without the start term), team, start (int,
    or 0/None for pre-qualifying), q_u (qualifying utility, pre-qualifying only),
    p_qual (probability of making the race, default 1), p_solo, p_mech (DNF hazards),
    open (an open entry: no charter). With `open_spots` (pre-qualifying, more
    entrants than the field; W4.4.2), every chartered car starts and, per scenario,
    the open entries take the `open_spots` places by qualifying utility plus extra
    noise (the Duels / qualifying); the others do not start and score 0.
    Returns S x P arrays: points, finish, start, led, fast, dnf (bool), dnf_lap,
    qualified (bool); per-scenario laps_run, green, caution_laps."""
    from .. import get, scoring
    pr = {**DEFAULT_PARAMS.get(track_type, DEFAULT_PARAMS["intermediate"]), **(params or {})}
    table = table or scoring.table_for("NAS")
    P = len(field)
    L = int(laps)
    u = np.array([float(f.get("u", 0.0)) for f in field])
    p_qual = np.array([float(f.get("p_qual", 1.0)) for f in field])
    teams = [str(f.get("team") or f"_{i}") for i, f in enumerate(field)]
    tix = {t: i for i, t in enumerate(dict.fromkeys(teams))}
    team_idx = np.array([tix[t] for t in teams])
    # 1. length
    short = rng.random(S) < p_short
    laps_run = np.where(short, rng.integers(int(np.ceil(0.5 * L)), L + 1, size=S), L)
    # 2. start
    fixed = np.array([int(f.get("start") or 0) for f in field])
    qualified = rng.random((S, P)) < p_qual[None, :]
    is_open = np.array([bool(f.get("open")) for f in field])
    if open_spots is not None and not (fixed > 0).all() and is_open.any():
        q_o = np.array([float(f.get("q_open", f.get("q_u", f.get("u", 0.0)))) for f in field])
        os_ = np.where(is_open[None, :], q_o[None, :] + rng.gumbel(size=(S, P)) * OPEN_NOISE, -1e9)
        os_ = np.where(qualified, os_, -1e12)
        made = _rank_desc(os_) <= max(int(open_spots), 0)
        qualified &= ~is_open[None, :] | made
    if (fixed > 0).all():
        start = np.broadcast_to(fixed, (S, P)).copy()
        qualified = np.ones((S, P), dtype=bool) if (p_qual >= 1).all() else qualified
        start = np.where(qualified, start, 0)
    else:
        q_u = np.array([float(f.get("q_u", f.get("u", 0.0))) for f in field])
        qs = q_u[None, :] + rng.gumbel(size=(S, P)) * 1.3
        qs = np.where(fixed[None, :] > 0, 1e6 - fixed[None, :], qs)      # known starters keep their spot
        qs = np.where(qualified, qs, -1e9)
        start = np.where(qualified, _rank_desc(qs), 0)
    n_start = qualified.sum(axis=1, keepdims=True)
    # 3. performance
    g = np.where(start > 0, -np.log(np.maximum(start, 1)), 0.0)
    shock = rng.normal(0.0, pr["sigma_team"], size=(S, len(tix)))[:, team_idx]
    perf = u[None, :] + pr["beta"] * g + shock + rng.gumbel(size=(S, P))
    perf = np.where(qualified, perf, -1e9)
    # 4. incidents
    big = 10 ** 6
    dnf_lap = np.full((S, P), big, dtype=np.int64)
    haz = np.array([float(f.get("p_solo", 0.03)) + float(f.get("p_mech", 0.02)) for f in field])
    solo = (rng.random((S, P)) < haz[None, :]) & qualified
    lap_draw = (rng.random((S, P)) * laps_run[:, None]).astype(np.int64) + 1
    dnf_lap = np.where(solo, lap_draw, dnf_lap)
    rank = _rank_desc(perf)                                  # running order proxy (1 = front)
    n_w = rng.poisson(pr["wreck_lambda"], size=S)
    for k in range(int(n_w.max()) if S else 0):
        act = n_w > k
        size = np.minimum(1 + rng.geometric(pr["wreck_p"], size=S), MAX_WRECK)
        lo = (rng.random(S) * n_start[:, 0]).astype(np.int64) + 1
        lo = np.minimum(lo, np.maximum(n_start[:, 0] - size + 1, 1))
        wl = (rng.random(S) * laps_run).astype(np.int64) + 1
        hit = act[:, None] & (rank >= lo[:, None]) & (rank < (lo + size)[:, None]) & qualified
        dnf_lap = np.where(hit & (wl[:, None] < dnf_lap), wl[:, None], dnf_lap)
    dnf = (dnf_lap < big) & (dnf_lap < laps_run[:, None]) & qualified
    allout = ~(qualified & ~dnf).any(axis=1)                 # someone always takes the flag: the best car runs
    if allout.any():
        best = np.argmax(np.where(qualified, perf, -1e12), axis=1)
        dnf[np.where(allout)[0], best[allout]] = False
    dnf_lap = np.where(dnf, dnf_lap, laps_run[:, None])
    # 5. finish: running by perf, then DNFs by DNF lap
    key = np.where(dnf, dnf_lap.astype(float) - 1e6 + 1e-6 * perf.clip(-50, 50), perf)
    key = np.where(qualified, key, -1e12)
    finish = np.where(qualified, _rank_desc(key), 0)
    # 6-7. laps led, fastest laps
    edges = np.rint(np.linspace(0, 1, nch + 1)[None, :] * laps_run[:, None]).astype(np.int64)   # S x (nch+1)
    caut = np.zeros((S, L + 2), dtype=np.int16)
    n_c = np.minimum(_nb(rng, pr["cautions_mean"], pr["cautions_var"], S), 30)
    clen = pr["caution_len"]
    for k in range(int(n_c.max()) if S else 0):
        act = n_c > k
        s0 = (rng.random(S) * laps_run).astype(np.int64) + 1
        d = np.maximum(1, np.rint(clen + rng.uniform(-1.5, 1.5, size=S))).astype(np.int64)
        s1 = np.minimum(s0 + d, laps_run + 1)
        rows = np.where(act)[0]
        np.add.at(caut, (rows, s0[rows]), 1)
        np.add.at(caut, (rows, s1[rows]), -1)
    is_caut = np.cumsum(caut, axis=1)[:, :L + 1] > 0                # index = lap
    is_caut[:, 0] = False
    lap_idx = np.arange(L + 1)[None, :]
    is_caut &= lap_idx <= laps_run[:, None]
    cum_c = np.cumsum(is_caut, axis=1)                               # caution laps up to lap
    rowsS = np.arange(S)
    led = np.zeros((S, P), dtype=np.int64)
    fast = np.zeros((S, P), dtype=np.int64)
    prev = np.full(S, -1)
    pole = (start == 1)
    ff = float(pr.get("fast_frac", 1.0))
    for c in range(nch):
        a, b = edges[:, c], edges[:, c + 1]
        size = b - a
        green_c = size - (cum_c[rowsS, b] - cum_c[rowsS, a])
        elig = (dnf_lap > b[:, None]) | (~dnf & qualified)
        elig &= qualified
        none = ~elig.any(axis=1)
        if none.any():                                           # (cannot happen: the winner runs) safety
            elig[none, np.argmax(np.where(qualified[none], -finish[none], -1e9), axis=1)] = True
        z = pr["lam_lead"] * perf + pr["rho_lead"] * (np.arange(P)[None, :] == prev[:, None])
        if c == 0:
            z = z + pr["kappa"] * pole
        w = np.where(elig, np.exp(np.clip(z - np.where(elig, z, -1e9).max(axis=1, keepdims=True), -50, 0)), 0.0)
        cw = np.cumsum(w, axis=1)
        r = rng.random(S) * cw[:, -1]
        leader = np.minimum((cw < r[:, None]).sum(axis=1), P - 1)
        led[rowsS, leader] += size
        prev = leader
        zf = pr["lam_fast"] * perf
        wf = np.where(elig, np.exp(np.clip(zf - np.where(elig, zf, -1e9).max(axis=1, keepdims=True), -50, 0)), 0.0)
        pf = wf / wf.sum(axis=1, keepdims=True)
        # DK counts NASCAR's loop-data fast laps: about one restart lap per caution fewer than
        # the green laps, so a per-track-type share of each chunk's green laps (fast_frac, default 1)
        n_fast = rng.binomial(np.maximum(green_c, 0), ff) if ff < 1.0 else np.maximum(green_c, 0)
        if (n_fast > 0).any():
            fast += rng.multinomial(n_fast, pf)
    green = laps_run - cum_c[rowsS, laps_run]
    # 8. DK points
    ft = finish_table(table, max(60, P))
    per = (table.get("per_stat") or {})
    pts = ft[finish] + float(per.get("place_diff", 1)) * np.where(qualified, start - finish, 0) + \
        float(per.get("laps_led", 0.25)) * led + float(per.get("fastest_laps", 0.45)) * fast
    pts = np.where(qualified, pts, 0.0).astype(np.float32)
    return {"points": pts, "finish": finish, "start": start, "led": led, "fast": fast, "dnf": dnf,
            "dnf_lap": dnf_lap, "qualified": qualified, "laps_run": laps_run, "green": green,
            "caution_laps": laps_run - green, "perf": perf}


def summary(res: dict) -> dict:
    """Per driver: p_win, p_top5, p_top10, e_led, e_fast, p_dnf, e_start."""
    f = res["finish"]
    q = res["qualified"]
    return {"p_win": (f == 1).mean(axis=0), "p_top5": ((f >= 1) & (f <= 5)).mean(axis=0),
            "p_top10": ((f >= 1) & (f <= 10)).mean(axis=0), "e_led": res["led"].mean(axis=0),
            "e_fast": res["fast"].mean(axis=0), "p_dnf": res["dnf"].mean(axis=0),
            "e_start": np.where(q, res["start"], np.nan).astype(float),
            "e_finish": np.where(q, f, np.nan).astype(float), "p_qual": q.mean(axis=0)}


def hhi(x: np.ndarray) -> np.ndarray:
    """Per scenario Herfindahl index of a zero-sum count (laps led / fastest laps)."""
    tot = x.sum(axis=1, keepdims=True).astype(float)
    sh = np.divide(x, tot, out=np.zeros_like(x, dtype=float), where=tot > 0)
    return (sh ** 2).sum(axis=1)
