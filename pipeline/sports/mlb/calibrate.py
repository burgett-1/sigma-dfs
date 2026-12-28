"""F1 (Wave 4c): the offline fit of the MLB sim mechanics constants (mechanics.json).

Fitted on 2024-25 aggregates only (boxscore moments: team PA, runs, LOB, outs, home and away
runs), never on DK points, bias, RMSE or any AC18 quantity. Offline and dev only: the runner
never imports this module. Rows dated on or after FIT_BEFORE are refused.

M1 home_mult and M3 sept_sub_mult are closed form; M2 sub_centre is on; M4-M9 (P_ERROR and the
out-dependent advancement) are fitted jointly by a bounded Nelder-Mead on the standardised
moment gaps, with common random numbers (one seed per evaluation)."""
from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

FIT_BEFORE = "2026-01-01"
HOME_KEYS = ("1b", "2b", "3b", "hr", "bb", "k")
OPT = ("P_ERROR", "P_3RD_SCORES_ON_OUT", "P_1ST_TO_2ND_ON_OUT", "P_2ND_TO_3RD_ON_OUT",
       "P_2ND_SCORES_ON_1B_2OUT", "P_1ST_SCORES_ON_2B_2OUT")
BOUNDS = {"P_ERROR": (0.015, 0.035), "P_3RD_SCORES_ON_OUT": (0.40, 0.75), "P_1ST_TO_2ND_ON_OUT": (0.10, 0.35),
          "P_2ND_TO_3RD_ON_OUT": (0.25, 0.55), "P_2ND_SCORES_ON_1B_2OUT": (0.66, 0.95),
          "P_1ST_SCORES_ON_2B_2OUT": (0.45, 0.80)}
START = {"P_ERROR": 0.021, "P_3RD_SCORES_ON_OUT": 0.65, "P_1ST_TO_2ND_ON_OUT": 0.25, "P_2ND_TO_3RD_ON_OUT": 0.45,
         "P_2ND_SCORES_ON_1B_2OUT": 0.88, "P_1ST_SCORES_ON_2B_2OUT": 0.68}          # R4C.1 starting values
WAVE4B = {"P_ERROR": 0.030, "P_3RD_SCORES_ON_OUT": 0.45, "P_1ST_TO_2ND_ON_OUT": 0.18, "P_2ND_TO_3RD_ON_OUT": 0.35,
          "P_2ND_SCORES_ON_1B_2OUT": 0.66, "P_1ST_SCORES_ON_2B_2OUT": 0.45}
IDENTITY = {"home_mult": {k: 1.0 for k in HOME_KEYS}, "sub_centre": False, "sept_sub_mult": 1.0, **WAVE4B}
PRIMARY = ("pa", "runs", "lob", "outs", "runs_home", "runs_away")
SOFT_SIGMA = 0.10                     # wide: ROE in [0.35, 0.40] a team-game; runs on outs >= real sac flies
ROE_RANGE = (0.35, 0.40)
SEED = 0x4C                           # "seed 4c"


# ── no-leak guards ───────────────────────────────────────────────────────────
def drop_2026(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    out = df[df[col].astype(str) < FIT_BEFORE].reset_index(drop=True)
    assert_pre2026(out, col)
    return out


def assert_pre2026(df: pd.DataFrame, col: str = "date") -> None:
    if len(df) and (df[col].astype(str) >= FIT_BEFORE).any():
        raise ValueError(f"calibrate: rows dated >= {FIT_BEFORE} are not allowed in the F1 fit")


# ── closed forms ─────────────────────────────────────────────────────────────
def home_mult(pg: pd.DataFrame, games: pd.DataFrame) -> dict:
    """M1: sqrt(home per-PA rate / away per-PA rate) over pooled team batting, games with a park."""
    assert_pre2026(pg)
    assert_pre2026(games)
    parked = set(int(x) for x in games.loc[games["park"].notna(), "game_pk"])
    h = pg[(pg["role"] == "H") & pg["game_pk"].astype(int).isin(parked)].copy()
    h["bbh"] = h["bb"].fillna(0) + h["hbp"].fillna(0)
    home = h["home"].astype(str).str.lower().isin(("true", "1"))
    out = {}
    for k, c in zip(HOME_KEYS, ("1b", "2b", "3b", "hr", "bbh", "so")):
        rh = float(h.loc[home, c].fillna(0).sum()) / float(h.loc[home, "pa"].fillna(0).sum())
        ra = float(h.loc[~home, c].fillna(0).sum()) / float(h.loc[~home, "pa"].fillna(0).sum())
        out[k] = round(math.sqrt(rh / ra), 4)
    return out


def sept_sub_mult(pg: pd.DataFrame) -> float:
    """M3: the share of starts with a substitute in the slot, September / April-August."""
    assert_pre2026(pg)
    h = pg[pg["role"] == "H"].copy()
    h["order"] = h["order"].fillna(0).astype(int)
    h = h[h["order"].between(1, 9)]
    subbed = h[h["sub"].fillna(0).astype(int) > 0].groupby(["game_pk", "team", "order"]).size()
    st = h[h["starter"] == 1][["game_pk", "team", "order", "date"]].copy()
    st["subbed"] = [k in subbed.index for k in zip(st["game_pk"], st["team"], st["order"])]
    month = pd.to_datetime(st["date"]).dt.month
    sept = float(st.loc[month == 9, "subbed"].mean())
    rest = float(st.loc[month.between(4, 8), "subbed"].mean())
    return round(sept / rest, 4)


# ── real moments (boxscores) ─────────────────────────────────────────────────
def real_team_games(box_dir: Path, pks) -> pd.DataFrame:
    """Per (game, side): team PA, runs, Team LOB, outs made (the opponent's pitching outs), sac
    flies, and ghost runners (outs + R + LOB - PA, the R4C.1 accounting rule)."""
    rows = []
    for pk in pks:
        p = Path(box_dir) / f"{int(pk)}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for side, opp, b in (("away", "home", 0), ("home", "away", 1)):
            t, o = d["teams"][side], d["teams"][opp]
            bat = t["teamStats"]["batting"]
            lob = None
            for blk in t.get("info", []):
                for f in blk.get("fieldList", []):
                    if f.get("label") == "Team LOB":
                        lob = int(str(f.get("value", "")).strip().rstrip("."))
            if lob is None:
                continue
            outs = int(o["teamStats"]["pitching"].get("outs", 0))
            pa, r = int(bat["plateAppearances"]), int(bat["runs"])
            rows.append({"game_pk": int(pk), "side": b, "pa": pa, "runs": r, "lob": lob, "outs": outs,
                         "sf": int(bat.get("sacFlies", 0)), "ghost": outs + r + lob - pa})
    return pd.DataFrame(rows)


FIT_DAY_PLANS = {
    # revision 0 (the plan): 2024 every 3rd game day from 05-01 (history 2024 only) + 2025 every 3rd from day 15
    "r0": {"d24": True, "every": 3},
    # revision 1 (W4c in-sample gate miss: runs +0.070): 2025 days only (history 2024-25 before each day), every
    # 2nd. The 2024 days have no prior season, so their per-PA inputs carry the R4C.1 #5 input error, which the
    # mechanics constants would absorb; the judged 2026 and production 2027 always have a full prior season.
    "r1": {"d24": False, "every": 2},
    # revision 2 (gate miss again: runs +0.062): r1's days; primary moments without outs and PA (see MOMENT_PLANS)
    "r2": {"d24": False, "every": 2},
}
# The primary moments per revision. r2 drops outs (its gap is game length, which no fitted constant moves:
# R4C.1 #6 holds those fixed) and PA (= outs + R + LOB - ghost runners, implied by the others).
MOMENT_PLANS = {"r0": PRIMARY, "r1": PRIMARY, "r2": ("runs", "lob", "runs_home", "runs_away")}


def fit_days(games: pd.DataFrame, every: int = 3, plan: str = "r0") -> list[str]:
    """The fit days (FIT_DAY_PLANS); 2025 days start at the season's first game day + 14."""
    assert_pre2026(games)
    pl = FIT_DAY_PLANS[plan]
    every = pl.get("every", every)
    g = games[games["status_code"].isin(["F", "O"])]
    days = sorted(g["date"].astype(str).unique())
    d24 = [d for d in days if "2024-05-01" <= d < "2025-01-01"][::every] if pl["d24"] else []
    d25 = [d for d in days if d.startswith("2025")]
    if d25:
        first = pd.Timestamp(d25[0]) + pd.Timedelta(days=14)
        d25 = [d for d in d25 if pd.Timestamp(d) >= first][::every]
    return d24 + d25


# ── the sim with constants ───────────────────────────────────────────────────
@contextlib.contextmanager
def constants(c: dict):
    """Temporarily set the sim module's mechanics constants (M1-M9)."""
    from . import sim as G
    keep = {k: getattr(G, k) for k in ("HOME_MULT", "SUB_CENTRE", "SEPT_SUB_MULT", *OPT)}
    try:
        if "home_mult" in c:
            G.HOME_MULT = np.array([float(c["home_mult"][k]) for k in HOME_KEYS])
        if "sub_centre" in c:
            G.SUB_CENTRE = bool(c["sub_centre"])
        if "sept_sub_mult" in c:
            G.SEPT_SUB_MULT = float(c["sept_sub_mult"])
        for k in OPT:
            if k in c:
                setattr(G, k, float(c[k]))
        yield
    finally:
        for k, v in keep.items():
            setattr(G, k, v)


def sim_team_games(inputs: list, c: dict, S: int = 100, seed: int = SEED) -> pd.DataFrame:
    """inputs: [(day, [(game_pk, away_tuple, home_tuple), ...])] (backtest._sides tuples).
    Returns per (game, side) the scenario means of PA, runs, LOB, outs, ROE, runs on outs, ghosts."""
    from . import sim as G
    rng = np.random.default_rng(seed)
    rows = []
    with constants(c):
        for day, items in inputs:
            k = len(items)

            def stack(side):
                a = [it[1 + side] for it in items]
                return G.Side(*(np.repeat(np.stack([x[j] for x in a]), S, 0) for j in range(4)),
                              np.repeat(np.array([x[4] for x in a]), S), np.repeat(np.stack([x[5] for x in a]), S, 0))
            cnt: dict = {}
            res = G.simulate(stack(0), stack(1), k * S, rng, counters=cnt)
            for b, name in ((0, "away"), (1, "home")):
                r, cb = res[name], cnt["sides"][b]
                pa = r["hitters"]["pa"].sum(1).reshape(k, S).mean(1)
                runs = r["runs"].reshape(k, S).mean(1)
                m = {q: cb[q].reshape(k, S).mean(1) for q in ("lob", "outs", "roe", "roo", "ghost")}
                for i, it in enumerate(items):
                    rows.append({"day": day, "game_pk": int(it[0]), "side": b, "pa": float(pa[i]), "runs": float(runs[i]),
                                 **{q: float(m[q][i]) for q in m}})
    return pd.DataFrame(rows)


# ── the objective ────────────────────────────────────────────────────────────
def _moment_frame(df: pd.DataFrame) -> dict:
    out = {q: df[q] for q in ("pa", "runs", "lob", "outs")}
    out["runs_home"] = df.loc[df["side"] == 1, "runs"]
    out["runs_away"] = df.loc[df["side"] == 0, "runs"]
    return out


def real_se(real: pd.DataFrame) -> dict:
    """The real between-day standard error of each primary moment (per-day means)."""
    se = {}
    for q in PRIMARY:
        col = "runs" if q.startswith("runs_") else q
        sub = real if not q.startswith("runs_") else real[real["side"] == (1 if q == "runs_home" else 0)]
        dm = sub.groupby("day")[col].mean()
        se[q] = float(dm.std(ddof=1) / math.sqrt(len(dm))) if len(dm) > 1 else 1.0
    return se


def moments(sim: pd.DataFrame, real: pd.DataFrame) -> dict:
    """Pooled sim and real moments per team-game, on the same (game, side) set."""
    key = ["game_pk", "side"]
    j = sim.merge(real, on=key, suffixes=("_sim", "_real"))
    out = {}
    for q in PRIMARY:
        col = "runs" if q.startswith("runs_") else q
        sub = j if not q.startswith("runs_") else j[j["side"] == (1 if q == "runs_home" else 0)]
        out[q] = {"sim": round(float(sub[f"{col}_sim"].mean()), 4), "real": round(float(sub[f"{col}_real"].mean()), 4)}
    out["roe"] = {"sim": round(float(j["roe"].mean()), 4), "real_range": list(ROE_RANGE)}
    out["runs_on_outs"] = {"sim": round(float(j["roo"].mean()), 4), "real_sac_flies": round(float(j["sf"].mean()), 4)}
    out["ghost"] = {"sim": round(float(j["ghost_sim"].mean()), 4), "real": round(float(j["ghost_real"].mean()), 4)}
    out["n_team_games"] = int(len(j))
    return out


def objective(mom: dict, se: dict, primary=PRIMARY) -> float:
    f = sum(((mom[q]["sim"] - mom[q]["real"]) / se[q]) ** 2 for q in primary)
    roe = mom["roe"]["sim"]
    f += ((roe - min(max(roe, ROE_RANGE[0]), ROE_RANGE[1])) / SOFT_SIGMA) ** 2
    short = mom["runs_on_outs"]["real_sac_flies"] - mom["runs_on_outs"]["sim"]
    f += (max(0.0, short) / SOFT_SIGMA) ** 2
    return float(f)


# ── bounded Nelder-Mead (no scipy in the venv) ───────────────────────────────
def nelder_mead(f, x0, lo, hi, max_evals: int = 150, step: float = 0.15, tol: float = 1e-3):
    """Minimise f on the box [lo, hi] (each point projected into it). Returns (x, fx, evals, log)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = hi - lo
    clip = lambda u: np.clip(u, 0.0, 1.0)                     # noqa: E731
    log = []

    def F(u):
        x = lo + clip(u) * span
        fx = float(f(x))
        log.append({"x": [round(float(v), 5) for v in x], "f": round(fx, 4)})
        return fx
    u0 = clip((np.asarray(x0, float) - lo) / span)
    n = len(u0)
    simplex = [u0]
    for i in range(n):
        u = u0.copy()
        u[i] = u[i] + step if u[i] + step <= 1.0 else u[i] - step
        simplex.append(u)
    fs = [F(u) for u in simplex]
    while len(log) < max_evals:
        order = np.argsort(fs)
        simplex, fs = [simplex[i] for i in order], [fs[i] for i in order]
        if abs(fs[-1] - fs[0]) <= tol * (1 + abs(fs[0])) and len(log) > 2 * n:
            break
        c = np.mean(simplex[:-1], axis=0)
        xr = clip(c + (c - simplex[-1]))
        fr = F(xr)
        if fr < fs[0] and len(log) < max_evals:
            xe = clip(c + 2.0 * (c - simplex[-1]))
            fe = F(xe)
            simplex[-1], fs[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fs[-2]:
            simplex[-1], fs[-1] = xr, fr
        else:
            xc = clip(c + 0.5 * (simplex[-1] - c)) if fr >= fs[-1] else clip(c + 0.5 * (xr - c))
            fc = F(xc) if len(log) < max_evals else float("inf")
            if fc < min(fr, fs[-1]):
                simplex[-1], fs[-1] = xc, fc
            else:
                for i in range(1, len(simplex)):
                    if len(log) >= max_evals:
                        break
                    simplex[i] = clip(simplex[0] + 0.5 * (simplex[i] - simplex[0]))
                    fs[i] = F(simplex[i])
    i = int(np.argmin(fs))
    return lo + simplex[i] * span, float(fs[i]), len(log), log
