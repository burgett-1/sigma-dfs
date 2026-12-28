"""MLB backtest and correlation study (W4.14.4, W4.14.7).

B7 `corr_study`: the 5 pair correlations of DK points (AC12) in the 2025 history, in the
game sim and in a fitted factor copula (game, team, order windows {1,2,3} {3,4,5}
{5,6,7} {7,8,9} {9,1,2}), plus the q90 of 4- and 5-man consecutive stacks in the game
sim vs the copula (AC13). The result decides the registry `sim_model` (the bank switch).
B9 `run_all`: the walk-forward backtest -> mlb/audit.json.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

WINDOWS = ((1, 2, 3), (3, 4, 5), (5, 6, 7), (7, 8, 9), (9, 1, 2))
PAIRS = ("adjacent", "gap4", "sp_vs_opp_hitters", "sp_vs_own_hitters", "opp_hitters")


# ── correlation study (B7) ───────────────────────────────────────────────────
def _pairs_from_game(h: dict, sp: dict) -> dict[str, list]:
    """h: {side: 9 x n array of slot points}, sp: {side: n array}. -> pair lists (x, y)."""
    out = {k: ([], []) for k in PAIRS}
    for s, o in (("a", "b"), ("b", "a")):
        H, Ho, P = h[s], h[o], sp[s]
        for i in range(9):
            for j in range(9):
                if i < j:
                    key = "adjacent" if j - i == 1 else "gap4" if j - i >= 4 else None
                    if key:
                        out[key][0].append(H[i])
                        out[key][1].append(H[j])
                if s == "a":
                    out["opp_hitters"][0].append(H[i])
                    out["opp_hitters"][1].append(Ho[j])
            out["sp_vs_opp_hitters"][0].append(P)
            out["sp_vs_opp_hitters"][1].append(Ho[i])
            out["sp_vs_own_hitters"][0].append(P)
            out["sp_vs_own_hitters"][1].append(H[i])
    return out


def _corr(xy) -> float:
    x, y = np.concatenate(xy[0]).astype(float), np.concatenate(xy[1]).astype(float)
    return float(np.corrcoef(x, y)[0, 1])


def empirical_pairs(hist: pd.DataFrame, season: int = 2025) -> dict:
    """The 5 AC12 correlations over team-games of `season`: starting hitters (slot 1-9,
    sub 0) and the starting pitcher. n = team-games used."""
    d = hist[(hist["season"] == season) & (hist["status_code"].isin(["F", "O"]))]
    hs = d[(d["role"] == "H") & (d["starter"] == 1) & (d["order"].between(1, 9))]
    sp = d[(d["role"] == "P") & (d["starter"] == 1)]
    H = hs.pivot_table(index=["game_pk", "team"], columns="order", values="dk_fp", aggfunc="first")
    H = H.dropna()
    P = sp.set_index(["game_pk", "team"])["dk_fp"]
    P = P[~P.index.duplicated()]
    opp = d.drop_duplicates(["game_pk", "team"]).set_index(["game_pk", "team"])["opp"]
    games = {}
    for (pk, t) in H.index:
        games.setdefault(pk, []).append(t)
    xs = {k: ([], []) for k in PAIRS}
    n = 0
    for pk, ts in games.items():
        if len(ts) != 2:
            continue
        a, b = ts
        if (pk, a) not in P.index or (pk, b) not in P.index:
            continue
        h = {"a": H.loc[(pk, a)].to_numpy()[:, None], "b": H.loc[(pk, b)].to_numpy()[:, None]}
        s = {"a": np.array([P.loc[(pk, a)]]), "b": np.array([P.loc[(pk, b)]])}
        for k, (x, y) in _pairs_from_game(h, s).items():
            xs[k][0].extend(x)
            xs[k][1].extend(y)
        n += 2
    return {"n_team_games": n, **{k: round(_corr(v), 4) for k, v in xs.items()}}


def sim_pairs(res: dict) -> dict:
    h = {"a": res["away"]["dk_h"].T, "b": res["home"]["dk_h"].T}
    s = {"a": res["away"]["sp"]["dk"], "b": res["home"]["sp"]["dk"]}
    return {k: round(_corr(v), 4) for k, v in _pairs_from_game(h, s).items()}


def stack_q90(H: np.ndarray, sizes=(4, 5)) -> dict:
    """H: S x 9 slot points of one team. q90 of every consecutive k-man stack, averaged."""
    out = {}
    for k in sizes:
        q = [float(np.quantile(sum(H[:, (i + j) % 9] for j in range(k)), 0.9)) for i in range(9)]
        out[str(k)] = round(float(np.mean(q)), 3)
    return out


def copula_draws(res: dict, ld: dict, S: int, rng: np.random.Generator) -> dict:
    """Factor-copula draws with the game sim's own marginals (slot / SP quantiles)."""
    G = rng.standard_normal(S)
    T = {s: rng.standard_normal(S) for s in ("away", "home")}
    O = {s: rng.standard_normal((S, len(WINDOWS))) for s in ("away", "home")}
    out = {}
    for s, o in (("away", "home"), ("home", "away")):
        H = np.zeros((S, 9))
        for i in range(9):
            mem = [w for w, win in enumerate(WINDOWS) if i + 1 in win]
            lo = ld["h_order"] / math.sqrt(len(mem))
            ss = ld["h_game"] ** 2 + ld["h_team"] ** 2 + len(mem) * lo ** 2
            z = ld["h_game"] * G + ld["h_team"] * T[s] + lo * O[s][:, mem].sum(1) + \
                math.sqrt(max(1e-6, 1 - ss)) * rng.standard_normal(S)
            H[:, i] = np.quantile(res[s]["dk_h"][:, i], _phi(z))
        ss = ld["p_game"] ** 2 + ld["p_team"] ** 2 + ld["p_opp"] ** 2
        z = ld["p_game"] * G + ld["p_team"] * T[s] + ld["p_opp"] * T[o] + \
            math.sqrt(max(1e-6, 1 - ss)) * rng.standard_normal(S)
        P = np.quantile(res[s]["sp"]["dk"], _phi(z))
        out[s] = (H, P)
    return out


def _phi(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def copula_pairs(draws: dict) -> dict:
    h = {"a": draws["away"][0].T, "b": draws["home"][0].T}
    s = {"a": draws["away"][1], "b": draws["home"][1]}
    return {k: round(_corr(v), 4) for k, v in _pairs_from_game(h, s).items()}


def fit_copula(res: dict, target: dict, S: int = 8000, seed: int = 3, rounds: int = 3) -> tuple[dict, dict]:
    """Coordinate search of the 6 loadings so the copula's pair correlations match `target`."""
    ld = {"h_game": 0.15, "h_team": 0.30, "h_order": 0.20, "p_game": -0.05, "p_team": 0.10, "p_opp": -0.35}
    signs = {"h_game": 1, "h_team": 1, "h_order": 1, "p_game": -1, "p_team": 1, "p_opp": -1}

    def loss(x):
        c = copula_pairs(copula_draws(res, x, S, np.random.default_rng(seed)))
        return sum((c[k] - target[k]) ** 2 for k in PAIRS), c
    best, cbest = loss(ld)
    for step in (0.08, 0.04, 0.02)[:rounds]:
        for k in ld:
            for d in (step, -step):
                x = dict(ld)
                x[k] = round(x[k] + d, 4)
                if x[k] * signs[k] < 0:
                    continue
                val, c = loss(x)
                if val < best:
                    best, cbest, ld = val, c, x
    return ld, cbest


def corr_real(hist: pd.DataFrame, games: pd.DataFrame, hands: dict, season: int = 2025, n_days: int = 40,
              n: int = 250, seed: int = 9) -> dict:
    """The game sim's pair correlations pooled over REAL games (each with its own lineups,
    starters, park and weather; history before the day), so between-game differences the
    model knows about count, as they do in the empirical table."""
    from . import model as M
    rng = np.random.default_rng(seed)
    gm = games[(games["season"] == season) & games["status_code"].isin(["F", "O"])].copy()
    gm["date"] = gm["date"].astype(str)
    days = sorted(d for d in gm["date"].unique() if d >= f"{season}-05-15")
    days = days[:: max(1, len(days) // n_days)][:n_days]
    h = hist[hist["season"] == season]
    st = h[(h["role"] == "H") & (h["starter"] == 1) & h["order"].between(1, 9)]
    spr = h[(h["role"] == "P") & (h["starter"] == 1)]
    xs = {k: ([], []) for k in PAIRS}
    used = 0
    for day in days:
        F = M.Features(hist, day, hands)
        R = M.Rates(F, {}, season)
        items = []
        for g in gm[gm["date"] == day].to_dict("records"):
            hs, ps = st[st["game_pk"] == g["game_pk"]], spr[spr["game_pk"] == g["game_pk"]]
            lu = {t: [int(x) for x in grp.sort_values("order")["player_id"]] for t, grp in hs.groupby("team")}
            if ps["team"].nunique() != 2 or any(len(lu.get(t, [])) != 9 for t in (g["away"], g["home"])):
                continue
            sps = {t: int(grp["player_id"].iloc[0]) for t, grp in ps.groupby("team")}
            sd = _sides(R, F, game_context(g), lu, sps, g["away"], g["home"])
            items.append((sd[g["away"]], sd[g["home"]]))
        if not items:
            continue
        for res in simulate_batch(items, n, rng):
            hh = {"a": res["away"]["dk_h"].T, "b": res["home"]["dk_h"].T}
            ss = {"a": res["away"]["sp_dk"], "b": res["home"]["sp_dk"]}
            for k, (x, y) in _pairs_from_game(hh, ss).items():
                xs[k][0].extend(x)
                xs[k][1].extend(y)
            used += 1
    return {"games": used, "days": len(days), "n_per_game": n, **{k: round(_corr(v), 4) for k, v in xs.items()}}


def corr_study(hist: pd.DataFrame, rates_day: str = "2026-01-01", S: int = 20000, seed: int = 7,
               games: pd.DataFrame | None = None, hands: dict | None = None) -> dict:
    """AC12 / AC13 table: empirical 2025 vs game sim vs fitted copula."""
    from . import model as M, sim as G
    emp = empirical_pairs(hist, 2025)
    F = M.Features(hist, rates_day, {})
    R = M.Rates(F, {}, int(rates_day[:4]))
    side = lambda: G.Side(np.tile(M.log5(R.lg, R.sp_lg, R.lg), (9, 1)),   # noqa: E731
                          np.tile(M.log5(R.lg, R.pen_lg, R.lg), (9, 1)),
                          np.full(9, R.sb_att), np.full(9, R.sb_succ), R.sp_bf_lg)
    res = G.simulate(side(), side(), S, np.random.default_rng(seed))
    sp = sim_pairs(res)
    ld, cp = fit_copula(res, emp)
    draws = copula_draws(res, ld, S, np.random.default_rng(seed + 1))
    q_sim = {s: stack_q90(res[s]["dk_h"]) for s in ("away", "home")}
    q_cop = {s: stack_q90(draws[s][0]) for s in ("away", "home")}
    gap13 = {f"{s}_{k}": round(q_cop[s][k] / q_sim[s][k] - 1, 4) for s in q_sim for k in q_sim[s]}
    ac12_cop = {k: round(cp[k] - emp[k], 4) for k in PAIRS}
    ac12_sim = {k: round(sp[k] - emp[k], 4) for k in PAIRS}
    cop_ok = all(abs(v) <= 0.03 for v in ac12_cop.values()) and all(abs(v) <= 0.03 for v in gap13.values())
    sim_ok = all(abs(v) <= 0.03 for v in ac12_sim.values())
    real = corr_real(hist, games, hands or {}) if games is not None else None
    ac12_real = {k: round(real[k] - emp[k], 4) for k in PAIRS} if real else None
    if real:
        sim_ok = all(abs(v) <= 0.03 for v in ac12_real.values())
    return {"empirical_2025": emp, "game_sim_league_avg": sp, "game_sim_real_games": real,
            "ac12_bank_real_minus_empirical": ac12_real, "copula": cp, "copula_loadings": ld,
            "ac12_copula_minus_empirical": ac12_cop, "ac12_sim_minus_empirical": ac12_sim,
            "stack_q90_sim": q_sim, "stack_q90_copula": q_cop, "ac13_copula_vs_sim": gap13,
            "copula_passes": cop_ok, "bank_passes_ac12": sim_ok,
            "decision": "copula" if cop_ok else "bank", "S": S}


# ── walk-forward backtest (B9) ───────────────────────────────────────────────
# C4B-2 (Critic, Wave 4b, ruling 1): the 4b audit note, verbatim. Wave 4c: the W4c.5 rule reproduces it from the
# 4b pooled numbers (test_note_rule_reproduces_4b_text); the live note is READ_WITH_CARE below (SD-1, the 2026 block)
READ_WITH_CARE_4B = ("MLB model, first season: read with care. Tested walk-forward on 2025\u201326 (83,250 hitter games, "
                  "9,250 starts). It beats a trailing-average baseline by about 1% on hitter and pitcher DK-points error, "
                  "2.5% on strikeouts and 1% on team runs, short of its targets. Hitters project about 0.2 pts high. "
                  "Its outcome ranges are well calibrated and its postponement risk beats the base rate. "
                  "No market data was used in the test.")
TARGETS = {"hitter_rmse_ratio": 0.98, "pitcher_rmse_ratio": 0.95, "pitcher_k_mae_ratio": 0.97,
           "team_runs_mae_ratio": 0.98, "coverage_tol": 0.05}
BASE_K_H, BASE_K_P = 10.0, 4.0
JUDGED_SEASON_FLOOR = 2025           # Wave 4c: 2024 is backtest history only, never judged (a floor, so 2027+ still is)
COVER_LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)


# ── Wave 4c C5 (F2): the pinned reference block and the note rule (W4c.3 C5, SD-1) ──
REFERENCE_PATH = Path(__file__).with_name("audit_reference.json")
NOTE_TARGET_NAMES = {"hitter_rmse": "hitter", "pitcher_rmse": "pitcher", "pitcher_k_mae": "strikeout", "team_runs_mae": "team-runs"}


def load_reference() -> dict | None:
    """The committed walk-forward block (C4, audit_reference.json), verbatim; the weekly audit never recomputes it."""
    return json.loads(REFERENCE_PATH.read_text()) if REFERENCE_PATH.exists() else None


def _half_up(x: float, step: float) -> float:
    from decimal import Decimal, ROUND_HALF_UP
    return float((Decimal(repr(float(x))) / Decimal(repr(step))).quantize(Decimal(1), rounding=ROUND_HALF_UP) * Decimal(repr(step)))


def _edge(ratio) -> str:
    """W4c.5: p = (1 - ratio) x 100 -> "no edge" / "less than 1%" / "about 1%" / p to the nearest 0.5 (half up)."""
    p = round((1.0 - float(ratio)) * 100.0, 6)
    if p <= 0:
        return "no edge"
    if p < 0.5:
        return "less than 1%"
    if p < 1.5:
        return "about 1%"
    return f"{_half_up(p, 0.5):.1f}".rstrip("0").rstrip(".") + "%"


def note_from_block(m: dict, verdicts: dict, ppd_pass: bool, tested: str) -> str:
    """The W4c.5 note rule on one metrics block (hitter uses ratio_plain; `tested` names the judged seasons)."""
    h, p, t = m["hitter"], m["pitcher"], m["team_runs"]
    ph, pp = _edge(h.get("ratio_plain", h["ratio"])), _edge(p["ratio"])
    pk, pr = _edge(p["k_ratio"]), _edge(t["ratio"])
    items = ([(ph, "hitter and pitcher DK-points error")] if ph == pp else
             [(ph, "hitter"), (pp, "pitcher DK-points error")]) + [(pk, "strikeouts"), (pr, "team runs")]
    edges = [(e, w) for e, w in items if e != "no edge"]
    none = [w for e, w in items if e == "no edge"]
    if edges:
        parts = [f"{e if i == 0 else e.replace('about ', '')} on {w}" for i, (e, w) in enumerate(edges)]
        txt = "It beats a trailing-average baseline by " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0])
        if none:
            txt += ", with no edge on " + " or ".join(none)
    else:
        txt = "It does not beat a trailing-average baseline"
    passed = [NOTE_TARGET_NAMES[k] for k in NOTE_TARGET_NAMES if (verdicts.get(k) or {}).get("pass")]
    if not passed:
        txt += ", short of its targets."
    elif len(passed) == len(NOTE_TARGET_NAMES):
        txt += ", meeting its targets."
    else:
        txt += ", meeting its " + " and ".join(passed) + " target" + ("s" if len(passed) > 1 else "") + " and short of the others."
    b = float(h["bias"])
    if abs(b) < 0.05:
        bias = "Hitter projections are unbiased on average."
    else:
        bias = f"Hitters project about {abs(_half_up(b, 0.1)):.1f} pts {'high' if b > 0 else 'low'}."
    cov_ok = bool((verdicts.get("hitter_coverage") or {}).get("pass")) and bool((verdicts.get("pitcher_coverage") or {}).get("pass"))
    if cov_ok and ppd_pass:
        cal = "Its outcome ranges are well calibrated and its postponement risk beats the base rate."
    elif cov_ok:
        cal = "Its outcome ranges are well calibrated, but its postponement risk does not beat the base rate."
    elif ppd_pass:
        cal = "Its outcome ranges are not well calibrated, but its postponement risk beats the base rate."
    else:
        cal = "Its outcome ranges are not well calibrated and its postponement risk does not beat the base rate."
    return (f"MLB model, first season: read with care. Tested walk-forward on {tested} ({h['n']:,} hitter games, "
            f"{p['n']:,} starts). {txt} {bias} {cal} No market data was used in the test.")


def note_from_reference(ref: dict | None) -> str:
    """SD-1 (lead): the note quotes the 2026 block (out of sample for the fitted mechanics constants)."""
    if not ref:
        return READ_WITH_CARE_4B
    ppd = ref.get("ppd") or {}
    ppd_pass = ppd.get("brier") is not None and ppd["brier"] <= ppd["brier_base"]
    return note_from_block(ref["metrics"]["2026"], ref["verdicts_by_season"]["2026"], ppd_pass, "2026, out of sample")


READ_WITH_CARE = note_from_reference(load_reference())


def load_dev_history(history_dir, extra=()) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Wave 4c (dev / backtest only): the history in `history_dir` plus each `extra` dir (e.g.
    data/mlb/history_2024), concatenated with equal columns -> (player_games, games, schedule).
    Production (runner.run_audit, _ensure_history) never calls this and never reads history_2024."""
    from pathlib import Path
    from . import data as D
    pg, gm, sc = [], [], []
    for d in [*extra, history_dir]:           # older seasons first; each file's row order is kept
        d = Path(d)
        a, b = D.load_history(d)
        c = pd.read_csv(d / "schedule.csv.gz") if (d / "schedule.csv.gz").exists() else None
        for lst, x in ((pg, a), (gm, b), (sc, c)):
            if x is None:
                continue
            if lst and list(x.columns) != list(lst[0].columns):
                raise ValueError(f"load_dev_history: columns differ in {d}")
            lst.append(x)
    out = [pd.concat(x, ignore_index=True) if x else pd.DataFrame() for x in (pg, gm, sc)]
    return out[0], out[1], out[2]


def game_context(g: dict) -> dict:
    from . import data as D
    info = D.park_info(g.get("park") if isinstance(g.get("park"), str) else None) or {}
    wx = {k: (None if g.get(k) is None or (isinstance(g.get(k), float) and math.isnan(g.get(k))) else float(g[k]))
          for k in ("temp_f", "wind_mph", "wind_dir", "precip_mm")}
    rt = g.get("roof_text")
    return {"park": g.get("park") if isinstance(g.get("park"), str) else None, "roof": info.get("roof", ""),
            "roof_text": rt if isinstance(rt, str) else "", "bearing": info.get("cf_bearing"), "weather": wx}


def _sides(R, F, c: dict, lineups: dict, sps: dict, away: str, home: str):
    from . import model as M, sim as G
    park_f = R.parks.get(c["park"]) if c.get("park") else None
    wx_m = M.weather_mult(c.get("weather"), c.get("roof", ""), c.get("bearing"), c.get("roof_text", ""))
    out = {}
    is_home = {away: False, home: True} if c.get("park") else {away: None, home: None}     # F1 M1
    for t, o in ((away, home), (home, away)):
        spv, thr, pen = R.pitcher(sps.get(o)), F.throws(sps.get(o)), R.bullpen(o)
        ids = (list(lineups.get(t) or []) + [None] * 9)[:9]
        bs = np.array([M.matchup(R, p, F.bats(p) if p else "", spv, thr, park_f, wx_m, i + 1, is_home[t])
                       for i, p in enumerate(ids)])
        bp = np.array([M.matchup(R, p, F.bats(p) if p else "", pen, "", park_f, wx_m, i + 1, is_home[t])
                       for i, p in enumerate(ids)])
        sb = [R.sb(p) for p in ids]
        ex = np.array([R.exit_p(p, i + 1) for i, p in enumerate(ids)])
        out[t] = (bs, bp, np.array([x[0] for x in sb]), np.array([x[1] for x in sb]), R.sp_bf(sps.get(t)), ex)
    return out


def simulate_batch(items: list[tuple], n: int, rng) -> list[dict]:
    """items: (away_tuple, home_tuple) per game -> one batched simulate call, split back."""
    from . import sim as G
    k = len(items)

    def stack(side):
        a = [it[side] for it in items]
        ex = np.repeat(np.stack([x[5] for x in a]), n, 0) if len(a[0]) > 5 and a[0][5] is not None else None
        return G.Side(np.repeat(np.stack([x[0] for x in a]), n, 0), np.repeat(np.stack([x[1] for x in a]), n, 0),
                      np.repeat(np.stack([x[2] for x in a]), n, 0), np.repeat(np.stack([x[3] for x in a]), n, 0),
                      np.repeat(np.array([x[4] for x in a]), n), ex)
    res = G.simulate(stack(0), stack(1), k * n, rng)
    out = []
    for i in range(k):
        sl = slice(i * n, (i + 1) * n)
        g = {}
        for side in ("away", "home"):
            r = res[side]
            hh = r["hitters"]
            g[side] = {"dk_h": r["dk_h"][sl], "runs": r["runs"][sl], "sp_dk": r["sp"]["dk"][sl],
                       "sp_k": r["sp"]["k"][sl], "pa": hh.get("starter_pa", hh["pa"])[sl],
                       # Wave 4c: team totals over the 9 slots (substitutes included) for the F1 checks
                       "team": {k: float(hh[k][sl].sum(1).mean()) for k in ("pa", "1b", "2b", "3b", "hr", "bb", "k")}}
        out.append(g)
    return out


def _pit(samples: np.ndarray, y: float, rng) -> float:
    """Randomised PIT: F(y-) + U * P(Y = y) (handles the zero mass and integer steps)."""
    lo = float((samples < y - 1e-9).mean())
    eq = float((np.abs(samples - y) <= 1e-9).mean())
    return lo + rng.random() * eq


def walk_forward(hist: pd.DataFrame, games: pd.DataFrame, seasons=(2025, 2026), n: int = 300, hands: dict | None = None,
                 cache_dir=None, start_offset_days: int = 14, max_days: int | None = None, seed: int = 17,
                 every: int = 1) -> dict:
    """Per day: history strictly before it; actual lineups as confirmed (W4.14.7), actual
    starters, Open-Meteo archive weather, park factors from prior seasons only."""
    from . import model as M
    rng = np.random.default_rng(seed)
    gm = games[games["season"].isin(seasons) & games["status_code"].isin(["F", "O"])].copy()
    gm["date"] = gm["date"].astype(str)
    h = hist[hist["season"].isin(seasons)]
    starters = h[(h["role"] == "H") & (h["starter"] == 1) & h["order"].between(1, 9)]
    sp_rows = h[(h["role"] == "P") & (h["starter"] == 1)]
    by_game_h = {k: v for k, v in starters.groupby("game_pk")}
    by_game_p = {k: v for k, v in sp_rows.groupby("game_pk")}
    # Wave 4c: the real team batting lines (every hitter row, substitutes included) for the F1 checks
    hb = h[h["role"] == "H"]
    hb = hb.assign(on=hb[["1b", "2b", "3b", "hr", "bb", "hbp"]].fillna(0).sum(axis=1), bbh=hb["bb"].fillna(0) + hb["hbp"].fillna(0))
    team_real = hb.groupby(["game_pk", "team"])[["pa", "on", "hr", "so", "bbh"]].sum().to_dict("index")
    days = sorted(gm["date"].unique())
    rec = {"H": [], "P": [], "T": []}
    first = {s: min(d for d in days if d.startswith(str(s))) for s in seasons if any(d.startswith(str(s)) for d in days)}
    use_days = [d for d in days if pd.Timestamp(d) >= pd.Timestamp(first[int(d[:4])]) + pd.Timedelta(days=start_offset_days)]
    use_days = use_days[::every]
    if max_days:
        use_days = use_days[:max_days]
    for day in use_days:
        season = int(day[:4])
        F = M.Features(hist, day, hands or {})
        sav = M.savant_priors(cache_dir, season) if cache_dir else {}
        R = M.Rates(F, sav, season)
        R.set_weather_norm(games)
        todays = gm[gm["date"] == day]
        items, meta = [], []
        for g in todays.to_dict("records"):
            pk = int(g["game_pk"])
            hs, ps = by_game_h.get(pk), by_game_p.get(pk)
            if hs is None or ps is None or ps["team"].nunique() != 2:
                continue
            away, home = g["away"], g["home"]
            lineups = {t: [int(x) for x in grp.sort_values("order")["player_id"]] for t, grp in hs.groupby("team")}
            if any(len(lineups.get(t, [])) != 9 for t in (away, home)):
                continue
            sps = {t: int(grp["player_id"].iloc[0]) for t, grp in ps.groupby("team")}
            sd = _sides(R, F, game_context(g), lineups, sps, away, home)
            items.append((sd[away], sd[home]))
            meta.append((g, hs, ps, lineups, sps))
        if not items:
            continue
        sims = simulate_batch(items, n, rng)
        for (g, hs, ps, lineups, sps), res in zip(meta, sims):
            for side, t in (("away", g["away"]), ("home", g["home"])):
                r = res[side]
                for i, pid in enumerate(lineups[t]):
                    row = hs[(hs["player_id"] == pid) & (hs["team"] == t)].iloc[0]
                    x = r["dk_h"][:, i].astype(float)
                    rec["H"].append({"date": day, "season": season, "pid": pid, "order": i + 1, "y": float(row["dk_fp"]),
                                     "pred": float(x.mean()), "base": _base_h(F, pid, i + 1),
                                     "base_plain": _base_h_plain(F, pid),
                                     "sim_pa": float(r["pa"][:, i].mean()), "pa": float(row["pa"]),
                                     "pit": _pit(x, float(row["dk_fp"]), rng)})
                prow = ps[ps["team"] == t].iloc[0]
                x = r["sp_dk"].astype(float)
                rec["P"].append({"date": day, "season": season, "pid": int(prow["player_id"]), "y": float(prow["dk_fp"]),
                                 "pred": float(x.mean()), "base": _base_p(F, int(prow["player_id"])),
                                 "k": float(prow["k"]), "k_pred": float(r["sp_k"].mean()),
                                 "k_base": _base_k(F, int(prow["player_id"])), "pit": _pit(x, float(prow["dk_fp"]), rng)})
                runs = float(g["away_runs"] if side == "away" else g["home_runs"])
                tm, tr = r["team"], team_real.get((int(g["game_pk"]), t), {})
                rec["T"].append({"date": day, "season": season, "team": t, "y": runs, "pred": float(r["runs"].mean()),
                                 "base": _base_runs(R, F, g.get("park")), "home": side == "home",
                                 "sim_pa": tm["pa"], "pa": float(tr.get("pa", np.nan)),
                                 "sim_on": tm["1b"] + tm["2b"] + tm["3b"] + tm["hr"] + tm["bb"], "on": float(tr.get("on", np.nan)),
                                 "sim_hr": tm["hr"], "hr": float(tr.get("hr", np.nan)),
                                 "sim_k": tm["k"], "k": float(tr.get("so", np.nan))})
    return {k: pd.DataFrame(v) for k, v in rec.items()}


_BASE_CACHE: dict = {}


_BASE_COLS = ("date", "game_pk", "team", "player_id", "role", "starter", "order", "dk_fp", "k", "team_runs")


def _history_key(F) -> tuple:
    """A4BR-3: the walk-forward day plus a content hash of the history columns the baselines
    read (computed once per Features and kept on it). Two histories of the same day and size
    no longer share a cached baseline; never id(F) (A4B-6: an id can be reused)."""
    key = getattr(F, "_base_key", None)
    if key is None:
        cols = [c for c in _BASE_COLS if c in F.h.columns]
        hv = pd.util.hash_pandas_object(F.h[cols], index=False).to_numpy() if len(F.h) else []
        key = (F.day, len(F.h), tuple(cols), hashlib.sha256(bytes(memoryview(np.asarray(hv, np.uint64)))).hexdigest())
        F._base_key = key
    return key


def _starts(F):
    key = _history_key(F)
    if key not in _BASE_CACHE:
        _BASE_CACHE.clear()
        hs = F.H[F.H["starter"] == 1]
        sp = F.P[F.P["starter"] == 1]
        lg_h = float(hs["dk_fp"].mean()) if len(hs) else 7.0
        slot = (hs.groupby("order")["dk_fp"].mean() / lg_h).to_dict() if len(hs) else {}
        _BASE_CACHE[key] = {"h": {k: list(v.tail(30)) for k, v in hs.groupby("player_id")["dk_fp"]},
                            "ho": {k: list(v.tail(30)) for k, v in hs.groupby("player_id")["order"]},
                            "p": {k: list(v.tail(10)) for k, v in sp.groupby("player_id")["dk_fp"]},
                            "k": {k: list(v.tail(10)) for k, v in sp.groupby("player_id")["k"]},
                            "lg_h": lg_h, "lg_p": float(sp["dk_fp"].mean()) if len(sp) else 13.0,
                            "lg_k": float(sp["k"].mean()) if len(sp) else 5.0, "slot": slot,
                            "lg_runs": float(F.h.drop_duplicates(["game_pk", "team"])["team_runs"].mean())
                            if len(F.h) else 4.4}
    return _BASE_CACHE[key]


def _base_h(F, pid, order) -> float:
    """Trailing DK average (last 30 starts), shrunk to the league starter mean, order-adjusted."""
    b = _starts(F)
    v = b["h"].get(pid, [])
    m = (sum(v) + BASE_K_H * b["lg_h"]) / (len(v) + BASE_K_H)
    past = b["ho"].get(pid, [])
    own_slot = float(np.mean([b["slot"].get(o, 1.0) for o in past])) if past else 1.0
    return m * b["slot"].get(order, 1.0) / own_slot


def _base_h_plain(F, pid) -> float:
    """The plain trailing baseline (A4B.4): last 30 starts shrunk k = 10 to the league starter mean."""
    b = _starts(F)
    v = b["h"].get(pid, [])
    return (sum(v) + BASE_K_H * b["lg_h"]) / (len(v) + BASE_K_H)


def _base_p(F, pid) -> float:
    b = _starts(F)
    v = b["p"].get(pid, [])
    return (sum(v) + BASE_K_P * b["lg_p"]) / (len(v) + BASE_K_P)


def _base_k(F, pid) -> float:
    b = _starts(F)
    v = b["k"].get(pid, [])
    return (sum(v) + BASE_K_P * b["lg_k"]) / (len(v) + BASE_K_P)


def _base_runs(R, F, park) -> float:
    """League average x the park's runs factor from prior seasons (1.0 when none)."""
    b = _starts(F)
    pf = R.parks.get(park) if isinstance(park, str) else None
    if pf is None:
        return b["lg_runs"]
    w = np.array([3, 5, 8, 14, 2, 0, 0], float) * R.lg
    return b["lg_runs"] * float((pf * w).sum() / w.sum())


def metrics(rec: dict, by_season: bool = True) -> dict:
    def rmse(a, b):
        return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

    def mae(a, b):
        return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))

    def block(H, P, T):
        out = {}
        if len(H):
            out["hitter"] = {"n": int(len(H)), "rmse": round(rmse(H.pred, H.y), 4), "rmse_base": round(rmse(H.base, H.y), 4),
                             "bias": round(float((H.pred - H.y).mean()), 4)}
            out["hitter"]["ratio"] = round(out["hitter"]["rmse"] / out["hitter"]["rmse_base"], 4)
            out["hitter"]["coverage"] = {str(q): round(float((H.pit <= q).mean()), 4) for q in COVER_LEVELS}
            if "base_plain" in H:      # Wave 4c (R4C.3 a, d)
                out["hitter"]["rmse_base_plain"] = round(rmse(H.base_plain, H.y), 4)
                out["hitter"]["ratio_plain"] = round(out["hitter"]["rmse"] / out["hitter"]["rmse_base_plain"], 4)
                by = H.groupby("order")
                out["hitter"]["bias_by_slot"] = {str(int(k)): round(float((g.pred - g.y).mean()), 4) for k, g in by}
                out["hitter"]["pa_gap_by_slot"] = {str(int(k)): round(float((g.sim_pa - g.pa).mean()), 4) for k, g in by}
        if len(P):
            out["pitcher"] = {"n": int(len(P)), "rmse": round(rmse(P.pred, P.y), 4), "rmse_base": round(rmse(P.base, P.y), 4),
                              "k_mae": round(mae(P.k_pred, P.k), 4), "k_mae_base": round(mae(P.k_base, P.k), 4),
                              "bias": round(float((P.pred - P.y).mean()), 4)}
            out["pitcher"]["ratio"] = round(out["pitcher"]["rmse"] / out["pitcher"]["rmse_base"], 4)
            out["pitcher"]["k_ratio"] = round(out["pitcher"]["k_mae"] / out["pitcher"]["k_mae_base"], 4)
            out["pitcher"]["coverage"] = {str(q): round(float((P.pit <= q).mean()), 4) for q in COVER_LEVELS}
        if len(T):
            out["team_runs"] = {"n": int(len(T)), "mae": round(mae(T.pred, T.y), 4), "mae_base": round(mae(T.base, T.y), 4),
                                "bias": round(float((T.pred - T.y).mean()), 4)}
            out["team_runs"]["ratio"] = round(out["team_runs"]["mae"] / out["team_runs"]["mae_base"], 4)
            if "home" in T and "sim_pa" in T:       # Wave 4c (F1 checks): home/away bias, team PA and per-PA rates
                hm = T["home"].astype(bool)
                out["team_runs"]["bias_home"] = round(float((T.pred - T.y)[hm].mean()), 4) if hm.any() else None
                out["team_runs"]["bias_away"] = round(float((T.pred - T.y)[~hm].mean()), 4) if (~hm).any() else None
                out["team_runs"]["pa_gap"] = round(float((T.sim_pa - T.pa).mean()), 4)
                spa, rpa = float(T.sim_pa.sum()), float(T.pa.sum())
                out["team_runs"]["per_pa"] = {k: {"sim": round(float(T[f"sim_{k}"].sum()) / spa, 5),
                                                  "real": round(float(T[k].sum()) / rpa, 5)} for k in ("on", "hr", "k")}
        return out
    H, P, T = rec["H"], rec["P"], rec["T"]
    out = {"all": block(H, P, T)}
    if by_season and len(H):
        for s in sorted(H["season"].unique()):
            out[str(int(s))] = block(H[H.season == s], P[P.season == s], T[T.season == s])
    return out


def ppd_metrics(schedule: pd.DataFrame) -> dict:
    """p_ppd Brier on 2026 occurrences, the model fitted on 2025 (walk-forward by season),
    vs the 2025 base rate. Open-air parks only carry signal; domes / retractable ~0."""
    from . import model as M
    if schedule is None or not len(schedule):
        return {"n": 0}
    s = schedule.copy()
    s["date"] = s["date"].astype(str)
    train, test = s[s["date"] < "2026-01-01"], s[s["date"] >= "2026-01-01"]
    if not len(test) or not len(train):
        return {"n": int(len(test))}
    fit = M.PPD.fit(train)
    base = float(train["postponed"].mean())
    p = np.array([fit.predict(None if pd.isna(x) else float(x), str(r)) for x, r in zip(test["precip_mm"], test["roof"])])
    y = test["postponed"].to_numpy(float)
    return {"n": int(len(test)), "postponed": int(y.sum()), "brier": round(float(np.mean((p - y) ** 2)), 6),
            "brier_base": round(float(np.mean((base - y) ** 2)), 6), "fit": fit.to_json(), "label": M.PPD.label}


def verdicts(m: dict, ppd: dict) -> dict:
    a = m.get("all", {})
    v = {}
    if "hitter" in a:
        v["hitter_rmse"] = {"ratio": a["hitter"]["ratio"], "target": TARGETS["hitter_rmse_ratio"],
                            "pass": a["hitter"]["ratio"] <= TARGETS["hitter_rmse_ratio"]}
        cov = {q: round(c - float(q), 4) for q, c in a["hitter"]["coverage"].items()}
        v["hitter_coverage"] = {"gap": cov, "pass": all(abs(x) <= TARGETS["coverage_tol"] for x in cov.values())}
    if "pitcher" in a:
        v["pitcher_rmse"] = {"ratio": a["pitcher"]["ratio"], "target": TARGETS["pitcher_rmse_ratio"],
                             "pass": a["pitcher"]["ratio"] <= TARGETS["pitcher_rmse_ratio"]}
        v["pitcher_k_mae"] = {"ratio": a["pitcher"]["k_ratio"], "target": TARGETS["pitcher_k_mae_ratio"],
                              "pass": a["pitcher"]["k_ratio"] <= TARGETS["pitcher_k_mae_ratio"]}
        cov = {q: round(c - float(q), 4) for q, c in a["pitcher"]["coverage"].items()}
        v["pitcher_coverage"] = {"gap": cov, "pass": all(abs(x) <= TARGETS["coverage_tol"] for x in cov.values())}
    if "team_runs" in a:
        v["team_runs_mae"] = {"ratio": a["team_runs"]["ratio"], "target": TARGETS["team_runs_mae_ratio"],
                              "pass": a["team_runs"]["ratio"] <= TARGETS["team_runs_mae_ratio"]}
    if ppd.get("brier") is not None:
        v["ppd_brier"] = {"brier": ppd["brier"], "base": ppd["brier_base"], "pass": ppd["brier"] <= ppd["brier_base"]}
    return v


def _scoring_block() -> dict:
    """The registry's scoring provenance, as the runner's placeholder writes it (R4C.3 b)."""
    from .. import get
    sc = get("MLB")["scoring"]
    return {k: sc.get(k) for k in ("id", "verified", "source", "as_of")}


def run_all(hist: pd.DataFrame, out_root=None, games: pd.DataFrame | None = None, schedule: pd.DataFrame | None = None,
            n: int = 300, last_days: int | None = 14, hands=None, cache_dir=None, now=None, **kw) -> dict:
    """The audit -> <data>/mlb/audit.json. Weekly (production): the last `last_days` game
    days. B9: the full 2025 + 2026 walk-forward (last_days=None)."""
    from ..paths import paths
    from ..nfl.runner import _write_json
    from . import data as D
    P = paths("MLB", out_root)
    if games is None:
        _, games = D.load_history(P.history)
    if schedule is None:
        sp = P.history / "schedule.csv.gz"
        schedule = pd.read_csv(sp) if sp.exists() else pd.DataFrame()
    g = games
    if last_days:
        days = sorted(games["date"].astype(str).unique())[-last_days:]
        g = games[games["date"].astype(str).isin(days)]
    seasons = tuple(sorted(int(x) for x in g["season"].unique() if int(x) >= JUDGED_SEASON_FLOOR))
    rec = walk_forward(hist, g, seasons=seasons, n=n, hands=hands, cache_dir=cache_dir,
                       start_offset_days=0 if last_days else 14)
    m = metrics(rec)
    ppd = ppd_metrics(schedule)
    doc = {"version": 1, "sport": "MLB", "generated_at": (now.isoformat() if now else None),
           "label": "no market data (OA-2m blend not backtested: no historical odds)", "note": READ_WITH_CARE,
           "design": {"walk_forward": "history strictly before each day; actual lineups as confirmed; actual starters; "
                                      "Open-Meteo archive weather; park factors from prior seasons only; Savant priors "
                                      "from the prior season only; 2024: backtest history only (not judged); production uses 2025\u201326",
                      "S_per_game": n,
                      "seasons": list(seasons), "last_days": last_days},
           "metrics": m, "ppd": ppd, "verdicts": verdicts(m, ppd), "targets": TARGETS,
           "scoring": _scoring_block(),
           # Wave 4c C5: the committed C4 block, verbatim (never recomputed here); the rolling window is labelled
           "reference": load_reference()}
    if last_days:
        nh = int(((m.get("all") or {}).get("hitter") or {}).get("n") or 0)
        doc["window"] = {"last_days": last_days, "n_hitter": nh, "label": f"last {last_days} game days, n = {nh:,}"}
    _write_json(P.root / "audit.json", doc)
    return doc
