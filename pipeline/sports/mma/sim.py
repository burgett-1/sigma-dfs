"""Joint MMA bout simulation (W3.4): per scenario, draw the winner, method, round
and time, then both fighters' volume over the simulated fight minutes, then both
DK scores. Fighters in a bout are mutually exclusive winners (the opposite of a
copula); bouts are independent. A draw (P_DRAW, decisions only) gives no win bonus.

Volume is conditional on the fight's duration: counts ~ Poisson(rate x minutes x
Gamma(5)/5), so long decisions inflate both fighters and early finishes cut both.
A KO winner gets >= 1 knockdown with p = 0.75, plus knockdowns at his rate.
"""
from __future__ import annotations

import numpy as np

from .. import scoring
from .model import P_DRAW, VOL

ROUND_S = 300.0
GAMMA_SHAPE = 1.5     # volume over-dispersion, backtest-chosen for coverage (5 / 2.5 / 1.5)
KO_KD_P = 0.75


def simulate_bout(par: dict, S: int, rng: np.random.Generator, table: dict | None = None) -> dict:
    """par from model.bout_params. Returns per-scenario arrays for fighters a and b:
    points (S x 2), win (S x 2), method code (S: 0 KO, 1 SUB, 2 DEC, 3 DRAW),
    finish round (S, 0 = decision), fight seconds (S)."""
    table = table or scoring.table_for("MMA")
    sr = int(par["sched_rounds"])
    a_wins = rng.random(S) < par["p_a"]
    ma, mb = np.asarray(par["method_a"]), np.asarray(par["method_b"])
    probs = np.where(a_wins[:, None], ma[None, :], mb[None, :])
    u = rng.random(S)
    method = (u[:, None] > np.cumsum(probs, axis=1)[:, :-1]).sum(axis=1)          # 0 KO, 1 SUB, 2 DEC
    rs = np.asarray(par["round_share"][:sr], dtype=float)
    rs = rs / rs.sum()
    rnd = rng.choice(np.arange(1, sr + 1), size=S, p=rs)
    times = par.get("r1_times")
    t_in = rng.uniform(5, ROUND_S, size=S)
    if times is not None and len(times):
        r1 = rng.choice(np.asarray(times, dtype=float), size=S)
        t_in = np.where(rnd == 1, np.clip(r1, 1, ROUND_S), t_in)
    dec = method == 2
    draw = dec & (rng.random(S) < P_DRAW)
    finish_round = np.where(dec, 0, rnd)
    fight_s = np.where(dec, sr * ROUND_S, (rnd - 1) * ROUND_S + t_in)
    minutes = fight_s / 60.0
    win = np.stack([a_wins & ~draw, ~a_wins & ~draw], axis=1)
    pts = np.zeros((S, 2), dtype=np.float64)
    for j, key in enumerate(("rate_a", "rate_b")):
        rate = par[key]
        line = {}
        for v in VOL:
            lam = rate[v] * minutes * rng.gamma(GAMMA_SHAPE, 1 / GAMMA_SHAPE, size=S)
            line[v] = lam if v == "control_s" else rng.poisson(np.maximum(lam, 0)).astype(float)
        line["strikes"] = np.maximum(line["strikes"], line["sig_strikes"])
        ko_win = win[:, j] & (method == 0)
        line["kd"] = line["kd"] + (ko_win & (rng.random(S) < KO_KD_P))
        line["win"] = win[:, j].astype(float)
        line["decision"] = dec.astype(float)
        line["finish_round"] = finish_round.astype(float)
        line["finish_time_s"] = np.where(dec, 0.0, fight_s)
        pts[:, j] = _score(line, table)
    return {"points": pts.astype(np.float32), "win": win, "method": np.where(draw, 3, method),
            "finish_round": finish_round, "fight_s": fight_s}


def _score(line: dict, table: dict) -> np.ndarray:
    ps = table.get("per_stat") or {}
    tot = sum(float(w) * line.get(k, 0.0) for k, w in ps.items())
    wb = table.get("win_bonus") or {}
    win, dec, rnd = line["win"], line["decision"], line["finish_round"]
    bonus = np.where(dec > 0, float(wb.get("decision", 0)), 0.0)
    for r in range(1, 6):
        bonus = np.where((dec == 0) & (rnd == r), float(wb.get(f"r{r}", 0)), bonus)
    qw = table.get("quick_win")
    if qw:
        bonus = bonus + np.where((dec == 0) & (line["finish_time_s"] > 0) & (line["finish_time_s"] <= float(qw["seconds"])),
                                 float(qw["pts"]), 0.0)
    return tot + bonus * (win > 0)


def summarize(res: dict) -> dict:
    """Per-fighter probabilities from a bout simulation."""
    m, w, fr, fs = res["method"], res["win"], res["finish_round"], res["fight_s"]
    out = []
    for j in (0, 1):
        out.append({"p_win": float(w[:, j].mean()), "p_ko": float((w[:, j] & (m == 0)).mean()),
                    "p_sub": float((w[:, j] & (m == 1)).mean()), "p_dec": float((w[:, j] & (m == 2)).mean()),
                    "p_r1": float((w[:, j] & (fr == 1)).mean()),
                    "p_quick": float((w[:, j] & (fr == 1) & (fs <= 60)).mean())})
    return {"a": out[0], "b": out[1], "p_draw": float((m == 3).mean())}
