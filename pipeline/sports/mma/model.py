"""MMA fighter model (W3.4), pre-fight information only.

- Win probability per bout, by source (published as `odds_source`):
  1. ESPN odds when present (de-vigged), 2. The Odds API with the separate
  MMA/GOLF key (OA-9; inert without SIGMA_ODDS_KEY_INDIVIDUAL), 3. the salary-
  implied fallback p = logistic(k (sal_A - sal_B) / 1000), k = 0.9 by default
  and refitted whenever a card has both odds and salaries, 4. (backtest) an Elo
  rating from results.
- Method | win: the winner's KO and SUB finish rates (per fight, shrunk to the
  weight-class prior with k = 5 fights), blended with the loser's rates of being
  finished; the remainder is a decision. Five-round bouts finish more often.
- Round | finish: the weight class's empirical finish-round shares (3 or 5
  scheduled rounds); time within the round from the history's finish clock.
- Volume per fight minute (strikes, sig strikes, takedowns, control seconds,
  reversals, knockdowns): EWMA over the last 8 fights, shrunk to the class prior
  with k = 60 minutes, geometrically blended with the opponent's absorbed rates.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

VOL = ("strikes", "sig_strikes", "td", "control_s", "rev", "kd")
SHRINK_FIGHTS = 5.0
SHRINK_MIN = 60.0
EWMA_N = 8
ELO_K = 60.0          # backtest-chosen (20 / 32 / 60)
SALARY_K = 0.9
P_DRAW = 0.01
FIVE_ROUND_FINISH = 1.15
DEFAULT_FINISH = {"KO": 0.32, "SUB": 0.18}
DEFAULT_ROUND = {3: [0.52, 0.30, 0.18, 0.0, 0.0], 5: [0.40, 0.25, 0.17, 0.11, 0.07]}
DEFAULT_RATES = {"strikes": 7.0, "sig_strikes": 4.2, "td": 0.12, "control_s": 25.0, "rev": 0.01, "kd": 0.03}


def logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def salary_p(sal_a: float, sal_b: float, k: float = SALARY_K) -> float:
    return logistic(k * (float(sal_a) - float(sal_b)) / 1000.0)


def refit_k(pairs: list[tuple[float, float, float]], default: float = SALARY_K) -> float:
    """k minimising log loss of salary_p against market probabilities: pairs of
    (sal_a, sal_b, p_market_a). Grid 0.1..3.0."""
    if len(pairs) < 3:
        return default
    grid = np.arange(0.1, 3.01, 0.05)
    def loss(k):
        return sum(-(p * math.log(max(salary_p(a, b, k), 1e-9)) + (1 - p) * math.log(max(1 - salary_p(a, b, k), 1e-9)))
                   for a, b, p in pairs)
    return float(min(grid, key=loss))


class Features:
    """History-derived fighter and weight-class features as of a date."""

    def __init__(self, hist: pd.DataFrame, before: str):
        h = hist[hist["date"].astype(str) < before] if len(hist) else hist
        self.h = h
        fin = h[h["win"] == 1]
        self.cls_finish = {}
        for wc, g in fin.groupby("weight_class"):
            n = len(g)
            self.cls_finish[wc] = {"KO": (g["method"] == "KO").sum() / n if n else DEFAULT_FINISH["KO"],
                                   "SUB": (g["method"] == "SUB").sum() / n if n else DEFAULT_FINISH["SUB"], "n": n}
        self.round_share = {}
        for sr, g in fin[fin["decision"] == 0].groupby("sched_rounds"):
            c = np.bincount(g["finish_round"].clip(1, 5).astype(int), minlength=6)[1:6].astype(float)
            if c.sum() >= 30:
                self.round_share[int(sr)] = list(c / c.sum())
        r1 = fin[(fin["decision"] == 0) & (fin["finish_round"] == 1)]["finish_time_s"]
        self.r1_times = r1.to_numpy() if len(r1) >= 30 else None
        mins = h["fight_s"].clip(lower=30) / 60.0
        self.cls_rates = {}
        hs = h[h["has_stats"] == 1]
        for wc, g in hs.groupby("weight_class"):
            m = (g["fight_s"].clip(lower=30) / 60.0).sum()
            self.cls_rates[wc] = {v: float(g[v].sum() / m) if m else DEFAULT_RATES[v] for v in VOL}
        self.elo = _elo(h)
        self._by_fighter = {f: g.sort_values("date") for f, g in hs.groupby("fighter_id")} if len(hs) else {}
        self._all_by_fighter = {f: g.sort_values("date") for f, g in h.groupby("fighter_id")} if len(h) else {}
        self._by_opp = {f: g.sort_values("date") for f, g in hs.groupby("opp_id")} if len(hs) else {}
        del mins

    def n_fights(self, fid: str) -> int:
        g = self._all_by_fighter.get(str(fid))
        return 0 if g is None else len(g)

    def finish_rates(self, fid: str, wc: str) -> dict:
        prior = self.cls_finish.get(wc) or DEFAULT_FINISH
        g = self._all_by_fighter.get(str(fid))
        out = {}
        n_w = 0 if g is None else int((g["win"] == 1).sum())
        n_l = 0 if g is None else int((g["result"] == "L").sum())
        for m in ("KO", "SUB"):
            wins = 0 if g is None else int(((g["win"] == 1) & (g["method"] == m)).sum())
            lost = 0 if g is None else int(((g["result"] == "L") & (g["method"] == m)).sum())
            out[m] = (wins + SHRINK_FIGHTS * prior[m]) / (n_w + SHRINK_FIGHTS)            # share of his wins
            out[m + "_against"] = (lost + SHRINK_FIGHTS * prior[m]) / (n_l + SHRINK_FIGHTS)  # share of his losses
        return out

    def rates(self, fid: str, wc: str, allowed: bool = False) -> dict:
        """Per-minute volume (or, allowed=True, what opponents landed on him)."""
        prior = self.cls_rates.get(wc) or DEFAULT_RATES
        g = (self._by_opp if allowed else self._by_fighter).get(str(fid))
        if g is None or g.empty:
            return dict(prior)
        g = g.tail(EWMA_N)
        w = 0.8 ** np.arange(len(g))[::-1]
        mins = (g["fight_s"].clip(lower=30) / 60.0).to_numpy()
        out = {}
        for v in VOL:
            num = float((w * g[v].to_numpy()).sum())
            den = float((w * mins).sum())
            out[v] = (num + SHRINK_MIN * prior[v]) / (den + SHRINK_MIN)
        return out


def _elo(h: pd.DataFrame) -> dict:
    r: dict[str, float] = {}
    if h.empty:
        return r
    for _, b in h[h["win"] == 1].sort_values("date").iterrows():
        a, o = str(b["fighter_id"]), str(b["opp_id"])
        ra, ro = r.get(a, 1500.0), r.get(o, 1500.0)
        e = 1 / (1 + 10 ** ((ro - ra) / 400))
        r[a], r[o] = ra + ELO_K * (1 - e), ro - ELO_K * (1 - e)
    return r


def elo_p(F: Features, a: str, b: str) -> float:
    ra, rb = F.elo.get(str(a), 1500.0), F.elo.get(str(b), 1500.0)
    return 1 / (1 + 10 ** ((rb - ra) / 400))


METHOD_WEIGHT = 0.4      # F4: weight on the fighter terms; cross-fitted picks 0.3 / 0.5 (mma/backtest.py, audit.json)


def class_method(F: "Features", wc: str, sched_rounds: int = 3) -> list[float]:
    """Weight-class base rates of KO / SUB / DEC among wins."""
    c = F.cls_finish.get(wc) or DEFAULT_FINISH
    ko, sub = max(float(c.get("KO", 0.3)), 0.01), max(float(c.get("SUB", 0.18)), 0.01)
    v = [ko, sub, max(1.0 - ko - sub, 0.05)]
    return [x / sum(v) for x in v]


def bout_params(F: Features, a: dict, b: dict, p_a: float, sched_rounds: int, wc: str) -> dict:
    """Everything the joint bout simulation needs for fighters a and b."""
    fa, fb = F.finish_rates(a["fighter_id"], wc), F.finish_rates(b["fighter_id"], wc)
    boost = FIVE_ROUND_FINISH if sched_rounds == 5 else 1.0

    base = class_method(F, wc, sched_rounds)

    def method(w, l):
        ko = 0.5 * (w["KO"] + l["KO_against"]) * boost
        sub = 0.5 * (w["SUB"] + l["SUB_against"]) * boost
        tot = ko + sub
        if tot > 0.9:
            ko, sub = ko * 0.9 / tot, sub * 0.9 / tot
        return [ko, sub, 1 - ko - sub]

    def shrink(v):
        # F4: shrink toward the weight-class base rates (cross-fitted weight, backtest)
        return [METHOD_WEIGHT * x + (1 - METHOD_WEIGHT) * y for x, y in zip(v, base)]
    ra, rb = F.rates(a["fighter_id"], wc), F.rates(b["fighter_id"], wc)
    aa, ab = F.rates(a["fighter_id"], wc, allowed=True), F.rates(b["fighter_id"], wc, allowed=True)

    def blend(own, opp_allowed):
        # geometric blend of his rate and what the opponent absorbs (both per minute)
        return {v: math.sqrt(max(own[v], 0.0) * max(opp_allowed[v], 0.0)) for v in VOL}
    raw_a, raw_b = method(fa, fb), method(fb, fa)
    return {"p_a": float(min(max(p_a, 0.02), 0.98)), "method_a": shrink(raw_a), "method_b": shrink(raw_b),
            "method_raw_a": raw_a, "method_raw_b": raw_b, "method_base": base,
            "round_share": F.round_share.get(sched_rounds) or DEFAULT_ROUND[sched_rounds if sched_rounds == 5 else 3],
            "sched_rounds": int(sched_rounds), "r1_times": F.r1_times,
            "rate_a": blend(ra, ab), "rate_b": blend(rb, aa)}
