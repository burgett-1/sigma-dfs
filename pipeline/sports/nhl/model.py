"""NHL projection model (W2.3.2), pre-game information only.

Skaters: TOI (EWMA, half-life 5 games, clipped to the player's recent range) x
per-60 rates (G, A, SOG, BLK, SH points; EWMA half-life 10, shrunk to the
position prior with k = 300 minutes) x team environment (implied goals from the
ESPN total and moneyline by a Poisson solve; ratings when there is no line) ->
expected DK points, with the four +3 bonuses in expectation (Poisson tails;
negative binomial for shots).

Goalies: start probability (DK Starting flag, else start share over the last 10
team games, back-to-back rule, injuries), saves from the opponent's shot volume
x a shrunk save %, goals against Poisson(opponent implied goals), win / OTL /
shutout / 35-save probabilities. proj = E[DK | start]; p_start goes to the
simulator as the play probability.
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ...distribution import U_SAMPLE
from .. import get

TOI_HL, RATE_HL = 5.0, 40.0          # rate half-life chosen in the backtest sweep (10/20/40)
PRIOR_SEASON_WEIGHT = 0.5
LOOKBACK = 30
RATE_K_SECONDS = 100 * 60.0         # shrink k = 100 minutes (sweep: 100/300/900)
RETURN_GAMES, RETURN_MULT = 5, 0.9
SV_PRIOR, SV_K = 0.905, 600.0
SOG_DISPERSION = 8.0
SO_FACTOR = 0.95
B2B_FACTOR = 0.2
START_WINDOW = 20
START_DECAY = 1.0          # per-game weight decay of past starts in the start share (1.0 = equal weights)
START_FLOOR = 0.1          # start shares are kept in [floor, 1 - floor] before the team sum is renormalised
FALLBACK_AVG_MULT = 0.9
OWN_EWMA_BLEND = 0.5      # skater mean = blend of the component model and his own DK-point EWMA (backtest-chosen)
MIN_GAMES = 3
DEFAULT_TOTAL = 6.0
GOAL_ELASTICITY, SOG_ELASTICITY, BLK_ELASTICITY = 1.0, 0.4, 0.5
DEFAULT_CV = {"F": 0.85, "D": 0.95, "G": 0.70}
STAT_KEYS = ("g", "a", "sog", "blk", "sh_pts", "so_g")
NOT_PLAYING = {"OUT"}


def _pois_cdf(k: int, lam: float) -> float:
    lam = max(lam, 1e-9)
    term, tot = math.exp(-lam), 0.0
    for i in range(k + 1):
        tot += term
        term *= lam / (i + 1)
    return min(1.0, tot)


def pois_tail(k: int, lam: float) -> float:
    """P(X >= k), X ~ Poisson(lam)."""
    return 0.0 if k <= 0 and lam <= 0 else max(0.0, 1.0 - _pois_cdf(k - 1, lam))


def nb_tail(k: int, mean: float, r: float = SOG_DISPERSION) -> float:
    """P(X >= k), X ~ negative binomial with the given mean and dispersion r."""
    if mean <= 0:
        return 0.0
    p = r / (r + mean)
    tot, pmf = 0.0, p ** r
    for i in range(k):
        tot += pmf
        pmf *= (i + r) / (i + 1) * (1 - p)
    return max(0.0, 1.0 - tot)


def win_probs(lam_t: float, lam_o: float) -> dict:
    """P(team wins incl. OT/SO), P(regulation tie) under independent Poissons;
    ties after regulation split 50/50."""
    tie = sum(math.exp(-lam_t - lam_o) * lam_t ** k * lam_o ** k / math.factorial(k) ** 2 for k in range(15))
    win_reg = 0.0
    pt = [math.exp(-lam_t) * lam_t ** k / math.factorial(k) for k in range(15)]
    po = [math.exp(-lam_o) * lam_o ** k / math.factorial(k) for k in range(15)]
    for i in range(15):
        win_reg += pt[i] * sum(po[:i])
    return {"win": win_reg + 0.5 * tie, "tie": tie}


def solve_lambdas(total: float, p_home: float | None, split: float = 0.5) -> tuple[float, float]:
    """Home / away implied goals summing to `total` whose Poisson win probability
    (incl. OT) equals p_home. Without p_home, `split` gives the home share."""
    if p_home is None:
        return total * split, total * (1 - split)
    lo, hi = 0.05, 0.95
    for _ in range(40):
        mid = (lo + hi) / 2
        w = win_probs(total * mid, total * (1 - mid))["win"]
        lo, hi = (mid, hi) if w < p_home else (lo, mid)
    s = (lo + hi) / 2
    return total * s, total * (1 - s)


def _weights(seasons: np.ndarray, current: int, hl: float) -> np.ndarray:
    n = len(seasons)
    age = np.arange(n - 1, -1, -1, dtype=float)
    return 0.5 ** (age / hl) * np.where(seasons < current, PRIOR_SEASON_WEIGHT, 1.0)


def _ewma(v: np.ndarray, s: np.ndarray, current: int, hl: float) -> float:
    if not len(v):
        return float("nan")
    w = _weights(s, current, hl)
    return float((w * v).sum() / w.sum())


class Features:
    """History before `day` (ISO date): per-player, per-team and league aggregates."""

    def __init__(self, hist: pd.DataFrame, day: str, season: int):
        h = hist[(hist["date"].astype(str) < day) & (hist["season"] >= season - 1)]
        self.season, self.day = season, day
        self.h = h.sort_values(["date", "game_id"])
        sk = self.h[self.h["position"] != "G"]
        self.players = {pid: g for pid, g in self.h.groupby("player_id")}
        tg = self.h.drop_duplicates(["game_id", "team"])
        self.team_games = {t: g for t, g in tg.groupby("team")}
        self.goalies = self.h[self.h["position"] == "G"]
        self.league_goals = float(tg["team_goals"].mean()) if len(tg) else 3.0
        self.league_sog = float(tg["team_sog"].mean()) if len(tg) else 29.0
        self.pos_rates = {}
        for grp, sel in (("F", sk["position"].isin(["C", "W"])), ("D", sk["position"] == "D")):
            sub = sk[sel]
            toi = float(sub["toi_s"].sum()) or 1.0
            self.pos_rates[grp] = {k: float(sub[k].sum()) / toi for k in STAT_KEYS}
        g = self.goalies
        self.league_sv = float(g["sv"].sum()) / max(float(g["sa"].sum()), 1.0) if len(g) else SV_PRIOR

    def team(self, team: str) -> dict:
        g = self.team_games.get(team)
        if g is None or g.empty:
            return {"gf": self.league_goals, "ga": self.league_goals, "sog": self.league_sog, "sa": self.league_sog,
                    "n": 0, "last_date": None}
        g = g.tail(LOOKBACK)
        s = g["season"].to_numpy()
        f = lambda c: _ewma(g[c].to_numpy(float), s, self.season, RATE_HL)   # noqa: E731
        return {"gf": f("team_goals"), "ga": f("opp_goals"), "sog": f("team_sog"), "sa": f("opp_sog"), "n": len(g),
                "last_date": str(g["date"].iloc[-1]), "games": g}

    def skater(self, pid) -> dict | None:
        g = self.players.get(pid)
        if g is None or g.empty or (g["position"] == "G").all():
            return None
        g = g[g["toi_s"] > 0].tail(LOOKBACK)
        if g.empty:
            return None
        s = g["season"].to_numpy()
        toi = g["toi_s"].to_numpy(float)
        last20 = toi[-20:]
        t = _ewma(toi, s, self.season, TOI_HL)
        t = float(np.clip(t, np.percentile(last20, 3), np.percentile(last20, 97)))
        w = _weights(s, self.season, RATE_HL)
        out = {"n": len(g), "toi": t, "position": g["position"].iloc[-1], "team": g["team"].iloc[-1],
               "last_date": str(g["date"].iloc[-1]), "dk_mean": float(g["dk_fp"].mean())}
        wt = float((w * toi).sum())
        for k in STAT_KEYS:
            out[k + "_w"] = float((w * g[k].to_numpy(float)).sum())
        out["toi_w"] = wt
        out["pp_g"] = float(g["pp_g"].tail(10).sum())
        out["dk_ewma"] = _ewma(g["dk_fp"].to_numpy(float), s, self.season, RATE_HL)
        return out

    def goalie(self, pid) -> dict | None:
        g = self.players.get(pid)
        if g is None:
            return None
        g = g[(g["position"] == "G") & (g["toi_s"] > 0)].tail(LOOKBACK)
        if g.empty:
            return None
        sa, sv = float(g["sa"].sum()), float(g["sv"].sum())
        return {"n": len(g), "sv_pct": (sv + SV_K * self.league_sv) / (sa + SV_K), "dk_mean": float(g["dk_fp"].mean()),
                "last_date": str(g["date"].iloc[-1])}

    def missed_team_games(self, pid, team: str) -> int:
        """Team games since the player's last appearance (return-from-absence rule)."""
        p, t = self.players.get(pid), self.team_games.get(team)
        if p is None or t is None or t.empty:
            return 0
        return int((t["date"].astype(str) > str(p["date"].iloc[-1])).sum())

    def start_share(self, team: str, goalie_ids: list) -> dict:
        t = self.team_games.get(team)
        gs = self.goalies[(self.goalies["team"] == team) & self.goalies["starter"].astype(bool)]
        if t is None or t.empty or gs.empty:
            return {pid: 1.0 / max(len(goalie_ids), 1) for pid in goalie_ids}
        recent = list(t.tail(START_WINDOW)["game_id"])
        weight = {gid: START_DECAY ** (len(recent) - 1 - k) for k, gid in enumerate(recent)}
        starts: dict = {}
        for gid, pid in zip(gs["game_id"], gs["player_id"]):
            if gid in weight:
                starts[pid] = starts.get(pid, 0.0) + weight[gid]
        tot = sum(starts.get(pid, 0.0) for pid in goalie_ids)
        if tot <= 0:
            return {pid: 1.0 / max(len(goalie_ids), 1) for pid in goalie_ids}
        share = {pid: starts.get(pid, 0.0) / tot for pid in goalie_ids}
        if START_FLOOR and len(goalie_ids) > 1:
            share = {pid: min(max(v, START_FLOOR), 1 - START_FLOOR) for pid, v in share.items()}
        return share

    def started_yesterday(self, team: str, day: str) -> int | None:
        y = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        g = self.goalies[(self.goalies["team"] == team) & (self.goalies["date"].astype(str) == y)
                         & self.goalies["starter"].astype(bool)]
        return None if g.empty else g["player_id"].iloc[0]


def environment(team: str, opp: str, ctx: dict, F: Features) -> dict:
    """Implied goals for the team and its opponent, and the source."""
    c = ctx.get(team) or {}
    tf, of = F.team(team), F.team(opp)
    raw_t = (tf["gf"] + of["ga"]) / 2.0
    raw_o = (of["gf"] + tf["ga"]) / 2.0
    total, pw = c.get("total"), c.get("p_win")
    if total:
        if pw is not None:
            lt, lo = solve_lambdas(float(total), float(pw))
            src = "vegas"
        else:
            share = raw_t / max(raw_t + raw_o, 1e-6)
            lt, lo = float(total) * share, float(total) * (1 - share)
            src = "vegas_total"
    else:
        lt, lo, src = raw_t, raw_o, "ratings"
    return {"lam": lt, "lam_opp": lo, "source": src, "team_gf": tf["gf"], "opp_sog": of["sog"], "team_sa": tf["sa"],
            "league_sog": F.league_sog}


def project(players: list[dict], hist: pd.DataFrame, ctx: dict, day: str, season: int,
            dist: dict | None = None, lines: dict | None = None) -> list[dict]:
    """players: dk_player_id, name, team, opp, position (C/W/D/G), status, dk_avg,
    player_id (NHL id or None), salary, start_flag (True / False / None from DK
    'Starting'). Returns rows with mean, proj (median), q, p_start, line, pp_unit."""
    F = Features(hist, day, season)
    lines = lines or {}
    cfg = get("NHL")
    tables = {"F": cfg["scoring"]["tables"]["skater"], "G": cfg["scoring"]["tables"]["goalie"]}
    p_start = _start_probs(players, F, day)
    rows = []
    for p in players:
        pos = p["position"].split("/")[0]
        env = environment(p["team"], p.get("opp", ""), ctx, F)
        status = p.get("status") or ""
        ln = lines.get(p.get("player_id")) or {}
        out = {"env_source": env["source"], "implied_total": round(env["lam"], 3), "line": ln.get("line", ""),
               "pp_unit": ln.get("pp_unit", ""), "line_confidence": ln.get("confidence", 0.0), "has_history": False,
               "p_start": None}
        comp: dict = {}
        if status in NOT_PLAYING:
            mean = 0.0
            if pos == "G":
                out["p_start"] = 0.0
        elif pos == "G":
            ps = p_start.get(p["dk_player_id"], 0.0)
            out["p_start"] = round(ps, 4)
            f = F.goalie(p.get("player_id"))
            out["has_history"] = bool(f and f["n"] >= MIN_GAMES)
            if ps <= 0:
                mean = 0.0
            elif out["has_history"]:
                mean, comp = _goalie_mean(f, env, tables["G"])
            else:
                mean = FALLBACK_AVG_MULT * float(p.get("dk_avg") or 0.0)
        else:
            f = F.skater(p.get("player_id"))
            out["has_history"] = bool(f and f["n"] >= MIN_GAMES)
            if out["has_history"]:
                mean, comp = _skater_mean(f, pos, env, F, p)
            else:
                mean = FALLBACK_AVG_MULT * float(p.get("dk_avg") or 0.0)
        out.update(_curve(max(0.0, mean), pos, dist, p.get("salary") or 0))
        if out["p_start"] is not None:
            out["p_play"] = out["p_start"]
        rows.append({**p, **out, "components": {k: round(float(v), 4) for k, v in comp.items()}})
    return rows


def _start_probs(players: list[dict], F: Features, day: str) -> dict:
    """P(start) per goalie: DK Starting flag first, else recent start share, the
    back-to-back rule and injuries; a team's goalies sum to 1."""
    by_team: dict[str, list[dict]] = {}
    for p in players:
        if p["position"].split("/")[0] == "G":
            by_team.setdefault(p["team"], []).append(p)
    out = {}
    for team, gs in by_team.items():
        avail = [g for g in gs if (g.get("status") or "") not in NOT_PLAYING]
        flagged = [g for g in avail if g.get("start_flag") is True]
        if flagged:
            for g in gs:
                out[g["dk_player_id"]] = 1.0 if g is flagged[0] else 0.0
            continue
        share = F.start_share(team, [g.get("player_id") for g in avail])
        probs = {g["dk_player_id"]: share.get(g.get("player_id"), 0.0) for g in avail}
        y = F.started_yesterday(team, day)
        if y is not None and len(avail) > 1:
            for g in avail:
                if g.get("player_id") == y:
                    freed = probs[g["dk_player_id"]] * (1 - B2B_FACTOR)
                    probs[g["dk_player_id"]] -= freed
                    others = [o for o in avail if o is not g]
                    for o in others:
                        probs[o["dk_player_id"]] += freed / len(others)
        tot = sum(probs.values())
        for g in gs:
            out[g["dk_player_id"]] = (probs.get(g["dk_player_id"], 0.0) / tot) if tot > 0 else 0.0
    return out


def _skater_mean(f: dict, pos: str, env: dict, F: Features, p: dict) -> tuple[float, dict]:
    grp = "D" if pos == "D" else "F"
    prior = F.pos_rates.get(grp, {k: 0.0 for k in STAT_KEYS})
    toi = f["toi"]
    if F.missed_team_games(p.get("player_id"), p["team"]) >= RETURN_GAMES:
        toi *= RETURN_MULT
    rate = {k: (f[k + "_w"] + RATE_K_SECONDS * prior[k]) / (f["toi_w"] + RATE_K_SECONDS) for k in STAT_KEYS}
    goal_mult = (env["lam"] / max(env["team_gf"], 0.5)) ** GOAL_ELASTICITY
    sog_mult = (env["lam"] / max(env["team_gf"], 0.5)) ** SOG_ELASTICITY
    blk_mult = (env["opp_sog"] / max(F.league_sog, 1.0)) ** BLK_ELASTICITY
    c = {"toi_min": toi / 60.0}
    c["g"] = rate["g"] * toi * goal_mult
    c["a"] = rate["a"] * toi * goal_mult
    c["sog"] = rate["sog"] * toi * sog_mult
    c["blk"] = rate["blk"] * toi * blk_mult
    c["sh_pts"] = rate["sh_pts"] * toi
    c["so_g"] = rate["so_g"] * toi
    t = get("NHL")["scoring"]["tables"]["skater"]["per_stat"]
    mean = sum(t[k] * c[k] for k in ("g", "a", "sog", "blk", "sh_pts", "so_g"))
    bonus = 3 * pois_tail(3, c["g"]) + 3 * nb_tail(5, c["sog"]) + 3 * pois_tail(3, c["blk"]) + \
        3 * pois_tail(3, c["g"] + c["a"])
    c["bonus"] = bonus
    c["model_mean"] = mean + bonus
    # ensemble: the component model blended with the player's own recent DK points
    blended = (1 - OWN_EWMA_BLEND) * (mean + bonus) + OWN_EWMA_BLEND * f["dk_ewma"] * (toi / max(f["toi"], 1.0))
    return blended, c


def _goalie_mean(f: dict, env: dict, table: dict) -> tuple[float, dict]:
    # opponent shot volume x this team's shots-allowed factor (both vs league average)
    shots = max(env["opp_sog"] * env["team_sa"] / max(env["league_sog"], 1.0), 15.0)
    ga = env["lam_opp"]
    sv = shots * f["sv_pct"]
    w = win_probs(env["lam"], env["lam_opp"])
    p_otl = w["tie"] * 0.5
    p_so = math.exp(-ga) * SO_FACTOR
    p35 = pois_tail(35, sv)
    t = table["per_stat"]
    mean = t["win"] * w["win"] + t["sv"] * sv + t["ga"] * ga + t["otl"] * p_otl + t["shutout"] * p_so + 3 * p35
    return mean, {"shots": shots, "sv": sv, "ga": ga, "p_win": w["win"], "p_otl": p_otl, "p_shutout": p_so,
                  "p_35_saves": p35}


# ── outcome curves ──────────────────────────────────────────────────────────
_ZS = None


def _z_grid():
    global _ZS
    if _ZS is None:
        from statistics import NormalDist
        nd = NormalDist()
        _ZS = np.array([nd.inv_cdf(min(max(u, 1e-4), 1 - 1e-4)) for u in U_SAMPLE])
    return _ZS


def group(pos: str) -> str:
    return "G" if pos == "G" else "D" if pos == "D" else "F"


def default_ratios(pos: str) -> list[float]:
    cv = DEFAULT_CV[group(pos)]
    s2 = math.log(1.0 + cv * cv)
    r = np.exp(-s2 / 2.0 + math.sqrt(s2) * _z_grid())
    r[0] = 0.0
    return [float(x) for x in r]


def ratios_for(pos: str, mean: float, dist: dict | None) -> list[float]:
    g = group(pos)
    cuts = ((dist or {}).get("terciles") or {}).get(g)
    curves = (dist or {}).get("curves") or {}
    if cuts:
        t = 0 if mean < cuts[0] else 1 if mean < cuts[1] else 2
        r = curves.get(f"{g}|{t}")
        if r and len(r) == len(U_SAMPLE):
            return r
    return default_ratios(pos)


def _curve(mean: float, pos: str, dist: dict | None, salary: int) -> dict:
    proj_cfg = get("NHL").get("projection") or {}
    if mean <= 0:
        return {"mean": 0.0, "proj": 0.0, "q": [0.0] * len(U_SAMPLE), "std_dev": 0.0, "ceiling": 0.0, "floor": 0.0,
                "boom": 0.0, "bust": 1.0 if salary else 0.0, "value": 0.0}
    q = np.maximum.accumulate(np.array(ratios_for(pos, mean, dist)) * mean)
    u = np.linspace(0.0005, 0.9995, 2000)
    x = np.interp(u, U_SAMPLE, q)
    k = salary / 1000.0 if salary else 0.0
    med = float(np.interp(0.5, U_SAMPLE, q))
    return {"mean": round(mean, 2), "proj": round(med, 2), "q": [round(float(v), 2) for v in q],
            "std_dev": round(float(x.std()), 2), "ceiling": round(float(np.interp(0.85, U_SAMPLE, q)), 2),
            "floor": round(float(np.interp(0.15, U_SAMPLE, q)), 2),
            "boom": round(float((x >= proj_cfg.get("boom_multiple", 4.0) * k).mean()), 4) if k else 0.0,
            "bust": round(float((x < proj_cfg.get("bust_multiple", 2.0) * k).mean()), 4) if k else 0.0,
            "value": round(med / k, 3) if k else 0.0}
