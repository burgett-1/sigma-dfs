"""MLB projection model (W4.14.3), pre-game information only.

B5 (this part): the history index (`Features`), lineups before and after confirmation
(`lineup_probs`: PStart and the order-slot distribution, the NHL PStart mechanism),
the postponement model (`PPD`: realised precipitation in mm x an open-roof indicator,
W4b.1 #5), the outcome-curve helper and trailing-mean placeholder projections.
B6 adds the per-PA talent rates, the log5 matchup, park and weather, and pitcher usage
that feed the game simulation (mlb/sim.py).

Everything takes `day` (the slate's ET date) and uses history strictly before it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ...distribution import U_SAMPLE
from .. import get

LINEUP_GAMES = 10            # team games looked back for PStart and the order distribution
LINEUP_DECAY = 0.85          # per game back
SAME_HAND_WEIGHT = 2.0       # games against a same-handed starter count double
NEW_HITTER_PSTART = 0.05     # a DK hitter with no start in the window (call-ups, returns)
PLACEHOLDER_K = {"H": 10.0, "SP": 4.0, "RP": 10.0}   # trailing-mean shrink (games) toward the role mean


# ── history index ────────────────────────────────────────────────────────────
class Features:
    """History rows before `day`, indexed for lineups, trailing means and (B6) rates."""

    def __init__(self, hist: pd.DataFrame, day: str, hands: dict | None = None):
        h = hist[hist["date"].astype(str) < str(day)] if hist is not None and len(hist) else \
            pd.DataFrame(columns=getattr(hist, "columns", []))
        self.day = str(day)
        self.h = h
        self.hands = hands or {}
        self.H = h[h["role"] == "H"]
        self.P = h[h["role"] == "P"]
        starters = self.H[self.H["starter"] == 1]
        self.starts = starters.sort_values(["date", "game_pk"])
        sp = self.P[self.P["starter"] == 1]
        # game_pk -> team -> the starting pitcher's id (the opposing SP of the other team)
        self.sp_by_game = {(int(pk), t): int(pid) for pk, t, pid in zip(sp["game_pk"], sp["team"], sp["player_id"])}
        self._team_games: dict[str, list] = {}

    def throws(self, pid) -> str:
        try:
            return (self.hands.get(int(pid)) or {}).get("throws", "")
        except (TypeError, ValueError):
            return ""

    def bats(self, pid) -> str:
        try:
            return (self.hands.get(int(pid)) or {}).get("bats", "")
        except (TypeError, ValueError):
            return ""

    def team_lineups(self, team: str) -> list[dict]:
        """The team's last LINEUP_GAMES starting lineups, newest first:
        {game_pk, date, opp_sp_throws, order: {player_id: slot}}."""
        if team in self._team_games:
            return self._team_games[team]
        t = self.starts[self.starts["team"] == team]
        out = []
        for pk, g in reversed(list(t.groupby("game_pk", sort=False))):
            if len(out) >= LINEUP_GAMES:
                break
            opp = str(g["opp"].iloc[0])
            opp_sp = self.sp_by_game.get((int(pk), opp))
            out.append({"game_pk": int(pk), "date": str(g["date"].iloc[0]),
                        "opp_sp_throws": self.throws(opp_sp) if opp_sp else "",
                        "order": {int(p): int(o) for p, o in zip(g["player_id"], g["order"])}})
        out.sort(key=lambda x: (x["date"], x["game_pk"]), reverse=True)
        self._team_games[team] = out
        return out


# ── lineups (W4.14.3 "Lineups before confirmation") ──────────────────────────
def lineup_probs(F: Features, team: str, opp_sp_throws: str = "", confirmed: list[int] | None = None) -> dict:
    """{"confirmed", "projected": [9 ids in order], "players": {pid: {"p_start", "order": {slot: p}}}}.
    Confirmed: PStart 1 / order fixed for the listed nine; anyone else 0.
    Before confirmation: recency-weighted start share over the last 10 team games
    (same-handed opposing starters count double), the order-slot distribution of those
    starts, and the projected lineup = the most recent lineup against a same-handed
    starter (the most recent lineup when there is none)."""
    if confirmed:
        ids = [int(x) for x in confirmed][:9]
        return {"confirmed": True, "projected": ids,
                "players": {pid: {"p_start": 1.0, "order": {i + 1: 1.0}} for i, pid in enumerate(ids)}}
    games = F.team_lineups(team)
    players: dict[int, dict] = {}
    tot = 0.0
    for age, g in enumerate(games):
        w = LINEUP_DECAY ** age * (SAME_HAND_WEIGHT if opp_sp_throws and g["opp_sp_throws"] == opp_sp_throws else 1.0)
        tot += w
        for pid, slot in g["order"].items():
            q = players.setdefault(pid, {"w": 0.0, "slots": {}})
            q["w"] += w
            q["slots"][slot] = q["slots"].get(slot, 0.0) + w
    same = [g for g in games if opp_sp_throws and g["opp_sp_throws"] == opp_sp_throws]
    proj_game = (same or games or [None])[0]
    projected = [pid for pid, _ in sorted(proj_game["order"].items(), key=lambda kv: kv[1])] if proj_game else []
    out = {}
    for pid, q in players.items():
        sw = sum(q["slots"].values())
        out[pid] = {"p_start": round(min(1.0, q["w"] / tot), 4) if tot else 0.0,
                    "order": {s: round(v / sw, 4) for s, v in sorted(q["slots"].items())}}
    return {"confirmed": False, "projected": projected, "players": out}


def likely_slot(order: dict) -> int:
    return int(max(order.items(), key=lambda kv: kv[1])[0]) if order else 0


# ── postponement (W4.14.3, AC9) ──────────────────────────────────────────────
class PPD:
    """p_ppd = logistic(a + b * log1p(precip_mm)) at open-air parks; ~0 under a dome or a
    retractable roof (the roof closes for rain), and also when the realised boxscore text
    says "Roof Closed". Calibrated on the 2025-26 schedule occurrences (postponed = D/C)
    with the realised Open-Meteo precipitation; production uses the forecast's expected
    precipitation (mm) for the same window, so training and production share the feature.
    Labelled "calibrated on observed rain" (the forecast-vs-observed noise is a known limit)."""
    CLOSED_P = 0.0005
    label = "calibrated on observed rain"

    def __init__(self, a: float = -6.0, b: float = 1.2, n: int = 0, base_rate: float = 0.0):
        self.a, self.b, self.n, self.base_rate = a, b, n, base_rate

    @classmethod
    def fit(cls, schedule: pd.DataFrame, before: str | None = None) -> "PPD":
        s = schedule
        if before is not None and len(s):
            s = s[s["date"].astype(str) < str(before)]
        s = s[(s.get("roof", pd.Series(dtype=str)).astype(str) == "open") & s["precip_mm"].notna()] if len(s) else s
        if len(s) < 200 or int(s["postponed"].sum()) < 3:
            return cls(n=int(len(s)))
        x = np.log1p(s["precip_mm"].astype(float).clip(lower=0).to_numpy())
        y = s["postponed"].astype(float).to_numpy()
        a, b = math.log(max(y.mean(), 1e-4) / max(1 - y.mean(), 1e-4)), 0.0
        for _ in range(50):                       # Newton (2 parameters), ridge 1e-3
            z = np.clip(a + b * x, -30, 30)
            p = 1 / (1 + np.exp(-z))
            w = p * (1 - p)
            g = np.array([np.sum(y - p), np.sum((y - p) * x) - 1e-3 * b])
            Hm = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum() + 1e-3]])
            step = np.clip(np.linalg.solve(Hm, g), -2.0, 2.0)
            a, b = float(np.clip(a + step[0], -12.0, 4.0)), float(np.clip(b + step[1], 0.0, 6.0))
            if np.abs(step).max() < 1e-8:
                break
        return cls(float(a), float(b), int(len(s)), float(y.mean()))

    def predict(self, precip_mm, roof: str, roof_text: str = "") -> float:
        if roof in ("dome", "retractable") or str(roof_text).lower() in ("closed", "dome"):
            return self.CLOSED_P
        if roof != "open":
            return self.CLOSED_P               # neutral / unknown site: no weather model
        if precip_mm is None or (isinstance(precip_mm, float) and math.isnan(precip_mm)):
            return _sigmoid(self.a)
        return _sigmoid(self.a + self.b * math.log1p(max(0.0, float(precip_mm))))

    def to_json(self) -> dict:
        return {"a": round(self.a, 5), "b": round(self.b, 5), "n": self.n, "base_rate": round(self.base_rate, 5),
                "label": self.label}


def _sigmoid(z: float) -> float:
    z = max(-40.0, min(40.0, float(z)))
    return float(1.0 / (1.0 + math.exp(-z)))


# ── outcome curves ───────────────────────────────────────────────────────────
def curve_from_samples(x: np.ndarray, p_start: float = 1.0, salary: int = 0) -> dict:
    """Zero-inflated quantile curve at U_SAMPLE from conditional-on-start samples x
    (a share 1 - p_start of the outcomes is 0: did not start)."""
    proj_cfg = get("MLB").get("projection") or {}
    x = np.sort(np.asarray(x, dtype=np.float64))
    ps = float(min(1.0, max(0.0, p_start)))
    if ps <= 0 or x.size == 0:
        return {"mean": 0.0, "proj": 0.0, "q": [0.0] * len(U_SAMPLE), "std_dev": 0.0, "ceiling": 0.0, "floor": 0.0,
                "boom": 0.0, "bust": 1.0 if salary else 0.0}
    u = np.asarray(U_SAMPLE, dtype=np.float64)
    zero_mass = 1.0 - ps
    # the mixture's quantiles: x (weight ps / n each) and a point mass 1 - ps at 0
    vals = np.concatenate([x, [0.0]]) if zero_mass > 0 else x
    w = np.concatenate([np.full(x.size, ps / x.size), [zero_mass]]) if zero_mass > 0 else np.full(x.size, 1.0 / x.size)
    o = np.argsort(vals, kind="stable")
    vals, cw = vals[o], np.cumsum(w[o])
    q = vals[np.minimum(np.searchsorted(cw, u * cw[-1], side="left"), vals.size - 1)]
    q[0] = vals[0]
    q = np.maximum.accumulate(q)
    mean = ps * float(x.mean())
    var = ps * float((x ** 2).mean()) - mean ** 2
    k = salary / 1000.0 if salary else 0.0
    boom_t, bust_t = proj_cfg.get("boom_multiple", 4.0) * k, proj_cfg.get("bust_multiple", 2.0) * k
    med = float(np.interp(0.5, u, q))
    return {"mean": round(mean, 2), "proj": round(mean, 2), "median": round(med, 2), "q": [round(float(v), 2) for v in q],
            "std_dev": round(math.sqrt(max(var, 0.0)), 2), "ceiling": round(float(np.interp(0.85, u, q)), 2),
            "floor": round(float(np.interp(0.15, u, q)), 2),
            "boom": round(ps * float((x >= boom_t).mean()), 4) if k else 0.0,
            "bust": round(zero_mass + ps * float((x < bust_t).mean()), 4) if k else 0.0}


# ── B5 placeholder projections (trailing means) ─────────────────────────────
def _trailing(series: pd.Series, k: float, prior: float, n_max: int = 30) -> float:
    v = series.tail(n_max).astype(float)
    return float((v.sum() + k * prior) / (len(v) + k))


def placeholder_cond(F: Features, pid, role: str) -> tuple[float, np.ndarray]:
    """(conditional mean, samples) from a player's trailing DK points (shrunk to the role mean)."""
    if role == "H":
        pool, k = F.H[F.H["starter"] == 1], PLACEHOLDER_K["H"]
    elif role == "SP":
        pool, k = F.P[F.P["starter"] == 1], PLACEHOLDER_K["SP"]
    else:
        pool, k = F.P[F.P["starter"] == 0], PLACEHOLDER_K["RP"]
    prior = float(pool["dk_fp"].mean()) if len(pool) else 5.0
    mine = pool[pool["player_id"] == pid]["dk_fp"] if pid is not None and len(pool) else pd.Series(dtype=float)
    m = _trailing(mine, k, prior)
    base = pool["dk_fp"].tail(20000).to_numpy(dtype=float) if len(pool) else np.array([prior])
    scale = m / prior if prior else 1.0
    return m, base * scale


def load_hands(cache_dir: Path) -> dict[int, dict]:
    """Bats / throws from the cached StatsAPI people batches (data.handedness)."""
    from . import data as D
    out: dict[int, dict] = {}
    d = Path(cache_dir) / "people"
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            out.update(D.handedness(json.loads(f.read_text())))
        except (ValueError, KeyError):
            continue
    return out


# ── B6: talent rates, matchup, park, weather, usage (W4.14.3) ────────────────
OUT7 = ("1b", "2b", "3b", "hr", "bb", "k", "out")       # per-PA outcomes; bb = BB + HBP (same DK points)
HALF_LIFE_DAYS = 365.0
LOOKBACK_DAYS = 730
K_HITTER, K_PITCHER, K_PEN = 200.0, 150.0, 400.0           # empirical-Bayes shrink (PA / BF)
K_SB = 40.0
SP_BF_K = 3.0                                              # starts
PARK_K = 8000.0                                            # PA: park factors regressed (prior seasons only)
SAVANT_K = 1.0                                             # the prior's xwOBA ratio is used at full weight
HOOK_RUNS = 6                                              # an SP is pulled after allowing this many runs
LEAGUE_DEFAULT = {"1b": 0.142, "2b": 0.042, "3b": 0.0035, "hr": 0.031, "bb": 0.0975, "k": 0.222}
TEMP_HR, TEMP_XBH, WIND_HR = 0.010, 0.003, 0.015            # per F above 70, per mph blowing out
RETRACTABLE_WEATHER = 0.5                                  # roof state unknown before the game
K_SUB = 30.0                                               # starts: a player's early-exit rate shrunk to his slot's
SUB_Q_DEFAULT = 0.15                                       # B9d fallbacks (no history): share of starts with a substitute
EXIT_M_DEFAULT = np.array([0.45, 0.45, 0.08, 0.02, 0.0, 0.0, 0.0])      # the substitutes' PAs in the slot when he leaves


def _vec(d: dict) -> np.ndarray:
    v = np.array([float(d.get(k, 0.0)) for k in OUT7[:-1]])
    return np.append(v, max(0.0, 1.0 - v.sum()))


def log5(b: np.ndarray, p: np.ndarray, lg: np.ndarray) -> np.ndarray:
    """Odds-ratio combination per outcome (batter x pitcher / league), renormalised."""
    b, p, lg = (np.clip(x, 1e-5, 1 - 1e-5) for x in (b, p, lg))
    o = (b / (1 - b)) * (p / (1 - p)) / (lg / (1 - lg))
    x = o / (1 + o)
    return x / x.sum()


def _norm_out(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, None).astype(float)
    s = v[:-1].sum()
    if s > 0.92:
        v[:-1] *= 0.92 / s
    v[-1] = 1.0 - v[:-1].sum()
    return v


class Rates:
    """Per-PA outcome rates before `F.day` (decayed over 2 seasons, half-life 1 season)."""

    def __init__(self, F: Features, savant: dict | None = None, season: int | None = None):
        self.F = F
        day = pd.Timestamp(F.day)
        self.season = int(season or day.year)
        H, P = F.H, F.P
        if len(H):
            age = (day - pd.to_datetime(H["date"])).dt.days.to_numpy()
            keep = age <= LOOKBACK_DAYS
            H = H[keep]
            wH = 0.5 ** (age[keep] / HALF_LIFE_DAYS)
        else:
            wH = np.array([])
        if len(P):
            agep = (day - pd.to_datetime(P["date"])).dt.days.to_numpy()
            keep = agep <= LOOKBACK_DAYS
            P = P[keep]
            wP = 0.5 ** (agep[keep] / HALF_LIFE_DAYS)
            self._agep = agep[keep]
        else:
            wP = np.array([])
            self._agep = np.array([])
        # hitters
        cols = {"1b": "1b", "2b": "2b", "3b": "3b", "hr": "hr", "k": "so"}
        hf = pd.DataFrame({"player_id": H["player_id"].to_numpy() if len(H) else [],
                           "pa": (H["pa"].fillna(0).to_numpy() * wH) if len(H) else []})
        for o, c in cols.items():
            hf[o] = H[c].fillna(0).to_numpy() * wH if len(H) else []
        hf["bb"] = (H["bb"].fillna(0).to_numpy() + H["hbp"].fillna(0).to_numpy()) * wH if len(H) else []
        for c in ("sb", "cs"):
            hf[c] = H[c].fillna(0).to_numpy() * wH if len(H) else []
        hf["opp"] = hf["1b"] + hf["bb"] if len(hf) else []
        self.hit = hf.groupby("player_id").sum() if len(hf) else pd.DataFrame()
        tot = self.hit.sum() if len(self.hit) else None
        if tot is not None and tot["pa"] > 1000:
            self.league = {o: float(tot[o] / tot["pa"]) for o in OUT7[:-1]}
            self.sb_att = float((tot["sb"] + tot["cs"]) / max(tot["opp"], 1.0))
            self.sb_succ = float(tot["sb"] / max(tot["sb"] + tot["cs"], 1.0))
        else:
            self.league = dict(LEAGUE_DEFAULT)
            self.sb_att, self.sb_succ = 0.075, 0.77
        self.lg = _vec(self.league)
        # non-HR hit split (pitchers' lines have no 2B / 3B allowed)
        nh = self.league["1b"] + self.league["2b"] + self.league["3b"]
        self.hit_split = np.array([self.league["1b"], self.league["2b"], self.league["3b"]]) / nh
        # pitchers (every appearance) and bullpens (relief appearances, last 60 days)
        if len(P):
            pf = pd.DataFrame({"player_id": P["player_id"].to_numpy(), "team": P["team"].to_numpy(),
                               "starter": P["starter"].to_numpy(), "w": wP})
            for c in ("bf", "h_allowed", "hr_allowed", "bb_allowed", "hbp_allowed", "k"):
                pf[c] = P[c].fillna(0).to_numpy() * wP
            self.pit = pf.groupby("player_id")[["bf", "h_allowed", "hr_allowed", "bb_allowed", "hbp_allowed", "k"]].sum()
            rel = pf[(pf["starter"] == 0) & (self._agep <= 60)]
            self.pen = rel.groupby("team")[["bf", "h_allowed", "hr_allowed", "bb_allowed", "hbp_allowed", "k"]].sum()
            pr = rel[["bf", "h_allowed", "hr_allowed", "bb_allowed", "hbp_allowed", "k"]].sum()
            self.pen_lg = self._pvec(pr) if pr["bf"] > 500 else self.lg
            spr = pf[pf["starter"] == 1][["bf", "h_allowed", "hr_allowed", "bb_allowed", "hbp_allowed", "k"]].sum()
            self.sp_lg = self._pvec(spr) if spr["bf"] > 500 else self.lg
            sp = P[P["starter"] == 1].sort_values(["date", "game_pk"])
            self.sp_bf_lg = float(sp["bf"].mean()) if len(sp) > 50 else 22.0
            self.sp_recent = sp.groupby("player_id")["bf"].apply(lambda s: list(s.tail(5)))
        else:
            self.pit = self.pen = pd.DataFrame()
            self.pen_lg, self.sp_bf_lg, self.sp_recent = self.lg, 22.0, pd.Series(dtype=object)
            self.sp_lg = self.lg
        self.savant = savant or {}
        self.savant_slot = self._savant_slot(H)
        self.platoon = self._platoon(H, wH)
        self.parks = self._parks()
        self._slot_tables(H, wH)
        self.wx_norm = np.ones(7)

    def _savant_slot(self, H) -> dict:
        """F1 (Wave 4c, R4C.2): the PA-weighted mean Savant hitter ratio of the PRIOR season's
        starters in each batting slot. The slot prior already holds the talent of that slot, so
        the Savant prior is taken relative to it (no double count)."""
        out = {}
        if not self.savant or not len(H) or "order" not in H:
            return out
        h = H[(H["season"].astype(int) == self.season - 1) & (H["starter"] == 1) & H["order"].between(1, 9)]
        if not len(h):
            return out
        r = np.array([self.savant.get(("H", int(p))) or np.nan for p in h["player_id"]], float)
        ok = ~np.isnan(r)
        r = np.clip(r, 0.7, 1.4)
        pa = h["pa"].fillna(0).to_numpy(float)
        order = h["order"].astype(int).to_numpy()
        for s in range(1, 10):
            m = ok & (order == s)
            if pa[m].sum() > 0:
                out[s] = float((r[m] * pa[m]).sum() / pa[m].sum())
        return out

    def _slot_tables(self, H, wH) -> None:
        """B9d (structural, fitted on the history before the day only):
        - `slot_prior[s]`: per-outcome rates of starters batting in slot s / the league. The
          shrink prior of a hitter batting in slot s (managers order by talent; a low-PA
          hitter in slot 9 is not a league-average hitter).
        - the starter's exit: `sub_q[s]` = the (decayed) share of starts in slot s where a
          substitute later batted or played in that slot, `exit_m[s]` = the distribution of the
          number of the slot's PAs the substitutes took (0..6) in those games, and per player
          (subbed, starts) for a shrunk player rate. The game sim gives the substitute the slot's
          last j PAs and credits the DK player (the starter) with the earlier ones."""
        self.slot_prior = {s: np.ones(7) for s in range(1, 10)}
        self.sub_q = np.full(9, SUB_Q_DEFAULT)
        self.exit_m = np.tile(EXIT_M_DEFAULT, (9, 1))
        self.sub_player: dict[int, tuple[float, float]] = {}
        self.sub_centre = np.ones(9)      # F1 M2: the starters' mean shrunk q equals the slot table
        self._sept = pd.Timestamp(self.F.day).month == 9
        if not len(H) or "order" not in H or "sub" not in H:
            return
        order = H["order"].fillna(0).astype(int).to_numpy()
        sub = H["sub"].fillna(0).astype(int).to_numpy()
        st = (H["starter"].to_numpy() == 1) & (order >= 1) & (order <= 9)
        pa = H["pa"].fillna(0).to_numpy()
        lgv = self.lg
        for s in range(1, 10):
            m = st & (order == s)
            n = float((pa * wH)[m].sum())
            if n < 2000:
                continue
            v = {o: float((H[c].fillna(0).to_numpy() * wH)[m].sum()) / n for o, c in
                 (("1b", "1b"), ("2b", "2b"), ("3b", "3b"), ("hr", "hr"), ("k", "so"))}
            v["bb"] = float(((H["bb"].fillna(0) + H["hbp"].fillna(0)).to_numpy() * wH)[m].sum()) / n
            self.slot_prior[s] = np.append(_vec(v)[:-1] / lgv[:-1], 1.0)
        keys = pd.MultiIndex.from_arrays([H["game_pk"].to_numpy(), H["team"].to_numpy(), order])
        subbed_keys = set(keys[(sub > 0) & (order >= 1)])
        if not st.any():
            return
        subbed = np.array([k in subbed_keys for k in keys[st]])
        w = wH[st]
        o = order[st]
        slot_pa = pd.Series(pa).groupby(keys).transform("sum").to_numpy()
        mpa = np.clip((slot_pa[st] - pa[st]).astype(int), 0, 6)       # the substitutes' PAs
        for s in range(1, 10):
            m = o == s
            tw = float(w[m].sum())
            if tw < 200:
                continue
            self.sub_q[s - 1] = float(w[m & subbed].sum()) / tw
            hist = np.bincount(mpa[m & subbed], weights=w[m & subbed], minlength=7)[:7]
            if hist.sum() > 50:
                self.exit_m[s - 1] = hist / hist.sum()
        pid = H["player_id"].to_numpy()[st]
        g = pd.DataFrame({"pid": pid, "w": w, "ws": w * subbed}).groupby("pid")[["ws", "w"]].sum()
        self.sub_player = {int(k): (float(a), float(b)) for k, a, b in zip(g.index, g["ws"], g["w"])}
        # F1 M2 (Wave 4c): the per-player shrink lowers the starters' mean exit rate below the slot
        # table (regulars are subbed less and carry most starts); re-centre it per slot
        a_p, b_p = g["ws"].reindex(pid).to_numpy(), g["w"].reindex(pid).to_numpy()
        for s in range(1, 10):
            m = o == s
            if float(w[m].sum()) < 200:
                continue
            qs = float(self.sub_q[s - 1])
            shr = (a_p[m] + K_SUB * qs) / (b_p[m] + K_SUB)
            mean = float((shr * w[m]).sum() / w[m].sum())
            if mean > 0:
                self.sub_centre[s - 1] = qs / mean

    def exit_p(self, pid, slot: int) -> np.ndarray:
        """8 probabilities: a substitute takes the slot's last j = 0..6 PAs (j = 0: a late defensive
        change), and 'stays'."""
        from . import sim as G
        s = int(slot) if slot else 9
        q = float(self.sub_q[s - 1])
        if pid is not None and int(pid) in self.sub_player:
            a, b = self.sub_player[int(pid)]
            q = (a + K_SUB * q) / (b + K_SUB)
            if G.SUB_CENTRE:
                q *= float(self.sub_centre[s - 1])
        if self._sept:                                    # F1 M3: more substitutes in September
            q *= G.SEPT_SUB_MULT
        q = min(q, 1.0)
        return np.append(q * self.exit_m[s - 1], 1.0 - q)

    def set_weather_norm(self, games: pd.DataFrame | None) -> None:
        """B9d: the hitters' rates already contain the average weather of their games, so the
        weather multiplier is taken relative to its mean over the prior games (the same
        window as the rates; domes and closed roofs count as 1). Without games: no change."""
        if games is None or not len(games):
            return
        g = games[(games["date"].astype(str) < self.F.day)]
        age = (pd.Timestamp(self.F.day) - pd.to_datetime(g["date"])).dt.days.to_numpy()
        g = g[age <= LOOKBACK_DAYS]
        w = 0.5 ** (age[age <= LOOKBACK_DAYS] / HALF_LIFE_DAYS)
        if len(g) < 200:
            return
        mult = _game_wx_mults(g)
        self.wx_norm = (mult * w[:, None]).sum(0) / w.sum()

    def _pvec(self, r) -> np.ndarray:
        bf = max(float(r["bf"]), 1.0)
        hr = float(r["hr_allowed"]) / bf
        hits = max(float(r["h_allowed"]) / bf - hr, 0.0)
        s = hits * self.hit_split
        return _norm_out(np.array([s[0], s[1], s[2], hr, (float(r["bb_allowed"]) + float(r["hbp_allowed"])) / bf,
                                   float(r["k"]) / bf, 0.0]))

    def _platoon(self, H, wH) -> dict:
        """League multipliers by (bat side vs the opposing starter's hand): 'same' / 'opp'.
        Every PA of a game is assigned to the starter's hand (approximation, flagged)."""
        F = self.F
        if not len(H) or not F.hands:
            return {"same": np.ones(7), "opp": np.ones(7)}
        sp_hand = np.array([F.throws(F.sp_by_game.get((int(pk), o))) for pk, o in zip(H["game_pk"], H["opp"])])
        bats = np.array([F.bats(p) for p in H["player_id"]])
        rel = np.where((bats == "S") | (sp_hand == "") | (bats == ""), "", np.where(bats == sp_hand, "same", "opp"))
        out = {}
        for k in ("same", "opp"):
            m = rel == k
            pa = float((H["pa"].fillna(0).to_numpy() * wH)[m].sum())
            if pa < 5000:
                return {"same": np.ones(7), "opp": np.ones(7)}
            v = {o: float((H[c].fillna(0).to_numpy() * wH)[m].sum()) / pa for o, c in
                 (("1b", "1b"), ("2b", "2b"), ("3b", "3b"), ("hr", "hr"), ("k", "so"))}
            v["bb"] = float(((H["bb"].fillna(0) + H["hbp"].fillna(0)).to_numpy() * wH)[m].sum()) / pa
            out[k] = _vec(v) / self.lg
        # B9d: each hitter's own rates already contain his platoon mix (a switch hitter always
        # has the advantage; a LHB mostly faces RHP). Per hitter, the PA-weighted mean of the
        # multiplier he faced is divided out of his observed rates, so matchup() applies it once.
        mult = np.ones((len(H), 7))
        mult[rel == "same"] = out["same"]
        mult[rel == "opp"] = out["opp"]
        mult[bats == "S"] = out["opp"]
        w = H["pa"].fillna(0).to_numpy() * wH
        mf = pd.DataFrame(mult * w[:, None], columns=list(OUT7))
        mf["w"] = w
        mf["pid"] = H["player_id"].to_numpy()
        g = mf.groupby("pid").sum()
        ok = g["w"] > 0
        self.platoon_mix = {int(pid): (row[list(OUT7)].to_numpy(float) / row["w"])
                            for pid, row in g[ok].iterrows()}
        return out

    def _parks(self) -> dict:
        """Outcome park factors from PRIOR seasons only (AC9), regressed to 1."""
        h = self.F.H
        if not len(h):
            return {}
        h = h[h["season"].astype(int) < self.season]
        if not len(h):
            return {}
        g = h.groupby("park")[["pa", "1b", "2b", "3b", "hr", "bb", "hbp", "so"]].sum()
        tot = g.sum()
        out = {}
        for park, r in g.iterrows():
            n = float(r["pa"])
            f = {}
            for o, c in (("1b", "1b"), ("2b", "2b"), ("3b", "3b"), ("hr", "hr"), ("k", "so")):
                ratio = (r[c] / n) / max(tot[c] / tot["pa"], 1e-6) if n else 1.0
                f[o] = (n * ratio + PARK_K) / (n + PARK_K)
            ratio = ((r["bb"] + r["hbp"]) / n) / max((tot["bb"] + tot["hbp"]) / tot["pa"], 1e-6) if n else 1.0
            f["bb"] = (n * ratio + PARK_K) / (n + PARK_K)
            out[park] = np.array([f[o] for o in OUT7[:-1]] + [1.0])
        return out

    def hitter(self, pid, slot: int | None = None) -> np.ndarray:
        prior = _norm_out(self.lg * self.slot_prior[int(slot)]) if slot in self.slot_prior else self.lg.copy()
        sv = self.savant.get(("H", int(pid))) if pid is not None else None
        if sv:
            # F1 (Wave 4c): relative to the slot's prior-season starters (1.0 with no slot), HR linear in r
            r = float(np.clip(sv, 0.7, 1.4)) / (self.savant_slot.get(int(slot), 1.0) if slot else 1.0)
            prior[[0, 1, 2]] *= r
            prior[3] *= r
            prior[4] *= r
            prior = _norm_out(prior)
        if pid is None or not len(self.hit) or int(pid) not in self.hit.index:
            return prior
        r = self.hit.loc[int(pid)]
        n = float(r["pa"])
        mix = self.mix(pid)
        v = np.array([(float(r[o]) / mix[i] + K_HITTER * prior[i]) / (n + K_HITTER) for i, o in enumerate(OUT7[:-1])]
                     + [0.0])
        return _norm_out(v)

    def pitcher(self, pid) -> np.ndarray:
        prior = self.sp_lg.copy()                 # the league starter (relievers are better per batter)
        sv = self.savant.get(("P", int(pid))) if pid is not None else None
        if sv:
            r = float(np.clip(sv, 0.7, 1.4))
            prior[[0, 1, 2, 4]] *= r
            prior[3] *= r * r
            prior[5] /= r
            prior = _norm_out(prior)
        if pid is None or not len(self.pit) or int(pid) not in self.pit.index:
            return prior
        r = self.pit.loc[int(pid)]
        n = float(r["bf"])
        mine = self._pvec(r)
        return _norm_out((mine * n + prior * K_PITCHER) / (n + K_PITCHER))

    def bullpen(self, team) -> np.ndarray:
        if not len(self.pen) or team not in self.pen.index:
            return self.pen_lg
        r = self.pen.loc[team]
        n = float(r["bf"])
        return _norm_out((self._pvec(r) * n + self.pen_lg * K_PEN) / (n + K_PEN))

    def sb(self, pid) -> tuple[float, float]:
        """(attempt rate per time on first, success rate), shrunk to the league."""
        if pid is None or not len(self.hit) or int(pid) not in self.hit.index:
            return self.sb_att, self.sb_succ
        r = self.hit.loc[int(pid)]
        att = (float(r["sb"] + r["cs"]) + K_SB * self.sb_att) / (float(r["opp"]) + K_SB)
        succ = (float(r["sb"]) + 10 * self.sb_succ) / (float(r["sb"] + r["cs"]) + 10)
        return float(att), float(succ)

    def sp_bf(self, pid) -> float:
        rec = list(self.sp_recent.get(int(pid), [])) if pid is not None and len(self.sp_recent) else []
        return float((sum(rec) + SP_BF_K * self.sp_bf_lg) / (len(rec) + SP_BF_K))

    def mix(self, pid) -> np.ndarray:
        m = getattr(self, "platoon_mix", {}).get(int(pid)) if pid is not None else None
        return m if m is not None else np.ones(7)

    def platoon_mult(self, bats: str, throws: str) -> np.ndarray:
        if not bats or not throws or bats == "S":
            return self.platoon.get("opp", np.ones(7)) if bats == "S" else np.ones(7)
        return self.platoon["same" if bats == throws else "opp"]


def weather_mult(wx: dict | None, roof: str, bearing, roof_text: str = "") -> np.ndarray:
    """Outcome multipliers from temperature and wind blowing out (open air; half under a
    retractable roof whose state is unknown; none in a dome or with the roof closed)."""
    m = np.ones(7)
    if roof not in ("open", "retractable") or not wx or str(roof_text).lower() in ("closed", "dome"):
        return m
    if roof == "retractable" and str(roof_text).lower() == "open":
        roof = "open"                          # known open (backtest: the realised boxscore text)
    scale = 1.0 if roof == "open" else RETRACTABLE_WEATHER
    t = wx.get("temp_f")
    if t is not None and not (isinstance(t, float) and math.isnan(t)):
        m[3] *= 1 + scale * float(np.clip(TEMP_HR * (float(t) - 70.0), -0.2, 0.25))
        m[1] *= 1 + scale * float(np.clip(TEMP_XBH * (float(t) - 70.0), -0.08, 0.1))
        m[2] *= 1 + scale * float(np.clip(TEMP_XBH * (float(t) - 70.0), -0.08, 0.1))
    out = wind_out(wx.get("wind_mph"), wx.get("wind_dir"), bearing)
    if out is not None:
        m[3] *= 1 + scale * float(np.clip(WIND_HR * out, -0.25, 0.35))
        m[1] *= 1 + scale * float(np.clip(0.004 * out, -0.06, 0.08))
        m[2] *= 1 + scale * float(np.clip(0.004 * out, -0.06, 0.08))
    return m


def wind_out(speed, from_dir, bearing) -> float | None:
    """mph blowing toward centre field (Open-Meteo gives the direction the wind comes FROM)."""
    try:
        s, d, b = float(speed), float(from_dir), float(bearing)
    except (TypeError, ValueError):
        return None
    if any(math.isnan(x) for x in (s, d, b)):
        return None
    return s * math.cos(math.radians(((d + 180.0) % 360.0) - b))


def home_mult(home: bool | None) -> np.ndarray:
    """F1 M1 (Wave 4c): per-outcome home-field multipliers (7; other out takes the residual).
    home True: the home batters, False: the visitors (1 / m), None: a neutral or unknown park."""
    from . import sim as G
    if home is None:
        return np.ones(7)
    m = G.HOME_MULT if home else 1.0 / G.HOME_MULT
    return np.append(m, 1.0)


def matchup(R: Rates, batter, bats: str, pitcher_vec: np.ndarray, throws: str, park_f: np.ndarray | None,
            wx_m: np.ndarray, slot: int | None = None, home: bool | None = None) -> np.ndarray:
    # vs a known hand: the league platoon multiplier; otherwise (the bullpen, unknown hand) the
    # hitter's own average mix, so his observed rates are reproduced (B9d)
    pm = R.platoon_mult(bats, throws) if throws else R.mix(batter)
    v = log5(R.hitter(batter, slot) * pm, pitcher_vec, R.lg)
    if park_f is not None:
        v = v * park_f
    return _norm_out(v * wx_m / getattr(R, "wx_norm", 1.0) * home_mult(home))


_WX_ROWS: dict = {}


def _game_wx_mults(g: pd.DataFrame) -> np.ndarray:
    """Per game row: weather_mult (cached by game_pk; the inputs of a past game never change)."""
    from . import data as D
    out = np.ones((len(g), 7))
    for i, r in enumerate(g[["game_pk", "park", "temp_f", "wind_mph", "wind_dir", "roof_text"]].itertuples(index=False)):
        key = int(r.game_pk)
        v = _WX_ROWS.get(key)
        if v is None:
            park = r.park if isinstance(r.park, str) else None
            info = D.park_info(park) or {}
            wx = {"temp_f": _num(r.temp_f), "wind_mph": _num(r.wind_mph), "wind_dir": _num(r.wind_dir)}
            rt = r.roof_text if isinstance(r.roof_text, str) else ""
            v = weather_mult(wx, info.get("roof", ""), info.get("cf_bearing"), rt)
            _WX_ROWS[key] = v
        out[i] = v
    return out


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def savant_priors(cache_dir: Path, season: int) -> dict:
    """{("H"|"P", id): xwOBA / league xwOBA} from the PRIOR season's Savant expected stats
    (a full-season leaderboard of the current season would look ahead). Missing -> {}."""
    from . import data as D
    out = {}
    for who, role in (("batter", "H"), ("pitcher", "P")):
        f = Path(cache_dir) / "savant" / f"expected_statistics_{who}_{season - 1}.json"
        if not f.exists():
            continue
        try:
            df = D.savant_frame(json.loads(f.read_text()))
        except ValueError:
            continue
        if df.empty or "est_woba" not in df or "pa" not in df:
            continue
        df = df[pd.to_numeric(df["pa"], errors="coerce") > 0]
        x = pd.to_numeric(df["est_woba"], errors="coerce")
        pa = pd.to_numeric(df["pa"], errors="coerce")
        lg = float((x * pa).sum() / pa.sum())
        for pid, xv, n in zip(df["player_id"], x, pa):
            if pd.notna(xv) and lg > 0:
                ratio = float(xv) / lg
                out[(role, int(pid))] = 1.0 + (ratio - 1.0) * float(n) / (float(n) + 200.0)
    return out


# ── B6: one game -> every player's distribution (via mlb/sim.py) ─────────────
PTS_PER_PA = np.array([3.0, 5.0, 8.0, 10.0, 2.0, 0.0, 0.0])


def _pid(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def project_game(R: Rates, c: dict, players: list[dict], F: Features, S: int, seed: int) -> tuple[dict, dict]:
    """players: the DK players of one game (team, position, player_id, status, salary, ...).
    Returns ({dk_player_id: row fields}, game summary {runs_proj, p_ppd, ...}) and keeps the
    joint conditional samples in summary["samples"] ({dk_player_id: (S,) float32}) and the
    start probabilities, for the scenario bank."""
    from . import sim as G
    rng = np.random.default_rng(seed)
    away, home = c.get("away"), c.get("home")
    prob = c.get("probable") or {}
    park_f = R.parks.get(c.get("park")) if c.get("park") else None
    wx_m = weather_mult(c.get("weather"), c.get("roof", ""), c.get("bearing"), c.get("roof_text", ""))
    by_team = {t: [p for p in players if p["team"] == t] for t in (away, home)}
    sps, sp_guess = {}, {}
    for t in (away, home):
        pp = prob.get(t) or {}
        if pp.get("id"):
            sps[t] = int(pp["id"])
        else:                                   # no probable posted: the top-salary DK pitcher, 50%
            cands = sorted([p for p in by_team[t] if str(p["position"]).split("/")[0] == "P"],
                           key=lambda p: -int(p.get("salary") or 0))
            sps[t] = _pid(cands[0].get("player_id")) if cands else None
            sp_guess[t] = cands[0]["dk_player_id"] if cands else None
    lineups, lps = {}, {}
    for t, o in ((away, home), (home, away)):
        conf = [x["id"] for x in (c.get("lineups") or {}).get(t) or []] or None
        lp = lineup_probs(F, t, F.throws(sps.get(o)) if sps.get(o) else "", conf)
        lps[t] = lp
        ids = list(lp["projected"])[:9]
        # DK OUT / unlisted players never fill the projected nine: replace them with the next most likely
        out_ids = {_pid(p.get("player_id")) for p in by_team[t] if p.get("status") == "OUT"}
        if not lp["confirmed"]:
            ranked = [pid for pid, _ in sorted(lp["players"].items(), key=lambda kv: -kv[1]["p_start"])]
            ids = [i for i in ids if i not in out_ids]
            for pid in ranked:
                if len(ids) >= 9:
                    break
                if pid not in ids and pid not in out_ids:
                    ids.append(pid)
        ids = (ids + [None] * 9)[:9]
        lineups[t] = ids
    sides = {}
    is_home = {away: False, home: True} if c.get("park") else {away: None, home: None}     # F1 M1
    for t, o in ((away, home), (home, away)):
        spv = R.pitcher(sps.get(o))
        thr = F.throws(sps.get(o)) if sps.get(o) else ""
        pen = R.bullpen(o)
        bat_sp = np.array([matchup(R, pid, F.bats(pid) if pid else "", spv, thr, park_f, wx_m, i + 1, is_home[t])
                           for i, pid in enumerate(lineups[t])])
        bat_pen = np.array([matchup(R, pid, F.bats(pid) if pid else "", pen, "", park_f, wx_m, i + 1, is_home[t])
                            for i, pid in enumerate(lineups[t])])
        sb = [R.sb(pid) for pid in lineups[t]]
        sides[t] = G.Side(bat_sp, bat_pen, np.array([x[0] for x in sb]), np.array([x[1] for x in sb]),
                          R.sp_bf(sps.get(t)), np.array([R.exit_p(pid, i + 1) for i, pid in enumerate(lineups[t])]))
    res = G.simulate(sides[away], sides[home], S, rng)
    out, samples, pstart = {}, {}, {}
    for t, side in ((away, "away"), (home, "home")):
        o = home if t == away else away
        r = res[side]
        lp = lps[t]
        ev_slot = [float(sides[t].bat_sp[i] @ PTS_PER_PA) for i in range(9)]
        for p in by_team[t]:
            dk = p["dk_player_id"]
            pid = _pid(p.get("player_id"))
            is_p = str(p["position"]).split("/")[0] == "P"
            row = {"role": "H", "order": 0, "p_start": 0.0, "lineup_confirmed": bool(lp["confirmed"]),
                   "opp_sp": (prob.get(o) or {}).get("name", ""), "runs_proj": round(float(r["runs"].mean()), 3),
                   "opp_hand": F.throws(sps.get(o)) if sps.get(o) else ""}
            if is_p:
                is_sp = (pid is not None and pid == sps.get(t) and t not in sp_guess) or sp_guess.get(t) == dk
                if is_sp:
                    ps = 1.0 if t not in sp_guess else 0.5
                    x = r["sp"]["dk"].astype(np.float32)
                    row.update(role="SP", p_start=ps, k_proj=round(ps * float(r["sp"]["k"].mean()), 2),
                               ip_proj=round(ps * float(r["sp"]["outs"].mean()) / 3.0, 2),
                               p_win=round(ps * float(r["sp"]["w"].mean()), 4), probable_posted=t not in sp_guess)
                else:
                    m, xr = placeholder_cond(F, pid, "RP")
                    x = rng.choice(xr, size=S).astype(np.float32) if len(xr) else np.zeros(S, np.float32)
                    ps = 0.35
                    row.update(role="RP", p_start=0.0)
            else:
                info = lp["players"].get(pid) if pid is not None else None
                ps = float(info["p_start"]) if info else (0.0 if lp["confirmed"] else NEW_HITTER_PSTART)
                if pid is not None and pid in lineups[t]:
                    i = lineups[t].index(pid)
                    x = r["dk_h"][:, i].astype(np.float32)
                    hr = r["hitters"].get("starter_hr", r["hitters"]["hr"])[:, i]
                    ps = 1.0 if lp["confirmed"] else max(ps, 0.0)
                else:
                    i = (likely_slot(info["order"]) if info else 9) - 1
                    mine = float(matchup(R, pid, F.bats(pid) if pid else "", R.pitcher(sps.get(o)),
                                         F.throws(sps.get(o)) if sps.get(o) else "", park_f, wx_m, i + 1,
                                         is_home[t]) @ PTS_PER_PA)
                    scale = mine / ev_slot[i] if ev_slot[i] > 0 else 1.0
                    x = (r["dk_h"][:, i] * scale).astype(np.float32)
                    hr = r["hitters"].get("starter_hr", r["hitters"]["hr"])[:, i]
                    if lp["confirmed"]:
                        ps = 0.0
                row.update(order=(i + 1) if ps > 0 else 0, p_hr=round(ps * float((hr > 0).mean()), 4),
                           order_dist=(info or {}).get("order", {}) if not lp["confirmed"] else
                           ({i + 1: 1.0} if ps > 0 else {}))
            if p.get("status") == "OUT" or c.get("ppd_out"):
                ps = 0.0
                row["p_start"] = 0.0
            elif not is_p:
                row["p_start"] = round(ps, 4)
            samples[dk] = x
            pstart[dk] = ps
            row.update(curve_from_samples(x, ps, int(p.get("salary") or 0)))
            out[dk] = row
    summary = {"runs_proj": {away: round(float(res["away"]["runs"].mean()), 3),
                             home: round(float(res["home"]["runs"].mean()), 3)},
               "samples": samples, "p_start": pstart, "lineups": lineups, "sp": sps,
               "p_ppd": float(c.get("p_ppd") or 0.0)}
    return out, summary
