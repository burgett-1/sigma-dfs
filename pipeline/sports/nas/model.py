"""NAS driver strength and race parameters (W4.4.2), pre-race information only.

- Finish skill: a rank-ordered logit (Plackett-Luce) on the finishing order of the
  cars still running at the end (a DNF is censored, not a bad finish), fitted by
  the MM algorithm (Hunter 2004) with a gamma prior (ALPHA pseudo-races) and race
  weights 0.5 ** (races ago / HALF_LIFE). Track-type skill theta_tt = theta +
  n_tt / (n_tt + K_TT) * (theta_tt_only - theta).
- Weekend signals: practice and qualifying best-lap speed, z-scored in the
  session. Combined with skill and the start position by per-track-type PL
  coefficients fitted on earlier races (walk-forward, `fit_coefs`).
- DNF hazards: solo crash and mechanical rates by track type; a driver crash
  multiplier shrunk with K_DNF races; multi-car wrecks (clusters of accident DNFs
  within WRECK_GAP laps) -> wreck_lambda, wreck_p.
- Cautions: negative binomial mean / variance and the mean caution length.
- Laps-led and fastest-lap concentration (lam_lead, rho_lead, lam_fast) are
  calibrated by `calibrate` against the empirical HHI per track type.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import sim as NS

HALF_LIFE = 15
K_TT = 6
K_DNF = 20
ALPHA = 2.0
WRECK_GAP = 2
TYPES = ("superspeedway", "intermediate", "short", "road")
ACCIDENT = re.compile(r"accident|crash|dvp|damage", re.I)
FEATURES = ("theta", "g_start", "z_prac", "z_qual", "arp")
ARP_N = 10
ARP_K = 3


# ── tracks ──────────────────────────────────────────────────────────────────
def load_tracks() -> dict:
    p = Path(__file__).with_name("tracks.json")
    return json.loads(p.read_text())["tracks"] if p.exists() else {}


def track_type(track_id, tracks: dict | None = None) -> str:
    t = (tracks if tracks is not None else load_tracks()).get(str(int(track_id)) if str(track_id).isdigit() else str(track_id))
    return (t or {}).get("type", "intermediate")


def add_track_type(df: pd.DataFrame, tracks: dict | None = None) -> pd.DataFrame:
    tracks = tracks if tracks is not None else load_tracks()
    df = df.copy()
    df["tt"] = [track_type(t, tracks) for t in df["track_id"]]
    return df


# ── Plackett-Luce (MM) ──────────────────────────────────────────────────────
def pl_fit(orders: list[np.ndarray], weights: np.ndarray, n: int, iters: int = 60,
           alpha: float = ALPHA) -> np.ndarray:
    """log-strengths (mean 0 over drivers seen) from finishing orders (arrays of
    driver indices, best first)."""
    R = len(orders)
    if R == 0 or n == 0:
        return np.zeros(n)
    M = max(len(o) for o in orders)
    O = np.full((R, M), -1, dtype=np.int64)
    for r, o in enumerate(orders):
        O[r, :len(o)] = o
    valid = O >= 0
    lens = valid.sum(axis=1)
    stage = (np.arange(M)[None, :] < (lens - 1)[:, None])            # positions that are a "choice" stage
    w = np.asarray(weights, dtype=float)[:, None]
    Oc = np.where(valid, O, 0)
    wins = np.bincount(Oc[stage], weights=np.broadcast_to(w, O.shape)[stage], minlength=n)
    seen = np.bincount(Oc[valid], minlength=n) > 0
    gamma = np.ones(n)
    for _ in range(iters):
        G = np.where(valid, gamma[Oc], 0.0)
        D = np.cumsum(G[:, ::-1], axis=1)[:, ::-1]                    # sum over j >= k
        inv = np.where(stage, w / np.maximum(D, 1e-300), 0.0)
        C = np.cumsum(inv, axis=1)
        last = np.take_along_axis(C, np.maximum(lens - 2, 0)[:, None], axis=1)
        contrib = np.where(stage, C, np.where(valid, last, 0.0))
        den = np.bincount(Oc[valid], weights=contrib[valid], minlength=n)
        # gamma prior centred on 1 (alpha pseudo-races at strength 1)
        new = (wins + alpha) / (den + alpha)
        new = np.where(seen, new, 1.0)
        gamma = new / np.exp(np.log(new[seen]).mean()) if seen.any() else new
    th = np.log(gamma)
    th[~seen] = 0.0
    return th


def _race_orders(h: pd.DataFrame, idx: dict) -> tuple[list[np.ndarray], list]:
    orders, rids = [], []
    for rid, g in h.groupby("race_id", sort=False):
        run = g[g["dnf"] == 0].sort_values("finish")
        o = np.array([idx[d] for d in run["driver_id"]], dtype=np.int64)
        if len(o) >= 2:
            orders.append(o)
            rids.append(rid)
    return orders, rids


def strength(hist: pd.DataFrame, before: str | None = None, tracks: dict | None = None) -> dict:
    """driver_id -> {"theta", "theta_tt": {tt: value}, "n", "n_tt": {tt: n}} from
    races strictly before `before` (YYYY-MM-DD)."""
    h = hist if before is None else hist[hist["date"].astype(str) < before]
    if not len(h):
        return {}
    if "tt" not in h:
        h = add_track_type(h, tracks)
    drivers = sorted(h["driver_id"].unique())
    idx = {d: i for i, d in enumerate(drivers)}
    race_order = h.drop_duplicates("race_id").sort_values(["date", "race_id"])["race_id"].tolist()
    age = {rid: len(race_order) - 1 - i for i, rid in enumerate(race_order)}
    orders, rids = _race_orders(h, idx)
    w = np.array([0.5 ** (age[r] / HALF_LIFE) for r in rids])
    th = pl_fit(orders, w, len(drivers))
    tt_of = h.drop_duplicates("race_id").set_index("race_id")["tt"].to_dict()
    n_all = h.groupby("driver_id").size().to_dict()
    out = {d: {"theta": float(th[idx[d]]), "theta_tt": {}, "n": int(n_all.get(d, 0)), "n_tt": {}} for d in drivers}
    for tt in TYPES:
        sel = [k for k, r in enumerate(rids) if tt_of.get(r) == tt]
        if not sel:
            continue
        th_t = pl_fit([orders[k] for k in sel], w[sel], len(drivers))
        n_tt = h[h["tt"] == tt].groupby("driver_id").size().to_dict()
        for d in drivers:
            n = int(n_tt.get(d, 0))
            sh = n / (n + K_TT)
            out[d]["theta_tt"][tt] = float(th[idx[d]] + sh * (th_t[idx[d]] - th[idx[d]])) if n else float(th[idx[d]])
            out[d]["n_tt"][tt] = n
    return out


def theta_for(st: dict, driver_id, tt: str, rookie: float | None = None) -> float:
    s = st.get(driver_id)
    if not s:
        return rookie if rookie is not None else _rookie(st)
    return float(s["theta_tt"].get(tt, s["theta"]))


def _rookie(st: dict) -> float:
    vals = np.array([v["theta"] for v in st.values()]) if st else np.array([0.0])
    return float(np.quantile(vals, 0.25))


def zscore(x: pd.Series, positive: bool = False) -> pd.Series:
    """z-score over the race (0 when missing). positive=True: a value <= 0 is missing
    (the feeds write speed 0 for "no time"; W4a-B2)."""
    v = pd.to_numeric(x, errors="coerce")
    if positive:
        v = v.where(v > 0)
    m, s = v.mean(), v.std()
    if not np.isfinite(s) or s <= 0:
        return pd.Series(0.0, index=x.index)
    return ((v - m) / s).fillna(0.0).clip(-3, 3)


def arp_score(prior: pd.DataFrame | None, drivers) -> pd.Series:
    """Running-position form: minus each driver's mean loopstats average running
    position over his last ARP_N races, shrunk (ARP_K races) to the field mean,
    z-scored over the race's drivers (0 when no history)."""
    drivers = list(drivers)
    if prior is None or not len(prior) or "avg_ps" not in prior:
        return pd.Series(0.0, index=range(len(drivers)))
    p = prior.dropna(subset=["avg_ps"]).sort_values("date")
    if not len(p):
        return pd.Series(0.0, index=range(len(drivers)))
    mu = float(p["avg_ps"].mean())
    g = p.groupby("driver_id")["avg_ps"].apply(lambda x: (x.tail(ARP_N).sum() + ARP_K * mu) / (min(len(x), ARP_N) + ARP_K))
    v = pd.Series([-float(g.get(d, mu)) for d in drivers])
    return zscore(v)


def race_features(rows: pd.DataFrame, st: dict, tt: str, prior: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per driver of one race: theta (track-type skill), g_start = -log(start),
    z_prac, z_qual (speed z-scores; 0 when missing), arp (running-position form)."""
    f = pd.DataFrame(index=rows.index)
    rk = _rookie(st)
    f["theta"] = [theta_for(st, d, tt, rk) for d in rows["driver_id"]]
    # a start of 0 is unknown (W4a-B3), not the pole: it takes the back of the known grid
    st0 = pd.to_numeric(rows["start"], errors="coerce")
    st0 = st0.where(st0 > 0)
    f["g_start"] = -np.log(st0.fillna(st0.max() if st0.notna().any() else 40).clip(lower=1))
    f["z_prac"] = zscore(rows["practice_speed"], positive=True) if "practice_speed" in rows else 0.0
    f["z_qual"] = zscore(rows["qual_speed"], positive=True) if "qual_speed" in rows else 0.0
    f["arp"] = arp_score(prior, rows["driver_id"]).to_numpy()
    return f


def fit_coefs(samples: list[tuple[np.ndarray, np.ndarray]], iters: int = 300, lr: float = 0.5,
              ridge: float = 1.0) -> np.ndarray:
    """PL coefficients c (for FEATURES) maximising sum log P(order | X c) over
    samples of (X (n x F, best finisher first, running cars only), weight)."""
    F = len(FEATURES)
    c = np.array([1.0, 0.3, 0.1, 0.1, 0.3])
    if not samples:
        return c
    N = sum(len(X) for X, _ in samples)
    for _ in range(iters):
        grad = -ridge * (c - np.array([1.0, 0.3, 0.0, 0.0, 0.0]))
        for X, w in samples:
            u = X @ c
            e = np.exp(u - u.max())
            D = np.cumsum(e[::-1])[::-1]
            Xe = np.cumsum((X * e[:, None])[::-1], axis=0)[::-1]
            k = len(X) - 1
            grad += w * (X[:k] - Xe[:k] / D[:k, None]).sum(axis=0)
        c = c + lr * grad / max(N, 1)
    return c


# ── hazards, cautions ───────────────────────────────────────────────────────
def hazards(hist: pd.DataFrame, before: str | None = None, tracks: dict | None = None) -> dict:
    """Per track type: solo crash and mechanical DNF rates per driver-race, wreck
    lambda / p; per driver: crash multiplier (shrunk, K_DNF)."""
    h = hist if before is None else hist[hist["date"].astype(str) < before]
    if "tt" not in h:
        h = add_track_type(h, tracks)
    out = {"types": {}, "mult": {}}
    acc = h["dnf"].astype(bool) & h["status"].astype(str).str.contains(ACCIDENT)
    mech = h["dnf"].astype(bool) & ~acc
    clusters = []
    for rid, g in h[acc].groupby("race_id"):
        laps = np.sort(g["laps_completed"].to_numpy())
        sizes, cur = [], 1
        for a, b in zip(laps, laps[1:]):
            if b - a <= WRECK_GAP:
                cur += 1
            else:
                sizes.append(cur)
                cur = 1
        sizes.append(cur)
        clusters += [(g["tt"].iloc[0], s) for s in sizes]
    cl = pd.DataFrame(clusters, columns=["tt", "size"]) if clusters else pd.DataFrame(columns=["tt", "size"])
    for tt in TYPES:
        sel = h["tt"] == tt
        n_races = max(h.loc[sel, "race_id"].nunique(), 1)
        n_dr = max(int(sel.sum()), 1)
        c = cl[cl["tt"] == tt]
        multi = c[c["size"] >= 2]
        solo = int((c["size"] == 1).sum())
        mean_size = float(multi["size"].mean()) if len(multi) else 2.5
        out["types"][tt] = {"p_solo": solo / n_dr, "p_mech": float(mech[sel].sum()) / n_dr,
                            "wreck_lambda": len(multi) / n_races,
                            "wreck_p": float(np.clip(1.0 / max(mean_size - 1.0, 1.0), 0.1, 0.95)),
                            "n_races": int(h.loc[sel, "race_id"].nunique())}
    base = {tt: v["p_solo"] + v["wreck_lambda"] * (1 + 1 / v["wreck_p"]) / 38.0 for tt, v in out["types"].items()}
    exp_acc = h["tt"].map(base).fillna(0.05)
    g = pd.DataFrame({"d": h["driver_id"], "acc": acc.astype(float), "exp": exp_acc}).groupby("d").sum()
    for d, r in g.iterrows():
        out["mult"][d] = float((r["acc"] + K_DNF * (r["exp"] / max(len(h[h["driver_id"] == d]), 1)))
                               / (r["exp"] + K_DNF * (r["exp"] / max(len(h[h["driver_id"] == d]), 1))))
    return out


def caution_params(races: pd.DataFrame, before: str | None = None, tracks: dict | None = None) -> dict:
    r = races if before is None else races[races["date"].astype(str) < before]
    if "tt" not in r:
        r = add_track_type(r, tracks)
    out = {}
    for tt in TYPES:
        x = r[r["tt"] == tt]
        if len(x) < 3:
            continue
        cm = float(x["cautions"].mean())
        out[tt] = {"cautions_mean": cm, "cautions_var": float(max(x["cautions"].var(), cm + 0.1)),
                   "caution_len": float(np.clip((x["caution_laps"] / x["cautions"].clip(lower=1)).mean(), 2, 10))}
    return out


def empirical_hhi(hist: pd.DataFrame, tracks: dict | None = None) -> dict:
    h = hist if "tt" in hist else add_track_type(hist, tracks)
    out = {}
    for tt in TYPES:
        x = h[h["tt"] == tt]
        led, fast = [], []
        for _, g in x.groupby("race_id"):
            for col, acc in (("laps_led", led), ("fastest_laps", fast)):
                v = pd.to_numeric(g[col], errors="coerce").fillna(0).to_numpy(float)
                if v.sum() > 0:
                    acc.append(float(((v / v.sum()) ** 2).sum()))
        out[tt] = {"led": float(np.mean(led)) if led else None, "fast": float(np.mean(fast)) if fast else None,
                   "n": int(x["race_id"].nunique())}
    return out


def load_params(reg: dict | None = None) -> dict:
    """Calibrated per-track-type sim parameters and PL coefficients (registry NAS
    `model`, written from the dev calibration and re-checked by the audit);
    defaults where absent."""
    from .. import get
    doc = get("NAS", reg).get("model") or {}
    out = {tt: {**NS.DEFAULT_PARAMS[tt], **(doc.get("types") or {}).get(tt, {})} for tt in TYPES}
    out["coefs"] = doc.get("coefs") or {}
    out["q_coefs"] = doc.get("q_coefs") or [1.0, 0.3]
    out["blend"] = doc.get("blend") or {}
    return out
