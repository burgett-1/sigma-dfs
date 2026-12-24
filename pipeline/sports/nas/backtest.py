"""NAS walk-forward backtest (W4.4.7) -> nas/audit.json.

Every Cup points race of the test seasons (default 2023-2026; 2022 is warm-up)
is predicted with pre-race information only: history before the race date
(strength, hazards, cautions), that weekend's practice and qualifying speeds,
and the official grid. PL coefficients for season Y are fitted on races before
Y. Each race is simulated (S draws) and compared with what happened.

Baselines: (a) the driver's trailing-10 mean DK points at the same track type,
shrunk (K_BASE races) to his trailing-10 mean at any track (the field mean for a
rookie); (b) trailing-10 average finish; trailing-10 rate of >= 20 laps led and
mean fastest laps at the track type (shrunk to the type's base); the DNF base rate
by track type.

Published predictor (W4a round 2): the DK-points projection is a linear blend
a + b1 * sim mean + b2 * baseline (a), and P(laps led >= 20) a logistic blend of
the sim and baseline probabilities, both fitted walk-forward on earlier races only;
fastest-lap MAE is scored on the sim median. The pure-sim numbers are reported too.

    python -m pipeline.sports.nas.backtest --history DIR [--out DIR] [--seasons 2023 2024 2025 2026]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import scoring
from . import model as M
from . import sim as NS

K_BASE = 3
_FEATS: dict = {}            # (history fingerprint, race_id, n prior rows) -> (rows, features): reused across
                             # calibration runs on the same history; a changed history drops the cache (W4a-B5)
S_BT = 2000
LED20 = 20
BLEND_MIN_RACES = 10         # races before the walk-forward blend is fitted (50/50 until then)


def _rank(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average").to_numpy()


def _spearman(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


def _corr(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def baselines(prior: pd.DataFrame, rows: pd.DataFrame, tt: str) -> pd.DataFrame:
    """Per driver of the race: base_fp (a), base_finish (b), base_led20, base_fast, base_dnf."""
    pr = prior.sort_values("date")
    pt = pr[pr["tt"] == tt]
    field_fp = float(pt["dk_fp"].mean()) if len(pt) else float(pr["dk_fp"].mean())
    led20_rate = float((pt["laps_led"] >= LED20).mean()) if len(pt) else 0.05
    fast_rate = float(pt["fastest_laps"].fillna(0).mean()) if len(pt) else 3.0
    fast_med = float(pt["fastest_laps"].fillna(0).median()) if len(pt) else 0.0
    dnf_rate = float(pt["dnf"].mean()) if len(pt) else 0.1
    out = []
    g_all = {d: g.tail(10) for d, g in pr.groupby("driver_id")}
    g_tt = {d: g.tail(10) for d, g in pt.groupby("driver_id")}
    for d in rows["driver_id"]:
        a, t = g_all.get(d), g_tt.get(d)
        anyv = float(a["dk_fp"].mean()) if a is not None and len(a) else field_fp
        n = len(t) if t is not None else 0
        ttv = float(t["dk_fp"].mean()) if n else anyv
        fp = (n * ttv + K_BASE * anyv) / (n + K_BASE)
        fin = float(a["finish"].mean()) if a is not None and len(a) else 30.0
        l20 = ((t["laps_led"] >= LED20).sum() + 2 * led20_rate) / (n + 2) if n else led20_rate
        fa = (t["fastest_laps"].fillna(0).sum() + 2 * fast_rate) / (n + 2) if n else fast_rate
        fm = float(t["fastest_laps"].fillna(0).median()) if n >= 3 else fast_med
        out.append({"base_fp": fp, "base_finish": fin, "base_led20": l20, "base_fast": fa, "base_fast_med": fm,
                    "base_dnf": dnf_rate})
    return pd.DataFrame(out, index=rows.index)


def walk(hist: pd.DataFrame, races: pd.DataFrame, seasons: list[int], S: int = S_BT, params: dict | None = None,
         race_ids: list | None = None, keep_sims: bool = True, seed: int = 5) -> dict:
    """Walk-forward predictions. Returns {"rows": DataFrame, "sims": {race_id: res-lite}, "coefs": {...}}."""
    tracks = M.load_tracks()
    h = M.add_track_type(hist, tracks)
    rc = M.add_track_type(races, tracks) if races is not None and len(races) else races
    prm0 = params or M.load_params()
    order = h.drop_duplicates("race_id").sort_values(["date", "race_id"])[["race_id", "date", "season", "tt"]]
    feats: dict = {}
    fp = int(pd.util.hash_pandas_object(h.drop(columns=["tt"], errors="ignore"), index=False).sum())
    for k in [k for k in _FEATS if k[0] != fp]:
        del _FEATS[k]
    # 1. features for every race from its own pre-race strength (2022 races too, for the coefficient fit)
    for rid, date, season, tt in order.itertuples(index=False):
        if race_ids is not None and rid not in race_ids and season in seasons:
            continue
        prior = h[h["date"].astype(str) < str(date)]
        if prior["race_id"].nunique() < 5:
            continue
        key = (fp, rid, len(prior))
        if key not in _FEATS:
            rows = h[h["race_id"] == rid].copy()
            _FEATS[key] = (rows, M.race_features(rows, M.strength(prior, tracks=tracks), tt, prior))
        rows, F = _FEATS[key]
        feats[rid] = (rows, F, prior, tt, season, date)
    # 2. coefficients per season (fitted on races of earlier seasons), per track type
    coefs = {}
    for y in seasons:
        samples = {tt: [] for tt in M.TYPES}
        for rid, (rows, F, prior, tt, season, date) in feats.items():
            if season >= y:
                continue
            run = rows["dnf"] == 0
            X = F[run].assign(_f=rows.loc[run, "finish"]).sort_values("_f")[list(M.FEATURES)].to_numpy(float)
            samples[tt].append((X, 1.0))
        allx = [s for v in samples.values() for s in v]
        c_all = M.fit_coefs(allx)
        coefs[y] = {tt: (M.fit_coefs(v) if len(v) >= 8 else c_all).tolist() for tt, v in samples.items()}
    # 3. simulate each test race
    out, sims = [], {}
    table = scoring.table_for("NAS")
    for rid, (rows, F, prior, tt, season, date) in feats.items():
        if season not in seasons:
            continue
        hz = M.hazards(prior, tracks=tracks)
        prm = {**prm0[tt]}
        cp = M.caution_params(rc, before=str(date), tracks=tracks) if rc is not None and len(rc) else {}
        prm.update(cp.get(tt, {}))
        t_hz = hz["types"].get(tt) or {}
        if t_hz.get("n_races", 0) >= 3:
            prm.update(wreck_lambda=t_hz["wreck_lambda"], wreck_p=t_hz["wreck_p"])
        c = np.array(coefs[season][tt])
        prm["beta"] = float(c[1])
        Xf = F[list(M.FEATURES)].to_numpy(float)
        u = Xf[:, 0] * c[0] + Xf[:, 2] * c[2] + Xf[:, 3] * c[3] + Xf[:, 4] * c[4]
        field = [{"driver_id": int(d), "u": float(u[j]), "start": int(s), "team": str(tm),   # organisation (team_id is per car)
                  "p_solo": float(t_hz.get("p_solo", 0.03)) * hz["mult"].get(d, 1.0),
                  "p_mech": float(t_hz.get("p_mech", 0.02))}
                 for j, (d, s, tm) in enumerate(zip(rows["driver_id"], rows["start"], rows["team_name"]))]
        laps = int(rc.loc[rc["race_id"] == rid, "scheduled_laps"].iloc[0]) if rc is not None and (rc["race_id"] == rid).any() \
            else int(rows["laps_completed"].max())
        res = NS.simulate(field, S, np.random.default_rng(seed + int(rid)), laps, tt, prm, table)
        pts = res["points"]
        q = np.quantile(pts, [0.1, 0.5, 0.9], axis=0)
        b = baselines(prior, rows, tt)
        df = pd.DataFrame({"race_id": rid, "date": date, "season": season, "tt": tt, "driver_id": rows["driver_id"].values,
                           "team_id": rows["team_id"].values, "team_name": rows["team_name"].values, "start": rows["start"].values,
                           "actual_fp": rows["dk_fp"].values, "actual_finish": rows["finish"].values,
                           "actual_led": rows["laps_led"].values, "actual_fast": rows["fastest_laps"].fillna(0).values,
                           "actual_dnf": rows["dnf"].values, "pred_fp": pts.mean(axis=0), "q10": q[0], "q50": q[1],
                           "q90": q[2], "pred_finish": res["finish"].mean(axis=0),
                           "p_led20": (res["led"] >= LED20).mean(axis=0), "pred_fast": res["fast"].mean(axis=0),
                           "pred_fast_med": np.median(res["fast"], axis=0),
                           "p_dnf": res["dnf"].mean(axis=0)})
        df = pd.concat([df, b.reset_index(drop=True)], axis=1)
        out.append(df)
        if keep_sims:
            sims[rid] = {"pts": pts, "led": res["led"], "fast": res["fast"], "starts": rows["start"].to_numpy(),
                         "teams": rows["team_name"].to_numpy()}
    return {"rows": pd.concat(out, ignore_index=True) if out else pd.DataFrame(), "sims": sims, "coefs": coefs}


def calibrate(hist: pd.DataFrame, races: pd.DataFrame, seasons: list[int], per_type: int = 10, S: int = 400,
              grid_lead=(0.4, 0.7, 1.0, 1.3), grid_rho=(0.0, 0.6, 1.2), grid_fast=(0.1, 0.25, 0.4, 0.55)) -> dict:
    """lam_lead / rho_lead / lam_fast per track type matched to the empirical HHI of
    laps led and fastest laps (W4.4.3 calibration), on up to `per_type` races of
    each type from `seasons`. Returns {tt: {lam_lead, rho_lead, lam_fast, hhi...}}."""
    tracks = M.load_tracks()
    h = M.add_track_type(hist, tracks)
    emp = M.empirical_hhi(h[h["season"].isin(seasons)], tracks)
    pick = []
    for tt in M.TYPES:
        ids = h[(h["tt"] == tt) & h["season"].isin(seasons)].drop_duplicates("race_id")["race_id"].tolist()
        pick += ids[-per_type:]
    base = M.load_params()
    out = {}
    lead_res: dict = {}
    fast_res: dict = {}
    for i, (a, r) in enumerate([(a, r) for a in grid_lead for r in grid_rho]):
        lf = grid_fast[i % len(grid_fast)]
        prm = {tt: {**base[tt], "lam_lead": a, "rho_lead": r, "lam_fast": lf} for tt in M.TYPES}
        prm.update(coefs=base["coefs"], q_coefs=base["q_coefs"])
        res = walk(hist, races, seasons, S=S, params=prm, race_ids=pick)
        for tt, g in res["rows"].groupby("tt"):
            sl = [float(NS.hhi(res["sims"][rid]["led"]).mean()) for rid in g["race_id"].unique()]
            sf = [float(NS.hhi(res["sims"][rid]["fast"]).mean()) for rid in g["race_id"].unique()]
            lead_res.setdefault(tt, []).append(((a, r), float(np.mean(sl))))
            fast_res.setdefault(tt, []).append((lf, float(np.mean(sf))))
    for tt in M.TYPES:
        e = emp.get(tt) or {}
        if tt not in lead_res or not e.get("led"):
            continue
        (a, r), sl = min(lead_res[tt], key=lambda x: abs(x[1] - e["led"]))
        fs = {}
        for lf, v in fast_res[tt]:
            fs.setdefault(lf, []).append(v)
        lf, sf = min(((k, float(np.mean(v))) for k, v in fs.items()), key=lambda x: abs(x[1] - e["fast"]))
        out[tt] = {"lam_lead": a, "rho_lead": r, "lam_fast": lf, "hhi_led_emp": round(e["led"], 4),
                   "hhi_led_sim": round(sl, 4), "hhi_fast_emp": round(e["fast"], 4), "hhi_fast_sim": round(sf, 4)}
    return out


def _brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def metrics(d: pd.DataFrame) -> dict:
    if not len(d):
        return {"n": 0}
    rm = lambda a: float(np.sqrt(np.mean((d["actual_fp"] - a) ** 2)))     # noqa: E731
    d = d.copy()
    # the published projection is the stacked blend (W4a round 2) when present; the pure sim is reported too
    proj = d["proj_fp"] if "proj_fp" in d else d["pred_fp"]
    pl20 = d["p_led20_cal"] if "p_led20_cal" in d else d["p_led20"]
    fmed = d["pred_fast_med"] if "pred_fast_med" in d else d["pred_fast"]
    sp_m = [s for _, g in d.groupby("race_id") if (s := _spearman(-g["pred_finish"], -g["actual_finish"])) is not None]
    sp_b = [s for _, g in d.groupby("race_id") if (s := _spearman(-g["base_finish"], -g["actual_finish"])) is not None]
    led20 = (d["actual_led"] >= LED20).astype(float)
    return {"n": int(len(d)), "races": int(d["race_id"].nunique()),
            "rmse": round(rm(proj), 3), "rmse_base": round(rm(d["base_fp"]), 3),
            "rmse_ratio": round(rm(proj) / rm(d["base_fp"]), 4),
            "corr": round(_corr(proj, d["actual_fp"]) or 0, 4),
            "corr_base": round(_corr(d["base_fp"], d["actual_fp"]) or 0, 4),
            "rmse_sim": round(rm(d["pred_fp"]), 3), "corr_sim": round(_corr(d["pred_fp"], d["actual_fp"]) or 0, 4),
            "finish_spearman": round(float(np.mean(sp_m)), 4) if sp_m else None,
            "finish_spearman_base": round(float(np.mean(sp_b)), 4) if sp_b else None,
            "led20_brier": round(_brier(pl20, led20), 5), "led20_brier_base": round(_brier(d["base_led20"], led20), 5),
            "led20_ratio": round(_brier(pl20, led20) / max(_brier(d["base_led20"], led20), 1e-9), 4),
            "led20_brier_sim": round(_brier(d["p_led20"], led20), 5),
            # MAE is scored on a median forecast (the sim median); the sim mean and a median baseline are reported too
            "fast_mae": round(float(np.mean(np.abs(fmed - d["actual_fast"]))), 3),
            "fast_mae_base": round(float(np.mean(np.abs(d["base_fast"] - d["actual_fast"]))), 3),
            "fast_mae_sim_mean": round(float(np.mean(np.abs(d["pred_fast"] - d["actual_fast"]))), 3),
            "fast_mae_base_median": round(float(np.mean(np.abs(d["base_fast_med"] - d["actual_fast"]))), 3)
            if "base_fast_med" in d else None,
            "dnf_brier": round(_brier(d["p_dnf"], d["actual_dnf"]), 5),
            "dnf_brier_base": round(_brier(d["base_dnf"], d["actual_dnf"]), 5),
            "cov_q10": round(float((d["actual_fp"] <= d["q10"]).mean()), 4),
            "cov_q50": round(float((d["actual_fp"] <= d["q50"]).mean()), 4),
            "cov_q90": round(float((d["actual_fp"] <= d["q90"]).mean()), 4)}


def targets(m: dict) -> dict:
    """W4.4.7 targets (pass / fail) for one metrics block."""
    if not m.get("n"):
        return {}
    t = {"rmse_le_0.97_base": m["rmse"] <= 0.97 * m["rmse_base"], "corr_ge_base": m["corr"] >= m["corr_base"],
         "finish_spearman_ge_base_plus_0.02": (m["finish_spearman"] or 0) >= (m["finish_spearman_base"] or 0) + 0.02,
         "led20_brier_le_0.95_base": m["led20_brier"] <= 0.95 * m["led20_brier_base"],
         "fast_mae_le_base": m["fast_mae"] <= m["fast_mae_base"], "dnf_brier_le_base": m["dnf_brier"] <= m["dnf_brier_base"],
         "coverage_within_0.06": all(abs(m[f"cov_q{q}"] - q / 100) <= 0.06 for q in (10, 50, 90))}
    return t


def fidelity(d: pd.DataFrame, sims: dict) -> dict:
    """Simulated vs empirical correlation of DK points for front-row pairs,
    teammates and start >= 25 pairs on superspeedways (empirical: residuals vs the
    model mean, pooled over races); HHI of laps led / fastest laps per track type."""
    emp = {"front_row": [], "teammates": [], "ss_back": []}
    sim = {"front_row": [], "teammates": [], "ss_back": []}
    for rid, g in d.groupby("race_id"):
        s = sims.get(rid)
        if s is None:
            continue
        g = g.reset_index(drop=True)
        res = (g["actual_fp"] - g["pred_fp"]).to_numpy()
        pts = s["pts"]
        pairs = {"front_row": [], "teammates": [], "ss_back": []}
        st = g["start"].to_numpy()
        fr = [i for i in range(len(g)) if st[i] in (1, 2)]
        if len(fr) == 2:
            pairs["front_row"].append(tuple(fr))
        for _, tg in g.groupby("team_name"):   # organisation; team_id is per car
            ix = list(tg.index)
            pairs["teammates"] += [(a, b) for k, a in enumerate(ix) for b in ix[k + 1:]]
        if g["tt"].iloc[0] == "superspeedway":
            back = [i for i in range(len(g)) if st[i] >= 25]
            pairs["ss_back"] += [(a, b) for k, a in enumerate(back) for b in back[k + 1:]]
        for k, ps in pairs.items():
            for a, b in ps:
                emp[k].append((res[a], res[b]))
                c = _corr(pts[:, a], pts[:, b])
                if c is not None:
                    sim[k].append(c)
    out = {}
    for k in emp:
        e = np.array(emp[k]) if emp[k] else np.zeros((0, 2))
        ec = _corr(np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]) if len(e) >= 3 else None
        sc = float(np.mean(sim[k])) if sim[k] else None
        out[k] = {"empirical": None if ec is None else round(ec, 4), "sim": None if sc is None else round(sc, 4),
                  "n_pairs": int(len(e)),
                  "within_0.05": None if ec is None or sc is None else abs(ec - sc) <= 0.05}
    hh = {}
    for tt, g in d.groupby("tt"):
        e_led, e_fast, s_led, s_fast = [], [], [], []
        for rid, r in g.groupby("race_id"):
            for col, acc in (("actual_led", e_led), ("actual_fast", e_fast)):
                v = r[col].to_numpy(float)
                if v.sum() > 0:
                    acc.append(float(((v / v.sum()) ** 2).sum()))
            s = sims.get(rid)
            if s is not None:
                s_led.append(float(NS.hhi(s["led"]).mean()))
                s_fast.append(float(NS.hhi(s["fast"]).mean()))
        rec = {}
        for nm, e, sv in (("led", e_led, s_led), ("fast", e_fast, s_fast)):
            em, sm = (float(np.mean(e)) if e else None), (float(np.mean(sv)) if sv else None)
            rec[nm] = {"empirical": None if em is None else round(em, 4), "sim": None if sm is None else round(sm, 4),
                       "within_10pct": None if not em or sm is None else abs(sm - em) <= 0.10 * em}
        rec["n"] = int(g["race_id"].nunique())
        hh[tt] = rec
    return {"corr": out, "hhi": hh}


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def fit_fp_blend(pred, base, y) -> list[float]:
    """Least squares y ~ a + b1 * sim mean + b2 * baseline."""
    X = np.c_[np.ones(len(pred)), np.asarray(pred, float), np.asarray(base, float)]
    return [float(v) for v in np.linalg.lstsq(X, np.asarray(y, float), rcond=None)[0]]


def fit_led20_blend(p_sim, p_base, y, iters: int = 50, lam: float = 1e-3) -> list[float]:
    """Logistic regression of (laps led >= 20) on [1, logit sim, logit baseline] (Newton, tiny ridge)."""
    X = np.c_[np.ones(len(p_sim)), _logit(p_sim), _logit(p_base)]
    y = np.asarray(y, float)
    b = np.zeros(3)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None]) + lam * np.eye(3)
        b = b + np.linalg.solve(H, X.T @ (y - p) - lam * b)
    return [float(v) for v in b]


def apply_fp_blend(c, pred, base) -> np.ndarray:
    return c[0] + c[1] * np.asarray(pred, float) + c[2] * np.asarray(base, float)


def apply_led20_blend(c, p_sim, p_base) -> np.ndarray:
    return 1 / (1 + np.exp(-(c[0] + c[1] * _logit(p_sim) + c[2] * _logit(p_base))))


def stack(d: pd.DataFrame, min_races: int = BLEND_MIN_RACES) -> tuple[pd.DataFrame, dict]:
    """Walk-forward blends (W4a round 2): for each race, the DK-points blend and the
    laps-led >= 20 calibration are fitted on earlier races only (50/50 before
    `min_races`). The quantiles move with the projection. Returns the rows with
    proj_fp, q10/q50/q90 shifted, p_led20_cal, and the coefficients fitted on all rows
    (what production uses)."""
    d = d.sort_values(["date", "race_id"], kind="stable").reset_index(drop=True).copy()
    proj = 0.5 * d["pred_fp"] + 0.5 * d["base_fp"]
    pl = 0.5 * d["p_led20"] + 0.5 * d["base_led20"]
    proj, pl = proj.to_numpy(float).copy(), pl.to_numpy(float).copy()
    y_led = (d["actual_led"] >= LED20).astype(float).to_numpy()
    dates = d["date"].astype(str).to_numpy()
    for rid, date in d.drop_duplicates("race_id")[["race_id", "date"]].itertuples(index=False):
        prev = dates < str(date)
        if d.loc[prev, "race_id"].nunique() < min_races:
            continue
        cur = (d["race_id"] == rid).to_numpy()
        c = fit_fp_blend(d.loc[prev, "pred_fp"], d.loc[prev, "base_fp"], d.loc[prev, "actual_fp"])
        proj[cur] = apply_fp_blend(c, d.loc[cur, "pred_fp"], d.loc[cur, "base_fp"])
        cl = fit_led20_blend(d.loc[prev, "p_led20"], d.loc[prev, "base_led20"], y_led[prev])
        pl[cur] = apply_led20_blend(cl, d.loc[cur, "p_led20"], d.loc[cur, "base_led20"])
    shift = proj - d["pred_fp"].to_numpy(float)
    for q in ("q10", "q50", "q90"):
        d[q] = d[q] + shift
    d["proj_fp"], d["p_led20_cal"] = proj, pl
    full = {"fp": [round(v, 4) for v in fit_fp_blend(d["pred_fp"], d["base_fp"], d["actual_fp"])],
            "led20": [round(v, 4) for v in fit_led20_blend(d["p_led20"], d["base_led20"], y_led)],
            "n_rows": int(len(d)), "seasons": sorted(int(s) for s in d["season"].unique())}
    return d, full


def report(res: dict) -> dict:
    d, blend = stack(res["rows"])
    overall = metrics(d)
    by_tt = {tt: {**metrics(g), "targets": targets(metrics(g))} for tt, g in d.groupby("tt")}
    by_season = {int(s): metrics(g) for s, g in d.groupby("season")}
    return {"overall": {**overall, "targets": targets(overall)}, "by_track_type": by_tt, "by_season": by_season,
            "fidelity": fidelity(d, res["sims"]), "coefs": {str(k): v for k, v in res["coefs"].items()},
            "blend": blend}


def run_all(hist: pd.DataFrame, races: pd.DataFrame, seasons: list[int] | None = None, write: bool = True,
            out_root: Path | None = None, S: int = S_BT) -> dict:
    if seasons is None:
        have = sorted(int(s) for s in hist["season"].unique()) if len(hist) else []
        seasons = [s for s in have if s >= 2023]
    res = walk(hist, races, seasons, S=S)
    rep = {"version": 1, "sport": "NAS", "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "method": "walk-forward, pre-race info only (history before the race, weekend speeds, official grid)",
           "seasons": seasons, "S": S, **report(res),
           "notes": ["2022 is warm-up", "ownership uncalibrated (no NAS exports)"]}
    if write:
        from ..paths import paths
        root = paths("NAS", out_root).root if out_root is not None else paths("NAS").root
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / "audit.json.tmp"
        tmp.write_text(json.dumps(rep, indent=1, default=_js))
        tmp.replace(root / "audit.json")
    return rep


def _js(x):
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return str(x)


def main(argv=None) -> int:
    from . import data as D
    ap = argparse.ArgumentParser(description="NAS walk-forward backtest")
    ap.add_argument("--history", required=True)
    ap.add_argument("--out")
    ap.add_argument("--seasons", type=int, nargs="*")
    ap.add_argument("--S", type=int, default=S_BT)
    a = ap.parse_args(argv)
    hist, races = D.load_history(Path(a.history))
    rep = run_all(hist, races, a.seasons, write=bool(a.out), out_root=Path(a.out) if a.out else None, S=a.S)
    print(json.dumps({k: rep[k] for k in ("overall", "by_track_type", "fidelity")}, indent=1, default=_js))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
