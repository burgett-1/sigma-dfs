"""MMA job runner (W3.4), on the shared SportRunner.

history: chunked ESPN backfill (scoreboards, bout status, fight statistics; paced,
deadline-bounded), then the fighter-fight history. context: the card's ESPN
scoreboard (bouts, fighters, scheduled rounds, order, odds). project: per bout,
win probability (ESPN odds > OA-9 odds key > salary-implied, labelled
`odds_source`), method / round from history, volume rates, and a joint bout
simulation; per-fighter curves and a scenario bank per slate. DK fighters are
paired to ESPN bouts by name (or by an `A@B` Game Info); unpaired fighters are
left out (fail closed). Writes only under data/mma/.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from ... import health
from ...config import ET
from ...names import norm_name
from .. import bank as BK, slots
from ..base import SportRunner
from ..nfl.runner import _iso
from . import data as D
from . import model as M
from . import ownership as O
from . import sim as MS

log = logging.getLogger(__name__)
ODDS_KEY_ENV = "SIGMA_ODDS_KEY_INDIVIDUAL"     # OA-9 (not set: inert)
LOW_HISTORY_FIGHTS = 2


class MMARunner(SportRunner):
    sport = "MMA"
    no_slate_message = "No UFC card open on DraftKings in the next 7 days"
    opt_other_classics = 1
    attribution = D.ATTRIBUTION

    def __init__(self, data_dir=None, get_json=None, get_text=None):
        super().__init__(data_dir, get_json, get_text)
        self._scen: dict[str, np.ndarray] = {}      # dk_player_id -> S points
        self.odds_k = M.SALARY_K

    def load_history(self) -> pd.DataFrame:
        return D.load_history(self.P.history)

    def client(self, max_calls, deadline: float | None = None):
        get_ = self.get_json
        if get_ is None:
            from ...http import get_json as get_
        return D.Client(self.P.cache, get_json=get_, max_calls=max_calls, pace=self.pace, deadline=deadline,
                        clock=self.clock, sleep=self.sleep)

    def backfill_pending(self) -> bool:
        return bool((self.state().get("backfill") or {}).get("pending", 1))

    def history(self, now: datetime, max_calls: int | None = None, t_left: float | None = None) -> dict:
        end = (now.astimezone(ET) - timedelta(days=1)).date()
        start = end.replace(year=end.year - 2)
        if max_calls is not None:
            max_calls = min(max_calls, self.HISTORY_MAX_CALLS)
        client = self.client(max_calls, self.chunk_deadline(t_left))
        with health.scope(self.sport):
            try:
                res = D.backfill(client, start, end)
            except D.TooManyRequests:
                health.fail("ESPN MMA", "rate limited")
                return {"changed": False, "error": "rate limited"}
            t0 = self.clock()
            hist = D.build_history(D.Client(self.P.cache, max_calls=0), start, end)
            if len(hist):
                D.save_history(hist, self.P.history)
                self.hist = hist
            self.note_rebuild(self.clock() - t0)
            health.ok("ESPN MMA", f"{res['complete']}/{res['bouts']} bouts cached, {res['calls']} calls")
        st = self.state()
        st["backfill"] = {"bouts": res["bouts"], "complete": res["complete"],
                          "pending": res["bouts"] - res["complete"], "calls": res["calls"]}
        self._save(st)
        return {"changed": bool(res["calls"]), "calls": res["calls"]}

    def context(self, now: datetime) -> dict:
        self._ensure_slates(now)
        days = sorted({(s.start_utc or now).astimezone(ET).strftime("%Y%m%d") for s in self.slates.values()})
        get_ = self.get_json
        if get_ is None:
            from ...http import get_json as get_
        bouts = []
        with health.scope(self.sport):
            for d in days:
                try:
                    bouts += D.bouts(get_(D.SCOREBOARD_URL.format(ymd=d)))
                except Exception as e:  # noqa: BLE001
                    health.fail("ESPN UFC scoreboard", e)
            health.ok("ESPN UFC scoreboard", f"{len(bouts)} bouts")
            api = self._odds_api(now)
        ctx = {"bouts": bouts, "odds_api": api}
        changed = ctx != self.ctx
        self.ctx = ctx
        st = self.state()
        st["context"], st["context_at"] = _jsonable(ctx), _iso(now)
        self._save(st)
        return {"changed": changed}

    def _odds_api(self, now: datetime) -> dict:
        """OA-9: The Odds API h2h with the separate MMA/GOLF key, at most once per 24 h
        (about 2 calls per card). Inert (no request) when SIGMA_ODDS_KEY_INDIVIDUAL
        is not set."""
        key = os.environ.get(ODDS_KEY_ENV)
        st = self.state()
        cached = st.get("odds_api") or {}
        if not key:
            return {}
        last = cached.get("at")
        if last and now - datetime.fromisoformat(last) < timedelta(hours=24):
            return {tuple(k.split("|")): tuple(v) for k, v in (cached.get("pairs") or {}).items()}
        get_ = self.get_json
        if get_ is None:
            from ...http import get_json as get_
        try:
            pairs = D.odds_api_pairs(get_(D.ODDS_API_URL.format(key=key)))
            health.ok("Odds API (MMA)", f"{len(pairs)} bouts")
        except Exception as e:  # noqa: BLE001
            health.fail("Odds API (MMA)", e)
            return {}
        st["odds_api"] = {"at": _iso(now), "pairs": {"|".join(k): list(v) for k, v in pairs.items()}}
        self._save(st)
        return pairs

    # ── model ───────────────────────────────────────────────────────────────
    def model_rows(self, players: list[dict], now: datetime) -> tuple[dict, dict]:
        hist = self._ensure_history()
        F = M.Features(hist if hist is not None else D.frame([]), now.astimezone(ET).date().isoformat())
        pairs = pair_bouts(players, (self.ctx or {}).get("bouts") or [])
        # R1: fighters without an ESPN id (ESPN card missing or lagging) join history by name
        if hist is not None and len(hist):
            # N4: a name shared by several history ids needs a weight-class match, else low_history
            idx = D.name_index(hist)
            pairs = [tuple(({**x, "espn_id": D.join_name(idx, x["name"], (bt or {}).get("weight_class", ""))}
                            if not x.get("espn_id") else x) for x in (a, b)) + (bt, odds) for a, b, bt, odds in pairs]
        # salary-implied k, refitted on bouts with both odds and salaries (W3.0)
        fit = [(a["salary"], b["salary"], o[0]) for a, b, bt, o in pairs if o is not None]
        self.odds_k = M.refit_k(fit) if len(fit) >= 3 else M.SALARY_K
        S = int((self.cfg().get("projection") or {}).get("S", 20000))
        rng = np.random.default_rng(7)
        out, n_orders = {}, len(pairs)
        orders = sorted({bt.get("order", 0) for _, _, bt, _ in pairs})
        top2 = set(orders[-2:])
        self._scen = {}
        for a, b, bt, odds in pairs:
            api = (self.ctx or {}).get("odds_api") or {}
            key2 = (norm_name(a["name"]), norm_name(b["name"]))
            if odds is not None:
                p_a, src = odds[0], "market"
            elif key2 in api or key2[::-1] in api:
                pa_pb = api.get(key2) or tuple(reversed(api[key2[::-1]]))
                p_a, src = pa_pb[0], "market (Odds API)"
            else:
                p_a, src = M.salary_p(a["salary"], b["salary"], self.odds_k), "salary-implied"
            wc = bt.get("weight_class", "")
            par = M.bout_params(F, {"fighter_id": a.get("espn_id", "")}, {"fighter_id": b.get("espn_id", "")},
                                p_a, int(bt.get("sched_rounds") or 3), wc)
            res = MS.simulate_bout(par, S, rng)
            sm = MS.summarize(res)
            key = f"{a['name']} vs {b['name']}"
            for j, (p, o) in enumerate(((a, b), (b, a))):
                col = res["points"][:, j]
                info = sm["a" if j == 0 else "b"]
                low = F.n_fights(p.get("espn_id", "")) < LOW_HISTORY_FIGHTS
                r = {**p, **BK.curve(col, p.get("salary") or 0), **{k: round(v, 4) for k, v in info.items()},
                     "competition_id": key, "opp_dk": o["name"], "opp": o["name"], "bout": key,
                     "odds_source": src, "low_history": low, "has_history": not low, "main_event": int(bt.get("order", 0) in top2),
                     "sched_rounds": int(bt.get("sched_rounds") or 3), "weight_class": wc, "env_source": src}
                if (p.get("status") or "") == "OUT":
                    r.update(_out(p))
                out[p["dk_player_id"]] = r
                self._scen[p["dk_player_id"]] = col
        for p in players:
            if p["dk_player_id"] not in out:
                out[p["dk_player_id"]] = {**_out(p), "note": "unpaired (no bout found)"}
        unpaired = sum(1 for r in out.values() if r.get("note"))
        if unpaired:
            health.fail("MMA bout pairing", f"{unpaired} fighters without a bout left out")
        return out, {"bouts": n_orders, "salary_k": round(self.odds_k, 3), "low_data": False,
                     "odds_sources": sorted({r.get("odds_source") for r in out.values() if r.get("odds_source")})}

    def estimate(self, rows: list[dict], kind: str) -> None:
        O.estimate(rows, kind)

    def project(self, now: datetime) -> dict:
        res = super().project(now)
        K = int((self.cfg().get("projection") or {}).get("bank_K", 2000))
        rng = np.random.default_rng(13)
        for dg in list(self.rows):
            b = self.bank_for(dg)
            if b is not None:
                BK.write(self.P.root / "banks" / f"{dg}.json", BK.doc(dg, b[0], b[1], K, rng, BK.inputs_hash(b[0]), now))
        BK.prune(self.P.root / "banks", now=now, keep=set(self.rows))
        return res

    def bank_for(self, dg: int, kind: str = "classic", owner: bool = False):
        rows = self.rows.get(dg) or []
        keep = [r for r in rows if r["dk_player_id"] in self._scen and (r.get("proj") or 0) > 0]
        if not keep:
            return None
        return [int(r["draftable_id"]) for r in keep], np.stack([self._scen[r["dk_player_id"]] for r in keep], axis=1)

    def rules(self) -> dict:
        r = super().rules()
        # W4.1 (OA-5): registry-driven. DK allows opponent pairs; the legacy overlay pins max_per_game 1
        mpg = slots.spec(self.sport, "classic").max_per_game
        return {**r, "max_per_game": mpg} if mpg else r

    def extra_values(self, r: dict) -> list:
        f = lambda k: "" if r.get(k) is None else f"{float(r[k]):.4f}"   # noqa: E731
        return [r.get("bout") or "", f("p_win"), f("p_ko"), f("p_sub"), f("p_dec"), f("p_r1"), r.get("odds_source") or "",
                "1" if r.get("low_history") else "0"]

    def extra_public(self, r: dict) -> dict:
        return {k: r.get(k) for k in ("bout", "p_win", "p_ko", "p_sub", "p_dec", "p_r1", "p_quick", "odds_source",
                                      "low_history", "weight_class", "sched_rounds", "note")}

    def run_audit(self, now: datetime) -> dict:
        from . import backtest
        return backtest.run_all(self._ensure_history(), out_root=self.data_dir)


def _out(p: dict) -> dict:
    from ...distribution import U_SAMPLE
    return {**p, "mean": 0.0, "proj": 0.0, "q": [0.0] * len(U_SAMPLE), "std_dev": 0.0, "ceiling": 0.0, "floor": 0.0,
            "boom": 0.0, "bust": 0.0, "value": 0.0, "has_history": False, "env_source": "out", "p_win": None}


def _jsonable(ctx: dict) -> dict:
    return {"bouts": [{k: v for k, v in b.items() if k != "odds"} for b in ctx.get("bouts") or []]}



def pair_bouts(players: list[dict], bouts: list[dict]) -> list[tuple]:
    """(fighter a, fighter b, espn bout, de-vigged odds or None) for every DK pair.
    DK `A@B` pairs are kept; otherwise fighters are joined to ESPN bouts by name.
    A changed opponent in either source resets the bout (it is rebuilt here)."""
    by_name = {norm_name(p["name"]): p for p in players}
    out, used = [], set()
    for bt in bouts:
        fs = bt.get("fighters") or []
        if len(fs) != 2 or bt.get("completed"):
            continue
        a, b = by_name.get(norm_name(fs[0]["name"])), by_name.get(norm_name(fs[1]["name"]))
        if a is None or b is None or a["dk_player_id"] in used or b["dk_player_id"] in used:
            continue
        a = {**a, "espn_id": fs[0]["id"]}
        b = {**b, "espn_id": fs[1]["id"]}
        used |= {a["dk_player_id"], b["dk_player_id"]}
        out.append((a, b, bt, D.bout_odds(bt)))
    # DK-paired bouts ESPN doesn't list yet (late additions): keep with history-free priors
    by_game: dict = {}
    for p in players:
        if p["dk_player_id"] not in used and p.get("competition_id") and "@" in str(p["competition_id"]):
            by_game.setdefault(p["competition_id"], []).append(p)
    for key, ps in by_game.items():
        if len(ps) == 2:
            out.append((ps[0], ps[1], {"order": -1, "sched_rounds": 3, "weight_class": ""}, None))
    return out
