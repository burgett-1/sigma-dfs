"""GOLF job runner (W3.5), on the shared SportRunner.

history: chunked backfill of ESPN PGA TOUR leaderboards (paced, deadline-bounded),
then the golfer-round history. context: the current ESPN event (field, tee times,
waves, hole pars, live leaderboard state). project: skill model + hole-by-hole
tournament simulation; per golfer mean / q-curve / P(cut, top-10, top-20, win)
and a scenario bank per slate (banks/{dg}.json). live: during play windows,
refresh the leaderboard, re-run the conditional simulation, write LiveFP /
GameProgress and re-bank. Non-PGA-TOUR groups (no ESPN PGA event joins) are
listed as "Not modelled (thin data)" with no projections (fail closed).
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from ... import health
from ...config import ET
from ...names import norm_name
from .. import bank as BK
from .. import get
from ..base import SportRunner
from ..nfl.runner import _iso, _read_json, _write_json
from . import data as D
from . import model as M
from . import ownership as O
from . import sim as GS

log = logging.getLogger(__name__)
MIN_JOIN = 0.5               # share of DK golfers joined to the ESPN PGA field for the group to be modelled
PLAY_WINDOW_BEFORE = timedelta(minutes=15)
PLAY_WINDOW_AFTER = timedelta(hours=5)


def golf_season(now: datetime) -> int:
    return now.astimezone(ET).year


class GolfRunner(SportRunner):
    sport = "GOLF"
    no_slate_message = "No PGA TOUR contest open on DraftKings in the next 5 days"
    opt_other_classics = 1
    attribution = D.ATTRIBUTION
    blank_columns = tuple(c for c in SportRunner.blank_columns if c not in ("LiveFP", "GameProgress"))

    def __init__(self, data_dir=None, get_json=None, get_text=None):
        super().__init__(data_dir, get_json, get_text)
        self.scen: dict[int, tuple] = {}         # dg -> (draftable ids, S x P)

    # ── data ────────────────────────────────────────────────────────────────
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
        season = golf_season(now)
        if max_calls is not None:
            max_calls = min(max_calls, self.HISTORY_MAX_CALLS)
        client = self.client(max_calls, self.chunk_deadline(t_left))
        with health.scope(self.sport):
            try:
                res = D.backfill(client, [season - 1, season], now)
            except D.TooManyRequests:
                health.fail("ESPN golf", "rate limited")
                return {"changed": False, "error": "rate limited"}
            t0 = self.clock()
            hist = D.build_history(D.Client(self.P.cache, max_calls=0), [season - 1, season])
            if len(hist):
                D.save_history(hist, self.P.history)
                self.hist = hist
            self.note_rebuild(self.clock() - t0)
            health.ok("ESPN golf leaderboards", f"{res['complete']}/{res['events']} events cached, {res['calls']} calls")
        st = self.state()
        st["backfill"] = {"events": res["events"], "complete": res["complete"],
                          "pending": res["events"] - res["complete"], "calls": res["calls"]}
        self._save(st)
        return {"changed": bool(res["calls"]), "calls": res["calls"]}

    def context(self, now: datetime) -> dict:
        """The current ESPN PGA event: field, tee times, waves, pars, live state."""
        get_ = self.get_json
        if get_ is None:
            from ...http import get_json as get_
        ctx = {}
        with health.scope(self.sport):
            try:
                board = get_(D.SCOREBOARD_URL.format(ymd=now.astimezone(ET).strftime("%Y%m%d")))
                evs = board.get("events") or []
                if evs:
                    eid = str(evs[0]["id"])
                    lb = get_(D.LEADERBOARD_URL.format(event=eid))
                    ctx = event_context(lb)
                health.ok("ESPN golf event", ctx.get("event_name") or "no event")
            except Exception as e:  # noqa: BLE001
                health.fail("ESPN golf event", e)
                return {"changed": False, "error": str(e)}
        changed = ctx != self.ctx
        self.ctx = ctx
        st = self.state()
        st["context"], st["context_at"] = ctx, _iso(now)
        self._save(st)
        return {"changed": changed}

    # ── model ───────────────────────────────────────────────────────────────
    def model_rows(self, players: list[dict], now: datetime) -> tuple[dict, dict]:
        """Per-player rows for every DK golfer (all slates share one field)."""
        ctx = self.ctx or {}
        field = ctx.get("field") or {}
        out, joined = {}, []
        for p in players:
            g = field.get(norm_name(p["name"]))
            if g:
                joined.append((p, g))
        modelled = bool(players) and len(joined) / len(players) >= MIN_JOIN and ctx.get("tour") == "PGA TOUR"
        if not modelled:
            for p in players:
                out[p["dk_player_id"]] = _empty(p, "Not modelled (thin data)")
            return out, {"modelled": False, "note": get("GOLF").get("tours", {}).get("not_modelled_note"),
                         "low_data": True}
        hist = self._ensure_history()
        skills = M.fit(hist, before=ctx.get("start_date")) if hist is not None and len(hist) else {}
        fld = M.field_skills([{"golfer_id": g["golfer_id"], "salary": p["salary"], "wave_r1": g.get("wave_r1", ""),
                               "dk_player_id": p["dk_player_id"]} for p, g in joined], skills)
        self._field = fld
        S = int((self.cfg().get("projection") or {}).get("S", 5000))
        level, level_src = M.course_level(hist, ctx.get("course", ""), ctx.get("start_date"), skills) \
            if hist is not None and len(hist) else (0.5, "default")
        par = int(ctx.get("par", 72))
        rule = GS.cut_rule(ctx.get("event_name", ""), len(fld))
        pc, _ = M.prior_cut(hist, ctx.get("event_name", ""), ctx.get("start_date")) if hist is not None and len(hist) \
            else (None, "none")
        if pc is not None and rule is not None:
            # F5: move the scoring level so the simulated cut meets the blend with the event's prior cut
            probe = GS.simulate(fld, min(S, 1000), np.random.default_rng(_seed(ctx) + 7), par_total=par,
                                pars=ctx.get("hole_pars"), event_name=ctx.get("event_name", ""), level=level)
            sc = M.sim_cut(probe["strokes"], rule, par)
            if sc is not None:
                level += (1 - M.CUT_BLEND) * (pc - sc) / 2.0
        state = ctx.get("state") or None
        sim_level = level
        if state:
            # live: once rounds are in, their field-adjusted scoring re-centres the rest (F5)
            sk = {f["golfer_id"]: f["skill"] for f in fld}
            adj = [v - par + sk[g] for g, st in state.items() if g in sk for v in (st.get("done") or {}).values()]
            if adj:
                sim_level = M.LIVE_LEVEL_W * float(np.mean(adj)) + (1 - M.LIVE_LEVEL_W) * level
        self._level = sim_level
        res = GS.simulate(fld, S, np.random.default_rng(_seed(ctx)), par_total=par,
                          pars=ctx.get("hole_pars"), event_name=ctx.get("event_name", ""),
                          state=state, level=sim_level)
        self._cut_projection = M.sim_cut(res["strokes"], rule, par)
        self._res = res
        form = _form(hist, ctx.get("start_date"))
        for j, (p, g) in enumerate(joined):
            col = res["points"][:, j]
            r = {**p, **BK.curve(col, p.get("salary") or 0), "golfer_id": g["golfer_id"],
                 "p_cut": round(float(res["p_cut"][j]), 4), "p_top10": round(float(res["p_top10"][j]), 4),
                 "p_top20": round(float(res["p_top20"][j]), 4), "p_win": round(float(res["p_win"][j]), 4),
                 "wave_r1": g.get("wave_r1", ""), "tee_r1": g.get("tee_r1", ""), "skill": round(fld[j]["skill"], 3),
                 "low_history": fld[j]["low_history"], "has_history": not fld[j]["low_history"],
                 "form": form.get(g["golfer_id"], 0.5), "modelled": True, "env_source": "skill model (ESPN rounds)",
                 "live_fp": g.get("live_fp"), "progress": g.get("progress")}
            if (p.get("status") or "") in ("OUT",) or g.get("wd"):
                r.update(_empty(p, "WD"))
            out[p["dk_player_id"]] = r
        self._cols = {g["golfer_id"]: j for j, (_, g) in enumerate(joined)}
        for p in players:
            out.setdefault(p["dk_player_id"], _empty(p, "Not in the ESPN field"))
        return out, {"modelled": True, "event": ctx.get("event_name"), "low_data": True,
                     "projected_cut": None if self._cut_projection is None else round(self._cut_projection, 1),
                     "event_status": {"pre": "upcoming", "in": "live", "post": "final"}.get(ctx.get("status"), "upcoming"),
                     "round": ctx.get("round"),
                     "limits": "Free ESPN-based skill model: no strokes-gained categories or course fit; "
                               "thin data for golfers with little PGA TOUR history; hole outcomes use default rates."}

    def estimate(self, rows: list[dict], kind: str) -> None:
        O.estimate(rows, kind)

    def project(self, now: datetime) -> dict:
        res = super().project(now)
        self._write_banks(now)
        return res

    def _write_banks(self, now: datetime) -> None:
        if getattr(self, "_res", None) is None:
            return
        K = int((self.cfg().get("projection") or {}).get("bank_K", 2000))
        rng = np.random.default_rng(11)
        for dg, rows in self.rows.items():
            b = self._slate_bank(dg, rows)
            if b is None:
                continue
            ids, scen = b
            BK.write(self.P.root / "banks" / f"{dg}.json", BK.doc(dg, ids, scen, K, rng, BK.inputs_hash(ids), now))
        BK.prune(self.P.root / "banks", now=now, keep=set(self.rows))

    def _slate_bank(self, dg: int, rows: list[dict]):
        res = getattr(self, "_res", None)
        if res is None:
            return None
        s = self.slates.get(dg)
        if s is not None and s.kind == "single_round":
            res = self._single_round(dg)
            if res is None:
                return None
        cols = getattr(self, "_cols", {})
        ids = [int(r["draftable_id"]) for r in rows if r.get("golfer_id") in cols and r.get("proj", 0) > 0]
        idx = [cols[r["golfer_id"]] for r in rows if r.get("golfer_id") in cols and r.get("proj", 0) > 0]
        if not ids:
            return None
        return ids, res["points"][:, idx]

    def _single_round(self, dg: int):
        s = self.slates.get(dg)
        m = re.search(r"R(?:ound)?\s*([1-4])", s.name or "") if s else None
        rnd = int(m.group(1)) if m else int((self.ctx or {}).get("round", 1) or 1)
        S = int((self.cfg().get("projection") or {}).get("S", 5000))
        return GS.simulate(self._field, S, np.random.default_rng(_seed(self.ctx) + rnd), par_total=self.ctx.get("par", 72),
                           pars=self.ctx.get("hole_pars"), kind="single_round", rounds=(rnd,),
                           level=getattr(self, "_level", None))

    def bank_for(self, dg: int, kind: str = "classic", owner: bool = False):
        rows = self.rows.get(dg)
        if not rows:
            return None
        return self._slate_bank(dg, rows)

    def extra_values(self, r: dict) -> list:
        f = lambda k: "" if r.get(k) is None else f"{float(r[k]):.4f}"   # noqa: E731
        return [f("p_cut"), f("p_top10"), f("p_top20"), f("p_win"), r.get("wave_r1") or "", r.get("tee_r1") or "",
                "1" if r.get("modelled") else "0"]

    def extra_public(self, r: dict) -> dict:
        return {k: r.get(k) for k in ("p_cut", "p_top10", "p_top20", "p_win", "wave_r1", "tee_r1", "low_history",
                                      "modelled", "note")}

    def status(self, now: datetime) -> dict:
        """Golf events run four days: a started group stays in progress while ESPN
        says the event is live, or for 4.5 days after its first tee."""
        st = super().status(now)
        if st.get("groups") and not st.get("in_progress"):
            groups = list((self.state().get("groups") or {}).values())
            from ...sources import draftkings
            starts = [d for g in groups if (d := draftkings.parse_dt(g.get("start_utc")))]
            live = (self.ctx or {}).get("status") == "in"
            st["in_progress"] = live or any(s <= now < s + timedelta(days=4, hours=12) for s in starts)
        return st

    # ── live (W3.5.4) ───────────────────────────────────────────────────────
    def in_play_window(self, now: datetime) -> bool:
        """first tee of the day - 15 min .. last tee of the day + 5 h, while ESPN says the event is live."""
        st = (self.ctx or {})
        if st.get("status") != "in":
            return False
        tees = [datetime.fromisoformat(t.replace("Z", "+00:00")) for t in st.get("tee_times") or []]
        day = [t for t in tees if t.astimezone(ET).date() == now.astimezone(ET).date()]
        return bool(day) and min(day) - PLAY_WINDOW_BEFORE <= now <= max(day) + PLAY_WINDOW_AFTER

    def live(self, now: datetime) -> dict:
        """Leaderboard refresh + conditional re-simulation + re-bank (play windows only)."""
        if not self.in_play_window(now):
            return {"changed": False, "skipped": "outside play window"}
        self.context(now)
        return self.project(now)

    def run_audit(self, now: datetime) -> dict:
        from . import backtest
        hist = self._ensure_history()
        season = golf_season(now)
        return backtest.run_all(hist, [s for s in (season - 1, season) if (hist["season"] == s).any()],
                                out_root=self.data_dir)


# ── helpers ─────────────────────────────────────────────────────────────────
def _empty(p: dict, note: str) -> dict:
    from ...distribution import U_SAMPLE
    return {**p, "mean": 0.0, "proj": 0.0, "q": [0.0] * len(U_SAMPLE), "std_dev": 0.0, "ceiling": 0.0, "floor": 0.0,
            "boom": 0.0, "bust": 0.0, "value": 0.0, "modelled": False, "note": note, "has_history": False,
            "env_source": note, "p_cut": None, "p_top10": None, "p_top20": None, "p_win": None}


def _seed(ctx: dict | None) -> int:
    return int(str((ctx or {}).get("event_id") or "1")[-6:] or 1)


def _form(hist: pd.DataFrame | None, before: str | None) -> dict:
    """Mean finish percentile (1 = won) over each golfer's last 4 events."""
    if hist is None or not len(hist):
        return {}
    h = hist if before is None else hist[hist["date"].astype(str) < before]
    ev = h.drop_duplicates(["event_id", "golfer_id"]).copy()
    ev["pct"] = np.where(ev["finish_pos"] > 0, 1 - ev["finish_pos"] / ev["n_field"].clip(lower=1), 0.0)
    return ev.sort_values("date").groupby("golfer_id")["pct"].apply(lambda s: float(s.tail(4).mean())).to_dict()


def event_context(lb: dict) -> dict:
    """Field (by normalised name), waves, tee times, pars and live state from a
    leaderboard response."""
    ev = (lb.get("events") or [{}])[0]
    comp = (ev.get("competitions") or [{}])[0]
    rows = D.event_rows(lb, int((ev.get("date") or "2026")[:4]))
    r1 = {r["golfer_id"]: r for r in rows if r["round"] == 1}
    st_type = ((ev.get("status") or {}).get("type") or {})
    field, state, tee_days = {}, {}, set()
    cs = D.courses(lb)
    host = next((c for c in cs if c.get("host")), cs[0] if cs else {})
    par = int(host.get("shotsToPar") or 72)
    for g in comp.get("competitors") or []:
        gid = str(g.get("id"))
        name = (g.get("athlete") or {}).get("displayName", "")
        st = g.get("status") or {}
        ls = [l for l in g.get("linescores") or [] if l.get("period")]
        tee1 = next((l.get("teeTime") for l in ls if l.get("period") == 1), "") or ""
        for l in ls:
            if l.get("teeTime"):
                tee_days.add(l["teeTime"])
        done = {int(l["period"]): float(l["value"]) for l in ls
                if l.get("value") is not None and int(l["period"]) < int(st.get("period") or 0)}
        thru = int(st.get("thru") or 0)
        cur = None
        if st_type.get("state") == "in" and 0 < thru < 18:
            cur_par = (st.get("detail") or "")
            m = re.match(r"([+-]?\d+|E)", str(cur_par))
            total = 0 if not m or m.group(1) == "E" else int(m.group(1))       # ESPN: tournament to par
            to_par = total - sum(v - par for v in done.values())               # this round so far
            cur = (int(st.get("period") or 1), thru, to_par)
        tname = ((st.get("type") or {}).get("name") or "")
        live_fp = progress = None
        if st_type.get("state") in ("in", "post") and (done or cur):
            # estimated: ESPN has no hole-by-hole scores, so completed holes count as
            # birdies / bogeys for the strokes under / over par and pars for the rest
            pc = np.array([13, 8, 3, 0.5, -0.5, -1], dtype=float)
            live_fp = float(sum(GS._est_points(np.array([v - par]), np.array([18]), pc)[0] for v in done.values()))
            holes = 18 * len(done)
            if cur:
                live_fp += float(GS._est_points(np.array([cur[2]]), np.array([cur[1]]), pc)[0])
                holes += cur[1]
            progress = round(min(1.0, holes / 72.0), 3)
        field[norm_name(name)] = {"golfer_id": gid, "name": name, "wave_r1": (r1.get(gid) or {}).get("wave", ""),
                                  "tee_r1": tee1, "wd": "WD" in tname.upper(),
                                  "live_fp": None if live_fp is None else round(live_fp, 2), "progress": progress}
        if st_type.get("state") == "in" and (done or cur):
            state[gid] = {"done": done, "cur": cur, "cut": False if tname == "STATUS_CUT" else None}
    return {"event_id": str(ev.get("id")), "event_name": ev.get("name", ""), "tour": "PGA TOUR",
            "course": host.get("name", ""),
            "start_date": (ev.get("date") or "")[:10], "par": par, "hole_pars": D.hole_pars(lb),
            "status": st_type.get("state", "pre"), "round": int(((ev.get("status") or {}).get("period")) or 1),
            "field": field, "state": state, "tee_times": sorted(tee_days)}
