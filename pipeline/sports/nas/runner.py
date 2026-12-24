"""NAS (NASCAR Cup) job runner (W4.4), on the shared SportRunner.

history: chunked, paced backfill of the cf.nascar.com feeds (race lists, weekend
feeds, lap times, loopstats) -> nas/history/races.csv.gz + race_table.csv.gz.
context: per DK draft group, its Cup race (the race-list race nearest the group's
start, within 12 h; Game Info vs race name breaks a tie; Critic C1), then per
race the weekend feed (entry list, practice and qualifying speeds, the official
starting lineup once posted, results once final) and, within 72 h, the
Open-Meteo precipitation forecast at the track. A group with no race in the
window fails closed: "Not modelled (race not matched)". Duels, the All-Star
Open and the Clash are their own (exhibition) races.
project: strength model + race simulation; per driver mean / q-curve / P(win,
top 5, top 10) / E[led] / E[fastest] / P(DNF) / start, ownership (uncalibrated)
and the scenario bank (banks/{dg}.json).

Lifecycle per race (W4.4.5; the sport-level phase is the race of the next group to lock): posted -> pre_qualifying (E[start]) -> grid_set
(re-bank on a grid change) -> locked (scheduled start; no new outputs) -> final
(official results). A race not final 6 h after its start is "postponed": the
slate stays locked and a health note says so. No live scoring in 4a.
Groups whose drivers do not join their race's Cup entry list (< 90%, tested per
group) are "Not modelled (series)" (O'Reilly / Truck), with no projections (fail closed).
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ... import health
from ...config import ET
from ...names import norm_name
from ...sources import draftkings
from ...sources.draftkings import parse_dt
from .. import bank as BK
from .. import get, scoring
from ..base import SportRunner
from ..nfl.runner import _iso, _main_id
from . import data as D
from . import model as M
from . import ownership as O
from . import sim as NS

log = logging.getLogger(__name__)
MIN_JOIN = 0.9
POSTPONED_AFTER = timedelta(hours=6)
PRE_QUAL_WITHIN = timedelta(hours=72)
FORECAST_URL = ("https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                "&hourly=precipitation&timezone=UTC&start_date={d}&end_date={d}")
NOT_MODELLED = "Not modelled (series)"
NOT_MATCHED = "Not modelled (race not matched)"
MATCH_WINDOW = timedelta(hours=12)
FIELD_SIZE = 40          # Cup starting field (36 chartered cars + 4 open spots; W4.4.2)
CHARTER_RACES = 26       # chartered cars / full-time drivers: in >= 80% of the last 26 points races


def nas_season(now: datetime) -> int:
    return now.astimezone(ET).year


def p_short(precip_mm: float | None, reg: dict | None = None) -> float:
    """Rain-shortened-race probability from the forecast precipitation (mm) over
    the race window: logistic, registry NAS model.p_short {a, b}; 0 when unfitted."""
    ps = (get("NAS", reg).get("model") or {}).get("p_short")
    if not ps or precip_mm is None:
        return 0.0
    return float(1.0 / (1.0 + np.exp(-(ps["a"] + ps["b"] * float(precip_mm)))))


class NASRunner(SportRunner):
    sport = "NAS"
    no_slate_message = "No NASCAR Cup contest open on DraftKings in the next 5 days"
    opt_other_classics = 1
    attribution = D.ATTRIBUTION

    def __init__(self, data_dir=None, get_json=None, get_text=None):
        super().__init__(data_dir, get_json, get_text)
        self.ctxs: dict[str, dict] = {}            # race id -> context (Critic C1: one per matched race)
        self.group_race: dict[str, int | None] = {}  # draft group -> race id (None: not matched)
        self._info_used: dict[str, str] = {}       # draft group -> Game Info used for the match
        self._race_cache: dict = {}                # race id -> (rows by group, sim, group info)
        self._sims: dict = {}                      # race id -> {"res", "cols"}
        self._dg_rows: dict = {}
        self._group_info: dict = {}
        self._ctx_loaded = False

    # ── data ────────────────────────────────────────────────────────────────
    def load_history(self) -> pd.DataFrame:
        return D.load_history(self.P.history)[0]

    def race_table(self) -> pd.DataFrame:
        return D.load_history(self.P.history)[1]

    def client(self, max_calls, deadline: float | None = None):
        get_ = self.get_json
        if get_ is None:
            from ...http import get_json as get_
        return D.Client(self.P.cache, get_json=get_, max_calls=max_calls, pace=self.pace, deadline=deadline,
                        clock=self.clock, sleep=self.sleep)

    def backfill_pending(self) -> bool:
        return bool((self.state().get("backfill") or {}).get("pending", 1))

    def history(self, now: datetime, max_calls: int | None = None, t_left: float | None = None) -> dict:
        season = nas_season(now)
        seasons = list(range(D.FIRST_SEASON, season + 1))
        if max_calls is not None:
            max_calls = min(max_calls, self.HISTORY_MAX_CALLS)
        client = self.client(max_calls, self.chunk_deadline(t_left))
        with health.scope(self.sport):
            try:
                res = D.backfill(client, seasons, now)
            except D.TooManyRequests:
                health.fail("NASCAR feeds", "rate limited")
                return {"changed": False, "error": "rate limited"}
            t0 = self.clock()
            try:
                hist, races = D.build_history(D.Client(self.P.cache, max_calls=0), seasons,
                                              scoring.table_for("NAS"), now)
            except D.FeedChanged as e:
                health.fail("NASCAR feeds", f"feed changed: {e}")
                return {"changed": False, "error": str(e)}
            if len(hist):
                D.save_history(hist, races, self.P.history)
                self.hist = hist
            self.note_rebuild(self.clock() - t0)
            health.ok("NASCAR results", f"{res['complete']}/{res['races']} races cached, {res['calls']} calls")
        st = self.state()
        st["backfill"] = {"races": res["races"], "complete": res["complete"],
                          "pending": res["races"] - res["complete"], "calls": res["calls"]}
        self._save(st)
        return {"changed": bool(res["calls"]), "calls": res["calls"]}

    def context(self, now: datetime, reproject: bool = True) -> dict:
        """Per DK draft group (Critic C1): match each group to its Cup race (the
        race whose start is nearest the group's start, within 12 h; Game Info vs
        race name breaks a tie), then one context per matched race: entry list,
        weekend sessions, grid, results; weather within 72 h of the start."""
        get_ = self.get_json
        if get_ is None:
            from ...http import get_json as get_
        st = self.state()
        groups = st.get("groups") or {}
        prev = self._load_ctxs()
        prev_map = dict(self.group_race or st.get("group_race") or {})
        ctxs: dict[str, dict] = {}
        group_race: dict[str, int | None] = {}
        info_used: dict[str, str] = {}
        pending: set[str] = set()
        with health.scope(self.sport):
            try:
                starts = {dg: parse_dt(h.get("start_utc")) for dg, h in groups.items()}
                seasons = sorted({s.astimezone(ET).year for s in starts.values() if s}) or ([nas_season(now)] if groups else [])
                races: list[dict] = []
                for yr in seasons:
                    races += get_(D.RACE_LIST_URL.format(yr=yr)) or []
                by_id = {int(r["race_id"]): r for r in races if r.get("race_id") is not None}
                feeds: dict[int, dict] = {}

                def weekend(rid: int) -> dict:
                    if rid not in feeds:
                        race = by_id[rid]
                        season = int(race.get("race_season") or race_start(race.get("race_date"))[0].astimezone(ET).year)
                        feeds[rid] = get_(D.WEEKEND_URL.format(yr=season, race=rid)) or {}
                    return feeds[rid]

                for dg in groups:
                    info = self._game_info(int(dg))
                    info_used[dg] = info
                    old = prev_map.get(dg)
                    if old is not None and int(old) in by_id and self._group_locked(dg, now):
                        group_race[dg] = int(old)            # retest-2 N1: a locked group keeps its race
                        continue
                    cand = match_candidates(races, starts[dg], info) if starts[dg] else []
                    tied = same_time_ties(cand)
                    race = cand[0][1] if cand else None
                    if len(tied) > 1:                        # retest-2 N3: same-time tie -> entry-list overlap
                        drivers = {norm_name(p["name"]) for p in (self.slates.get(int(dg)).players
                                                                  if self.slates.get(int(dg)) else [])}
                        entries = {int(r["race_id"]): set(race_entry_names(weekend(int(r["race_id"])))) for r in tied}
                        race = resolve_tie(tied, drivers, entries)
                        if race is None:                     # retest-3 N5: an unresolved tie fails closed
                            if not drivers:
                                pending.add(dg)              # no slate yet: project() re-matches with the drivers
                            _note("NAS race match", f"group {dg}: {len(tied)} races at the same time and the entry "
                                                    f"lists do not tell them apart: {NOT_MATCHED}")
                            group_race[dg] = None
                            continue
                    group_race[dg] = int(race["race_id"]) if race else None
                    if race is None:
                        _note("NAS race match", f"group {dg}: no Cup race within 12 h of its start")
                for rid in sorted({r for r in group_race.values() if r is not None}):
                    race = by_id[rid]
                    lock = min(starts[dg] for dg, r in group_race.items() if r == rid)
                    ctx = race_context(race, weekend(rid), now, lock_utc=lock)
                    trk = M.load_tracks().get(str(ctx["track_id"])) or {}
                    if not trk:
                        _note("NAS tracks", f"unknown track id {ctx['track_id']}: typed intermediate")
                    if trk.get("lat") is not None and ctx.get("start_utc") and not ctx["final"] and \
                            _parse(ctx["start_utc"]) - now <= PRE_QUAL_WITHIN:
                        try:
                            fc = get_(FORECAST_URL.format(lat=trk["lat"], lon=trk["lon"],
                                                          d=ctx["start_utc"][:10]))
                            ctx["precip_mm"] = race_window_precip(fc, ctx["start_utc"])
                        except Exception as e:  # noqa: BLE001
                            _note("Open-Meteo", e)
                    ctxs[str(rid)] = ctx
                names = sorted({c.get("race_name") or "" for c in ctxs.values()})
                health.ok("NASCAR race", ", ".join(n for n in names if n) or "no race")
            except Exception as e:  # noqa: BLE001
                health.fail("NASCAR race", e)
                return {"changed": False, "error": str(e)}
        for c in ctxs.values():
            if c.get("postponed"):
                _note("NASCAR race", f"{c.get('race_name')}: postponed")
        grid_changed_races = [rid for rid, c in ctxs.items()
                              if c.get("grid") and (c.get("grid") or {}) != ((prev.get(rid) or {}).get("grid") or {})]
        changed = ctxs != prev or group_race != prev_map
        self.ctxs, self.group_race, self._info_used = ctxs, group_race, info_used
        self._match_pending = pending
        self._ctx_loaded = True
        self.ctx = self._primary_ctx(now)
        st = self.state()
        st["contexts"], st["group_race"], st["match_info"] = ctxs, group_race, info_used
        if pending:
            st["match_pending"] = sorted(pending)
        else:
            st.pop("match_pending", None)
        st["context"], st["context_at"] = self.ctx, _iso(now)
        self._save(st)
        live = {str(r) for dg, r in group_race.items() if r is not None and not self._group_locked(dg, now)}
        if reproject and any(rid in live for rid in grid_changed_races) and groups:
            self.project(now)                      # W4.4.5: a grid change re-banks
        return {"changed": changed, "grid_changed": bool(grid_changed_races), "group_race": group_race}

    def _game_info(self, dg: int) -> str:
        s = self.slates.get(dg)
        return " ".join(str(g.get("name") or "") for g in (s.games if s else [])).strip()

    def _load_ctxs(self) -> dict:
        if not self._ctx_loaded:                   # retest-2 N4: an empty dict is a real (unmatched) state
            self._ctx_loaded = True
            st = self.state()
            self.ctxs = dict(st.get("contexts") or {})
            self.group_race = dict(st.get("group_race") or {})
            self._info_used = dict(st.get("match_info") or {})
            self._match_pending = set(st.get("match_pending") or ())
        return dict(self.ctxs)

    # ── lifecycle (per race; the sport-level phase is the primary race's) ──
    def _group_start(self, dg) -> datetime | None:
        return parse_dt(((self.state().get("groups") or {}).get(str(dg)) or {}).get("start_utc"))

    def _group_locked(self, dg, now: datetime) -> bool:
        s = self._group_start(dg)
        return s is not None and s <= now

    def _race_locked(self, rid, now: datetime) -> bool:
        dgs = [dg for dg, r in (self.group_race or {}).items() if str(r) == str(rid)]
        return bool(dgs) and all(self._group_locked(dg, now) for dg in dgs)

    def _primary_group(self, now: datetime) -> str | None:
        """The next group to lock; once every group has locked, the last to lock."""
        starts = {dg: s for dg in (self.state().get("groups") or {}) if (s := self._group_start(dg))}
        if not starts:
            return None
        ahead = [dg for dg, s in starts.items() if s > now]
        return min(ahead, key=lambda d: (starts[d], d)) if ahead else max(starts, key=lambda d: (starts[d], d))

    def _primary_ctx(self, now: datetime) -> dict:
        self._load_ctxs()
        dg = self._primary_group(now)
        rid = (self.group_race or {}).get(dg) if dg is not None else None
        return dict(self.ctxs.get(str(rid)) or {}) if rid is not None else {}

    def race_phase(self, ctx: dict, now: datetime, locked: bool) -> str:
        if ctx.get("final"):
            return "final"
        if locked:
            return "postponed" if ctx.get("postponed") else "locked"
        if ctx.get("grid"):
            return "grid_set"
        start = _parse(ctx.get("start_utc"))
        if start is not None and start - now <= PRE_QUAL_WITHIN:
            return "pre_qualifying"
        return "posted"

    def phase(self, now: datetime) -> str:
        self._load_ctxs()
        dg = self._primary_group(now)
        rid = (self.group_race or {}).get(dg) if dg is not None else None
        ctx = self.ctxs.get(str(rid)) or {} if rid is not None else (self.ctx or {})
        return self.race_phase(ctx, now, self._race_locked(rid, now) if rid is not None else self._locked(now))

    def _locked(self, now: datetime) -> bool:
        """Every group has started (W4.4.5: no new outputs once the last race locks)."""
        groups = self.state().get("groups") or {}
        starts = [s for g in groups.values() if (s := _parse(g.get("start_utc")))]
        return bool(starts) and max(starts) <= now

    def status(self, now: datetime) -> dict:
        st = super().status(now)
        ph = self.phase(now)
        st["phase"] = ph
        if st.get("groups"):
            nxt = st.get("next_lock")
            if ph in ("locked", "postponed"):
                st["in_progress"] = True
                st["cadence_state"] = "in_progress"
            elif nxt is not None and (nxt - now) < timedelta(hours=3):
                st["cadence_state"] = "lock_lt_3h"
            elif ph == "grid_set":
                st["cadence_state"] = "grid_set"
            elif ph == "pre_qualifying" or (nxt is not None and nxt - now <= PRE_QUAL_WITHIN):
                st["cadence_state"] = "pre_qualifying"
            else:
                st["cadence_state"] = "lock_24_144h"
        return st

    def project(self, now: datetime) -> dict:
        if (self.state().get("groups") or {}) and self._locked(now):
            return {"changed": False, "skipped": "locked"}      # W4.4.5: no new outputs after lock
        self._load_ctxs()
        self._ensure_slates(now)
        groups = self.state().get("groups") or {}
        stale = [dg for dg in groups if int(dg) in self.slates and
                 (dg not in (self.group_race or {}) or dg in (getattr(self, "_match_pending", None) or ()) or
                  (self._info_used or {}).get(dg, "") != self._game_info(int(dg)))]
        if stale:
            self.context(now, reproject=False)               # a new group, or its Game Info arrived: re-match
        res = super().project(now)
        self._write_banks(now)
        return res

    # ── model ───────────────────────────────────────────────────────────────
    def entry_list(self, hist: pd.DataFrame | None, ctx: dict | None = None) -> dict[str, list]:
        """norm_name -> driver ids: the race's entry list when posted, else the
        drivers of the last 10 Cup races before the race date."""
        ctx = ctx if ctx is not None else (self.ctx or {})
        out: dict[str, list] = {}
        if ctx.get("entry"):
            for d in ctx["entry"]:
                out.setdefault(norm_name(d["name"]), []).append(int(d["driver_id"]))
            return out
        if hist is not None and len(hist):
            day = (ctx.get("start_utc") or "")[:10]
            prior = hist[hist["date"].astype(str) < day] if day else hist
            last = prior.drop_duplicates("race_id").sort_values("date")["race_id"].tail(10)
            for (n, did) in prior[prior["race_id"].isin(last)][["name", "driver_id"]].drop_duplicates().itertuples(index=False):
                ids = out.setdefault(norm_name(n), [])
                if int(did) not in ids:
                    ids.append(int(did))
        return out

    def model_rows(self, players: list[dict], now: datetime) -> tuple[dict, dict]:
        """One model per Cup race (Critic C1): each draft group uses its own race's
        context, and its own 90% Cup-join test. `players` is the union over the
        groups (status merged); slate_rows() hands each group its race's rows."""
        self._load_ctxs()
        hist = self._ensure_history()
        byid = {p["dk_player_id"]: p for p in players}
        dgs = [dg for dg in sorted(self.slates) if self.slates[dg].players and str(dg) in (self.state().get("groups") or {})]
        self._dg_rows, self._group_info = {}, {}
        races: dict[str, list[int]] = {}
        for dg in dgs:
            rid = (self.group_race or {}).get(str(dg))
            if rid is None or str(rid) not in self.ctxs:
                plist = [byid[p["dk_player_id"]] for p in self.slates[dg].players if p["dk_player_id"] in byid]
                self._dg_rows[dg] = {p["dk_player_id"]: _empty(p, NOT_MATCHED) for p in plist}
                self._group_info[dg] = {"race_id": None, "modelled": False, "note": NOT_MATCHED}
                _note("NAS race match", f"group {dg}: {NOT_MATCHED}")
                continue
            races.setdefault(str(rid), []).append(dg)
        for rid in list(races):                        # retest-3 N5: never merge two disjoint groups into one race
            bad = self._disjoint_groups(races[rid], self.ctxs[rid], hist)
            for dg in bad:
                plist = [byid[p["dk_player_id"]] for p in self.slates[dg].players if p["dk_player_id"] in byid]
                self._dg_rows[dg] = {p["dk_player_id"]: _empty(p, NOT_MATCHED) for p in plist}
                self._group_info[dg] = {"race_id": None, "modelled": False, "note": NOT_MATCHED}
                _note("NAS race match", f"group {dg}: shares no driver with another group on race {rid}: {NOT_MATCHED}")
            races[rid] = [dg for dg in races[rid] if dg not in bad]
            if not races[rid]:
                del races[rid]
        keep = {}
        for rid, rdgs in races.items():
            ctx = self.ctxs[rid]
            locked = self._race_locked(rid, now)
            cached = self._race_cache.get(rid)
            if locked and cached is not None and all(dg in cached[0] for dg in rdgs):
                keep[rid] = cached                           # locked race: no new outputs
            else:
                keep[rid] = self._model_race(ctx, rdgs, byid, hist, now, locked)
            rows_by_dg, sim, info = keep[rid]
            for dg in rdgs:
                self._dg_rows[dg] = rows_by_dg[dg]
                self._group_info[dg] = {**info[dg], "race_status": self.race_phase(ctx, now, locked)}
        self._race_cache = keep
        self._sims = {rid: v[1] for rid, v in keep.items() if v[1] is not None}
        # projections.json and meta.json follow the main slate (as its own/opt% do): its race's rows first
        prim = _main_id(draftkings.sort_slates([self.slates[dg] for dg in dgs])) if dgs else None
        order = ([int(prim)] if prim is not None and int(prim) in self._dg_rows else []) + \
                [dg for dg in dgs if str(dg) != str(prim)]
        out: dict = {}
        for dg in order:
            for pid, r in self._dg_rows.get(dg, {}).items():
                out.setdefault(pid, r)
        for p in players:
            out.setdefault(p["dk_player_id"], _empty(p, NOT_MATCHED))
        info = self._group_info.get(int(prim)) if prim is not None else None
        info = info or (next(iter(self._group_info.values())) if self._group_info else {"modelled": False, "note": NOT_MATCHED})
        if not info.get("modelled"):
            return out, {"modelled": False, "note": info.get("note") or NOT_MODELLED, "low_data": True}
        extras = {"modelled": True, "race": info.get("race_name"), "track_type": info.get("track_type"), "low_data": False,
                  "race_status": info.get("race_status"), "grid_set": info.get("grid_set"),
                  "ownership_calibrated": bool((self.cfg().get("ownership") or {}).get("calibrated")),
                  "limits": "Free NASCAR-feed model: finish skill, weekend speed, grid; ownership uncalibrated "
                            "(no NAS contest exports)."}
        return out, extras

    def _disjoint_groups(self, dgs: list[int], ctx: dict, hist) -> set:
        """Groups on one race that would join its (effective) entry list but share no
        driver with another such group: two different races landed on one (e.g. both
        Duels before their entry lists post). They fail closed (retest-3 N5)."""
        if len(dgs) < 2:
            return set()
        entry = self.entry_list(hist, ctx)
        names = {}
        for dg in dgs:
            ps = self.slates[dg].players
            if ps and len(D.join_names([p["name"] for p in ps], entry)) / len(ps) >= MIN_JOIN:
                names[dg] = {norm_name(p["name"]) for p in ps}
        return {a for a in names for b in names if a != b and not (names[a] & names[b])}

    def _model_race(self, ctx: dict, dgs: list[int], byid: dict, hist, now: datetime, locked: bool):
        """({dg: {pid: row}}, sim or None, {dg: group info}) for one race."""
        entry = self.entry_list(hist, ctx)
        have_hist = hist is not None and len(hist) > 0
        plist = {dg: [byid[p["dk_player_id"]] for p in self.slates[dg].players if p["dk_player_id"] in byid] for dg in dgs}
        ok = []
        for dg in dgs:
            j = D.join_names([p["name"] for p in plist[dg]], entry)
            if plist[dg] and have_hist and len(j) / len(plist[dg]) >= MIN_JOIN:
                ok.append(dg)
        tracks = M.load_tracks()
        tt = M.track_type(ctx.get("track_id", 0), tracks) if ctx.get("track_id") else "intermediate"
        base_info = {"race_id": ctx.get("race_id"), "race_name": ctx.get("race_name"), "laps": ctx.get("laps"),
                     "exhibition": not ctx.get("points_race", True), "track_type": tt,
                     "race_status": self.race_phase(ctx, now, locked), "grid_set": bool(ctx.get("grid")),
                     "start_utc": ctx.get("start_utc"), "start_source": ctx.get("start_source")}
        rows_by_dg = {dg: {p["dk_player_id"]: _empty(p, NOT_MODELLED) for p in plist[dg]} for dg in dgs if dg not in ok}
        info = {dg: {**base_info, "modelled": False, "note": NOT_MODELLED} for dg in dgs if dg not in ok}
        if not ok:
            return rows_by_dg, None, info
        seen, players = set(), []
        for p in byid.values():                       # the union's order (one group: the slate's order)
            if p["dk_player_id"] not in seen and any(p["dk_player_id"] in {q["dk_player_id"] for q in plist[dg]} for dg in ok):
                seen.add(p["dk_player_id"])
                players.append(p)
        rows, sim = self._simulate(ctx, players, entry, hist, tt, now, locked)
        fs = sim.get("field") or {}
        for dg in ok:
            rows_by_dg[dg] = {p["dk_player_id"]: rows[p["dk_player_id"]] for p in plist[dg]}
            info[dg] = {**base_info, "modelled": True, "note": "",
                        **({"entrants": fs["entrants"], "field_size": fs["field_size"]} if fs else {})}
        return rows_by_dg, sim, info

    def _simulate(self, ctx: dict, players: list[dict], entry: dict, hist, tt: str, now: datetime, locked: bool):
        out = {}
        joined = D.join_names([p["name"] for p in players], entry)
        tracks = M.load_tracks()
        date = (ctx.get("start_utc") or now.isoformat())[:10]
        prm = M.load_params()
        field, rows_in = build_field(hist, self.race_table(), [(p, joined.get(p["name"])) for p in players],
                                     ctx, tt, date, prm, tracks)
        S = int((self.cfg().get("projection") or {}).get("S", 20000))
        laps = int(ctx.get("laps") or 267)
        fs = field_status(ctx, field, hist, date)
        res = NS.simulate(field, S, np.random.default_rng(_seed(ctx)), laps, tt, prm[tt],
                          p_short=p_short(ctx.get("precip_mm")), open_spots=fs["open_spots"] if fs else None)
        p_led20 = apply_blends(res, prm.get("blend") or {}, hist, [f["driver_id"] for f in field], tt, date, tracks)
        sm = NS.summary(res)
        p_start = res["qualified"].mean(axis=0)
        grid = bool(ctx.get("grid"))
        cols = {}
        for j, p in enumerate(rows_in):
            col = res["points"][:, j]
            q = res["qualified"][:, j]
            e_start = float(res["start"][q, j].mean()) if q.any() else 0.0
            e_fin = float(res["finish"][q, j].mean()) if q.any() else 0.0
            r = {**p, **BK.curve(col, p.get("salary") or 0), "driver_id": field[j]["driver_id"],
                 "start": int(field[j]["start"]) if grid else round(e_start, 1),
                 "start_basis": "grid" if grid else "E[start]", "e_finish": round(e_fin, 2),
                 "p_win": round(float(sm["p_win"][j]), 4), "p_top5": round(float(sm["p_top5"][j]), 4),
                 "p_top10": round(float(sm["p_top10"][j]), 4), "e_led": round(float(sm["e_led"][j]), 2),
                 "e_fast": round(float(sm["e_fast"][j]), 2), "p_dnf": round(float(sm["p_dnf"][j]), 4),
                 "p_led20": round(float(p_led20[j]), 4), "p_start": round(float(p_start[j]), 4),
                 "pd_upside": round(max(0.0, (e_start if not grid else field[j]["start"]) - e_fin), 2),
                 "track_type": tt, "modelled": True, "low_history": field[j]["low_history"],
                 "has_history": not field[j]["low_history"], "env_source": "Cup race sim (NASCAR feeds)"}
            # NAS points are right-skewed (dominators): the projection is the mean, not the median
            r["proj"] = r["mean"]
            r["value"] = round(r["mean"] / (p["salary"] / 1000.0), 3) if p.get("salary") else 0.0
            if field[j].get("p_qual", 1.0) <= 0 or (p.get("status") or "") == "OUT":
                r.update(_empty(p, "Not starting"))
                r["play_prob"] = 0.0
            out[p["dk_player_id"]] = r
            cols[p["dk_player_id"]] = j
        for p in players:
            out.setdefault(p["dk_player_id"], _empty(p, "Not in the Cup entry list"))
        unmatched = [p["name"] for p in players if p["name"] not in joined]
        if unmatched:
            _note("NAS joins", f"{ctx.get('race_name')}: unmatched: {', '.join(sorted(unmatched))}")
        return out, {"res": res, "cols": cols, "field": fs}

    def slate_rows(self, s, base_rows: dict) -> dict:
        return (self._dg_rows or {}).get(s.draft_group_id) or base_rows

    def _slate_meta(self, s, srows, now, main_id) -> dict:
        m = super()._slate_meta(s, srows, now, main_id)
        info = (self._group_info or {}).get(s.draft_group_id)
        if info is not None:
            m["nas"] = {k: info.get(k) for k in ("race_id", "race_name", "laps", "exhibition", "track_type",
                                                  "race_status", "grid_set", "modelled", "note")}
            if info.get("entrants"):                 # W4.4.2: open entries still racing for the last spots
                m["nas"].update(entrants=info["entrants"], field_size=info["field_size"])
        return m

    def estimate(self, rows: list[dict], kind: str) -> None:
        O.estimate(rows, kind)

    def _write_banks(self, now: datetime) -> None:
        if not self._sims:
            return
        K = int((self.cfg().get("projection") or {}).get("bank_K", 2000))
        for dg, rows in self.rows.items():
            b = self.bank_for(dg)
            if b is None:
                continue
            ids, scen = b
            rng = np.random.default_rng(11)                  # per group: a group's bank never depends on another's
            BK.write(self.P.root / "banks" / f"{dg}.json", BK.doc(dg, ids, scen, K, rng, BK.inputs_hash(ids), now))
        BK.prune(self.P.root / "banks", now=now, keep=set(self.rows))

    def bank_for(self, dg: int, kind: str = "classic", owner: bool = False):
        rows = self.rows.get(dg)
        rid = (self.group_race or {}).get(str(dg))
        sim = (self._sims or {}).get(str(rid)) if rid is not None else None
        if not rows or sim is None or not (self._group_info.get(dg) or {}).get("modelled"):
            return None
        cols = sim["cols"]
        sel = [r for r in rows if r.get("dk_player_id") in cols and (r.get("proj") or 0) > 0]
        if not sel:
            return None
        return [int(r["draftable_id"]) for r in sel], sim["res"]["points"][:, [cols[r["dk_player_id"]] for r in sel]]

    def extra_values(self, r: dict) -> list:
        f = lambda k: "" if r.get(k) is None else f"{float(r[k]):.4f}"   # noqa: E731
        return ["" if r.get("start") is None else str(r.get("start")), r.get("start_basis") or "", f("p_win"),
                f("p_top5"), f("p_top10"), f("e_led"), f("e_fast"), f("p_dnf"), f("pd_upside"), r.get("track_type") or "",
                "1" if r.get("modelled") else "0", f("p_start")]

    def extra_public(self, r: dict) -> dict:
        return {k: r.get(k) for k in ("start", "start_basis", "p_win", "p_top5", "p_top10", "e_led", "e_fast",
                                      "p_dnf", "p_led20", "pd_upside", "track_type", "low_history", "modelled", "note",
                                      "p_start")}

    def run_audit(self, now: datetime) -> dict:
        from . import backtest
        return backtest.run_all(self._ensure_history(), self.race_table(), out_root=self.data_dir)


# ── helpers ─────────────────────────────────────────────────────────────────
def apply_blends(res: dict, blend: dict, hist: pd.DataFrame, driver_ids: list, tt: str, date: str,
                 tracks: dict) -> np.ndarray:
    """W4a round 2: move each driver's simulated DK points so their mean is the
    backtested blend a + b1 * sim mean + b2 * baseline (registry NAS.model.blend.fp;
    only scenarios where he starts move, so the bank, quantiles and mean stay one
    distribution), and calibrate P(laps led >= 20) with blend.led20. Returns P(led >= 20)."""
    from . import backtest as B
    p_sim = (res["led"] >= B.LED20).mean(axis=0)
    if not blend or hist is None or not len(hist):
        return p_sim
    prior = M.add_track_type(hist[hist["date"].astype(str) < date], tracks)
    base = B.baselines(prior, pd.DataFrame({"driver_id": driver_ids}), tt)
    if blend.get("fp"):
        q = res["qualified"].astype(float)
        pq = np.maximum(q.mean(axis=0), 0.05)
        mean = res["points"].mean(axis=0)
        delta = (B.apply_fp_blend(blend["fp"], mean, base["base_fp"].to_numpy(float)) - mean) / pq
        res["points"] = res["points"] + q * delta[None, :]
    if blend.get("led20"):
        return B.apply_led20_blend(blend["led20"], p_sim, base["base_led20"].to_numpy(float))
    return p_sim


def _parse(s) -> datetime | None:
    if not s:
        return None
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _empty(p: dict, note: str) -> dict:
    from ...distribution import U_SAMPLE
    return {**p, "mean": 0.0, "proj": 0.0, "q": [0.0] * len(U_SAMPLE), "std_dev": 0.0, "ceiling": 0.0, "floor": 0.0,
            "boom": 0.0, "bust": 0.0, "value": 0.0, "modelled": False, "note": note, "has_history": False,
            "env_source": note, "p_win": None, "p_top5": None, "p_top10": None, "e_led": None, "e_fast": None,
            "p_dnf": None, "start": None, "start_basis": "", "track_type": ""}


def _seed(ctx: dict | None) -> int:
    return int(str((ctx or {}).get("race_id") or "1")[-6:] or 1)


def race_start(raw) -> tuple[datetime | None, bool]:
    """(UTC start, placeholder) from a NASCAR feed time. Only a naive time is
    Eastern (the feeds' local convention); an explicit `Z` or UTC offset is
    respected (Critic follow-up 6). A naive 00:00:00 is the feeds' placeholder
    for an unscheduled start time."""
    s = str(raw or "").strip()
    if not s:
        return None, False
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None, False
    if d.tzinfo is None:
        return d.replace(tzinfo=ET).astimezone(timezone.utc), (d.hour, d.minute, d.second) == (0, 0, 0)
    return d.astimezone(timezone.utc), False


def next_race(races: list[dict], now: datetime) -> dict | None:
    """The first Cup race (points or exhibition) whose start is not more than a
    day in the past. Kept for tools; the runner matches races per DK group
    (match_race)."""
    cand = []
    for r in races or []:
        d, _ = race_start(r.get("race_date"))
        if d is not None and d >= now - timedelta(days=1):
            cand.append((d, r))
    return min(cand, key=lambda x: x[0])[1] if cand else None


_STOP = {"at", "the", "of", "presented", "by"}


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(s or "").lower())) - _STOP


def _race_dist(r: dict, group_start: datetime) -> float | None:
    """Seconds from the group's start to the nearer of the race's `race_date` and
    `date_scheduled` (retest-2 N1: NASCAR moves race_date to the run date after a
    postponement; date_scheduled keeps the original, which is when DK's contests
    lock). A 00:00 placeholder counts as 0 on the same Eastern date. None: neither
    time is within MATCH_WINDOW."""
    gday = group_start.astimezone(ET).date()
    best = None
    for raw in (r.get("race_date"), r.get("date_scheduled")):
        st, ph = race_start(raw)
        if st is None:
            continue
        if ph:
            d = 0.0 if st.astimezone(ET).date() == gday else None
        else:
            d = abs((st - group_start).total_seconds())
            d = d if d <= MATCH_WINDOW.total_seconds() else None
        if d is not None and (best is None or d < best):
            best = d
    return best


def match_candidates(races: list[dict], group_start: datetime, game_info: str = "") -> list[tuple[float, dict]]:
    """[(distance, race)] still in contention after the window and the Game Info
    rule, nearest first (race id breaks exact ties)."""
    if group_start is None:
        return []
    cand = [(d, r) for r in races or [] if (d := _race_dist(r, group_start)) is not None]
    if len(cand) > 1 and game_info:
        g = _tokens(game_info)
        score = {id(r): len(g & _tokens(r.get("race_name"))) for _, r in cand}
        best = max(score.values())
        if best > 0:
            cand = [(d, r) for d, r in cand if score[id(r)] == best]
    return sorted(cand, key=lambda x: (x[0], int(x[1].get("race_id") or 0)))


def same_time_ties(cand: list[tuple[float, dict]]) -> list[dict]:
    """The candidates tied with the nearest one (same distance to within a minute)."""
    if not cand:
        return []
    return [r for d, r in cand if d - cand[0][0] < 60.0]


def match_race(races: list[dict], group_start: datetime, game_info: str = "",
               drivers: set | None = None, entries: dict | None = None) -> dict | None:
    """The Cup race of one DK draft group (Critic C1): the race whose start (the
    nearer of race_date and date_scheduled) is nearest the group's start, within
    MATCH_WINDOW. A race list time that is a 00:00 placeholder matches a group on
    the same Eastern date. When two or more races fall in the window (Duel 1 /
    Duel 2, All-Star Open / All-Star Race), the one whose name shares the most
    words with the group's Game Info wins, then the nearest start; races still
    tied at the same time (the 2024 list gives both Duels 19:00) go to the race
    whose entry list holds the most of the group's drivers (`drivers`: normalised
    names; `entries`: race id -> normalised names), then the lowest race id.
    None: no race in the window (fail closed)."""
    cand = match_candidates(races, group_start, game_info)
    if not cand:
        return None
    tied = same_time_ties(cand)
    if len(tied) > 1 and drivers and entries:
        ov = {int(r["race_id"]): len(set(drivers) & set(entries.get(int(r["race_id"])) or ())) for r in tied}
        if max(ov.values()) > 0:
            return max(tied, key=lambda r: (ov[int(r["race_id"])], -int(r["race_id"])))
    return cand[0][1]


def resolve_tie(tied: list[dict], drivers: set, entries: dict) -> dict | None:
    """Retest-3 N5: of races tied at the same time, the one whose entry list holds
    strictly the most of the group's drivers. None (fail closed): no drivers, no
    overlap (e.g. the Duel entry lists are not posted yet), or a tie on overlap."""
    if not drivers:
        return None
    ov = sorted(((len(set(drivers) & set(entries.get(int(r["race_id"])) or ())), r) for r in tied),
                key=lambda x: -x[0])
    if ov[0][0] == 0 or (len(ov) > 1 and ov[1][0] == ov[0][0]):
        return None
    return ov[0][1]


def race_entry_names(weekend: dict) -> list[str]:
    """Normalised driver names on a weekend feed's entry list (race results, then sessions)."""
    wr = ((weekend or {}).get("weekend_race") or [{}])[0] or {}
    out = [norm_name(x.get("driver_fullname", "")) for x in wr.get("results") or []]
    for run in (weekend or {}).get("weekend_runs") or []:
        out += [norm_name(x.get("driver_name", "")) for x in run.get("results") or []]
    return [n for n in out if n]


def race_context(race: dict, weekend: dict, now: datetime, lock_utc: datetime | None = None) -> dict:
    """Context for one race from its race-list row and weekend feed. The grid is
    set once the weekend feed's results carry starting positions (the official
    starting lineup); results are final once laps are completed and finishing
    positions posted after the start. When the feed's start time is a 00:00
    placeholder, the DK lock (`lock_utc`, the group's start) is the start for
    the postponed rule and the forecast window."""
    wr = (weekend.get("weekend_race") or [{}])[0] or {}
    res = wr.get("results") or []
    start, src = None, "feed"
    for raw in (wr.get("race_date"), race.get("race_date")):
        st, ph = race_start(raw)
        if st is not None and not ph:
            start = st
            break
        if st is not None and start is None:
            start, src = st, "placeholder"
    if (start is None or src == "placeholder") and lock_utc is not None:
        start, src = lock_utc.astimezone(timezone.utc), "dk_lock"
    entry, seen = [], set()
    for x in res:
        did = int(x.get("driver_id") or 0)
        if did and did not in seen:
            seen.add(did)
            entry.append({"driver_id": did, "name": x.get("driver_fullname", ""), "car": x.get("car_number", ""),
                          "team": str(x.get("team_name") or x.get("team_id") or ""),   # organisation; team_id is per car
                          "start": int(x.get("starting_position") or 0)})
    for run in weekend.get("weekend_runs") or []:
        for x in run.get("results") or []:
            did = int(x.get("driver_id") or 0)
            if did and did not in seen:
                seen.add(did)
                entry.append({"driver_id": did, "name": x.get("driver_name", ""), "car": x.get("car_number", ""),
                              "team": "", "start": 0})
    grid = {str(e["driver_id"]): e["start"] for e in entry if e["start"] > 0}
    grid_set = len(grid) >= max(20, int(0.9 * len(res))) if res else False
    final = bool(res) and start is not None and now > start and any(int(x.get("laps_completed") or 0) > 0 for x in res)
    prac = D._session_ranks(weekend.get("weekend_runs"), 1)
    qual = D._session_ranks(weekend.get("weekend_runs"), 2)
    return {"race_id": int(race["race_id"]), "season": int(race.get("race_season") or 0),
            "race_name": str(race.get("race_name", "")).strip(), "track_id": int(race.get("track_id") or 0),
            "track_name": race.get("track_name", ""), "laps": int(race.get("scheduled_laps") or 0),
            "points_race": int(race.get("race_type_id") or 0) == 1,
            "start_utc": start.isoformat() if start else None, "start_source": src, "entry": entry,
            "grid": grid if grid_set else {}, "final": final,
            "postponed": bool(start and not final and
                              now > min(start, lock_utc.astimezone(timezone.utc) if lock_utc else start) + POSTPONED_AFTER),
            "practice": {str(k): v[1] for k, v in prac.items()}, "qualifying": {str(k): v[1] for k, v in qual.items()}}


def race_window_precip(fc: dict, start_utc: str, hours: int = 4) -> float | None:
    h = (fc or {}).get("hourly") or {}
    t, p = h.get("time") or [], h.get("precipitation") or []
    s = _parse(start_utc)
    if not t or s is None:
        return None
    tot = 0.0
    for ti, pi in zip(t, p):
        d = _parse(ti)
        if d and s <= d < s + timedelta(hours=hours) and pi is not None:
            tot += float(pi)
    return round(tot, 2)


def build_field(hist: pd.DataFrame, races: pd.DataFrame, pairs: list[tuple[dict, int | None]], ctx: dict, tt: str,
                date: str, prm: dict, tracks: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Sim field rows for the joined drivers (pre-race information only)."""
    st = M.strength(hist, before=date, tracks=tracks)
    hz = M.hazards(hist, before=date, tracks=tracks)
    cp = M.caution_params(races, before=date, tracks=tracks) if races is not None and len(races) else {}
    if tt in cp:
        prm[tt] = {**prm[tt], **cp[tt]}
    if tt in hz["types"]:
        prm[tt] = {**prm[tt], "wreck_lambda": hz["types"][tt]["wreck_lambda"], "wreck_p": hz["types"][tt]["wreck_p"]}
    c = np.array(prm["coefs"].get(tt) or [1.0, 0.3, 0.1, 0.1, 0.3], dtype=float)
    c = np.r_[c, np.zeros(max(0, 5 - len(c)))]
    qc = np.array(prm.get("q_coefs") or [1.0, 0.3], dtype=float)
    sel = [(p, did) for p, did in pairs if did is not None]
    grid = ctx.get("grid") or {}
    prac = {int(k): v for k, v in (ctx.get("practice") or {}).items()}
    qual = {int(k): v for k, v in (ctx.get("qualifying") or {}).items()}
    teams = {int(e["driver_id"]): e.get("team") for e in ctx.get("entry") or []}
    cars = {int(e["driver_id"]): e.get("car") for e in ctx.get("entry") or []}
    last_team = hist.sort_values("date").groupby("driver_id")["team_name"].last().to_dict() if len(hist) else {}
    zp = M.zscore(pd.Series([prac.get(int(d), np.nan) for _, d in sel], dtype=float), positive=True)
    zq = M.zscore(pd.Series([qual.get(int(d), np.nan) for _, d in sel], dtype=float), positive=True)
    prior = hist[hist["date"].astype(str) < date] if len(hist) else hist
    arp = M.arp_score(prior, [int(d) for _, d in sel])
    rk = M._rookie(st)
    t_hz = hz["types"].get(tt) or {"p_solo": 0.03, "p_mech": 0.02}
    field, rows = [], []
    for j, (p, did) in enumerate(sel):
        th = M.theta_for(st, did, tt, rk)
        start = int(grid.get(str(did), 0)) if grid else 0
        nonstarter = bool(grid) and start == 0
        field.append({"driver_id": int(did), "u": float(c[0] * th + c[2] * zp.iloc[j] + c[3] * zq.iloc[j] + c[4] * arp.iloc[j]),
                      "q_u": float(qc[0] * th + qc[1] * zp.iloc[j]), "start": start if grid else None,
                      "q_open": float(qc[0] * th + qc[1] * zp.iloc[j] + zq.iloc[j]),
                      "team": str(teams.get(int(did)) or last_team.get(did) or f"_{did}"),
                      "p_qual": 0.0 if nonstarter else 1.0,
                      "p_solo": float(t_hz["p_solo"]) * hz["mult"].get(did, 1.0), "p_mech": float(t_hz["p_mech"]),
                      "low_history": int((st.get(did) or {}).get("n", 0)) < 5,
                      "car": str(cars.get(int(did)) or "")})
        rows.append(p)
    prm[tt]["beta"] = float(c[1])
    return field, rows


def charters(hist: pd.DataFrame, date: str) -> tuple[set, set]:
    """(car numbers, driver ids) that ran >= 80% of the last CHARTER_RACES points
    races before `date`: the chartered cars, and the full-time drivers (a charter
    often moves to a new car number over the winter, so either marks a charter)."""
    if hist is None or not len(hist):
        return set(), set()
    prior = hist[hist["date"].astype(str) < date]
    last = prior.drop_duplicates("race_id").sort_values("date")["race_id"].tail(CHARTER_RACES)
    if not len(last):
        return set(), set()
    pr = prior[prior["race_id"].isin(last)]
    need = 0.8 * len(last)
    cars = pr.groupby(pr["car"].astype(str))["race_id"].nunique()
    drv = pr.groupby("driver_id")["race_id"].nunique()
    return set(cars[cars >= need].index), {int(d) for d in drv[drv >= need].index}


def load_charters() -> dict[int, set]:
    """season -> chartered car numbers from the hand-maintained nas/charters.json
    (retest 3); a season not in the file uses the history heuristic (charters())."""
    p = Path(__file__).with_name("charters.json")
    try:
        doc = json.loads(p.read_text()) if p.exists() else {}
    except ValueError as e:
        _note("NAS charters", f"charters.json unreadable ({e}): heuristic used")
        return {}
    return {int(k): {_car(c) for c in (v.get("cars") or [])} for k, v in (doc.get("seasons") or {}).items()}


def _car(c) -> str:
    """A car number as NASCAR shows it, without padding or the feed's open-car '*' (leading zeros kept: 01 != 1)."""
    return str(c or "").strip().lstrip("*")


def field_status(ctx: dict, field: list[dict], hist: pd.DataFrame, date: str) -> dict | None:
    """W4.4.2 before the starting lineup posts: when the entry list holds more cars
    than FIELD_SIZE, mark each field row open and return {entrants, field_size,
    charters, open_spots}; the sim then samples which open entries make the field.
    Charters: the season's list in nas/charters.json when present, else the history
    heuristic (a charter by car number or by a full-time driver). Retest-3 N7: if
    more charters than FIELD_SIZE are counted, the weakest (q_open) beyond the field
    are treated as open, so no scenario starts more than FIELD_SIZE cars.
    None: grid set, or no excess."""
    if ctx.get("grid"):
        return None
    entry = ctx.get("entry") or []
    n = max(len(entry), len(field))
    if n <= FIELD_SIZE:
        return None
    season = int(ctx.get("season") or 0) or int(str(date)[:4])
    listed = load_charters().get(season)
    if listed is not None:
        is_ch = lambda did, car: _car(car) in listed      # noqa: E731
    else:
        c_cars, c_drv = charters(hist, date)
        is_ch = lambda did, car: str(car or "") in c_cars or int(did) in c_drv      # noqa: E731
    n_ch = sum(1 for e in entry if is_ch(e["driver_id"], e.get("car"))) if entry else \
        sum(1 for f in field if is_ch(f["driver_id"], f.get("car")))
    for f in field:
        f["open"] = not is_ch(f["driver_id"], f.get("car"))
    if n_ch > FIELD_SIZE:
        ch = [f for f in field if not f["open"]]
        keep = max(FIELD_SIZE - (n_ch - len(ch)), 0)       # charters on the entry list but not on DK take spots too
        ch.sort(key=lambda f: float(f.get("q_open", f.get("q_u", f.get("u", 0.0)))), reverse=True)
        for f in ch[keep:]:
            f["open"] = True
        _note("NAS field", f"{ctx.get('race_name') or date}: {n_ch} cars counted as chartered for {FIELD_SIZE} spots "
                           f"({'charters.json' if listed is not None else 'heuristic'}); the weakest "
                           f"{n_ch - FIELD_SIZE} treated as open")
        n_ch = FIELD_SIZE
    return {"entrants": n, "field_size": FIELD_SIZE, "charters": n_ch, "open_spots": max(FIELD_SIZE - n_ch, 0)}


def _note(source: str, detail) -> None:
    """A health note (health.py has ok / fail only; it is protected): recorded as
    ok with the note text, so the source shows but does not fail the sport."""
    health.ok(source, f"note: {detail}")
