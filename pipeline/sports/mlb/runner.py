"""MLB job runner (W4.14, W4b.2 #2), on the shared SportRunner (pipeline/sports/base.py).

Classic only (LD-1). The match key is the game, not the team or the day:
- salaries: each DK group's games (`Game Info`: AWY@HOM date time ET) are mapped to
  StatsAPI gamePks once, when the CSV is first read (or changes): same ET date, same
  teams, the nearest scheduled start within +-90 min; a tie or no candidate is
  unmatched. `state.group_games[dg] = {game key: gamePk}` is never recomputed from the
  clock after lock (a rain delay moves `gameDate`; DK's time drives lock).
  Fails closed: an unmatched game's players are excluded and named in health; < 90%
  matched -> "Not modelled (games not matched)"; all spring training / exhibition ->
  "Not modelled (spring training)"; a CSV whose slot set is not classic -> "Not
  modelled (slot set mismatch)". A group that is not modelled publishes nothing.
- context: per gamePk (shared by every group with that game): status, probable SPs,
  confirmed lineups, park, roof, forecast weather at DK's start, p_ppd.
- project: per (player, gamePk); each group's rows come from its own games only
  (`slate_rows`, the 4a hook), so a doubleheader split keeps both rows.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from ... import health
from ...config import ET
from ...names import norm_name
from ...sources import draftkings
from ..base import SportRunner
from ..nfl.runner import _iso, _read_json, _write_json
from . import data as D
from . import model as M

log = logging.getLogger(__name__)
MATCH_WINDOW = timedelta(minutes=90)
MATCH_MIN_SHARE = 0.90
NOT_MODELLED = {"not_matched": "Not modelled (games not matched)", "spring": "Not modelled (spring training)",
                "slot_set": "Not modelled (slot set mismatch)"}
CLASSIC_SLOTS = {"P", "C", "1B", "2B", "3B", "SS", "OF"}
SCHEDULE_TTL = timedelta(minutes=10)
WEATHER_TTL = timedelta(minutes=60)
WEATHER_TTL_FAR = timedelta(minutes=120)
# C4B-1 (Critic, Wave 4b): the publish gate and the production self-backfill of the two prior seasons
HISTORY_READY = 0.95                 # prior two seasons' Final regular-season games in history: publish at >= 95%
HISTORY_BUILDING = "Not modelled (history building: {pct}%)"
PRIOR_SEASON_GAMES = 2430            # A4BS-4: the displayed-% placeholder for a season not yet scheduled
PRIOR_SEASON_FLOOR = 2025            # 2024 is never fetched in production (lead decision, Wave 4c: dev/backtest only)
PRESEASON_FROM = "02-15"             # the history job may run before the season window from this day (ET)
PRIOR_BACKFILL_CAP = 4960            # hard stop: the W4.8 MLB backfill row (~4,960 for 2025-26)
BOX_RETRIES = 2                      # a boxscore that fails this many times is skipped (listed in state)
# A4BS-1 (W4b-7): the cap counts every request sent, failed ones too; reached before the backfill is
# done, the gate stays closed with this message (owner approval needed for more requests)
HISTORY_BUDGET_REACHED = "MLB history incomplete: request budget reached (owner approval needed)"


def game_key(competition_id: str, start_utc: datetime | None) -> str:
    """DK's game identity inside a group: 'AWY@HOM MM/DD/YYYY hh:mmPM ET'."""
    if start_utc is None:
        return f"{competition_id} ?"
    return f"{competition_id} {start_utc.astimezone(ET).strftime('%m/%d/%Y %I:%M%p')} ET"


def map_games(dk_games: list[dict], sched: list[dict]) -> dict[str, int | None]:
    """{game key: gamePk or None} (W4b.2 #2). Same ET date and teams, nearest scheduled
    start within +-90 min; a tie (two candidates equally near) or no candidate -> None."""
    out: dict[str, int | None] = {}
    for g in dk_games:
        key = game_key(g.get("competition_id", ""), g.get("start_utc"))
        st = g.get("start_utc")
        away, home = g.get("away"), g.get("home")
        if st is None:
            out[key] = None
            continue
        day = st.astimezone(ET).date().isoformat()
        cands = []
        for s in sched:
            gd = s.get("game_date_utc")
            if s.get("away") != away or s.get("home") != home or gd is None:
                continue
            if (s.get("date") or gd.astimezone(ET).date().isoformat()) != day:
                continue
            d = abs((gd - st).total_seconds())
            if d <= MATCH_WINDOW.total_seconds():
                cands.append((d, int(s.get("game_number") or 1), int(s["game_pk"])))
        cands.sort()
        if not cands or (len(cands) > 1 and cands[0][0] == cands[1][0] and cands[0][1] == cands[1][1]):
            out[key] = None
        elif len(cands) > 1 and cands[0][0] == cands[1][0]:
            out[key] = cands[0][2]                        # equally near: gameNumber breaks the tie
        else:
            out[key] = cands[0][2]
    return out


def group_status(mapping: dict, sched_by_pk: dict) -> str:
    vals = list(mapping.values())
    if not vals:
        return "not_matched"
    matched = [pk for pk in vals if pk is not None]
    if matched and all((sched_by_pk.get(pk) or {}).get("game_type") not in ("R", "F", "D", "L", "W") for pk in matched):
        return "spring"
    return "ok" if len(matched) / len(vals) >= MATCH_MIN_SHARE else "not_matched"


def _sig(s) -> str:
    keys = sorted(game_key(g.get("competition_id", ""), g.get("start_utc")) for g in s.games)
    return hashlib.sha1(json.dumps(keys).encode()).hexdigest()[:16]


def _ser(g: dict) -> dict:
    return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in g.items()}


def _de(g: dict) -> dict:
    out = dict(g)
    out["game_date_utc"] = D.parse_dt(g.get("game_date_utc"))
    return out


def weather_text(wx: dict | None, roof: str, park: str | None) -> str:
    """The park and weather chip text (W4.14.8): "dome", or "<temp>F" + wind out / in (mph,
    toward centre field; approximate bearings) for open-air and retractable parks. No commas."""
    if roof == "dome":
        return "dome"
    wx = wx or {}
    t = wx.get("temp_f")
    parts = [] if t is None else [f"{float(t):.0f}F"]
    info = D.park_info(park) or {}
    w = M.wind_out(wx.get("wind_mph"), wx.get("wind_dir"), info.get("cf_bearing"))
    if w is not None and abs(w) >= 3:
        parts.append(f"wind {'out' if w > 0 else 'in'} {abs(w):.0f} mph")
    elif wx.get("wind_mph") is not None:
        parts.append(f"wind {float(wx['wind_mph']):.0f} mph")
    if roof == "retractable":
        parts.append("roof TBD")
    return " ".join(parts)


def live_games(doc: dict | None) -> list[dict]:
    """A hydrated schedule (probablePitcher, lineups) -> game dicts with the probable SPs
    and confirmed lineups per team (DK codes). StatsAPI shape: teams.<side>.probablePitcher
    {id, fullName}; lineups.{homePlayers, awayPlayers}: [{id, fullName}] in batting order
    (absent until posted). Shapes re-checked by the March live check (LD-5)."""
    out = []
    by_pk = {}
    for d in (doc or {}).get("dates") or []:
        for g in d.get("games") or []:
            by_pk[int(g["gamePk"])] = g
    for g in D.schedule_games(doc):
        raw = by_pk.get(g["game_pk"]) or {}
        tm = raw.get("teams") or {}
        lu = raw.get("lineups") or {}
        prob, lineups = {}, {}
        for side in ("away", "home"):
            team = g[side]
            pp = (tm.get(side) or {}).get("probablePitcher") or {}
            if pp.get("id"):
                prob[team] = {"id": int(pp["id"]), "name": pp.get("fullName", "")}
            players = lu.get(f"{side}Players") or []
            if len(players) >= 9:
                lineups[team] = [{"id": int(p["id"]), "name": p.get("fullName", "")} for p in players[:9]]
        out.append({**g, "probable": prob, "lineups": lineups})
    return out


class MLBRunner(SportRunner):
    sport = "MLB"
    no_slate_message = "No MLB slate open on DraftKings today"
    opt_other_classics = 2
    attribution = D.ATTRIBUTION
    rules_extra: dict = {"max_per_team": 10}

    def __init__(self, data_dir=None, get_json=None, get_text=None):
        super().__init__(data_dir, get_json, get_text)
        self._dg_rows: dict[int, dict] = {}
        self._sched: dict[str, dict] = {}           # ET day -> {"at", "games"} (hydrated schedule)
        self._wx: dict[str, dict] = {}              # park -> {"at", "frame"}
        self.hands: dict | None = None
        self.schedule_hist: pd.DataFrame | None = None
        self.games_hist: pd.DataFrame | None = None

    # ── network ─────────────────────────────────────────────────────────────
    def _get(self, url: str):
        get = self.get_json
        if get is None:
            from ...http import get_json_once as get     # A4BS-5: one counted call = one attempt
        return get(url)

    def _schedule_day(self, day: str, now: datetime, force: bool = False) -> list[dict]:
        hit = self._sched.get(day)
        if hit and not force and now - hit["at"] < SCHEDULE_TTL:
            return hit["games"]
        try:
            doc = self._get(D.LIVE_SCHEDULE_URL.format(day=day))
            if not D.valid_schedule(doc):
                raise D.FeedChanged("schedule without dates")
            games = live_games(doc)
            self._sched[day] = {"at": now, "games": games}
            health.ok("MLB schedule", f"{len(games)} games on {day}")
        except Exception as e:  # noqa: BLE001
            health.fail("MLB schedule", e)
            if hit:
                return hit["games"]
            st = (self.state().get("schedule") or {}).get(day)
            return [_de(g) for g in st] if st else []
        st = self.state()
        sch = st.setdefault("schedule", {})
        sch[day] = [_ser({k: v for k, v in g.items()}) for g in games]
        for old in sorted(sch)[:-4]:
            sch.pop(old, None)
        self._save(st)
        return games

    # ── salaries: group -> gamePk mapping (computed once per CSV) ────────────
    def salaries(self, now: datetime, ttl_s: float | None = 900.0) -> dict:
        res = super().salaries(now, ttl_s)
        st = self.state()
        gg = st.setdefault("group_games", {})
        groups = st.get("groups") or {}
        for dg, s in list(self.slates.items()):
            rec = gg.get(str(dg)) or {}
            sig = _sig(s)
            if rec.get("sig") != sig:
                days = sorted({g["start_utc"].astimezone(ET).date().isoformat() for g in s.games if g.get("start_utc")})
                sched = [g for d in days for g in self._schedule_day(d, now)]
                mapping = map_games(s.games, sched)
                by_pk = {g["game_pk"]: g for g in sched}
                status = self._slot_status(s) or group_status(mapping, by_pk)
                rec = {"sig": sig, "map": mapping, "status": status, "mapped_at": now.isoformat(),
                       "game_types": {str(pk): (by_pk.get(pk) or {}).get("game_type") for pk in mapping.values() if pk}}
                gg[str(dg)] = rec
                res["changed"] = True
            self._apply_mapping(dg, s, rec, groups.get(str(dg)))
        for dg in list(gg):
            if dg not in groups:
                gg.pop(dg)
        st["groups"] = groups
        self._save(st)
        return res

    def _slot_status(self, s) -> str | None:
        """The CSV's slot set must be classic (P C 1B 2B 3B SS OF); a mismatch fails closed."""
        if s.kind != "classic":
            return "slot_set"
        seen = {x for p in s.players for x in str(p.get("position", "")).split("/")}
        if not seen or not seen <= CLASSIC_SLOTS or int((s.excluded or {}).get("eligibility", 0)) > len(s.players):
            return "slot_set"
        return None

    def _apply_mapping(self, dg: int, s, rec: dict, header: dict | None) -> None:
        status = rec.get("status")
        if status != "ok":
            self.slates.pop(dg, None)
            self.rows.pop(dg, None)
            if header is not None:
                header.update(modelled=False, note=NOT_MODELLED.get(status, status))
            health.fail(f"MLB group {dg}", NOT_MODELLED.get(status, status))
            return
        mapping = rec.get("map") or {}
        bad = sorted(k for k, v in mapping.items() if v is None)
        if bad:
            keep = {game_key(g.get("competition_id", ""), g.get("start_utc")) for g in s.games} - set(bad)
            n0 = len(s.players)
            s.players = [p for p in s.players if game_key(p.get("competition_id", ""), p.get("start_utc")) in keep]
            s.games = [g for g in s.games if game_key(g.get("competition_id", ""), g.get("start_utc")) in keep]
            s.excluded = {**(s.excluded or {}), "game_unmatched": n0 - len(s.players)}
            health.fail(f"MLB group {dg}", f"games not matched to StatsAPI (players excluded): {', '.join(bad)}")
        if header is not None:
            header.update(modelled=True, note=None, unmatched=bad)

    def _ensure_slates(self, now: datetime) -> None:
        st = self.state()
        groups = st.get("groups") or {}
        gg = st.get("group_games") or {}
        want = [dg for dg in groups if (gg.get(dg) or {}).get("status", "ok") == "ok"]
        if want and any(int(dg) not in self.slates for dg in want):
            self.salaries(now, ttl_s=10 * 365 * 86400.0)

    def pk_for(self, dg: int, p: dict, gg: dict | None = None) -> int | None:
        gg = self.state().get("group_games") or {} if gg is None else gg
        rec = (gg.get(str(dg)) or {}).get("map") or {}
        return rec.get(game_key(p.get("competition_id", ""), p.get("start_utc")))

    # ── context per gamePk ──────────────────────────────────────────────────
    def context(self, now: datetime) -> dict:
        self._ensure_slates(now)
        st = self.state()
        gg = st.get("group_games") or {}
        dk_start: dict[int, datetime] = {}
        for dg, s in self.slates.items():
            mp = (gg.get(str(dg)) or {}).get("map") or {}
            for g in s.games:
                pk = mp.get(game_key(g.get("competition_id", ""), g.get("start_utc")))
                if pk:
                    dk_start[int(pk)] = g["start_utc"]
        days = sorted({d.astimezone(ET).date().isoformat() for d in dk_start.values()})
        ctx: dict[str, dict] = {}
        with health.scope(self.sport):
            sched = {g["game_pk"]: g for d in days for g in self._schedule_day(d, now, force=True)}
            ppd = self._ppd()
            for pk, start in dk_start.items():
                g = sched.get(pk)
                if g is None:
                    continue
                park = D.park_for(g.get("venue", ""), g.get("home"), g.get("season"))
                info = D.park_info(park) or {}
                roof = info.get("roof", "")
                wx = self._weather(park, info, start, now) if roof in ("open", "retractable") else \
                    {"temp_f": None, "wind_mph": None, "wind_dir": None, "precip_mm": None}
                postponed = g.get("status_code") in D.POSTPONED + D.CANCELLED
                locked = start <= now
                p = 1.0 if postponed and not locked else ppd.predict(wx.get("precip_mm"), roof)
                if postponed and locked:
                    health.fail("MLB postponement", f"game {pk} ({g['away']}@{g['home']}) postponed after lock")
                ctx[str(pk)] = {"game_pk": pk, "away": g["away"], "home": g["home"], "game_type": g.get("game_type"),
                                "status_code": g.get("status_code"), "status": g.get("status"),
                                "postponed": bool(postponed), "ppd_out": bool(postponed and not locked),
                                "game_date_utc": _ser(g).get("game_date_utc"),
                                "dk_start_utc": start.isoformat(), "venue": g.get("venue"), "park": park,
                                "roof": roof, "bearing": info.get("cf_bearing"), "altitude_ft": info.get("altitude_ft"),
                                "weather": wx, "p_ppd": round(float(p), 4), "probable": g.get("probable") or {},
                                "lineups": g.get("lineups") or {}}
            self._market(ctx, now)
            teams = sum(2 for _ in ctx.values())
            conf = sum(len(c["lineups"]) for c in ctx.values())
            health.ok("MLB lineups", f"lineups confirmed {conf}/{teams} teams")
        changed = ctx != self.ctx
        self.ctx = ctx
        st = self.state()
        st["context_at"], st["context"] = now.isoformat(), ctx
        self._save(st)
        return {"changed": changed}

    MARKET_EVERY = timedelta(minutes=120)
    odds_get = None                 # get(url) -> (json, headers); tests pass a fake (no real odds calls)

    def _market(self, ctx: dict, now: datetime) -> None:
        """OA-2m: totals / moneylines (and K props once a day per game) through the ledger,
        only with SIGMA_ODDS_KEY_MLB. Without it nothing is requested and no ledger exists."""
        from ... import odds_budget as OB
        if not OB.key("MLB") or not ctx:
            return
        st = self.state()
        mk = st.get("market") or {}
        led = OB.Ledger(self.P.state / "odds_ledger.json", "MLB")
        get = self.odds_get or _odds_get
        day = now.astimezone(ET).date().isoformat()
        try:
            last = D.parse_dt(mk.get("lines_at"))
            if last is None or now - last >= self.MARKET_EVERY:
                mk["lines_at"] = now.isoformat()        # the attempt: a failure also waits MARKET_EVERY
                mk["lines"] = OB.mlb_game_lines(led, get, now)
                mk.pop("error", None)
            # A4B-3: strikeout props only for the slate's own games that start today (ET) and
            # have not started, once per game per day (a failed call is not retried that day)
            props = mk.setdefault("k_props", {})
            for c, ln in match_lines(ctx, mk.get("lines") or []).items():
                start = D.parse_dt(ctx[c].get("dk_start_utc"))
                if start is None or start <= now or start.astimezone(ET).date().isoformat() != day:
                    continue
                k = f"{day}|{ln['id']}"
                if ln.get("id") and k not in props:
                    props[k] = {}
                    props[k] = OB.mlb_k_props(led, ln["id"], get, now)
            if mk.get("error"):                         # the last failure stands until a call succeeds
                health.fail("Odds API (MLB)", mk["error"])
            else:
                health.ok("Odds API (MLB)", f"{led.used(now)}/{led.cap} credits this month")
        except OB.BudgetRefused as e:
            mk["error"] = f"refused: {OB.redact(e)}"
            health.fail("Odds API (MLB)", mk["error"])
        except Exception as e:  # noqa: BLE001
            mk["error"] = OB.redact(e)[:300]            # A4B-4: never the key
            health.fail("Odds API (MLB)", mk["error"])
        for k in [k for k in (mk.get("k_props") or {}) if not k.startswith(day)]:
            mk["k_props"].pop(k, None)
        st["market"] = mk
        self._save(st)
        for c, ln in match_lines(ctx, mk.get("lines") or []).items():
            cc = ctx[c]
            kp = (mk.get("k_props") or {}).get(f"{day}|{ln['id']}") or {}
            cc["market"] = {"total": ln["total"], cc["away"]: ln["away_runs"], cc["home"]: ln["home_runs"],
                            "k_props": kp}

    def _weather(self, park: str, info: dict, start: datetime, now: datetime) -> dict:
        hit = self._wx.get(park)
        ttl = WEATHER_TTL if start - now <= self.NEAR_LOCK else WEATHER_TTL_FAR     # W4.14.6: 120 min > 4 h out
        if not hit or now - hit["at"] >= ttl:
            try:
                doc = self._get(D.METEO_FORECAST_URL.format(lat=info["lat"], lon=info["lon"]))
                if not D.valid_meteo(doc):
                    raise D.FeedChanged("forecast without hourly precipitation")
                hit = self._wx[park] = {"at": now, "frame": D.meteo_frame(doc)}
                health.ok("Open-Meteo forecast")
            except Exception as e:  # noqa: BLE001
                health.fail("Open-Meteo forecast", e)
                if not hit:
                    return {"temp_f": None, "wind_mph": None, "wind_dir": None, "precip_mm": None}
        return D.weather_at(hit["frame"], start)

    def _ppd(self) -> M.PPD:
        doc = _read_json(self.P.state / "ppd.json", None)
        if doc:
            return M.PPD(doc["a"], doc["b"], doc.get("n", 0), doc.get("base_rate", 0.0))
        sch = self.load_schedule()
        fit = M.PPD.fit(sch) if sch is not None and len(sch) else M.PPD()
        if fit.n:
            _write_json(self.P.state / "ppd.json", fit.to_json())
        return fit

    # ── history ─────────────────────────────────────────────────────────────
    def load_history(self) -> pd.DataFrame:
        pg, gm = D.load_history(self.P.history)
        self.games_hist = gm
        return pg

    def load_schedule(self) -> pd.DataFrame | None:
        if self.schedule_hist is None:
            p = self.P.history / "schedule.csv.gz"
            self.schedule_hist = pd.read_csv(p) if p.exists() else pd.DataFrame()
        return self.schedule_hist

    # ── cadence (W4.14.6) ───────────────────────────────────────────────────
    NEAR_LOCK = timedelta(hours=4)
    PROJECT_IDLE = timedelta(minutes=15)       # 4 h -> lock: project on change, else every 15 min

    def status(self, now: datetime) -> dict:
        """The base status plus the row name: lock_gt_4h (> 4 h to the next lock),
        lock_lt_4h (4 h -> lock), in_progress (all locked, games running)."""
        out = super().status(now)
        nxt = out.get("next_lock")
        if out.get("groups"):
            if nxt is not None:
                out["cadence_state"] = "lock_lt_4h" if nxt - now <= self.NEAR_LOCK else "lock_gt_4h"
            elif out.get("in_progress"):
                out["cadence_state"] = "in_progress"
        return out

    def _near_lock(self, now: datetime) -> bool:
        nxt = super().status(now).get("next_lock")
        return nxt is not None and nxt - now <= self.NEAR_LOCK

    def _inputs_sig(self) -> str:
        keep = {pk: {k: c.get(k) for k in ("status_code", "probable", "lineups", "weather", "p_ppd", "market")}
                for pk, c in sorted(self.ctx.items())}
        sal = {dg: sorted((p.get("dk_player_id"), p.get("status")) for p in s.players) for dg, s in sorted(self.slates.items())}
        return hashlib.sha1(json.dumps([keep, sal], sort_keys=True, default=str).encode()).hexdigest()

    # ── history job (W4.14.6): boxscores after each game, then the history update ──
    HISTORY_SCHEDULE_REFRESH = timedelta(hours=6)

    def client(self, max_calls: int | None, deadline: float | None = None) -> D.Client:
        get = self.get_json
        if get is None:
            from ...http import get_json_once as get     # A4BS-5
        return D.Client(self.P.cache, get_json=get, max_calls=max_calls, pace=self.pace,
                        deadline=deadline, clock=self.clock, sleep=self.sleep)

    def backfill_pending(self) -> bool:
        """Current-season boxscores pending, or the prior-season backfill not finished (the
        scheduler then keeps history chunks >= 3 h away from every lock)."""
        st = self.state()
        pb = st.get("prior_backfill")
        return bool((st.get("backfill") or {}).get("pending", 0)) or bool(pb and not pb.get("done"))

    # ── C4B-1: prior-season coverage (the publish gate) ─────────────────────
    def prior_seasons(self, now: datetime) -> list[int]:
        """The two seasons before the current calendar year (2027 -> 2025, 2026)."""
        y = now.astimezone(ET).date().year
        return [y - 2, y - 1]

    def _prior_pks(self, season: int) -> list[int] | None:
        """Final regular-season gamePks of a prior season from its cached month schedules
        (None until every month is cached); memoised in state/prior_finals.json."""
        path = self.P.state / "prior_finals.json"
        memo = _read_json(path, {})
        if str(season) in memo:
            return memo[str(season)]
        if season < PRIOR_SEASON_FLOOR:
            return None
        c = D.Client(self.P.cache, max_calls=0)              # cache only: never a request
        games = []
        for a, b in D.month_ranges(season):
            doc = c.cached("schedule", f"{a}_{b}_R")
            if doc is None:
                return None
            games += D.schedule_games(doc)
        pks = sorted(g["game_pk"] for g in D.final_games(games))
        memo[str(season)] = pks
        _write_json(path, memo)
        return pks

    def history_coverage(self, now: datetime) -> dict:
        """{seasons, games, of, share, pct, ready}: the share of the prior two seasons' Final
        regular-season games (cached schedules) that are in the history. A season whose month
        schedules are not all cached (2024: never fetched) keeps the gate closed and counts as 2,430
        games still to fetch in the displayed % (A4BS-4)."""
        seasons = self.prior_seasons(now)
        if self.games_hist is not None:
            have = set(int(x) for x in self.games_hist["game_pk"]) if len(self.games_hist) else set()
        else:
            gp = self.P.history / "games.csv.gz"
            have = set(int(x) for x in pd.read_csv(gp, usecols=["game_pk"])["game_pk"]) if gp.exists() else set()
        got = need = missing = 0
        complete = True
        for s in seasons:
            pks = self._prior_pks(s)
            if pks is None:
                complete = False
                missing += 1
                continue
            need += len(pks)
            got += len(have.intersection(pks))
        # A4BS-4 (Wave 4c): a season whose month schedules are not all cached counts as 2430 games
        # still to fetch, so a partly fetched backfill shows a low, rising % (`ready` is unchanged)
        denom = need + PRIOR_SEASON_GAMES * missing
        share = got / denom if denom else 0.0
        # A4BS-1 (W4b-7): games alone are not enough. The gate also needs the whole prior backfill
        # done (Savant priors, people/handedness and the schedule.csv.gz p_ppd table are in only then).
        pb = self.state().get("prior_backfill") or {}
        mine = pb.get("seasons") == [s for s in seasons if s >= PRIOR_SEASON_FLOOR]
        done = bool(mine and pb.get("done"))
        budget = bool(mine and not done and int(pb.get("calls", 0)) >= PRIOR_BACKFILL_CAP)
        return {"seasons": seasons, "games": got, "of": need, "share": round(share, 4),
                "pct": int(share * 100), "backfill_done": done, "budget_reached": budget,
                "ready": bool(complete and need and share >= HISTORY_READY and done)}

    @staticmethod
    def history_note(cov: dict) -> str:
        """The gate's meta/health/chip text: the budget message once the cap stopped an unfinished
        backfill, else "Not modelled (history building: n%)"."""
        return HISTORY_BUDGET_REACHED if cov.get("budget_reached") else HISTORY_BUILDING.format(pct=cov["pct"])

    def history_off_season(self, now: datetime) -> bool:
        """The scheduler's pre-season history hook: from 02-15 (ET) until the season window opens,
        while coverage is under 95%. Never in December or January."""
        md = now.astimezone(ET).strftime("%m-%d")
        start = ((self.cfg().get("season") or {}).get("windows") or [["03-20", "10-31"]])[0][0]
        return PRESEASON_FROM <= md < start and not self.history_coverage(now)["ready"]

    def _season_windows(self, season: int, today) -> list[tuple[str, str]]:
        out = []
        for a, b in D.month_ranges(season):
            if a > today.isoformat():
                break
            out.append((a, min(b, (today - timedelta(days=1)).isoformat())))
        return [(a, b) for a, b in out if a <= b]

    def history(self, now: datetime, max_calls: int | None = None, t_left: float | None = None) -> dict:
        """One resumable chunk (<= 5 paced calls that end, with the rebuild, inside t_left):
        the season's month schedules up to yesterday (the current month re-read once a day
        under a new key), then the boxscores of final games not cached yet (yesterday's and
        today's finished games first, the season backfill after), then an incremental
        append of the new games to history (no 2024: LD 2024 backfill deferred)."""
        today = now.astimezone(ET).date()
        season = today.year
        if today.month == 12 or today.strftime("%m-%d") < PRESEASON_FROM:
            return {"changed": False, "calls": 0, "skipped": "no MLB history job from Dec 1 to Feb 14"}
        max_calls = min(max_calls if max_calls is not None else self.HISTORY_MAX_CALLS, self.HISTORY_MAX_CALLS)
        deadline = self.chunk_deadline(t_left)
        client = self.client(max_calls, deadline)
        from .. import scoring
        with health.scope(self.sport):
            games: list[dict] = []
            for a, b in self._season_windows(season, today):
                doc = D.schedule(client, a, b)
                games += D.schedule_games(doc)
            for day, lst in sorted((self.state().get("schedule") or {}).items()):
                games += [_de(g) for g in lst]                    # today's finished games (hydrated schedule)
            finals = D.final_games(games)
            pg = self._ensure_history()
            gm = self.games_hist if self.games_hist is not None else D.load_history(self.P.history)[1]
            have = set(int(x) for x in gm["game_pk"]) if len(gm) else set()
            todo = sorted((g for g in finals if g["game_pk"] not in have), key=lambda g: (g["date"] or ""), reverse=True)
            new_rows, new_games, missing = [], [], 0
            for g in todo:
                doc = D.boxscore(client, g["game_pk"])
                if doc is None:
                    missing += 1
                    continue
                try:
                    r, row = D.game_history(doc, g)
                except D.FeedChanged as e:
                    health.fail("MLB boxscore", e)
                    continue
                new_rows += r
                new_games.append(row)
            # C4B-1 (lead option a): the prior two seasons, in the calls this chunk has left
            pb = self._prior_backfill(now, max_calls - client.calls, deadline, have | {g["game_pk"] for g in new_games})
            new_rows += pb.pop("rows")
            new_games += pb.pop("games")
            t0 = self.clock()
            if new_rows:
                add = pd.DataFrame(new_rows)
                add["dk_fp"] = D.dk_points(add, scoring.table_for("MLB", "OF"), scoring.table_for("MLB", "P"))
                add = add.reindex(columns=D.HISTORY_COLUMNS)
                pg = pd.concat([pg.reindex(columns=D.HISTORY_COLUMNS), add], ignore_index=True) if len(pg) else add
                pg = pg.drop_duplicates(["game_pk", "player_id", "role"], keep="last")
                gm = pd.concat([gm, pd.DataFrame(new_games).reindex(columns=D.GAME_COLUMNS)], ignore_index=True)
                gm = gm.drop_duplicates("game_pk", keep="last").sort_values(["date", "game_pk"])
                D.save_history(pg, gm, self.P.history)
                self.hist, self.games_hist = pg, gm
            if pb.get("schedule_rows") is not None:               # the p_ppd table, once the backfill is done
                sch = pb["schedule_rows"]
                self.P.history.mkdir(parents=True, exist_ok=True)   # W4b-7: no game saved yet (all skipped)
                sch.to_csv(self.P.history / "schedule.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
                self.schedule_hist = sch
                (self.P.state / "ppd.json").unlink(missing_ok=True)
            self.note_rebuild(self.clock() - t0)
            calls = client.calls + pb["calls"]
            # A4BS-2 (W4b-7): the prior-backfill and Savant clients' errors reach health too (scrubbed:
            # an error string may hold a URL). The cap message (A4BS-1) is set in _prior_backfill.
            if pb["errors"] and not pb.get("budget_reached"):
                health.fail("MLB history backfill", health.scrub(f"{len(pb['errors'])} errors, e.g. {pb['errors'][0]}"))
            elif pb["calls"] and not pb.get("budget_reached"):
                sp = self.state().get("prior_backfill") or {}
                health.ok("MLB history backfill", f"{sp.get('calls', 0)}/{PRIOR_BACKFILL_CAP} requests sent"
                                                  + (", done" if sp.get("done") else ""))
            if client.errors:
                health.fail("MLB StatsAPI", f"{len(client.errors)} errors, e.g. {client.errors[0]}")
            else:
                health.ok("MLB StatsAPI", f"{len(new_games)} games added, {missing} boxscores pending, "
                                          f"{calls} calls")
        st = self.state()
        st["backfill"] = {"games": len(finals), "pending": missing, "calls": client.calls, "added": len(new_games)}
        st["history_at"] = now.isoformat()
        self._save(st)
        return {"changed": bool(new_games), "calls": calls}

    def _savant_client(self, max_calls: int, deadline: float | None) -> D.Client:
        """Savant leaderboards are CSV: wrapped as {"csv": text} (the B3 cache format)."""
        get = self.get_text
        if get is None:
            from ...http import get_text_once as get     # A4BS-5
        return D.Client(self.P.cache, get_json=lambda url: {"csv": get(url).lstrip("\ufeff")}, max_calls=max_calls,
                        pace=self.pace, deadline=deadline, clock=self.clock, sleep=self.sleep)

    def _prior_backfill(self, now: datetime, max_calls: int, deadline: float | None, have: set) -> dict:
        """C4B-1 (a): the production self-backfill of the two prior seasons, as the B3 dev tool did
        it, but with Savant moved up (A4BS-1): month schedules -> Open-Meteo archive per park-season
        (domes skipped) -> Savant season boards -> every Final regular-season boxscore (with its
        weather) -> people batches (ids from the boxscores) -> the schedule.csv.gz p_ppd table.
        Resumable (every response is cached, a re-run skips it), at most `max_calls` paced calls
        (the chunk's remainder of <= 5), and stopped for good at PRIOR_BACKFILL_CAP calls (W4.8).
        Seasons before 2025 are never fetched (2024 deferred)."""
        out = {"calls": 0, "rows": [], "games": [], "schedule_rows": None, "errors": []}
        seasons = [s for s in self.prior_seasons(now) if s >= PRIOR_SEASON_FLOOR]
        st = self.state()
        pb = st.get("prior_backfill") or {}
        if pb.get("seasons") != seasons:
            # a new pair of prior seasons is a new backfill (its own PRIOR_BACKFILL_CAP)
            pb = {"seasons": seasons, "calls": 0, "rows": {}, "failed": {}, "done": False,
                  "previous": {k: pb.get(k) for k in ("seasons", "calls", "done")} if pb else None}
        if pb.get("done") or not seasons:
            pb["done"] = True
            st["prior_backfill"] = pb
            self._save(st)
            return out
        budget = max(0, min(max_calls, PRIOR_BACKFILL_CAP - int(pb.get("calls", 0))))
        if budget == 0 and int(pb.get("calls", 0)) >= PRIOR_BACKFILL_CAP:
            out["budget_reached"] = True
            health.fail("MLB history backfill", f"{HISTORY_BUDGET_REACHED}: {pb.get('calls')} of the W4.8 cap "
                                                f"{PRIOR_BACKFILL_CAP} requests sent, {pb.get('pending', '?')} "
                                                f"boxscores pending")
        c = self.client(budget, deadline)
        failed = pb.setdefault("failed", {})
        rows = pb.setdefault("rows", {})

        def spent(kind, n0):
            rows[kind] = rows.get(kind, 0) + (c.calls - n0)

        def flush():
            out["calls"] = c.calls
            out["errors"] = c.errors + out["errors"]          # A4BS-2: reported to health by history()
            pb["calls"] = int(pb.get("calls", 0)) + c.calls
            st2 = self.state()
            st2["prior_backfill"] = pb
            self._save(st2)
            return out

        # 1. month schedules
        n0 = c.calls
        finals: dict[int, list[dict]] = {}
        for s in seasons:
            games = []
            for a, b in D.month_ranges(s):
                games += D.schedule_games(D.schedule(c, a, b))
            if self._prior_pks(s) is None:
                spent("schedule", n0)
                return flush()
            finals[s] = D.final_games(games)
        spent("schedule", n0)
        # 2. Open-Meteo archive, one call per open-air / retractable park-season
        n0 = c.calls
        for s in seasons:
            by_park: dict[str, list[str]] = {}
            for g in finals[s]:
                k = D.park_for(g["venue"], g["home"], s)
                if k:
                    by_park.setdefault(k, []).append(g["date"])
            for k, days in sorted(by_park.items()):
                info = D.park_info(k)
                key = f"meteo {k}_{min(days)}_{max(days)}"
                if info["roof"] == "dome" or failed.get(key, 0) >= BOX_RETRIES:
                    continue
                n1 = c.calls
                if D.meteo_archive(c, k, info["lat"], info["lon"], min(days), max(days)) is None:
                    if c.calls > n1:
                        failed[key] = failed.get(key, 0) + 1
                    if not c.budget_left():
                        spent("meteo", n0)
                        return flush()
        spent("meteo", n0)
        # 3. Savant season leaderboards (the prior season's board is the next season's prior).
        # A4BS-1 (W4b-7): before the boxscores, so a cap reached during the ~4,860 boxscores cannot
        # leave the priors out. The Savant client's calls are added to `c` (one count, one budget)
        # and `c` takes over its pacing clock, so the next request still waits `pace`.
        sc = self._savant_client(max(0, budget - c.calls), deadline)
        sc._last = max(sc._last, c._last)

        def savant_done():
            rows["savant"] = rows.get("savant", 0) + sc.calls
            c.calls += sc.calls
            c._last = max(c._last, sc._last)
            out["errors"] += sc.errors
            sc.calls, sc.errors = 0, []

        for s in seasons:
            for board, who in D.SAVANT_BOARDS:
                key = f"savant {board}_{who}_{s}"
                if failed.get(key, 0) >= BOX_RETRIES:
                    continue
                n1 = sc.calls
                if D.savant(sc, board, who, s) is None:
                    if sc.calls > n1:
                        failed[key] = failed.get(key, 0) + 1
                    if not sc.budget_left():
                        savant_done()
                        return flush()
        savant_done()
        # 4. boxscores of the Final games not in history yet (oldest first), with their weather
        n0 = c.calls
        todo = [g for s in seasons for g in finals[s]
                if g["game_pk"] not in have and failed.get(str(g["game_pk"]), 0) < BOX_RETRIES]
        frames: dict = {}
        for g in todo:
            if not c.budget_left() and c.cached("boxscore", g["game_pk"]) is None:
                break
            n1 = c.calls
            doc = D.boxscore(c, g["game_pk"])
            if doc is None:
                if c.calls > n1:
                    failed[str(g["game_pk"])] = failed.get(str(g["game_pk"]), 0) + 1
                continue
            park = D.park_for(g["venue"], g["home"], g["season"])
            fk = (park, g["season"])
            if fk not in frames:
                fs = sorted((c.cache / "meteo").glob(f"{park}_{g['season']}-*.json")) if park else []
                frames[fk] = D.meteo_frame(json.loads(fs[0].read_text())) if fs else None
            try:
                r, row = D.game_history(doc, g, frames[fk])
            except D.FeedChanged as e:
                health.fail("MLB boxscore", e)
                failed[str(g["game_pk"])] = BOX_RETRIES
                continue
            out["rows"] += r
            out["games"].append(row)
        spent("boxscore", n0)
        left = [g for g in todo if g["game_pk"] not in {x["game_pk"] for x in out["games"]}
                and failed.get(str(g["game_pk"]), 0) < BOX_RETRIES]
        pb["pending"] = len(left)
        if left:
            return flush()
        # 5. people (handedness) for every player in the prior seasons' history, in batches. Their
        # ids come only from the boxscores, so this step must follow them; the gate (A4BS-1) stays
        # closed until it is done.
        n0 = c.calls
        pg = self.hist if self.hist is not None else self._ensure_history()
        ids = {int(x["player_id"]) for x in out["rows"]}
        if pg is not None and len(pg):
            ids |= set(int(x) for x in pg.loc[pg["season"].isin(seasons), "player_id"])
        ids = sorted(ids)
        tag = "-".join(str(s) for s in seasons)
        for i in range(0, len(ids), D.PEOPLE_BATCH):
            key = f"people {tag}_{i // D.PEOPLE_BATCH:03d}"
            if failed.get(key, 0) >= BOX_RETRIES:
                continue
            n1 = c.calls
            if D.people(c, ids[i:i + D.PEOPLE_BATCH], f"{tag}_{i // D.PEOPLE_BATCH:03d}") is None:
                if c.calls > n1:
                    failed[key] = failed.get(key, 0) + 1
                if not c.budget_left():
                    spent("people", n0)
                    return flush()
        spent("people", n0)
        self.hands = None                                      # reloaded from the new people cache
        # 6. done: the p_ppd table from the cached schedules and archive weather
        out["schedule_rows"] = D.schedule_rows(D.Client(self.P.cache, max_calls=0), seasons)
        pb["done"] = True
        return flush()

    def _hands(self) -> dict:
        if self.hands is None:
            self.hands = M.load_hands(self.P.cache)
        return self.hands

    # ── projection: per (player, gamePk) ────────────────────────────────────
    S = None                       # scenarios per game (registry projection.S; tests may lower it)

    def model_rows(self, players: list[dict], now: datetime) -> tuple[dict, dict]:
        hist = self._ensure_history()
        day = now.astimezone(ET).date().isoformat()
        if not self.ctx:
            self.ctx = self.state().get("context") or {}
        F = M.Features(hist, day, self._hands())
        Rt = M.Rates(F, M.savant_priors(self.P.cache, int(day[:4])), int(day[:4]))
        Rt.set_weather_norm(self.games_hist)
        status_by_id = {p["dk_player_id"]: p.get("status", "") for p in players}
        all_players = [p for s in self.slates.values() for p in s.players]
        ids = join_ids(all_players, hist, self.ctx)
        gg = self.state().get("group_games") or {}
        S = int(self.S or (self.cfg().get("projection") or {}).get("S", 10000))
        # the players of each game, over every group that has it
        by_pk: dict = {}
        for dg, s in self.slates.items():
            for p in s.players:
                pk = self.pk_for(dg, p, gg)
                by_pk.setdefault(pk, {}).setdefault(p["dk_player_id"], dict(
                    p, status=status_by_id.get(p["dk_player_id"], p.get("dk_status", "")),
                    player_id=ids.get(p["dk_player_id"]), game_pk=pk))
        per_game: dict[tuple, dict] = {}
        self._games = {}
        for pk, ps in sorted(by_pk.items(), key=lambda kv: str(kv[0])):
            c = self.ctx.get(str(pk)) or {}
            plist = list(ps.values())
            if not c:
                health.fail("MLB context", f"no context for game {pk}; its players are left out")
                for p in plist:
                    per_game[(p["dk_player_id"], pk)] = self._empty_row(p, c)
                continue
            seed = int(hashlib.sha1(f"{pk}|{day}".encode()).hexdigest()[:8], 16)
            rows, summary = M.project_game(Rt, c, plist, F, S, seed)
            for p in plist:
                rows[p["dk_player_id"]].setdefault("team", p["team"])
                rows[p["dk_player_id"]].setdefault("name", p["name"])
                rows[p["dk_player_id"]].setdefault("salary", p.get("salary"))
            apply_market(rows, c, summary)
            self._games[pk] = summary
            for p in plist:
                r = {**p, **rows[p["dk_player_id"]], "p_ppd": 1.0 if c.get("ppd_out") else c.get("p_ppd", 0.0),
                     "park": c.get("park"), "weather": c.get("weather") or {}, "roof": c.get("roof", "")}
                if c.get("ppd_out"):
                    r["status"] = "OUT"
                r["proj_base"] = r["proj"]
                per_game[(p["dk_player_id"], pk)] = r
        self._dg_rows = {}
        for dg, s in self.slates.items():
            self._dg_rows[dg] = {p["dk_player_id"]: per_game[(p["dk_player_id"], self.pk_for(dg, p, gg))]
                                 for p in s.players}
        base = {f"{k[0]}#{k[1]}": v for k, v in per_game.items()}
        teams = 2 * len(self.ctx)
        conf = sum(len(c.get("lineups") or {}) for c in self.ctx.values())
        groups = self.state().get("groups") or {}
        from ... import odds_budget
        mk = odds_budget.market_label("MLB")
        extras = {"lineups_confirmed": {"teams": conf, "of": teams}, "market": mk,
                  "groups_not_modelled": {dg: h.get("note") for dg, h in groups.items() if h.get("modelled") is False},
                  "join_rate": round(sum(1 for v in ids.values() if v) / max(len(ids), 1), 3),
                  "ppd": self._ppd().to_json(), "model": "PA game sim (W4.14.3)", "S": S,
                  "runs_proj": {str(pk): g["runs_proj"] for pk, g in self._games.items()},
                  "w_rule": "simplified (starter 15+ outs, leads at exit, lead never lost)"}
        return base, extras

    def _empty_row(self, p: dict, c: dict) -> dict:
        r = {**p, "role": "P" if str(p["position"]).split("/")[0] == "P" else "H", "order": 0, "p_start": 0.0,
             "lineup_confirmed": False, "p_ppd": 0.0, "opp_sp": "", "park": None, "weather": {}, "roof": ""}
        r.update(M.curve_from_samples(np.zeros(1), 0.0, int(p.get("salary") or 0)))
        r["proj_base"] = r["proj"]
        return r

    # ── scenario bank (W4.14.4 bank switch, B7) and the postponement void ────
    BANK_PRUNE_PSTART = 0.05

    def project(self, now: datetime) -> dict:
        """4 h -> lock the scheduler offers project every 10 min (with context); it runs only
        when the inputs changed (lineups, probables, weather, status, DK status) or 15 min
        have passed. Farther out it runs at the row's cadence (60 min).
        C4B-1 gate: until the prior two seasons' Final games are >= 95% in history, MLB
        publishes nothing (no projections, no slate CSVs, no banks): "Not modelled (history
        building: n%)" in meta and health (fails closed)."""
        cov = self.history_coverage(now)
        note = self.history_note(cov)
        with health.scope(self.sport):
            if cov["ready"]:
                health.ok("MLB history", f"{cov['games']}/{cov['of']} prior-season games ({cov['pct']}%)")
            else:
                health.fail("MLB history", f"{note}: {cov['games']}/{cov['of']} games of {cov['seasons']}")
        self._audit_placeholder()
        st = self.state()
        if not cov["ready"]:
            if st.get("groups"):
                return self._history_not_ready(now, st, cov, note)
            res = super().project(now)                     # no slate: the no-slate meta, plus the note
            meta = _read_json(self.P.root / "meta.json", {})
            meta.update(modelled=False, note=note, history={k: cov[k] for k in ("seasons", "games", "of", "pct")})
            _write_json(self.P.root / "meta.json", meta)
            return res
        sig = self._inputs_sig() if self.ctx else None
        last = draftkings.parse_dt(st.get("project_run_at"))
        if (sig and self.rows and sig == st.get("project_sig") and last is not None
                and now - last < self.PROJECT_IDLE and self._near_lock(now)):
            return {"changed": False, "skipped": "inputs unchanged"}
        res = super().project(now)
        self._write_banks(now)
        st = self.state()
        st["project_sig"], st["project_run_at"] = sig, now.isoformat()
        self._save(st)
        return res

    def _audit_placeholder(self) -> None:
        """Until the weekly audit runs, audit.json carries the C4B-2 note (the base placeholder
        would say only "Backtest pending"). C4C-1: an existing audit.json (the 4b placeholder, or a
        weekly audit) gets only `note`, `reference` and `scoring` refreshed, and only when they differ
        from what this code writes; every other key (metrics, window, verdicts, ...) is kept as is."""
        from .backtest import READ_WITH_CARE, load_reference
        p = self.P.root / "audit.json"
        sc = self.cfg()["scoring"]
        fresh = {"note": READ_WITH_CARE,
                 "scoring": {k: sc.get(k) for k in ("id", "verified", "source", "as_of")},
                 "reference": load_reference()}                    # Wave 4c C5: the pinned C4 block
        doc = _read_json(p, None) if p.exists() else None
        if not isinstance(doc, dict):
            _write_json(p, {"version": 1, "sport": self.sport, **fresh})
            return
        if all(k in doc and doc[k] == v for k, v in fresh.items()):
            return                                                 # already current: no write
        doc.update(fresh)                                          # existing keys keep their position
        _write_json(p, doc)

    def _history_not_ready(self, now: datetime, st: dict, cov: dict, note: str) -> dict:
        """C4B-1: publish nothing for any MLB group; remove anything published before."""
        P, cfg = self.P, self.cfg()
        with health.scope(self.sport):
            meta = {"updated_at": _iso(now), "date": now.astimezone(ET).date().isoformat(), "sport": self.sport,
                    "slates": [], "message": note, "modelled": False, "note": note,
                    "history": {k: cov[k] for k in ("seasons", "games", "of", "pct")},
                    "scoring": {k: cfg["scoring"].get(k) for k in ("id", "verified", "source", "as_of")},
                    "attribution": self.attribution, "sources": health.snapshot(self.sport),
                    "control": {"auth": "hmac-v1"}}
        before = _read_json(P.root / "meta.json", {})
        _write_json(P.root / "meta.json", meta)
        _write_json(P.root / "slates.json", [])
        for f in [P.root / "projections.csv", P.root / "projections.json"] + \
                (sorted(P.slates.glob("*.csv")) if P.slates.exists() else []) + \
                (sorted((P.root / "banks").glob("*.json")) if (P.root / "banks").exists() else []) + \
                (sorted(P.lineups.glob("*.json")) if P.lineups.exists() else []):      # A4BS-3
            f.unlink(missing_ok=True)
        if not (P.root / "injury_log.json").exists():
            _write_json(P.root / "injury_log.json", [])
        self.rows.clear()
        self._dg_rows = {}
        st = self.state()
        st["project_at"] = _iso(now)
        st.pop("content", None)
        self._save(st)
        return {"changed": before.get("message") != note or bool(before.get("slates"))}

    def _void(self, pk, S: int) -> np.ndarray:
        """Exactly round(S * p_ppd) voided scenarios for game pk (stratified), seeded by the game."""
        g = (self._games or {}).get(pk) or {}
        p = float(g.get("p_ppd") or 0.0)
        m = np.zeros(S, bool)
        k = int(round(S * p))
        if k:
            rng = np.random.default_rng(int(pk) % (2 ** 32) if str(pk).isdigit() else 1)
            m[rng.choice(S, size=min(k, S), replace=False)] = True
        return m

    def bank_for(self, dg: int, kind: str = "classic", owner: bool = False):
        """(draftable ids, S x P scenarios): each game's joint game-sim draws; a player's
        start is a Bernoulli(p_start) per scenario; game_void zeroes the whole game in a
        share p_ppd of the scenarios. Players with p_start < 0.05 are pruned (score 0)."""
        rows = self.rows.get(dg)
        if not rows or not getattr(self, "_games", None):
            return None
        S = None
        cols, ids = [], []
        voids: dict = {}
        for r in rows:
            g = self._games.get(r.get("game_pk"))
            if g is None:
                continue
            x = g["samples"].get(r["dk_player_id"])
            ps = float(g["p_start"].get(r["dk_player_id"], 0.0))
            if x is None or ps < self.BANK_PRUNE_PSTART or r.get("status") == "OUT":
                continue
            S = len(x) if S is None else S
            if r["game_pk"] not in voids:
                voids[r["game_pk"]] = self._void(r["game_pk"], S)
            seed = int(hashlib.sha1(f"{r['dk_player_id']}|{r['game_pk']}".encode()).hexdigest()[:8], 16)
            start = np.random.default_rng(seed).random(S) < ps if ps < 1.0 else np.ones(S, bool)
            cols.append(np.where(start & ~voids[r["game_pk"]], x, 0.0).astype(np.float32))
            ids.append(int(r["draftable_id"]))
        if not cols:
            return None
        return ids, np.stack(cols, axis=1)

    def _write_banks(self, now: datetime) -> None:
        from .. import bank as BK
        proj = self.cfg().get("projection") or {}
        for dg in list(self.rows):
            b = self.bank_for(dg)
            if b is None:
                continue
            ids, scen = b
            K = int(proj.get("bank_K_large", 1000) if len(ids) > 250 else proj.get("bank_K", 2000))
            rng = np.random.default_rng(11)
            BK.write(self.P.root / "banks" / f"{dg}.json", BK.doc(dg, ids, scen, K, rng, BK.inputs_hash(ids), now))
        BK.prune(self.P.root / "banks", now=now, keep=set(self.rows))

    def slate_rows(self, s, base_rows: dict) -> dict:
        return self._dg_rows.get(s.draft_group_id) or {}

    def estimate(self, rows: list[dict], kind: str) -> None:
        from . import ownership as O
        O.estimate(rows, kind)

    def extra_values(self, r: dict) -> list:
        """registry csv_extra: Order, PStart, PPD, LineupConfirmed, OppSP, OppHand, PHR, Park, Roof,
        Weather, RunsProj (W4.14.8 chips; pitchers leave PHR empty)."""
        ps = r.get("p_start")
        phr = r.get("p_hr")
        rp = r.get("runs_proj")
        return [r.get("order") or "", "" if ps is None else f"{float(ps):.3f}", f"{float(r.get('p_ppd') or 0):.3f}",
                "true" if r.get("lineup_confirmed") else "false", r.get("opp_sp") or "", r.get("opp_hand") or "",
                "" if phr is None or r.get("role") != "H" else f"{float(phr):.4f}", r.get("park") or "",
                r.get("roof") or "", weather_text(r.get("weather"), r.get("roof") or "", r.get("park")),
                "" if rp is None else f"{float(rp):.2f}"]

    def extra_public(self, r: dict) -> dict:
        return {k: r.get(k) for k in ("order", "p_start", "p_ppd", "lineup_confirmed", "opp_sp", "opp_hand", "park", "roof",
                                      "game_pk", "p_hr", "k_proj", "ip_proj", "p_win", "runs_proj")}

    def _slate_meta(self, s, srows, now, main_id) -> dict:
        m = super()._slate_meta(s, srows, now, main_id)
        rec = (self.state().get("group_games") or {}).get(str(s.draft_group_id)) or {}
        mp = rec.get("map") or {}
        m["mlb"] = {"games": {k: v for k, v in mp.items()}, "unmatched": sorted(k for k, v in mp.items() if v is None)}
        return m

    def run_audit(self, now: datetime) -> dict:
        """Mondays 10:00 ET (registry cadence.audit), from the 600 s background block: the
        walk-forward over the last 14 game days (no market data; the blend is not backtested)."""
        from . import backtest
        hist = self._ensure_history()
        gm = self.games_hist if self.games_hist is not None else D.load_history(self.P.history)[1]
        return backtest.run_all(hist, out_root=self.data_dir, games=gm, schedule=self.load_schedule(),
                                hands=self._hands(), cache_dir=self.P.cache, now=now)


def _odds_get(url: str):
    """One Odds API GET. A4B-4: a failure is re-raised with the key redacted (requests puts the
    URL, and so the key, in its error text)."""
    import requests
    from ... import odds_budget as OB
    err = None
    try:
        r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0 (compatible; dfs-research-client/1.0)"})
        r.raise_for_status()
    except Exception as e:  # noqa: BLE001
        err = OB.OddsError(OB.redact(e))
    if err is not None:     # raised outside the except, so no __context__ / __cause__ holds the original
        raise err from None
    return r.json(), dict(r.headers)


LINE_MATCH = timedelta(hours=3)     # A4B-2: an Odds API event is a slate game if its commence time is this near


def match_lines(ctx: dict, lines: list[dict]) -> dict:
    """A4B-2: {ctx gamePk key: Odds API line} by teams AND commence time: the event of the same
    two teams whose commence time is nearest the game's DK start (StatsAPI gameDate if absent),
    within LINE_MATCH. So tomorrow's game of a series, or the other game of a doubleheader, is
    never today's line, and each event serves one game at most."""
    pairs = []
    for c, g in ctx.items():
        t = D.parse_dt(g.get("dk_start_utc")) or D.parse_dt(g.get("game_date_utc"))
        if t is None:
            continue
        teams = (_TEAM_NAMES.get(g["away"]), _TEAM_NAMES.get(g["home"]))
        for n, ln in enumerate(lines):
            ct = D.parse_dt(ln.get("commence"))
            if ct is None or (ln.get("away"), ln.get("home")) != teams or ln.get("total") is None:
                continue
            gap = abs((ct - t).total_seconds())
            if gap <= LINE_MATCH.total_seconds():
                pairs.append((gap, str(c), n))
    out, used = {}, set()
    for gap, c, n in sorted(pairs):
        if c not in out and n not in used:
            out[c] = lines[n]
            used.add(n)
    return out


# The Odds API names teams in full
_TEAM_NAMES = {"ARI": "Arizona Diamondbacks", "ATH": "Athletics", "ATL": "Atlanta Braves", "BAL": "Baltimore Orioles",
               "BOS": "Boston Red Sox", "CHC": "Chicago Cubs", "CIN": "Cincinnati Reds", "CLE": "Cleveland Guardians",
               "COL": "Colorado Rockies", "CWS": "Chicago White Sox", "DET": "Detroit Tigers", "HOU": "Houston Astros",
               "KC": "Kansas City Royals", "LAA": "Los Angeles Angels", "LAD": "Los Angeles Dodgers",
               "MIA": "Miami Marlins", "MIL": "Milwaukee Brewers", "MIN": "Minnesota Twins", "NYM": "New York Mets",
               "NYY": "New York Yankees", "PHI": "Philadelphia Phillies", "PIT": "Pittsburgh Pirates",
               "SD": "San Diego Padres", "SEA": "Seattle Mariners", "SF": "San Francisco Giants",
               "STL": "St. Louis Cardinals", "TB": "Tampa Bay Rays", "TEX": "Texas Rangers", "TOR": "Toronto Blue Jays",
               "WSH": "Washington Nationals"}


def apply_market(rows: dict, c: dict, summary: dict) -> None:
    """OA-2m blend (not backtested): team runs toward the market's team total (hitters'
    samples scaled), and each SP's K projection toward his strikeout line (2 DK pts per K)."""
    from ... import odds_budget as OB
    mk = c.get("market") or {}
    if not mk:
        return
    for dk, r in rows.items():
        x = (summary.get("samples") or {}).get(dk)
        if x is None:
            continue
        t = r.get("team")
        if r.get("role") == "H" and mk.get(t) and (r.get("runs_proj") or 0) > 0:
            target = OB.blend(float(r["runs_proj"]), float(mk[t]))
            x = x * (target / float(r["runs_proj"])) ** 0.8
        elif r.get("role") == "SP" and r.get("name") in (mk.get("k_props") or {}) and r.get("p_start"):
            k_model = float(r.get("k_proj") or 0) / float(r["p_start"])
            k_line = float(mk["k_props"][r["name"]])
            x = x + 2.0 * (OB.blend(k_model, k_line) - k_model)
            r["k_proj"] = round(float(r["p_start"]) * OB.blend(k_model, k_line), 2)
        else:
            continue
        summary["samples"][dk] = x.astype(np.float32)
        r.update(M.curve_from_samples(x, float(summary["p_start"].get(dk, r.get("p_start") or 0)), int(r.get("salary") or 0)))
        r["market_blend"] = True


def join_ids(players: list[dict], hist: pd.DataFrame, ctx: dict) -> dict[str, int | None]:
    """DK player -> StatsAPI id: the posted lineups / probable SPs first (ids from the feed),
    then history by normalised name + team, then name alone when unique (role-aware)."""
    by_nt: dict[tuple, int] = {}
    by_n: dict[str, set] = {}
    for c in (ctx or {}).values():
        for t, sp in (c.get("probable") or {}).items():
            by_nt[(norm_name(sp.get("name")), t, "P")] = int(sp["id"])
        for t, lu in (c.get("lineups") or {}).items():
            for x in lu:
                by_nt.setdefault((norm_name(x.get("name")), t, "H"), int(x["id"]))
    if hist is not None and len(hist):
        last = hist.sort_values("date").drop_duplicates(["player_id", "role"], keep="last")
        for pid, n, t, role in zip(last["player_id"], last["name"], last["team"], last["role"]):
            k = norm_name(str(n))
            by_nt.setdefault((k, t, role), int(pid))
            by_n.setdefault(k, set()).add(int(pid))
    out = {}
    for p in players:
        role = "P" if str(p["position"]).split("/")[0] == "P" else "H"
        k = norm_name(p["name"])
        pid = by_nt.get((k, p["team"], role)) or by_nt.get((k, p["team"], "H" if role == "P" else "P"))
        if pid is None and len(by_n.get(k, ())) == 1:
            pid = next(iter(by_n[k]))
        out[p["dk_player_id"]] = pid
    return out
