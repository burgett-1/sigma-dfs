"""CFB job runner, on the shared SportRunner (pipeline/sports/base.py).

history: chunked backfill of ESPN weekly scoreboards and game summaries (call
budget per job from the scheduler), then cfb/history. context: the ESPN
scoreboard for each slate date (lines) and the DK-to-ESPN team join
(cfb/state/team_map.json); unmatched games' players are left out with a health
note. project: the NFL football model with CFB parameters. Sims and opt% use a
pruned pool (W2.4): proj >= 3, no cheap players on low-total teams, at most 300.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from ... import health
from ...config import ET
from ...names import norm_name
from ..base import SportRunner
from ..nfl.runner import _read_json, _write_json
from . import backtest, data as D, teams as T
from . import model as CM
from . import ownership as O

WEEKS = list(range(1, 16))
POSTSEASON_FROM = (12, 7)          # ET month/day: bowl season (opt-out guard on)
LOW_TOTAL, CHEAP = 17.0, 4000


def cfb_season(now: datetime) -> int:
    d = now.astimezone(ET)
    return d.year if d.month >= 8 else d.year - 1


class CFBRunner(SportRunner):
    sport = "CFB"
    no_slate_message = "No college football slate open on DraftKings in the next 6 days"
    opt_other_classics = 2
    showdown_opt_within = timedelta(hours=24)
    attribution = D.ATTRIBUTION

    def load_history(self) -> pd.DataFrame:
        return D.load_history(self.P.history)

    def client(self, max_calls, deadline: float | None = None):
        get = self.get_json
        if get is None:
            from ...http import get_json as get
        return D.Client(self.P.cache, get_json=get, max_calls=max_calls, pace=self.pace,
                        deadline=deadline, clock=self.clock, sleep=self.sleep)

    def backfill_pending(self) -> bool:
        return bool((self.state().get("backfill") or {}).get("pending", 1))

    def history(self, now: datetime, max_calls: int | None = None, t_left: float | None = None) -> dict:
        season = cfb_season(now)
        if max_calls is not None:
            max_calls = min(max_calls, self.HISTORY_MAX_CALLS)
        client = self.client(max_calls, self.chunk_deadline(t_left))
        with health.scope(self.sport):
            try:
                res = D.backfill(client, season, WEEKS)
            except D.TooManyRequests:
                health.fail("ESPN CFB", "rate limited")
                return {"changed": False, "error": "rate limited"}
            evs = res.pop("events_list")
            t0 = self.clock()
            hist = D.build_history(D.Client(self.P.cache, max_calls=0), season, evs)
            if len(hist):
                D.save_history(hist, self.P.history)
                self.hist = None
            self.note_rebuild(self.clock() - t0)
            health.ok("ESPN CFB summaries", f"{res['complete']}/{res['events']} games cached, {res['calls']} calls")
        st = self.state()
        st["backfill"] = {k: res[k] for k in ("events", "complete", "pending", "calls")}
        self._save(st)
        return {"changed": bool(res["calls"]), "calls": res["calls"]}

    def context(self, now: datetime) -> dict:
        self._ensure_slates(now)
        days = sorted({g["start_utc"].astimezone(ET).date() for s in self.slates.values() for g in s.games
                       if g.get("start_utc")})
        get = self.get_json
        if get is None:
            from ...http import get_json as get
        evs = []
        with health.scope(self.sport):
            for d in days:
                try:
                    evs += D.events(get(D.SCOREBOARD_DATE_URL.format(ymd=d.strftime("%Y%m%d"))))
                except Exception as e:  # noqa: BLE001
                    health.fail("ESPN CFB scoreboard", e)
            team_map = self.join_teams(evs)
            self.ctx = {}
            for e in evs:
                imp = None
                if e.get("spread") is not None and e.get("total") is not None:
                    s, t = float(e["spread"]), float(e["total"])
                    imp = {"home": (t - s) / 2.0, "away": (t + s) / 2.0}
                h, a = e["home"].get("abbreviation", ""), e["away"].get("abbreviation", "")
                self.ctx[h] = {"opp": a, "spread": e.get("spread"), "total": e.get("total"),
                               "implied": imp and imp["home"], "indoor": e.get("indoor")}
                self.ctx[a] = {"opp": h, "spread": None if e.get("spread") is None else -float(e["spread"]),
                               "total": e.get("total"), "implied": imp and imp["away"], "indoor": e.get("indoor")}
            for t, c in self.ctx.items():
                c["opp_implied"] = (self.ctx.get(c["opp"]) or {}).get("implied")
            try:
                self.injuries = D.injuries(self.get_json)
            except Exception as e:  # noqa: BLE001
                health.fail("ESPN CFB injuries", e)
            health.ok("ESPN CFB scoreboard", f"{len(evs)} events, {len(team_map)} DK games matched")
        st = self.state()
        st["context"] = self.ctx
        self._save(st)
        return {"changed": True}

    def join_teams(self, evs: list[dict]) -> dict:
        """DK game -> ESPN event (state/team_map.json)."""
        games = {}
        for s in self.slates.values():
            for g in s.games:
                st = g.get("start_utc")
                if st is None:
                    continue
                loc = st.astimezone(ET)
                games[g["competition_id"]] = {"key": g["competition_id"], "away": g["away"], "home": g["home"],
                                              "date": loc.date().isoformat(), "time": loc.strftime("%H:%M")}
        found = T.match_games(list(games.values()), evs)
        old = _read_json(self.P.state / "team_map.json", {})
        doc = {**old, **found}
        _write_json(self.P.state / "team_map.json", doc)
        missing = [k for k in games if k not in doc]
        if missing:
            health.fail("CFB team join", f"{len(missing)} of {len(games)} DK games unmatched, e.g. {missing[0]}")
        return doc

    def model_rows(self, players: list[dict], now: datetime) -> tuple[dict, dict]:
        hist = self._ensure_history()
        tmap = _read_json(self.P.state / "team_map.json", {})
        season = cfb_season(now)
        cur = hist[hist["season"] == season] if len(hist) else hist
        week = int(cur["week"].max()) + 1 if len(cur) else 1
        espn_team, unmatched = {}, 0
        for p in players:
            m = tmap.get(p.get("competition_id") or "")
            if m:
                away, home = (p["competition_id"] or "@").split("@")
                espn_team[p["dk_player_id"]] = (m["home"] if p["team_dk"] == home else m["away"],
                                                m["away"] if p["team_dk"] == home else m["home"])
        join = _join(players, hist, espn_team)
        modelled, out = [], {}
        for p in players:
            if p["dk_player_id"] not in espn_team:
                unmatched += 1
                continue
            t, o = espn_team[p["dk_player_id"]]
            modelled.append({**p, "team": t, "opp": o, "position": p["position"].split("/")[0],
                             "player_id": join.get(p["dk_player_id"])})
        local = now.astimezone(ET)
        post = (local.month, local.day) >= POSTSEASON_FROM or local.month == 1
        dist = _read_json(self.P.state / "dist.json", None)
        for r in CM.project(modelled, hist, self.ctx, season, week, dist, postseason=post):
            r["team"], r["opp"] = r["team_dk"], r["opp_dk"]           # published under DK codes
            out[r["dk_player_id"]] = r
        for p in players:                                            # unmatched game: left out of the pools
            if p["dk_player_id"] not in out:
                out[p["dk_player_id"]] = {**p, "proj": 0.0, "mean": 0.0, "q": [0.0] * 25, "std_dev": 0.0, "ceiling": 0.0,
                                          "floor": 0.0, "boom": 0.0, "bust": 0.0, "value": 0.0, "has_history": False,
                                          "env_source": "unmatched", "implied_total": None, "components": {}}
        if unmatched:
            health.fail("CFB team join", f"{unmatched} players in unmatched games left out")
        return out, {"join_rate": round(len(join) / max(len(players), 1), 3), "week": f"{season} W{week}",
                     "history_rows": int(len(hist)), "scoring_gaps": D.GAPS, "low_data": True,
                     "correlation": {"model": "factor", "loadings": self.loadings()}}

    def estimate(self, rows: list[dict], kind: str) -> None:
        O.estimate(rows, kind)

    def sim_rows(self, rows: list[dict]) -> list[dict]:
        """Pruned pool for sims and opt% (W2.4)."""
        cap = int((self.cfg().get("projection") or {}).get("prune_max_players", 300))
        keep = [r for r in rows if r.get("proj", 0) >= 3.0 and not
                ((r.get("implied_total") or 99) < LOW_TOTAL and r.get("salary", 0) < CHEAP)]
        return sorted(keep, key=lambda r: -r.get("proj", 0))[:cap]

    def extra_public(self, r: dict) -> dict:
        return {"opt_out_risk": bool(r.get("opt_out_risk")), "env_source": r.get("env_source")}

    def run_audit(self, now: datetime) -> dict:
        season = cfb_season(now)
        hist = self._ensure_history()
        return backtest.run_all(hist, [s for s in (season - 1, season) if (hist["season"] == s).any()],
                                out_root=self.data_dir)


def _join(players: list[dict], hist: pd.DataFrame, espn_team: dict) -> dict:
    if hist is None or hist.empty:
        return {}
    last = hist.sort_values(["season", "week"]).drop_duplicates("player_id", keep="last")
    by = {(norm_name(str(n)), t): str(pid) for pid, n, t in zip(last["player_id"], last["name"], last["team"])}
    out = {}
    for p in players:
        t = espn_team.get(p["dk_player_id"])
        if t and (norm_name(p["name"]), t[0]) in by:
            out[p["dk_player_id"]] = by[(norm_name(p["name"]), t[0])]
    return out
