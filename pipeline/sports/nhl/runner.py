"""NHL job runner (W2.3.8), on the shared SportRunner (pipeline/sports/base.py).

history: chunked backfill of the NHL web API into the cache (resumable, a
call budget per job from the scheduler), then the player-game history files
and the line / PP-unit inference (state/lines.json). context: ESPN totals,
moneylines and injuries. project: TOI x rate model, goalie start probability.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from ... import health
from ...config import ET
from ...names import norm_name
from ..base import SportRunner
from ..nfl.runner import _read_json, _write_json
from . import backtest, data as D, lines as LN
from . import model as M
from . import ownership as O

log = logging.getLogger(__name__)


def nhl_season(now: datetime) -> int:
    d = now.astimezone(ET)
    return d.year if d.month >= 8 else d.year - 1


class NHLRunner(SportRunner):
    sport = "NHL"
    no_slate_message = "No NHL slate open on DraftKings in the next 48 hours"
    opt_other_classics = 1
    showdown_opt_within = timedelta(hours=12)
    attribution = D.ATTRIBUTION
    audit_days = 45                 # the weekly audit replays the last 45 game days (< 30 s)

    # ── data ────────────────────────────────────────────────────────────────
    def load_history(self) -> pd.DataFrame:
        return D.load_history(self.P.history)

    def client(self, max_calls: int | None, deadline: float | None = None) -> D.Client:
        get = self.get_json
        if get is None:
            from ...http import get_json as get
        return D.Client(self.P.cache, get_json=get, max_calls=max_calls, pace=self.pace,
                        deadline=deadline, clock=self.clock, sleep=self.sleep)

    def backfill_pending(self) -> bool:
        return bool((self.state().get("backfill") or {}).get("pending", 1))

    def history(self, now: datetime, max_calls: int | None = None, t_left: float | None = None) -> dict:
        """One chunk: up to max_calls (<= 5) paced API calls that finish, with the
        rebuild of history and lines, inside t_left (resumable)."""
        season = nhl_season(now)
        start = date(season - 1, 10, 1)
        end = (now.astimezone(ET) - timedelta(days=1)).date()
        if max_calls is not None:
            max_calls = min(max_calls, self.HISTORY_MAX_CALLS)
        client = self.client(max_calls, self.chunk_deadline(t_left))
        with health.scope(self.sport):
            try:
                res = D.backfill(client, start, end)
            except D.TooManyRequests as e:
                health.fail("NHL API", f"rate limited: {e}")
                return {"changed": False, "error": "rate limited"}
            games = res.pop("games_list")
            t0 = self.clock()
            hist = D.build_history(D.Client(self.P.cache, max_calls=0), games)
            if len(hist):
                D.save_history(hist, self.P.history)
                self.hist = hist
            self._update_lines(games, hist)
            self.note_rebuild(self.clock() - t0)
            if res["errors"]:
                health.fail("NHL API", f"{len(res['errors'])} errors, e.g. {res['errors'][0]}")
            else:
                health.ok("NHL API", f"{res['complete']}/{res['games']} games cached, {res['calls']} calls")
        st = self.state()
        st["backfill"] = {k: res[k] for k in ("games", "complete", "pending", "calls")}
        st["history_at"] = now.isoformat()
        self._save(st)
        return {"changed": bool(res["calls"]), "calls": res["calls"]}

    def _update_lines(self, games: list[dict], hist: pd.DataFrame) -> None:
        cache = D.Client(self.P.cache, max_calls=0)
        positions = dict(zip(hist["player_id"], hist["position"])) if len(hist) else {}
        recent: dict[str, list] = {}
        for g in reversed(games):
            for t in (g["home"], g["away"]):
                recent.setdefault(t, [])
                if len(recent[t]) < 3:
                    recent[t].append(g["id"])
        out, source = {}, {}
        for team, gids in recent.items():
            docs = [(cache.cached("shifts", gid), cache.cached("pbp", gid)) for gid in gids]
            docs = [(s, p) for s, p in docs if s and (s.get("data") or [])]
            if docs:
                found = LN.infer_from_shifts([{"shifts": D.shifts_by_player(s), "pp": D.pp_windows(p)} for s, p in docs],
                                             positions)
                found = {pid: v for pid, v in found.items()
                         if any(rec.get("team") == team for s, _ in docs for rec in [D.shifts_by_player(s).get(pid, {})])}
                out.update(found)
                source[team] = "shift_charts"
            elif len(hist):
                recent_rows = hist[(hist["team"] == team) & (hist["position"] != "G")].sort_values("date")
                agg = recent_rows.groupby("player_id").tail(5).groupby("player_id").agg(
                    toi_s=("toi_s", "mean"), pp_g=("pp_g", "sum"), position=("position", "last"),
                    team=("team", "last")).reset_index()
                out.update(LN.infer_from_toi(agg.to_dict("records")))
                source[team] = "toi_rank"
        _write_json(self.P.state / "lines.json", {"players": {str(k): v for k, v in out.items()}, "source": source})

    def context(self, now: datetime) -> dict:
        self._ensure_slates(now)
        days = sorted({g["start_utc"].astimezone(ET).date() for s in self.slates.values() for g in s.games
                       if g.get("start_utc")})
        changed = False
        with health.scope(self.sport):
            if days:
                try:
                    ctx = D.scoreboard(days, self.get_json)
                    changed, self.ctx = ctx != self.ctx, ctx
                    health.ok("ESPN NHL scoreboard", f"{len(ctx) // 2} games, "
                              f"{sum(1 for c in ctx.values() if c.get('total')) // 2} with totals")
                except Exception as e:  # noqa: BLE001
                    health.fail("ESPN NHL scoreboard", e)
            try:
                inj = D.injuries(self.get_json)
                changed, self.injuries = changed or inj != self.injuries, inj
                health.ok("ESPN NHL injuries", f"{len(inj)} players listed")
            except Exception as e:  # noqa: BLE001
                health.fail("ESPN NHL injuries", e)
        st = self.state()
        st["context_at"], st["context"] = now.isoformat(), self.ctx
        self._save(st)
        return {"changed": changed}

    # ── model ───────────────────────────────────────────────────────────────
    def model_rows(self, players: list[dict], now: datetime) -> tuple[dict, dict]:
        hist = self._ensure_history()
        ids, rate = join_ids(players, hist)
        for p in players:
            p["player_id"] = ids.get(p["dk_player_id"])
            p["position"] = p["position"].split("/")[0]
        lines_doc = _read_json(self.P.state / "lines.json", {})
        lines = {int(k) if str(k).lstrip("-").isdigit() else k: v for k, v in (lines_doc.get("players") or {}).items()}
        dist = _read_json(self.P.state / "dist.json", None)
        day = now.astimezone(ET).date().isoformat()
        rows = M.project(players, hist, self.ctx, day, nhl_season(now), dist, lines)
        have_pbp = bool(list((self.P.cache / "pbp").glob("*.json"))) if (self.P.cache / "pbp").exists() else False
        sources = lines_doc.get("source") or {}
        self._lines_health(sources, hist, now)
        extras = {"join_rate": round(rate, 3), "history_rows": int(len(hist)),
                  "lines": {"source": sorted(set(sources.values())) or ["none"], "teams": len(sources)},
                  "correlation": {"model": "factor", "loadings": self.loadings()},
                  "scoring_gaps": [] if have_pbp else ["sh_points", "shootout_goals"]}
        if not have_pbp:
            extras["scoring"] = {**{k: self.cfg()["scoring"].get(k) for k in ("id", "verified", "source", "as_of")},
                                 "gaps": ["sh_points", "shootout_goals"]}
        return {r["dk_player_id"]: r for r in rows}, extras

    LINES_GRACE = timedelta(hours=24)

    def _lines_health(self, sources: dict, hist, now: datetime) -> None:
        """W3.7: warn ("NHL lines") when lines come from the TOI fallback (or none)
        for more than 24 h after history is available; clear it once shift charts
        populate. Nothing is written while lines are fine."""
        st = self.state()
        bad = bool(hist is not None and len(hist)) and (not sources or any(v != "shift_charts" for v in sources.values()))
        if not bad:
            if "lines_fallback_since" in st:
                st.pop("lines_fallback_since")
                self._save(st)
                health._table().pop("NHL lines", None)          # inside health.scope("NHL") (project)
            return
        since = st.get("lines_fallback_since")
        if since is None:
            st["lines_fallback_since"] = now.isoformat()
            self._save(st)
            return
        if now - datetime.fromisoformat(since) > self.LINES_GRACE:
            kinds = sorted(set(sources.values())) or ["none"]
            health.fail("NHL lines", f"line / PP units from {', '.join(kinds)} for over 24 h (no shift charts)")

    def estimate(self, rows: list[dict], kind: str) -> None:
        O.estimate(rows, kind)

    def extra_values(self, r: dict) -> list:
        ps = r.get("p_start")
        return [r.get("line") or "", r.get("pp_unit") or "", "" if ps is None else f"{float(ps):.3f}"]

    def extra_public(self, r: dict) -> dict:
        return {"line": r.get("line"), "pp_unit": r.get("pp_unit"), "line_confidence": r.get("line_confidence"),
                "p_start": r.get("p_start"), "env_source": r.get("env_source")}

    def run_audit(self, now: datetime) -> dict:
        return backtest.run_all(self._ensure_history(), out_root=self.data_dir, last_days=self.audit_days)


def join_ids(players: list[dict], hist: pd.DataFrame) -> tuple[dict, float]:
    """DK player -> NHL player id by normalised name + team (then name alone when unique)."""
    if hist is None or hist.empty:
        return {}, 0.0
    last = hist.sort_values("date").drop_duplicates("player_id", keep="last")
    by_nt, by_n = {}, {}
    for pid, n, t in zip(last["player_id"], last["name"], last["team"]):
        k = norm_name(str(n))
        by_nt[(k, t)] = pid
        by_n.setdefault(k, set()).add(pid)
    ids, hit = {}, 0
    for p in players:
        k = norm_name(p["name"])
        pid = by_nt.get((k, p["team"]))
        if pid is None and len(by_n.get(k, ())) == 1:
            pid = next(iter(by_n[k]))
        if pid is not None:
            ids[p["dk_player_id"]] = pid
            hit += 1
    return ids, hit / len(players) if players else 0.0
