"""Shared job runner for registry sports (Wave 2: NHL, CFB).

The scheduler calls the same job API as the NFL runner:

    lobby -> salaries -> context -> project -> opt (one slate per job) -> history -> audit
    sim (owner request, fast then exact)

A sport subclasses SportRunner and supplies the sport-specific parts: its
history and context jobs, the projection (`model_rows`), ownership (`estimate`),
the backtest (`run_audit`) and optional extra CSV columns (registry `csv_extra`).
Everything here runs inside health.scope(sport) and writes only under the
sport's data prefix. (NFL keeps its own Wave 1 runner unchanged.)
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .. import contests, health
from ..config import ET
from ..sources import draftkings
from . import get, slots
from .paths import paths
from .nfl.runner import (KEEP_AFTER_LAST_START, _BLANK_COLUMNS, _Patch, _iso, _key, _main_id, _opt_hash,
                         _players_sig, _read_json, _slate_hash, _worse, _write_json)

log = logging.getLogger(__name__)
LINEUPS_KEEP_DAYS = 14
USER_AGENT = "Mozilla/5.0 (compatible; dfs-research-client/1.0)"   # generic: no owner name, email or repo


def _now_iso() -> str:
    from datetime import datetime as _dt, timezone as _tz
    return _dt.now(_tz.utc).isoformat(timespec="seconds")


def _stamp() -> str:
    """R4 request start: sub-millisecond UTC timestamp (pacing gaps can be checked from the log)."""
    from datetime import datetime as _dt, timezone as _tz
    return _dt.now(_tz.utc).isoformat(timespec="microseconds")


class TooManyRequests(RuntimeError):
    pass


# ── fetching (cached, paced) ────────────────────────────────────────────────
class CachedClient:
    """One cached file per request under `cache/<kind>/<key>.json`, so backfills are
    resumable; `get_json(url)` does the network part (None: requests, paced).
    With `pace` > 0, requests are spaced at least `pace` seconds apart and 429 /
    5xx answers back off exponentially (3 consecutive 429s raise)."""

    def __init__(self, cache, get_json=None, pace: float = 0.0, max_calls: int | None = None,
                 deadline: float | None = None, clock=time.monotonic, sleep=time.sleep, manifest=None):
        self.cache = Path(cache)
        self.get_json = get_json
        self.pace = pace
        self.max_calls = max_calls
        self.deadline = deadline          # clock() time by which the last call must have returned
        self.clock, self.sleep = clock, sleep
        self.calls = 0
        self.errors: list[str] = []
        # with pacing, the first call also waits `pace` (a chunk follows other requests in the same loop)
        self._last = clock() if pace > 0 else -1e18
        self._latency = 0.0               # the last call's duration (next call assumed as slow)
        self._started = None              # R4: wall-clock start of the last request sent
        self.counts: dict[str, int] = {}
        # W3.8: dev backfills append {path, url, fetched_at, bytes, sha256} lines here
        self.manifest = Path(manifest) if manifest else None

    def _wait(self) -> float:
        return max(0.0, self.pace - (self.clock() - self._last))

    def budget_left(self) -> bool:
        if self.max_calls is not None and self.calls >= self.max_calls:
            return False
        return self.deadline is None or self.clock() + self._wait() + self._latency <= self.deadline

    def _paced(self, fn, url):
        """Call fn(url) no sooner than `pace` seconds after the previous call (any get_json)."""
        w = self._wait()
        if w > 0:
            self.sleep(w)
        t0 = self._last = self.clock()
        self._started = _stamp()              # R4 (W3R1-O2): taken after the pacing wait, as the request goes out
        try:
            return fn(url)
        finally:
            self._latency = self.clock() - t0

    def path(self, kind: str, key) -> Path:
        return self.cache / kind / f"{key}.json"

    def cached(self, kind: str, key):
        p = self.path(kind, key)
        if p.exists():
            try:
                return json.loads(p.read_text())
            except ValueError:
                p.unlink()
        return None

    def fetch(self, kind: str, key, url: str, valid=None):
        hit = self.cached(kind, key)
        if hit is not None:
            return hit
        if not self.budget_left():
            return None
        self._started = None
        doc = self._get(url)
        started = self._started or _stamp()       # R4: when the (last) request was sent
        self.calls += 1
        host = url.split("/")[2]
        self.counts[host] = self.counts.get(host, 0) + 1
        if doc is None or (valid and not valid(doc)):
            self.errors.append(f"{kind} {key}: invalid response")
            return None
        p = self.path(kind, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        body = json.dumps(doc, separators=(",", ":"))
        tmp.write_text(body)
        tmp.replace(p)
        if self.manifest is not None:
            try:
                rel = str(p.resolve().relative_to(self.manifest.resolve().parent))
            except ValueError:
                rel = str(p)
            with self.manifest.open("a") as f:
                f.write(json.dumps({"path": rel, "url": url, "started_at": started, "fetched_at": _now_iso(),
                                    "bytes": len(body.encode()),
                                    "sha256": hashlib.sha256(body.encode()).hexdigest()}) + "\n")
        return doc

    def _get(self, url: str):
        if self.get_json is not None:
            try:
                return self._paced(self.get_json, url)
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"{url}: {e}")
                return None
        import requests
        streak = 0
        for attempt in range(6):
            try:
                r = self._paced(lambda u: requests.get(u, headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                                                       timeout=30), url)
            except requests.RequestException as e:
                self.errors.append(f"{url}: {type(e).__name__}")
                time.sleep(2 ** (attempt + 1))
                continue
            if r.status_code == 429:
                streak += 1
                if streak >= 3:
                    raise TooManyRequests(url)
                time.sleep(2 ** (attempt + 1))
                continue
            if r.status_code >= 500:
                time.sleep(2 ** (attempt + 1))
                continue
            if r.status_code != 200:
                self.errors.append(f"{url}: HTTP {r.status_code}")
                return None
            try:
                return r.json()
            except ValueError:
                self.errors.append(f"{url}: not JSON")
                return None
        self.errors.append(f"{url}: gave up after retries")
        return None



class SportRunner:
    sport = ""
    no_slate_message = ""
    opt_other_classics = 1
    showdown_opt_within = timedelta(hours=12)
    rules_extra: dict = {"max_per_team": 8}
    chunked_history = True
    attribution = ""
    blank_columns = _BLANK_COLUMNS      # basketball-only columns written empty (golf keeps LiveFP / GameProgress)
    pace = 1.0                  # F3: production history clients, <= 1 request/s per host
    clock = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)
    HISTORY_MAX_CALLS = 5       # AC31: a history chunk makes at most 5 calls
    REBUILD_DEFAULT_S = 3.0     # rebuild estimate before any rebuild was timed
    DEADLINE_MARGIN_S = 3.0

    def chunk_deadline(self, t_left: float | None) -> float | None:
        """Monotonic time by which the chunk's last call must have returned: start +
        t_left - margin - the EWMA of past rebuilds (the rebuild runs after the calls)."""
        if t_left is None:
            return None
        est = float((self.state().get("rebuild_ewma_s") or self.REBUILD_DEFAULT_S))
        return self.clock() + float(t_left) - self.DEADLINE_MARGIN_S - est

    def note_rebuild(self, seconds: float) -> None:
        st = self.state()
        old = st.get("rebuild_ewma_s")
        st["rebuild_ewma_s"] = round(seconds if old is None else 0.7 * float(old) + 0.3 * seconds, 3)
        self._save(st)

    def __init__(self, data_dir=None, get_json=None, get_text=None):
        self.data_dir = data_dir
        self.get_json = get_json
        self.get_text = get_text
        self.slates: dict[int, draftkings.Slate] = {}
        self.rows: dict[int, list[dict]] = {}
        self.ctx: dict[str, dict] = {}
        self.injuries: list[dict] = []
        self.hist: pd.DataFrame | None = None

    # ── sport hooks ─────────────────────────────────────────────────────────
    def model_rows(self, players: list[dict], now: datetime) -> tuple[dict, dict]:
        """({dk_player_id: projected row}, meta extras)."""
        raise NotImplementedError

    def estimate(self, rows: list[dict], kind: str) -> None:
        raise NotImplementedError

    def slate_rows(self, s, base_rows: dict) -> dict:
        """The projected rows for one draft group, {dk_player_id: row}. Every
        group shares `base_rows` unless a sport models groups separately (NAS:
        one race per group, W4a Critic C1)."""
        return base_rows

    def load_history(self) -> pd.DataFrame:
        raise NotImplementedError

    def run_audit(self, now: datetime) -> dict:
        raise NotImplementedError

    def backfill_pending(self) -> bool:
        return False

    def extra_values(self, r: dict) -> list:
        return []

    def bank_for(self, dg: int, kind: str = "classic", owner: bool = False):
        """(draftable ids, S x P scenarios) for scenario-bank sports (W3.3.1), else None."""
        return None

    def sim_rows(self, rows: list[dict]) -> list[dict]:
        """The players sims and opt% may use (CFB prunes huge slates)."""
        return rows

    def extra_public(self, r: dict) -> dict:
        return {}

    # ── paths / state ────────────────────────────────────────────────────────
    @property
    def P(self):
        return paths(self.sport, self.data_dir)

    def state(self) -> dict:
        return _read_json(self.P.state / "run_state.json", {})

    def _save(self, st: dict) -> None:
        _write_json(self.P.state / "run_state.json", st)

    def _http(self):
        return _Patch(draftkings, get_json=self.get_json, get_text=self.get_text)

    def cfg(self) -> dict:
        return get(self.sport)

    # ── scheduler interface ─────────────────────────────────────────────────
    def status(self, now: datetime) -> dict:
        st = self.state()
        groups = list((st.get("groups") or {}).values())
        starts = [d for g in groups for s in (g.get("game_starts") or [g.get("start_utc")]) if (d := draftkings.parse_dt(s))]
        upcoming = [s for s in starts if s > now]
        started = [s for s in starts if s <= now]
        last = max(starts) if starts else None
        return {"groups": len(groups), "next_lock": min(upcoming) if upcoming else None,
                "in_progress": bool(started and last and now < last + timedelta(hours=4)),
                "last_group_seen_at": st.get("last_group_seen_at"), "empty_polls": int(st.get("empty_polls", 0)),
                "slates": len(groups)}

    def opt_candidates(self, now: datetime) -> list[int]:
        groups = [g for g in (self.state().get("groups") or {}).values()
                  if (draftkings.parse_dt(g.get("start_utc")) or now) > now]
        classic = [g for g in groups if g.get("kind") == "classic"]
        feat = [g for g in classic if g.get("featured")]
        others = sorted([g for g in classic if not g.get("featured")], key=lambda g: -int(g.get("game_count") or 0))
        sd = [g for g in groups if g.get("kind") == "showdown"
              and draftkings.parse_dt(g.get("start_utc")) - now <= self.showdown_opt_within]
        return [int(g["draft_group_id"]) for g in feat + others[:self.opt_other_classics] + sd]

    def opt_needed(self, dg: int) -> bool:
        rows = self.rows.get(dg)
        if not rows:
            return False
        return ((self.state().get("opt") or {}).get(str(dg)) or {}).get("hash") != _opt_hash(rows)

    def dg_index(self) -> dict[str, str]:
        return {str(k): self.sport for k in (self.state().get("groups") or {})}

    # ── jobs ────────────────────────────────────────────────────────────────
    def lobby(self, now: datetime) -> dict:
        st = self.state()
        groups = st.get("groups") or {}
        with health.scope(self.sport), self._http():
            try:
                listed = draftkings.list_draft_groups(now, self.sport)
            except Exception as e:  # noqa: BLE001
                return {"changed": False, "error": str(e)}
        before = json.dumps(sorted(groups), default=str)
        for s in listed:
            groups[str(s.draft_group_id)] = {**(groups.get(str(s.draft_group_id)) or {}), **draftkings.slate_header(s),
                                             "seen_at": _iso(now)}
        ids = {str(s.draft_group_id) for s in listed}
        for dg in list(groups):
            if dg in ids:
                continue
            g = groups[dg]
            last = draftkings.parse_dt(g.get("last_start")) or draftkings.parse_dt(g.get("start_utc"))
            if last is None or now > last + KEEP_AFTER_LAST_START:
                groups.pop(dg)
                self.slates.pop(int(dg), None)
                self.rows.pop(int(dg), None)
        st["groups"] = groups
        st["empty_polls"] = 0 if listed else int(st.get("empty_polls", 0)) + 1
        if listed:
            st["last_group_seen_at"] = _iso(now)
        st["lobby_at"] = _iso(now)
        self._save(st)
        return {"changed": json.dumps(sorted(groups), default=str) != before}

    def salaries(self, now: datetime, ttl_s: float | None = 900.0) -> dict:
        st = self.state()
        groups = st.get("groups") or {}
        changed = False
        with health.scope(self.sport), self._http():
            for dg, h in groups.items():
                s = draftkings.slate_from_header(h)
                try:
                    draftkings.load_draftables(s, self.sport, ttl_s=ttl_s)
                except Exception as e:  # noqa: BLE001
                    h["skipped"] = str(e)[:120]
                    continue
                if not s.players:
                    h["skipped"] = "no players"
                    continue
                h.pop("skipped", None)
                old = self.slates.get(int(dg))
                changed = changed or old is None or _players_sig(old) != _players_sig(s)
                self.slates[int(dg)] = s
                starts = sorted(_iso(g["start_utc"]) for g in s.games if g.get("start_utc"))
                h.update(kind=s.kind, game_count=s.game_count, game_starts=starts,
                         last_start=starts[-1] if starts else h.get("start_utc"), excluded=dict(s.excluded or {}))
                archive_prelock(self.sport, s, now, self.data_dir)
        st["groups"] = groups
        st["salaries_at"] = _iso(now)
        self._save(st)
        return {"changed": changed}

    def project(self, now: datetime) -> dict:
        P, st, cfg = self.P, self.state(), self.cfg()
        with health.scope(self.sport):
            if not (st.get("groups") or {}):
                return self._no_slate(now, st)
            self._ensure_slates(now)
            slates = draftkings.sort_slates([s for s in self.slates.values() if s.players])
            if not slates:
                return self._no_slate(now, st)
            if not self.ctx:
                self.ctx = st.get("context") or {}
            injuries = {(i["team"], _key(i["name"])): i["status"] for i in self.injuries}
            players: dict[str, dict] = {}
            for s in slates:
                for p in s.players:
                    q = players.setdefault(p["dk_player_id"], dict(p, status=""))
                    q["status"] = _worse(q["status"], _worse(p.get("dk_status", ""),
                                                             injuries.get((p["team"], _key(p["name"])), "")))
            base_rows, extras = self.model_rows(list(players.values()), now)
            opt_cache = st.get("opt") or {}
            main_id = _main_id(slates)
            slate_meta = []
            for s in slates:
                srows = []
                src = self.slate_rows(s, base_rows)
                for p in s.players:
                    r = dict(src[p["dk_player_id"]])
                    r.update(draftable_id=p["draftable_id"], cpt_id=p.get("cpt_id"), cpt_salary=p.get("cpt_salary"),
                             salary=p["salary"], position=p["position"])
                    r["value"] = round(r["proj"] / (r["salary"] / 1000.0), 3) if r["salary"] else 0.0
                    srows.append(r)
                self.estimate(srows, s.kind)
                cached = opt_cache.get(str(s.draft_group_id)) or {}
                rates = cached.get("rates") if cached.get("hash") == _opt_hash(srows) else None
                for r in srows:
                    r["opt_pct"], r["lev"] = (rates or {}).get(str(r.get("draftable_id")), (0.0, -r.get("own", 0.0)))
                self.rows[s.draft_group_id] = srows
                self.write_csv(P.slates / f"{s.draft_group_id}.csv", srows)
                if s.draft_group_id == main_id:
                    self.write_csv(P.root / "projections.csv", srows)
                if not any(g.get("start_utc") and g["start_utc"] <= now for g in s.games):
                    try:
                        contests.snapshot(s.draft_group_id, now.astimezone(ET).date().isoformat(), srows, sport=self.sport)
                    except OSError:
                        pass
                slate_meta.append(self._slate_meta(s, srows, now, main_id))
            all_rows = list(base_rows.values())
            changes = self._injury_log(all_rows, now)
            _write_json(P.root / "slates.json", slate_meta)
            main_rows = {r["dk_player_id"]: r for r in self.rows.get(main_id, [])}
            from ..run import public
            _write_json(P.root / "projections.json", {
                "date": now.astimezone(ET).date().isoformat(), "updated_at": _iso(now), "sport": self.sport,
                "players": [public(r) | {"own": (main_rows.get(r["dk_player_id"]) or {}).get("own"),
                                         "opt_pct": (main_rows.get(r["dk_player_id"]) or {}).get("opt_pct"),
                                         "team": r["team"], "implied_total": r.get("implied_total"),
                                         "dk_avg": r.get("dk_avg"), **self.extra_public(r)} for r in all_rows]})
            unlocked = [g["start_utc"] for s in slates for g in s.games if g.get("start_utc") and g["start_utc"] > now]
            excluded: dict = {}
            for h in (st.get("groups") or {}).values():
                for k, v in (h.get("excluded") or {}).items():
                    excluded[k] = excluded.get(k, 0) + int(v)
            meta = {"updated_at": _iso(now), "date": now.astimezone(ET).date().isoformat(), "sport": self.sport,
                    "slates": [{"id": m["id"], "name": m["name"], "main": m["main"]} for m in slate_meta],
                    "players": len(all_rows), "next_lock_utc": _iso(min(unlocked)) if unlocked else None,
                    "scoring": {k: cfg["scoring"].get(k) for k in ("id", "verified", "source", "as_of")},
                    "excluded_players": excluded, "rules": self.rules(), "changes_this_run": len(changes),
                    "attribution": self.attribution, **extras,
                    "sources": health.snapshot(self.sport), "control": {"auth": "hmac-v1"}}
            _write_json(P.root / "meta.json", meta)
            if not (P.root / "audit.json").exists():
                _write_json(P.root / "audit.json", {"version": 1, "sport": self.sport, "note": "Backtest pending (weekly)",
                                                    "scoring": meta["scoring"]})
            content = hashlib.sha1(json.dumps([[(r["dk_player_id"], r["proj"], r.get("own"), r.get("status"))
                                                for r in self.rows[s.draft_group_id]] for s in slates],
                                              default=str).encode()).hexdigest()
            changed = content != st.get("content")
            st = self.state()
            st["content"], st["project_at"], st["last_run"] = content, _iso(now), _iso(now)
            self._save(st)
            return {"changed": changed}

    def opt(self, now: datetime, dg: int) -> dict:
        from .. import ownership
        rows, s = self.rows.get(dg), self.slates.get(dg)
        if not rows or s is None:
            return {"changed": False}
        proj = self.cfg().get("projection") or {}
        work = [dict(r) for r in self.sim_rows(rows)]
        sims_n = int(proj.get("opt_sims_showdown" if s.kind == "showdown" else "opt_sims", 600))
        bank = self.bank_for(dg, s.kind)
        with health.scope(self.sport):
            if bank is not None:
                bank_optimal_rates(work, s.kind, self.rules(), bank, sims_n, slots.spec(self.sport, s.kind))
            else:
                ownership.optimal_rates(work, s.kind, self.rules(), None, sims=sims_n,
                                        spec=slots.spec(self.sport, s.kind), loadings=self.loadings())
        rates = {str(r.get("draftable_id")): (round(r["opt_pct"], 3), round(r["lev"], 3)) for r in work}
        st = self.state()
        st.setdefault("opt", {})[str(dg)] = {"hash": _opt_hash(rows), "rates": rates, "at": _iso(now)}
        self._save(st)
        for r in rows:
            r["opt_pct"], r["lev"] = rates.get(str(r.get("draftable_id")), (0.0, -r.get("own", 0.0)))
        self.write_csv(self.P.slates / f"{dg}.csv", rows)
        if dg == _main_id(list(self.slates.values())):
            self.write_csv(self.P.root / "projections.csv", rows)
        return {"changed": True}

    def sim(self, now: datetime, request: dict) -> dict:
        from .. import sim
        dg = int(request["slate_id"])
        if dg not in self.rows:
            self.project(now)
        rows, s = self.rows.get(dg), self.slates.get(dg)
        if not rows or s is None or any(g.get("start_utc") and g["start_utc"] <= now for g in s.games):
            return {"sims_ran": [], "sim_errors": []}
        phase = request.get("phase", "fast")
        fast = (self.cfg().get("sim") or {}).get("fast") if phase == "fast" else None
        try:
            with health.scope(self.sport):
                res = sim.build_slate_lineups([dict(r) for r in self.sim_rows(rows)], self.rules(), {},
                                              exact=(phase == "exact"),
                                              seed=int(now.timestamp()) % 100000, kind=s.kind,
                                              spec=slots.spec(self.sport, s.kind), loadings=self.loadings(),
                                              n_lineups=(fast or {}).get("lineups"), sims=(fast or {}).get("sims"),
                                              bank=self.bank_for(dg, s.kind, owner=True))
        except Exception as e:  # noqa: BLE001
            log.exception("%s simulation failed for %s: %s", self.sport, dg, e)
            return {"sims_ran": [], "sim_errors": [str(e)]}
        res.update({"generated_at": _iso(now), "slate_id": dg, "phase": phase, "inputs": _slate_hash(rows),
                    "request": request.get("req"), "sport": self.sport})
        _write_json(self.P.lineups / f"{dg}.json", res)
        st = self.state()
        st.setdefault("sims", {})[str(dg)] = {"hash": _slate_hash(rows), "phase": phase, "at": _iso(now)}
        self._save(st)
        self._prune_lineups()
        doc = _read_json(self.P.root / "slates.json", [])
        for m in doc:
            if m.get("id") == dg:
                m["lineups_file"], m["lineups_phase"] = f"lineups/{dg}.json", phase
        _write_json(self.P.root / "slates.json", doc)
        return {"sims_ran": [(dg, phase)], "sim_errors": []}

    def audit(self, now: datetime) -> dict:
        hist = self._ensure_history()
        if hist is None or hist.empty:
            return {"changed": False, "skipped": f"no {self.sport} history yet"}
        with health.scope(self.sport):
            try:
                self.run_audit(now)
                health.ok(f"{self.sport} backtest", "audit.json refreshed")
                reconcile_safe(self.sport, hist, now, self.data_dir)
            except Exception as e:  # noqa: BLE001
                health.fail(f"{self.sport} backtest", e)
                return {"changed": False, "error": str(e)}
        st = self.state()
        st["audit_at"] = _iso(now)
        self._save(st)
        return {"changed": True}

    # ── helpers ─────────────────────────────────────────────────────────────
    def rules(self) -> dict:
        k = self.cfg()["kinds"]
        return {**self.rules_extra, "max_per_game": len(k["classic"]["slots"]),
                "min_salary": k["classic"]["pool_min_salary"], "min_salary_showdown": (k.get("showdown") or k["classic"])["pool_min_salary"],
                "stack_rules": k["classic"].get("stack_rules"), "field_min_salary": k["classic"]["field_min_salary"]}

    def loadings(self) -> dict:
        fit = _read_json(self.P.state / "corr.json", {})
        return fit["loadings"] if fit.get("used") and fit.get("loadings") else self.cfg()["corr"].get("loadings")

    def write_csv(self, path, rows: list[dict]) -> None:
        """The NBA header and format (run.csv_row), basketball-only columns empty,
        plus the sport's registry csv_extra columns (e.g. NHL Line,PP,PStart)."""
        from ..run import CSV_HEADER, csv_row
        extra = list(self.cfg().get("csv_extra") or [])
        blank = [CSV_HEADER.index(c) for c in self.blank_columns]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(CSV_HEADER + extra)
            for r in sorted(rows, key=lambda r: -r["proj"]):
                row = csv_row({**r, "proj_minutes": 0.0, "fpts_min": 0.0})
                for i in blank:
                    row[i] = ""
                w.writerow(row + self.extra_values(r)[:len(extra)])
        tmp.replace(path)

    def _ensure_slates(self, now: datetime) -> None:
        groups = self.state().get("groups") or {}
        if groups and any(int(dg) not in self.slates for dg in groups):
            self.salaries(now, ttl_s=10 * 365 * 86400.0)

    def _ensure_history(self) -> pd.DataFrame:
        if self.hist is None:
            self.hist = self.load_history()
        return self.hist

    def _slate_meta(self, s, srows, now, main_id) -> dict:
        games = []
        for g in s.games:
            stt = g.get("start_utc")
            games.append({"name": g.get("name"), "home": g.get("home"), "away": g.get("away"), "start_utc": _iso(stt),
                          "start_et": stt.astimezone(ET).strftime("%a %-I:%M %p") if stt else None,
                          "start_minutes": (stt.astimezone(ET).hour * 60 + stt.astimezone(ET).minute) if stt else None,
                          "locked": bool(stt and stt <= now)})
        n = len(s.games)
        lfile = f"lineups/{s.draft_group_id}.json"
        sims = (self.state().get("sims") or {}).get(str(s.draft_group_id), {})
        return {"id": s.draft_group_id, "name": s.name, "main": s.draft_group_id == main_id, "kind": s.kind,
                "contest_locked": any(g["locked"] for g in games), "start_utc": _iso(s.start_utc), "game_count": n,
                "file": f"slates/{s.draft_group_id}.csv",
                "lineups_file": lfile if (self.P.root / lfile).exists() else None, "spotlight_file": None,
                "size_bucket": "small" if n <= 3 else "medium" if n <= 7 else "large",
                "lineups_phase": sims.get("phase"), "inputs": _slate_hash(srows), "games": games,
                "locked": all(g["locked"] for g in games) if games else False, "sport": self.sport}

    def _injury_log(self, rows: list[dict], now: datetime) -> list[dict]:
        P = self.P
        old = _read_json(P.state / "injuries.json", {})
        new = {f"{r['name']}|{r['team']}": r.get("status") or "" for r in rows}
        changes = [{"name": k.split("|")[0], "team": k.split("|")[1], "from": old.get(k, ""), "to": v, "at": _iso(now)}
                   for k, v in new.items() if k in old and old[k] != v]
        path = P.root / "injury_log.json"
        if changes or not path.exists():
            _write_json(path, (changes + _read_json(path, []))[:300])
        _write_json(P.state / "injuries.json", {**old, **new})
        return changes

    def _no_slate(self, now: datetime, st: dict) -> dict:
        from . import in_season
        P, cfg = self.P, self.cfg()
        msg = self.no_slate_message if in_season(self.sport, now) else cfg["season"].get("note_off", self.no_slate_message)
        meta = {"updated_at": _iso(now), "date": now.astimezone(ET).date().isoformat(), "sport": self.sport,
                "slates": [], "message": msg, "scoring": {k: cfg["scoring"].get(k) for k in ("id", "verified")},
                "sources": health.snapshot(self.sport), "control": {"auth": "hmac-v1"}}
        before = _read_json(P.root / "meta.json", {})
        _write_json(P.root / "meta.json", meta)
        _write_json(P.root / "slates.json", [])
        if not (P.root / "injury_log.json").exists():
            _write_json(P.root / "injury_log.json", [])
        self.rows.clear()
        st["project_at"] = _iso(now)
        self._save(st)
        return {"changed": before.get("message") != msg or before.get("slates") != []}

    def _prune_lineups(self) -> None:
        cutoff = time.time() - LINEUPS_KEEP_DAYS * 86400
        for f in self.P.lineups.glob("*.json") if self.P.lineups.exists() else []:
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
            except OSError:
                pass


# ── W3.3.5 pre-lock archive ──────────────────────────────────────────────────
def first_lock(s) -> datetime | None:
    starts = [g["start_utc"] for g in (s.games or []) if g.get("start_utc")]
    return min(starts) if starts else s.start_utc


def archive_prelock(sport: str, s, now: datetime, data_dir=None) -> bool:
    """Copy the group's salary CSV (the last good fetch) to
    state/salaries_prelock/{dg}.csv while the group is still unlocked. Never
    overwritten after the first lock, and never replaced by a stripped or
    header-only body (DK strips locked groups)."""
    src = draftkings._salary_cache(s.draft_group_id, sport) if data_dir is None else \
        paths(sport, data_dir).state / "salaries" / f"{s.draft_group_id}.csv"
    prune_prelock(sport, now, data_dir)
    lock = first_lock(s)
    if not src.exists() or (lock is not None and now >= lock):
        return False
    body = src.read_bytes()
    if len(body) < draftkings.MIN_CSV_BYTES or len(body.splitlines()) < 2:
        return False
    dst = paths(sport, data_dir).state / "salaries_prelock" / f"{s.draft_group_id}.csv"
    if dst.exists() and dst.read_bytes() == body:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(body)
    tmp.replace(dst)
    return True


PRELOCK_KEEP = timedelta(days=45)       # R2: reconciliation reads 28 days; bounds data-branch growth


def prune_prelock(sport: str, now: datetime, data_dir=None) -> list[str]:
    folder = paths(sport, data_dir).state / "salaries_prelock"
    gone = []
    for f in sorted(folder.glob("*.csv")) if folder.exists() else []:
        if now.timestamp() - f.stat().st_mtime > PRELOCK_KEEP.total_seconds():
            f.unlink()
            gone.append(f.name)
    return gone


def bank_optimal_rates(rows: list[dict], kind: str, rules: dict, bank: tuple, sims: int, spec, seed: int = 7) -> None:
    """opt% / leverage for scenario-bank sports: share of bank draws in which the
    player is in the best legal lineup (same rules as lineup building)."""
    from .. import sim
    for r in rows:
        r["opt_pct"], r["lev"] = 0.0, -float(r.get("own", 0.0))
    pool = sim.build_pool(rows, kind, spec, bank=bank)
    if len(pool.mu) < pool.spec.size:
        return
    rng = np.random.default_rng(seed)
    counts = np.zeros(len(pool.mu))
    done = dropped = 0
    # F2 (W3 Round 1): no dropped draws. Individual 6-slot sports solve every draw
    # exactly (HiGHS); otherwise a greedy miss falls back to the exact solver.
    exact_all = sim.have_highs() and not pool.spec.team_sport and pool.spec.size <= 6
    for score in sim.sample_scores(pool, sims, rng, {}).astype(np.float64):
        if exact_all:     # W3R1-O1: the whole pool is a candidate (no top-k pruning)
            lu = sim.exact_lineup(score, pool, rules, None, k=len(pool.mu))
        else:
            lu = sim.best_lineup(score, pool, rules)
            if lu is None and sim.have_highs():
                lu = sim.exact_lineup(score, pool, rules, None)
        if lu:
            counts[list(lu)] += 1
            done += 1
        else:
            dropped += 1
    if sims and dropped / sims > 0.02:
        health.fail(f"{spec.sport} opt%", f"{dropped} of {sims} simulated slates had no lineup (no exact solver)")
    if not done:
        return
    by_id = {int(pool.ids[i]): 100.0 * counts[i] / done for i in range(len(pool.ids))}
    for r in rows:
        r["opt_pct"] = by_id.get(int(r.get("draftable_id") or 0), 0.0)
        r["lev"] = r["opt_pct"] - float(r.get("own", 0.0))


def collect_prelock(sport: str, now: datetime, data_dir=None, get_json=None, get_text=None) -> dict:
    """W3.3.7 collect-only (CFB while disabled): list the sport's lobby groups and
    archive each unlocked group's salary CSV (never after its lock, never a
    header-only body). Owner rule: nothing of a collect-only sport is published, so
    the archive lives in the local, unpublished cache dir
    (<cache>/<sport>/salaries_prelock/{dg}.csv plus collect.json), never under data/;
    no projections, no slates, no sports.json entry."""
    P = paths(sport, data_dir)
    local = P.cache
    log_path = local / "collect.json"
    rec = _read_json(log_path, {"groups": {}})
    got = 0
    with health.scope(sport), _Patch(draftkings, get_json=get_json, get_text=get_text):
        try:
            listed = draftkings.list_draft_groups(now, sport)
        except Exception as e:  # noqa: BLE001
            return {"changed": False, "error": str(e)}
        for s in listed:
            if s.start_utc is not None and now >= s.start_utc:
                continue
            try:
                text = draftkings.get_text(draftkings.SALARY_CSV_URL.format(ct=s.contest_type, dg=s.draft_group_id))
            except Exception as e:  # noqa: BLE001
                rec["groups"][str(s.draft_group_id)] = {"error": str(e)[:120], "at": _iso(now)}
                continue
            body = text.encode()
            if len(body) < draftkings.MIN_CSV_BYTES or len(text.splitlines()) < 2:
                continue
            dst = local / "salaries_prelock" / f"{s.draft_group_id}.csv"
            if not dst.exists() or dst.read_bytes() != body:
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".tmp")
                tmp.write_bytes(body)
                tmp.replace(dst)
                got += 1
            rec["groups"][str(s.draft_group_id)] = {"kind": s.kind, "start_utc": _iso(s.start_utc), "archived_at": _iso(now)}
    rec["last"] = _iso(now)
    _write_json(log_path, rec)
    return {"changed": bool(got), "archived": got}


def reconcile_safe(sport: str, hist, now: datetime, data_dir=None) -> None:
    """W3.3.6: write <sport>/reconcile.json; a failure never fails the audit."""
    try:
        from . import reconcile
        reconcile.run(sport, hist, now, data_dir)
    except Exception as e:  # noqa: BLE001
        log.warning("%s reconciliation failed: %s", sport, e)
