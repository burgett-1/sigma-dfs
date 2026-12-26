"""Live loop: `python -m pipeline.live --minutes 30` (started by the Mac updater).

Every pass (about once a minute) re-reads the injury report, starting lineups,
DraftKings and the betting markets, re-projects every player and publishes to
the `data` branch the site reads.

Lineups are built only when you ask: in owner mode the site's "Run on my Mac"
button sends an HMAC-signed request on your private control channel (a secret
ntfy topic set up with `python -m pipeline.owner_setup`). The loop picks it up
within a few seconds, runs 10,000 lineups x 1,000,000 simulated contests for that
slate with the projections as they stand, publishes the pool, then upgrades it
to exactly-solved lineups. Progress is published in run_status.json.

A watchdog ends any pass that hangs; the updater script restarts the loop.

Other sports (pipeline/scheduler.py) run after the NBA pass in whatever is left
of each interval; the NBA pass itself, its interval and the 600 s background
block are unchanged. SIGMA_SPORTS=NBA turns the other sports off entirely.
Owner sim requests for a non-NBA draft group (data/state/dg_index.json) go to
that sport's runner and report `sport` in run_status.json.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

from . import contest_reminders, contests, health, owner, patterns, run as runner
from .config import DATA_DIR
from .http import session

log = logging.getLogger("pipeline.live")
PASS_TIMEOUT = 20 * 60   # a pass (incl. a requested simulation) longer than this is treated as hung


def publish() -> bool:
    """Commit the data directory as one rolling commit and push it."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}     # never sit waiting for a password

    def git(*args, check=True):
        return subprocess.run(["git", "-C", str(DATA_DIR), *args], check=check,
                              capture_output=True, text=True, env=env, timeout=180)

    if not (DATA_DIR / ".git").exists():
        log.info("data directory is not a git worktree; skipping publish")
        return False
    git("add", "-A")
    has_head = git("rev-parse", "-q", "--verify", "HEAD", check=False).returncode == 0
    if has_head and git("diff", "--cached", "--quiet", check=False).returncode == 0:
        return False
    tree = git("write-tree").stdout.strip()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    commit = git("commit-tree", tree, "-m", f"data {stamp}").stdout.strip()
    for attempt in range(4):
        try:
            r = git("push", "-f", "origin", f"{commit}:refs/heads/data", check=False)
        except subprocess.TimeoutExpired:
            log.warning("push timed out, retrying")
            continue
        if r.returncode == 0:
            git("reset", "-q", "--soft", commit)
            log.info("published %s", commit[:8])
            return True
        log.warning("push failed (%s), retrying", r.stderr.strip()[:200])
        time.sleep(5 * (attempt + 1))
    return False


class Control:
    """Owner run requests from the site, delivered on a secret ntfy topic and
    signed with the owner's key (pipeline/owner.py). Unsigned, stale, replayed or
    rate-limited messages are dropped; the log shows reason counts only, never
    the message, key or topic."""
    LOG_EVERY = 60.0

    def __init__(self, cfg: dict, nonces: "owner.NonceStore | None" = None,
                 limiter: "owner.RateLimiter | None" = None):
        self.cfg = cfg
        self.url = f"{cfg['server'].rstrip('/')}/{cfg['topic']}/json"
        self.since = str(int(time.time()))      # ignore requests sent before we started
        self.nonces = nonces if nonces is not None else owner.NonceStore()
        self.limiter = limiter if limiter is not None else owner.RateLimiter()
        self.ignored: dict[str, int] = {}
        self._logged = 0.0
        self.pending: list[dict] = []          # requests seen by check() while other sports' jobs ran
        self.scheduler = None

    def _summary(self) -> None:
        if self.ignored and time.time() - self._logged >= self.LOG_EVERY:
            n = sum(self.ignored.values())
            log.info("control: ignored %d request%s (%s)", n, "" if n == 1 else "s",
                     ", ".join(f"{k} {v}" for k, v in sorted(self.ignored.items())))
            self.ignored, self._logged = {}, time.time()

    def check(self) -> bool:
        """Poll now and keep any valid request for the next take(); True if one is waiting."""
        self.pending = (self.pending + self.poll())[-1:]
        return bool(self.pending)

    def take(self) -> list[dict]:
        """Requests stashed by check() plus a fresh poll (the newest valid one)."""
        out = (self.pending + self.poll())[-1:]
        self.pending = []
        return out

    def poll(self) -> list[dict]:
        try:
            r = session().get(self.url, params={"poll": "1", "since": self.since}, timeout=15)
            r.raise_for_status()
        except Exception as e:  # noqa: BLE001
            log.debug("control poll failed: %s", type(e).__name__)
            return []
        out = []
        for line in r.text.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if not isinstance(ev, dict) or ev.get("event") != "message":
                continue
            self.since = ev.get("id") or self.since
            ok, why, req = owner.verify(ev.get("message") or "", self.cfg, time.time(), self.nonces, self.limiter)
            if ok:
                log.info("control: accepted run slate=%s req=%s", req["slate_id"], req["req"])
                out = [req]                     # only the newest valid request is run
            else:
                self.ignored[why] = self.ignored.get(why, 0) + 1
        self._summary()
        return out

    def run(self, req: dict, do_notify: bool) -> None:
        """handle_request inside the rate limiter."""
        self.limiter.start()
        try:
            if self.scheduler is not None:
                handle_request(req, do_notify=do_notify, scheduler=self.scheduler)
            else:
                handle_request(req, do_notify=do_notify)
        finally:
            self.limiter.finish()


def make_control() -> "Control | None":
    """Remote runs only with a valid private owner config; CONTROL_TOPIC is ignored."""
    cfg = owner.load_config()
    if cfg:
        return Control(cfg)
    if os.environ.get("CONTROL_TOPIC", "").strip():
        log.info("Remote runs are off until you run `python -m pipeline.owner_setup`. The old CONTROL_TOPIC is ignored.")
    return None


class NewsWatch:
    """Between full passes, checks the news feeds every ~20 seconds (a few small
    requests) and ends the wait as soon as anything changes, so a status change or
    lineup announcement is projected and pushed to your phone right away instead of
    at the next scheduled pass."""
    EVERY = 20.0

    def __init__(self, poller=None):
        self.last = None
        self.at = 0.0
        self.poller = poller

    def fingerprint(self) -> str:
        import hashlib
        from .sources import draftkings, espn, injury_report, lineups
        parts = []
        try:
            parts.append(sorted((i["name"], i["team"], i["status"]) for i in espn.injuries()))
        except Exception:  # noqa: BLE001
            parts.append("espn?")
        try:
            day = draftkings.dfs_day(datetime.now(timezone.utc))
            parts.append(sorted((t, v.get("status"), tuple(v.get("starters") or []))
                                for t, v in lineups.fetch(day).items()))
        except Exception:  # noqa: BLE001
            parts.append("lineups?")
        try:   # newest official injury report link (index page only, no PDF download)
            parts.append(injury_report.latest_link(datetime.now(timezone.utc)))
        except Exception:  # noqa: BLE001
            parts.append("nba?")
        return hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()

    def changed(self) -> bool:
        if self.poller is not None and self.poller.event.is_set():   # a post from X
            self.poller.event.clear()
            log.info("news post: starting a pass now")
            return True
        if time.time() - self.at < self.EVERY:
            return False
        self.at = time.time()
        fp = self.fingerprint()
        moved = self.last is not None and fp != self.last
        self.last = fp
        if moved:
            log.info("news changed: starting a pass now")
        return moved


def write_status(**kw) -> None:
    kw["at"] = datetime.now(timezone.utc).isoformat()
    path = DATA_DIR / "run_status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(kw, indent=1))


SHOULD_RUN_LOCK = 90 * 60


def should_run(now, data_dir=None) -> bool:
    """W3 inert probe (OA-1): True when any enabled sport's next lock is within 90
    minutes, or a golf / MMA event is in play. Reads published state only."""
    from . import sports
    from .scheduler import Scheduler, nba_next_lock
    root = Path(data_dir) if data_dir else DATA_DIR
    nxt = nba_next_lock(root) if "NBA" in sports.enabled() else None
    if nxt is not None and 0 <= (nxt - now).total_seconds() <= SHOULD_RUN_LOCK:
        return True
    codes = [c for c in sports.enabled() if c != "NBA"]
    if not codes:
        return False
    try:
        sched = Scheduler(codes, data_dir=root, collect=[])
    except Exception:  # noqa: BLE001
        return False
    for code, r in sched.runners.items():
        st = r.status(now)
        n = st.get("next_lock")
        if n is not None and 0 <= (n - now).total_seconds() <= SHOULD_RUN_LOCK:
            return True
        if code in ("GOLF", "MMA") and st.get("in_progress"):
            return True
    return False


def make_scheduler():
    """The other sports' scheduler, or None when only NBA is enabled (SIGMA_SPORTS=NBA)."""
    from . import sports
    if [c for c in sports.enabled() if c != "NBA"]:
        from .scheduler import Scheduler
        sched = Scheduler()
        return sched if sched.codes else None
    return None


def handle_request(req: dict, do_notify: bool, scheduler=None) -> None:
    """Fast pool first (published within about a minute), then the exact upgrade."""
    slate, rid = int(req["slate_id"]), req.get("req", "")
    sport = scheduler.sport_for(slate) if scheduler is not None else None
    if sport:
        return _handle_sport_request(scheduler, sport, slate, rid)
    write_status(state="running", slate_id=slate, req=rid, phase="fast",
                 message="Simulating 10,000 lineups x 1,000,000 contests…")
    publish()
    for phase in ("fast", "exact"):
        res = runner.run(datetime.now(timezone.utc), do_notify=do_notify,
                         sim_request={"slate_id": slate, "phase": phase, "req": rid})
        if res.get("sim_errors"):
            write_status(state="error", slate_id=slate, req=rid, phase=phase, message=res["sim_errors"][0][:300])
            publish()
            return
        if not res.get("sims_ran"):
            write_status(state="error", slate_id=slate, req=rid, phase=phase,
                         message="This slate is locked or no longer listed on DraftKings.")
            publish()
            return
        if phase == "fast":
            write_status(state="running", slate_id=slate, req=rid, phase="exact",
                         message="Lineups ready. Upgrading to exactly-solved lineups (2-3 min)…")
        else:
            write_status(state="done", slate_id=slate, req=rid, phase="exact", message="Exact lineups ready.")
        publish()


def _handle_sport_request(scheduler, sport: str, slate: int, rid: str) -> None:
    """handle_request for a non-NBA draft group: the same statuses, plus `sport`."""
    write_status(state="running", slate_id=slate, req=rid, phase="fast", sport=sport,
                 message="Simulating 10,000 lineups x 1,000,000 contests…")
    publish()
    for phase in ("fast", "exact"):
        res = scheduler.run_sim(sport, datetime.now(timezone.utc), {"slate_id": slate, "phase": phase, "req": rid})
        if res.get("sim_errors"):
            write_status(state="error", slate_id=slate, req=rid, phase=phase, sport=sport,
                         message=res["sim_errors"][0][:300])
            publish()
            return
        if not res.get("sims_ran"):
            write_status(state="error", slate_id=slate, req=rid, phase=phase, sport=sport,
                         message="This slate is locked or no longer listed on DraftKings.")
            publish()
            return
        if phase == "fast":
            write_status(state="running", slate_id=slate, req=rid, phase="exact", sport=sport,
                         message="Lineups ready. Upgrading to exactly-solved lineups (2-3 min)…")
        else:
            write_status(state="done", slate_id=slate, req=rid, phase="exact", sport=sport,
                         message="Exact lineups ready.")
        publish()


def run_other_sports(scheduler, t_left: float, control=None) -> bool:
    """The scheduler's turn after the NBA pass; publishes if anything changed."""
    from .scheduler import nba_next_lock
    if scheduler is None or t_left <= 0:
        return False
    faulthandler.dump_traceback_later(PASS_TIMEOUT, exit=True)
    try:
        res = scheduler.run_due(datetime.now(timezone.utc), t_left, nba_next_lock(DATA_DIR),
                                stop=(control.check if control else None))
        if res["changed"]:
            publish()
        return bool(res["changed"])
    except Exception as e:  # noqa: BLE001 - other sports must never stop the NBA loop
        log.warning("other sports failed: %s", e)
        return False
    finally:
        faulthandler.cancel_dump_traceback_later()


def run_background_sports(scheduler) -> bool:
    """Other sports' long jobs (weekly backtest audit), from the 600 s block."""
    from .scheduler import nba_next_lock
    if scheduler is None:
        return False
    faulthandler.dump_traceback_later(PASS_TIMEOUT, exit=True)
    try:
        res = scheduler.run_background(datetime.now(timezone.utc), nba_next_lock(DATA_DIR))
        if res["changed"]:
            publish()
        return bool(res["changed"])
    except Exception as e:  # noqa: BLE001
        log.warning("other sports' background jobs failed: %s", e)
        return False
    finally:
        faulthandler.cancel_dump_traceback_later()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30.0, help="how long to keep polling")
    ap.add_argument("--interval", type=float, default=60.0, help="seconds between projection passes")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--should-run", action="store_true",
                    help="exit 0 when an enabled sport locks within 90 min or a golf/MMA live window is open, else 1 "
                         "(no network, no writes; for the run-window check, OA-1)")
    args = ap.parse_args(argv)
    if args.should_run:
        return 0 if should_run(datetime.now(timezone.utc)) else 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    health.install_log_scrub()      # A4BR-1: urllib3 log lines never carry an odds key
    control = make_control()
    scheduler = make_scheduler()
    if control is not None:
        control.scheduler = scheduler
    deadline = time.time() + args.minutes * 60
    last_patterns = 0.0
    last_industry = 0.0
    poller = None
    from .sources import x_news
    if x_news.token():       # X API key set: follow the fast news accounts (news.py)
        from . import news, notify
        poller = news.Poller(lambda title, msg: notify.send("⚡ " + title, msg, 4, ["zap"]))
        poller.start()
        log.info("following X accounts %s", x_news.accounts())
    watch = NewsWatch(poller)
    status = 0
    first = True
    while time.time() < deadline:
        t0 = time.time()
        # watchdog: if this pass hangs, dump where it is to the log and exit; the
        # updater script restarts the loop a few seconds later
        faulthandler.dump_traceback_later(PASS_TIMEOUT, exit=True)
        try:
            reqs = control.take() if control else []
            if reqs:
                control.run(reqs[-1], do_notify=not args.no_notify)
            else:
                res = runner.run(datetime.now(timezone.utc), do_notify=not args.no_notify,
                                 force=args.force and first)
                status = res["status"]
                err_file = DATA_DIR / "updater_error.json"
                if err_file.exists():          # recovered: clear the warning on the site
                    err_file.unlink()
                    res["changed"] = True
                if res["changed"]:
                    publish()
        except Exception as e:  # noqa: BLE001 - keep polling; one bad pass must not end the loop
            log.exception("pass failed: %s", e)
            status = 1
            # show the failure on the site instead of silently going stale
            try:
                (DATA_DIR / "updater_error.json").write_text(json.dumps(
                    {"at": datetime.now(timezone.utc).isoformat(), "error": f"{type(e).__name__}: {e}"[:400]}))
                publish()
            except Exception:  # noqa: BLE001
                pass
        finally:
            faulthandler.cancel_dump_traceback_later()
        first = False
        # other sports in what is left of this interval (NBA's pass above is untouched)
        run_other_sports(scheduler, args.interval - (time.time() - t0) - 5.0, control)
        try:                          # new contest-standings exports in Downloads: import right away
            if contests.watch():
                publish()
        except Exception as e:  # noqa: BLE001
            log.warning("contest watch failed: %s", e)
        # historical pattern mining in quiet moments, a few nights at a time
        if time.time() - last_patterns > 600 and deadline - time.time() > 240:
            faulthandler.dump_traceback_later(PASS_TIMEOUT, exit=True)
            try:
                patterns.run(max_new_nights=20)
                publish()
            except Exception as e:  # noqa: BLE001
                log.warning("pattern analysis failed: %s", e)
            finally:
                faulthandler.cancel_dump_traceback_later()
            last_patterns = time.time()
            try:                      # your DraftKings contest exports (private, never published)
                res = contests.refresh()
                if res.get("new"):
                    log.info("imported contests %s; report: %s", res["new"], contests.PRIVATE / "report.html")
            except Exception as e:  # noqa: BLE001
                log.warning("contest import failed: %s", e)
            try:                      # remind the owner to export yesterday's contest results
                contest_reminders.check(datetime.now(timezone.utc))
            except Exception as e:  # noqa: BLE001
                log.warning("contest reminder failed: %s", e)
            try:                      # industry yardstick (private), until the first lock
                if time.time() - last_industry > 1800:
                    runner.snapshot_industry(datetime.now(timezone.utc))
                    last_industry = time.time()
            except Exception as e:  # noqa: BLE001
                log.info("industry snapshot failed: %s", e)
            try:                      # score yesterday's projections, ours and the industry's
                runner.refresh_benchmark(datetime.now(timezone.utc))
            except Exception as e:  # noqa: BLE001
                log.warning("benchmark failed: %s", e)
            # once a day: re-check every projection column against real results
            faulthandler.dump_traceback_later(PASS_TIMEOUT, exit=True)
            try:
                if runner.refresh_calibration(datetime.now(timezone.utc)):
                    publish()
            except Exception as e:  # noqa: BLE001
                log.warning("calibration failed: %s", e)
            finally:
                faulthandler.cancel_dump_traceback_later()
            run_background_sports(scheduler)       # other sports' weekly audit (never near a lock)
        # wait for the next pass, answering "Run simulations" within a few seconds and
        # starting the pass early when the news feeds change
        while time.time() - t0 < args.interval and time.time() < deadline:
            try:
                if watch.changed():
                    break
            except Exception as e:  # noqa: BLE001
                log.debug("news watch failed: %s", e)
            if control:
                reqs = control.take()
                if reqs:
                    faulthandler.dump_traceback_later(PASS_TIMEOUT, exit=True)
                    try:
                        control.run(reqs[-1], do_notify=not args.no_notify)
                    except Exception as e:  # noqa: BLE001
                        log.exception("simulation request failed: %s", e)
                    finally:
                        faulthandler.cancel_dump_traceback_later()
                    break
            time.sleep(4)
    return status


if __name__ == "__main__":
    sys.exit(main())
