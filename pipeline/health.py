"""Per-run health of every external data source (shown in meta.json and the app),
so a blocked or changed source is visible immediately instead of failing silently.

Sources are recorded in the global (NBA) table unless a sport scope is active:

    with health.scope("NFL"):
        health.ok("nflverse")          # -> snapshot("NFL"), never the NBA table
"""
from __future__ import annotations

import logging
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone

_status: dict[str, dict] = {}
_scoped: dict[str, dict[str, dict]] = {}
_active: list[str] = []


def _table() -> dict[str, dict]:
    return _scoped.setdefault(_active[-1], {}) if _active else _status


# Security (Wave 4b, A4B-4): health details are published (meta.json), and an HTTP error's text
# holds its request URL. No API key value may get in: any apiKey=... value and the value of
# every odds-key env var are replaced by *** before the 160-character cut.
_KEY_RE = re.compile(r"(api_?key=)[^&\s'\"]*", re.IGNORECASE)
KEY_ENVS = ("ODDS_API_KEY", "SIGMA_ODDS_KEY_MLB", "SIGMA_ODDS_KEY_INDIVIDUAL")


def scrub(text) -> str:
    s = str(text)
    for env in KEY_ENVS:
        v = os.environ.get(env, "").strip()
        if len(v) >= 6 and v in s:
            s = s.replace(v, "***")
    return _KEY_RE.sub(r"\1***", s)


# A4BR-1 (Wave 4b): urllib3 logs request URLs (its Retry WARNING "Retrying (...) after connection
# broken by ...: /v4/...?apiKey=...", and DEBUG lines under --verbose), and run.py / live.py log
# into ~/Library/Logs/sigma-dfs.log. A filter on every urllib3 logger applies `scrub` to the
# message, its args and any traceback text before a handler sees the record. Text with no key is
# left exactly as it was. Installed by pipeline.http on import and by run.py / live.py after
# logging.basicConfig; installing twice is a no-op.
LOG_SCRUB_LOGGERS = ("urllib3", "urllib3.connectionpool", "urllib3.connection", "urllib3.poolmanager",
                     "urllib3.response", "urllib3.util", "urllib3.util.retry", "requests")


class ScrubFilter:
    """logging filter: scrub keys out of a record (always lets the record through)."""

    def filter(self, record) -> bool:
        try:
            msg = record.getMessage()
        except Exception:                           # a bad format string: scrub the raw parts
            msg = None
        if msg is not None:
            clean = scrub(msg)
            if clean != msg:
                record.msg, record.args = clean, None
        else:
            record.msg = scrub(record.msg)
            if isinstance(record.args, tuple):
                record.args = tuple(scrub(a) if isinstance(a, str) else a for a in record.args)
        if record.exc_info and not getattr(record, "exc_text", None):
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if getattr(record, "exc_text", None):
            record.exc_text = scrub(record.exc_text)
        if getattr(record, "stack_info", None):
            record.stack_info = scrub(record.stack_info)
        return True


_SCRUB_FILTER = ScrubFilter()


def install_log_scrub() -> None:
    for name in LOG_SCRUB_LOGGERS:
        lg = logging.getLogger(name)
        if not any(isinstance(f, ScrubFilter) for f in lg.filters):
            lg.addFilter(_SCRUB_FILTER)


def ok(source: str, detail: str = "") -> None:
    _table()[source] = {"ok": True, "detail": scrub(detail)[:160], "at": datetime.now(timezone.utc).isoformat()}


def fail(source: str, err) -> None:
    _table()[source] = {"ok": False, "detail": scrub(err)[:160], "at": datetime.now(timezone.utc).isoformat()}


@contextmanager
def scope(sport: str):
    """Route ok/fail inside the block to the sport's own table."""
    _active.append(sport)
    try:
        yield
    finally:
        _active.pop()


def default_scope(sport: str):
    """scope(sport) unless a scope is already active (or the sport is NBA): for
    non-NBA code that may also be called directly, outside a runner."""
    from contextlib import nullcontext
    return scope(sport) if sport != "NBA" and not _active else nullcontext()


def snapshot(sport: str | None = None) -> dict:
    """The NBA/global table when sport is None (today's behaviour), else the sport's."""
    if sport is None:
        return dict(_status)
    return dict(_scoped.get(sport, {}))
