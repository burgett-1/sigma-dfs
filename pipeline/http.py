"""Shared HTTP session with retries and polite headers."""
from __future__ import annotations

import logging
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import health
from .config import HTTP_TIMEOUT, USER_AGENT

log = logging.getLogger(__name__)
health.install_log_scrub()          # A4BR-1: no odds key from urllib3's retry/debug lines in any log
_session: requests.Session | None = None


def session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        retry = Retry(
            total=3, backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "HEAD", "POST"),
        )
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
        s.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
        })
        _session = s
    return _session


def get_text(url: str, **kw) -> str:
    r = session().get(url, timeout=kw.pop("timeout", HTTP_TIMEOUT), **kw)
    r.raise_for_status()
    return r.text


def get_json(url: str, **kw):
    r = session().get(url, timeout=kw.pop("timeout", HTTP_TIMEOUT), **kw)
    r.raise_for_status()
    return r.json()


def get_bytes(url: str, **kw) -> bytes | None:
    """GET returning body bytes, or None on 403/404 (used for URL probing)."""
    r = session().get(url, timeout=kw.pop("timeout", HTTP_TIMEOUT), **kw)
    if r.status_code in (403, 404):
        return None
    r.raise_for_status()
    return r.content


# A4BS-5 (Wave 4c): a no-retry session for the paced, counted MLB clients, so one counted call is
# one HTTP attempt (the shared session above retries inside one call). Same headers and timeout.
_session_once: requests.Session | None = None


def session_once() -> requests.Session:
    global _session_once
    if _session_once is None:
        s = requests.Session()
        s.mount("https://", HTTPAdapter(max_retries=Retry(total=0, raise_on_status=False), pool_maxsize=16))
        s.mount("http://", HTTPAdapter(max_retries=Retry(total=0, raise_on_status=False)))
        s.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
        })
        _session_once = s
    return _session_once


def get_text_once(url: str, **kw) -> str:
    r = session_once().get(url, timeout=kw.pop("timeout", HTTP_TIMEOUT), **kw)
    r.raise_for_status()
    return r.text


def get_json_once(url: str, **kw):
    r = session_once().get(url, timeout=kw.pop("timeout", HTTP_TIMEOUT), **kw)
    r.raise_for_status()
    return r.json()


def polite_sleep(seconds: float = 0.15) -> None:
    time.sleep(seconds)
