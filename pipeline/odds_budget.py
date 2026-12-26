"""The Odds API credit ledger for MLB (OA-2m, LEAD DECISIONS 2026-12-24).

- The key comes ONLY from SIGMA_ODDS_KEY_MLB (never ODDS_API_KEY, which turns on NBA's
  polling in pipeline/markets.py). Without the key nothing is requested, no ledger file
  is created, and MLB is labelled "model totals (no market)".
- A hard cap of 1,800 credits per calendar month (UTC). Every request is checked against
  the ledger BEFORE it is sent (estimated cost) and recorded after it, from the provider's
  `x-requests-last` header when present (else the estimate). The ledger fails closed: an
  unreadable ledger, a missing month, a cost that would cross the cap, or a provider
  `x-requests-remaining` below the cost all refuse the request.
- No historical odds: the backtest is no-market; the live blend weight follows NBA's
  market_weight pattern and is labelled "not backtested".
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

KEY_ENV = {"MLB": "SIGMA_ODDS_KEY_MLB"}
CAP = {"MLB": 1800}
BASE = "https://api.the-odds-api.com/v4"
NO_MARKET = "model totals (no market)"
BLEND = "market blend (not backtested)"
MARKET_WEIGHT = 0.5                        # NBA pattern (config.MODEL market_weight), lower: not backtested
MAX_LOG = 200


class BudgetRefused(RuntimeError):
    pass


class OddsError(RuntimeError):
    """A failed Odds API request; the message is redacted (no key)."""


def redact(text) -> str:
    """A4B-4: error text without any key (apiKey=... values and the MLB key itself)."""
    from .sources.odds_api import redact as _redact
    return _redact(text, key("MLB"))


def key(sport: str = "MLB") -> str:
    env = KEY_ENV.get(sport)
    return os.environ.get(env, "").strip() if env else ""


def market_label(sport: str = "MLB") -> str:
    return BLEND if key(sport) else NO_MARKET


def _month(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m")


class Ledger:
    def __init__(self, path: Path, sport: str = "MLB", cap: int | None = None):
        self.path = Path(path)
        self.sport = sport
        self.cap = int(cap if cap is not None else CAP[sport])

    def _read(self, now: datetime) -> dict:
        month = _month(now)
        if not self.path.exists():
            return {"sport": self.sport, "month": month, "used": 0, "log": []}
        try:
            doc = json.loads(self.path.read_text())
            used = int(doc["used"])
            if used < 0 or not isinstance(doc.get("month"), str):
                raise ValueError("bad ledger")
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise BudgetRefused(f"odds ledger unreadable: {e}") from e
        if doc["month"] != month:
            if doc["month"] > month:
                raise BudgetRefused("odds ledger month is in the future")
            doc = {"sport": self.sport, "month": month, "used": 0, "log": [], "previous": {doc["month"]: used}}
        return doc

    def used(self, now: datetime | None = None) -> int:
        return int(self._read(now or datetime.now(timezone.utc))["used"])

    def check(self, cost: int, now: datetime | None = None) -> dict:
        doc = self._read(now or datetime.now(timezone.utc))
        if cost <= 0:
            raise BudgetRefused("cost must be positive")
        if doc["used"] + cost > self.cap:
            raise BudgetRefused(f"monthly cap: {doc['used']} + {cost} > {self.cap}")
        rem = doc.get("provider_remaining")
        if rem is not None and int(rem) < cost:
            raise BudgetRefused(f"provider credits remaining {rem} < {cost}")
        return doc

    def record(self, cost_est: int, headers: dict | None, url: str, now: datetime | None = None) -> int:
        now = now or datetime.now(timezone.utc)
        doc = self._read(now)
        h = {str(k).lower(): v for k, v in (headers or {}).items()}
        try:
            billed = int(float(h["x-requests-last"]))
        except (KeyError, ValueError, TypeError):
            billed = 0
        cost = max(billed, int(cost_est))                           # conservative: never under-count
        doc["used"] = int(doc["used"]) + cost
        if "x-requests-remaining" in h:
            try:
                doc["provider_remaining"] = int(float(h["x-requests-remaining"]))
            except (ValueError, TypeError):
                pass
        safe = url.split("apiKey=")[0].rstrip("?&")                 # never store the key
        doc["log"] = ([{"at": now.isoformat(timespec="seconds"), "cost": cost, "url": safe}] + list(doc.get("log") or []))[:MAX_LOG]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(self.path)
        return cost


def fetch(ledger: Ledger, path: str, params: dict, cost_est: int, get, now: datetime | None = None):
    """One paid request through the ledger. get(url) -> (json, headers). Refuses (raises
    BudgetRefused) without a key or past the cap; nothing is sent then."""
    k = key(ledger.sport)
    if not k:
        raise BudgetRefused(f"{KEY_ENV[ledger.sport]} not set")
    ledger.check(cost_est, now)
    q = "&".join(f"{a}={b}" for a, b in params.items())
    url = f"{BASE}{path}?{q}&apiKey={k}"
    try:
        doc, headers = get(url)
    except Exception:
        ledger.record(cost_est, None, url, now)                      # an error may still have been billed
        raise
    ledger.record(cost_est, headers, url, now)
    return doc


def mlb_game_lines(ledger: Ledger, get, now: datetime | None = None) -> list[dict]:
    """Totals and moneylines for every listed MLB game (cost = 2 markets x 1 region)."""
    doc = fetch(ledger, "/sports/baseball_mlb/odds", {"regions": "us", "markets": "totals,h2h", "oddsFormat": "american"},
                2, get, now)
    return parse_game_lines(doc)


def mlb_k_props(ledger: Ledger, event_id: str, get, now: datetime | None = None) -> dict:
    """Pitcher strikeout lines for one event (cost 1)."""
    doc = fetch(ledger, f"/sports/baseball_mlb/events/{event_id}/odds",
                {"regions": "us", "markets": "pitcher_strikeouts", "oddsFormat": "american"}, 1, get, now)
    return parse_k_props(doc)


def _implied(price) -> float | None:
    try:
        p = float(price)
    except (TypeError, ValueError):
        return None
    return 100.0 / (p + 100.0) if p > 0 else -p / (-p + 100.0)


def parse_game_lines(doc) -> list[dict]:
    out = []
    for ev in doc or []:
        totals, ml = [], {}
        for bk in ev.get("bookmakers") or []:
            for m in bk.get("markets") or []:
                if m.get("key") == "totals":
                    pts = [o.get("point") for o in m.get("outcomes") or [] if o.get("name") == "Over"]
                    totals += [float(x) for x in pts if x is not None]
                if m.get("key") == "h2h":
                    for o in m.get("outcomes") or []:
                        ip = _implied(o.get("price"))
                        if ip is not None:
                            ml.setdefault(o.get("name"), []).append(ip)
        if not totals:
            continue
        total = sorted(totals)[len(totals) // 2]
        home, away = ev.get("home_team"), ev.get("away_team")
        ph = sum(ml.get(home, [0.5])) / max(len(ml.get(home, [0.5])), 1)
        pa = sum(ml.get(away, [0.5])) / max(len(ml.get(away, [0.5])), 1)
        p_home = ph / (ph + pa) if ph + pa > 0 else 0.5
        # team totals: split the game total by win probability (a simple, flagged rule)
        split = 0.5 + 0.9 * (p_home - 0.5)
        out.append({"id": ev.get("id"), "home": home, "away": away, "commence": ev.get("commence_time"),
                    "total": total, "p_home": round(p_home, 4),
                    "home_runs": round(total * split, 3), "away_runs": round(total * (1 - split), 3)})
    return out


def parse_k_props(doc) -> dict:
    lines: dict[str, list] = {}
    for bk in (doc or {}).get("bookmakers") or []:
        for m in bk.get("markets") or []:
            if m.get("key") != "pitcher_strikeouts":
                continue
            for o in m.get("outcomes") or []:
                if o.get("name") == "Over" and o.get("point") is not None:
                    lines.setdefault(o.get("description", ""), []).append(float(o["point"]))
    return {k: sorted(v)[len(v) // 2] for k, v in lines.items() if k}


def blend(model: float, market: float | None, w: float = MARKET_WEIGHT) -> float:
    return model if market is None else (1 - w) * model + w * market
