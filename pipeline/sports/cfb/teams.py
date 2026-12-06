"""DraftKings <-> ESPN team join for college football.

There is no static table for 130+ FBS teams. A DK game `AWAY@HOME` on a date is
matched to the ESPN event on the same ET date by kickoff time and abbreviation
similarity (exact codes, then prefixes / letters of the ESPN location and
nickname). The best match must beat the runner-up clearly; unmatched games are
reported so their players can be excluded. Matches are cached in
cfb/state/team_map.json.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

ALIASES = {"UF": "FLA", "SALA": "USA", "APPST": "APP", "TEMP": "TEM", "MIA": "MIA", "PITT": "PITT", "UCONN": "CONN"}


def _norm(s: str) -> str:
    return re.sub(r"[^A-Z]", "", (s or "").upper())


def _forms(team: dict) -> list[str]:
    """Strings an abbreviation might be built from."""
    loc = team.get("location") or ""
    words = [w for w in re.split(r"[\s\-]+", loc) if w]
    initials = "".join(w[0] for w in words)
    return [_norm(team.get("abbreviation", "")), _norm(loc), _norm(team.get("shortDisplayName", "")),
            _norm(initials), _norm("".join(w[:2] for w in words))]


def similarity(dk_code: str, team: dict) -> float:
    c = _norm(ALIASES.get(dk_code.upper(), dk_code))
    if not c:
        return 0.0
    if c == _norm(team.get("abbreviation", "")):
        return 1.0
    best = 0.0
    for f in _forms(team):
        if not f:
            continue
        r = SequenceMatcher(None, c, f).ratio()
        if f.startswith(c) or c.startswith(f):
            r = max(r, 0.85)
        best = max(best, r)
    return best


MIN_SIDE = 0.6          # each team must resemble its side of the event on its own


def match_games(dk_games: list[dict], events: list[dict]) -> dict:
    """dk_games: [{key "AWAY@HOME", away, home, date (ET), time "HH:MM"}];
    events: [{id, date (ET), time, away {abbreviation, location, ...}, home {...}}].
    Returns {dk key: {event_id, away, home (ESPN codes), score}} for confident
    matches. Each side must clear MIN_SIDE, the best event must beat the runner-up
    clearly, and an event is given to at most one DK game (the best-scoring one)."""
    picks = []
    for g in dk_games:
        scored = []
        for e in (e for e in events if e["date"] == g["date"]):
            sa, sh = similarity(g["away"], e["away"]), similarity(g["home"], e["home"])
            if min(sa, sh) < MIN_SIDE:
                continue
            s = sa + sh + (0.5 if g.get("time") and e.get("time") == g["time"] else 0.0)
            scored.append((s, e))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            continue
        best, e = scored[0]
        runner = scored[1][0] if len(scored) > 1 else 0.0
        if best >= 1.3 and best - runner >= 0.25:
            picks.append((best, g["key"], e))
    out, used = {}, set()
    for best, key, e in sorted(picks, key=lambda x: -x[0]):
        if e["id"] in used:
            continue
        used.add(e["id"])
        out[key] = {"event_id": e["id"], "away": e["away"]["abbreviation"], "home": e["home"]["abbreviation"],
                    "score": round(best, 3)}
    return out
