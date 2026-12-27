"""W4.5 owner rules check: the rules hash, effective verification and the checklist rows.

`rules_hash(sport)` is the sha256 of a canonical JSON of the rules-relevant registry
subtree (`kinds`, `scoring`, `game_types`, `status_map`, `play_prob`, `not_playing`),
without `scoring.verified`, `verified_at`, `verified_hash`, `source` and `as_of` (writing
the verification must not change the hash it records).

Canonical form (the JS twin, web/src/rulescheck.js, produces the same bytes):
sorted keys, no whitespace, UTF-8 (no ASCII escaping), booleans and null as JSON;
an integral number is written as an integer (1.0 -> 1); any other float uses the
shortest round-trip digits laid out by the ECMAScript Number-to-String rule
(1e-07 -> 1e-7, 0.00001 -> 0.00001, 1.5e+21 -> 1.5e+21).

`rows(sport)` lists the checklist in DK rules-page order (W3.9 groups 1-6). Every row
carries the registry `path` its value is rendered from, so a test can walk them and
`verify --corrections` can apply {path: DK value}."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from decimal import Decimal

RULE_KEYS = ("kinds", "scoring", "game_types", "status_map", "play_prob", "not_playing")
SCORING_EXCLUDE = ("verified", "verified_at", "verified_hash", "source", "as_of")
GROUPS = {1: "Lineup requirements", 2: "Contest-specific", 3: "Scoring", 4: "Bonuses",
          5: "Sport-specific tables", 6: "Flagged nuances (unverified)"}
NAV = "DK client: Help → Rules & Scoring → {label}"


# ── canonical JSON and the hash ─────────────────────────────────────────────
def _num(x) -> str:
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        if abs(x) < 2 ** 53:
            return str(x)
        x = float(x)               # JS holds it as a double: shortest digits (W4a-B6)
    if not math.isfinite(x):
        raise ValueError("non-finite number in the rules subtree")
    if x == int(x) and abs(x) < 2 ** 53:
        return str(int(x))
    sign, digits, exp = Decimal(repr(x)).normalize().as_tuple()
    d = "".join(map(str, digits)).rstrip("0") or "0"
    k = len(d)
    n = exp + len(digits)          # value = 0.d1d2..dk x 10^n
    s = "-" if sign else ""
    if k <= n <= 21:
        return s + d + "0" * (n - k)
    if 0 < n <= 21:
        return s + d[:n] + "." + d[n:]
    if -6 < n <= 0:
        return s + "0." + "0" * (-n) + d
    e = n - 1
    return s + d[0] + ("." + d[1:] if k > 1 else "") + "e" + ("+" if e >= 0 else "-") + str(abs(e))


def _utf16(k) -> bytes:
    """JS sorts keys by UTF-16 code unit; UTF-16-BE bytes compare the same way (W4a-B6)."""
    return str(k).encode("utf-16-be", "surrogatepass")


def canonical(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, (bool, int, float)):
        return _num(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(canonical(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(json.dumps(str(k), ensure_ascii=False) + ":" + canonical(v[k]) for k in sorted(v, key=_utf16)) + "}"
    raise TypeError(f"not JSON: {type(v).__name__}")


def rules_subtree(s: dict) -> dict:
    out = {k: copy.deepcopy(s.get(k)) for k in RULE_KEYS}
    if isinstance(out["scoring"], dict):
        for k in SCORING_EXCLUDE:
            out["scoring"].pop(k, None)
    return out


def hash_of(s: dict) -> str:
    return hashlib.sha256(canonical(rules_subtree(s)).encode("utf-8")).hexdigest()


def _sport(sport, reg=None) -> dict:
    if isinstance(sport, dict):
        return sport
    if reg is None:
        from . import REGISTRY as reg   # noqa: N811
    return reg["sports"][sport]


def rules_hash(sport, reg=None) -> str:
    return hash_of(_sport(sport, reg))


def effective_verified_of(s: dict, raw_verified=None) -> bool:
    sc = s.get("scoring") or {}
    v = sc.get("verified") if raw_verified is None else raw_verified
    return bool(v) and sc.get("verified_hash") == hash_of(s)


def effective_verified(sport, reg=None) -> bool:
    return effective_verified_of(_sport(sport, reg))


def status(s: dict) -> str:
    sc = s.get("scoring") or {}
    if not sc.get("verified"):
        return "unverified"
    return "verified" if sc.get("verified_hash") == hash_of(s) else "stale"


# ── paths ───────────────────────────────────────────────────────────────────
_TOK = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def split_path(path: str) -> list:
    out, pos = [], 0
    for m in _TOK.finditer(path):
        out.append(int(m.group(2)) if m.group(2) is not None else m.group(1))
        pos = m.end()
    if not out or pos != len(path):
        raise ValueError(f"bad registry path {path!r}")
    return out


_MISSING = object()


def get_path(s: dict, path: str, default=_MISSING):
    cur = s
    for t in split_path(path):
        try:
            cur = cur[t]
        except (KeyError, IndexError, TypeError):
            if default is _MISSING:
                raise KeyError(path) from None
            return default
    return cur


def set_path(s: dict, path: str, value) -> None:
    toks = split_path(path)
    cur = s
    for t in toks[:-1]:
        cur = cur[t]
    cur[toks[-1]] = value


# ── checklist rows ──────────────────────────────────────────────────────────
def show(v) -> str:
    """Human rendering of a registry value (also used by the JS panel)."""
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return _num(v)
    if isinstance(v, str):
        return v
    return canonical(v)


def _row(group, item, path, value, section, note=""):
    return {"group": group, "group_name": GROUPS[group], "item": item, "path": path, "value": value,
            "display": show(value), "dk_section": section, "note": note}


SECTION = {1: "Lineup Requirements", 2: "Contest Rules (Captain / Late Swap)", 3: "Scoring", 4: "Scoring: Bonuses",
           5: "Scoring: sport tables", 6: "Rules & Scoring (various)"}
BONUS_KEYS = ("thresholds", "multi_cat", "round_bonuses", "tournament_bonuses", "quick_win")
TABLE5_KEYS = ("buckets", "win_bonus", "hole_outcomes", "finish_points", "tie_rule", "made_cut_bonus", "start_basis")


def rows(sport, reg=None) -> list[dict]:
    s = _sport(sport, reg)
    out: list[dict] = []
    kinds = s.get("kinds") or {}
    # 1. lineup requirements
    for kn, k in kinds.items():
        p = f"kinds.{kn}"
        out.append(_row(1, f"{kn}: roster slots", f"{p}.slots", k.get("slots"), SECTION[1]))
        out.append(_row(1, f"{kn}: salary cap", f"{p}.cap", k.get("cap"), SECTION[1]))
        out.append(_row(1, f"{kn}: minimum teams", f"{p}.min_teams", k.get("min_teams"), SECTION[1],
                        "none = no minimum"))
        out.append(_row(1, f"{kn}: minimum games", f"{p}.min_games", k.get("min_games"), SECTION[1],
                        "none = no minimum"))
        note = "none = no opponent rule"
        if s.get("code") == "MMA":
            note = "Opponent pairs: allowed (owner-confirmed OA-5, 2026-12-12)"
        out.append(_row(1, f"{kn}: opponent rule (max per game / bout)", f"{p}.max_per_game", k.get("max_per_game"),
                        SECTION[1], note))
        if "max_hitters_per_team" in k:       # W4b (MLB): the 4b rulecheck exception (new rule key)
            out.append(_row(1, f"{kn}: max hitters from one team (pitchers excluded)", f"{p}.max_hitters_per_team",
                            k.get("max_hitters_per_team"), SECTION[1]))
        if k.get("stack_rules"):
            out.append(_row(1, f"{kn}: lineup rules", f"{p}.stack_rules", k.get("stack_rules"), SECTION[1]))
    for gt, g in sorted((s.get("game_types") or {}).items()):
        out.append(_row(1, f"game type {gt}", f"game_types.{gt}", g, SECTION[1]))
    if s.get("game_type_names"):              # W4b (MLB): game types learned by name (unverified until pinned)
        out.append(_row(1, "game types learned by name", "game_type_names", s.get("game_type_names"), SECTION[1],
                        "other names are ignored (not modelled)"))
    # 2. contest-specific
    for kn, k in kinds.items():
        for i, sl in enumerate(k.get("slots") or []):
            if "mult" in sl:
                out.append(_row(2, f"{kn}: {sl.get('label')} multiplier (points and salary)",
                                f"kinds.{kn}.slots[{i}].mult", sl.get("mult"), SECTION[2]))
        out.append(_row(2, f"{kn}: late swap", f"kinds.{kn}.late_swap", k.get("late_swap"), SECTION[2]))
    sc = s.get("scoring") or {}
    tables = sc.get("tables") or {}
    # 3. scoring
    for tn, t in tables.items():
        for st, pts in (t.get("per_stat") or {}).items():
            out.append(_row(3, f"{tn}: {st}", f"scoring.tables.{tn}.per_stat.{st}", pts, SECTION[3]))
    if not tables:
        out.append(_row(3, "scoring table", "scoring.tables", None, SECTION[3], "not modelled yet"))
    # 4. bonuses
    for tn, t in tables.items():
        for key in BONUS_KEYS:
            v = t.get(key)
            if isinstance(v, list):
                for i, x in enumerate(v):
                    out.append(_row(4, f"{tn}: {key} {i + 1}", f"scoring.tables.{tn}.{key}[{i}]", x, SECTION[4]))
            elif isinstance(v, dict):
                for kk, x in v.items():
                    out.append(_row(4, f"{tn}: {key} {kk}", f"scoring.tables.{tn}.{key}.{kk}", x, SECTION[4]))
    # 5. sport-specific tables
    for tn, t in tables.items():
        for key in TABLE5_KEYS:
            if key not in t:
                continue
            v = t[key]
            if isinstance(v, list) and key in ("finish_points", "buckets"):
                for i, x in enumerate(v):
                    out.append(_row(5, f"{tn}: {key} {i + 1}", f"scoring.tables.{tn}.{key}[{i}]", x, SECTION[5]))
            elif isinstance(v, dict):
                for kk, x in v.items():
                    out.append(_row(5, f"{tn}: {key} {kk}", f"scoring.tables.{tn}.{key}.{kk}", x, SECTION[5]))
            else:
                out.append(_row(5, f"{tn}: {key}", f"scoring.tables.{tn}.{key}", v, SECTION[5]))
    for key in ("position_tables", "kind_tables", "default_table", "start_basis"):
        if key in sc:
            out.append(_row(5, f"scoring: {key}", f"scoring.{key}", sc[key], SECTION[5]))
    # 6. flagged nuances (each unverified until the owner confirms)
    for tn, t in tables.items():
        if "note" in t:
            out.append(_row(6, f"{tn}: note", f"scoring.tables.{tn}.note", t["note"], SECTION[6]))
    for kk, v in (sc.get("nuances") or {}).items():
        out.append(_row(6, f"nuance: {kk}", f"scoring.nuances.{kk}", v, SECTION[6]))
    if "notes" in sc:
        out.append(_row(6, "scoring notes", "scoring.notes", sc["notes"], SECTION[6]))
    out.append(_row(6, "player status map", "status_map", s.get("status_map"), SECTION[6]))
    out.append(_row(6, "not playing", "not_playing", s.get("not_playing"), SECTION[6]))
    out.append(_row(6, "play probability by status", "play_prob", s.get("play_prob"), SECTION[6]))
    return out


def sport_codes(reg=None) -> list[str]:
    if reg is None:
        from . import REGISTRY as reg   # noqa: N811
    return list(reg["sports"])
