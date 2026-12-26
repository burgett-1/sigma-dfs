"""Sport registry: one canonical file (web/src/sports/registry.json) read by the
pipeline and the web app, so the two sides can't drift.

    from pipeline import sports
    sports.get("NFL")            # the registry entry (dict)
    sports.enabled()             # codes that run, honouring SIGMA_SPORTS
    sports.in_season("NFL", now) # inside the season windows?

The registry is validated at import; a malformed file raises immediately
instead of producing illegal lineups later.
"""
from __future__ import annotations

import json
import os
from datetime import date, datetime
from pathlib import Path

from ..config import ET, ROOT

REGISTRY_PATH = ROOT / "web" / "src" / "sports" / "registry.json"
# stack-rule keys a classic kind may carry (anything else is a validation error)
STACK_RULES = {"qb_stack_min", "qb_stack_each", "no_dst_vs_qb", "bring_back_min",
               "no_goalie_vs_skaters", "team_stack_min", "line_stack_min", "secondary_stack_min",
               "mlb_pitcher_rules"}   # W4b (MLB): the "goalie" role is P, and no-hitter-vs-own-P is a build preference


class RegistryError(ValueError):
    pass


def validate(reg: dict) -> list[str]:
    """Every rule the web validator (sports.js validateRegistry) applies, same order.
    Returns the list of problems (empty = valid)."""
    errs: list[str] = []
    if not isinstance(reg, dict) or not isinstance(reg.get("sports"), dict):
        return ["registry must be an object with a 'sports' object"]
    codes = set()
    for key, s in reg["sports"].items():
        if not isinstance(s, dict):
            errs.append(f"{key}: entry must be an object")
            continue
        code = s.get("code")
        if code != key:
            errs.append(f"{key}: code {code!r} must equal its key")
        if code in codes:
            errs.append(f"{key}: duplicate code")
        codes.add(code)
        for gt in (s.get("game_types") or {}):
            if not str(gt).isdigit():
                errs.append(f"{key}: game_types key {gt!r} is not an integer string")
        for kname, k in (s.get("kinds") or {}).items():
            pos = k.get("positions") or []
            if not (isinstance(k.get("cap"), (int, float)) and k["cap"] > 0):
                errs.append(f"{key}.{kname}: cap must be > 0")
            for sl in k.get("slots") or []:
                p = sl.get("pos")
                if p != "*" and (not isinstance(p, list) or not p or not set(p) <= set(pos)):
                    errs.append(f"{key}.{kname}: slot {sl.get('label')} positions {p!r} not within {pos}")
            if kname == "showdown":
                n_mult = sum(1 for sl in k.get("slots") or [] if sl.get("mult"))
                if n_mult != 1:
                    errs.append(f"{key}.{kname}: showdown needs exactly one multiplier slot (has {n_mult})")
            for rk, rv in (k.get("stack_rules") or {}).items():
                if rk not in STACK_RULES:
                    errs.append(f"{key}.{kname}: unknown stack rule {rk!r}")
                elif not isinstance(rv, (bool, int)) or (not isinstance(rv, bool) and rv < 0):
                    errs.append(f"{key}.{kname}: stack rule {rk} must be a bool or a non-negative integer")
        extra = s.get("csv_extra")
        if extra is not None and (not isinstance(extra, list) or not all(isinstance(c, str) and c for c in extra)):
            errs.append(f"{key}: csv_extra must be a list of column names")
        errs += _switch_errors(key, s)
        errs += _w3_errors(key, s)
        corr = s.get("corr") or {}
        names = {f.get("name"): f.get("scope") for f in corr.get("factors") or []}
        for f in corr.get("factors") or []:
            sc = str(f.get("scope", ""))
            if sc not in ("game", "team") and not (sc.startswith("attr:") and len(sc) > 5):
                errs.append(f"{key}: factor {f.get('name')} has unknown scope {sc!r}")
            fold = f.get("fold_into")
            if fold is not None and (not sc.startswith("attr:") or names.get(fold) not in ("game", "team")):
                errs.append(f"{key}: factor {f.get('name')} fold_into {fold!r} must name a game/team factor")
        if corr.get("model") == "factor":
            for p, ld in (corr.get("loadings") or {}).items():
                ss = sum(float(v) ** 2 for v in ld.values())
                if ss >= 0.95:
                    errs.append(f"{key}: loadings for {p} have sum of squares {ss:.3f} >= 0.95")
    return errs


TABLE_KEYS = {"per_stat", "thresholds", "buckets", "multi_cat", "note", "win_bonus", "quick_win", "hole_outcomes",
              "round_bonuses", "tournament_bonuses", "finish_points", "tie_rule", "made_cut_bonus"}
WIN_BONUS_KEYS = {"r1", "r2", "r3", "r4", "r5", "decision"}
HOLE_KEYS = {"dbl_eagle", "eagle", "birdie", "par", "bogey", "dbl_bogey", "hole_in_one"}
ROUND_BONUS_KEYS = {"streak3", "bogey_free"}
TOURNAMENT_BONUS_KEYS = {"all_under_70"}


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _w3_errors(key: str, s: dict) -> list[str]:
    """Wave 3 keys: sim_model, collect_only, max_per_game, cut_rules and the
    individual-sport scoring table types (same rules as sports.js w3Errors)."""
    errs = []
    if "sim_model" in s and s["sim_model"] not in ("copula", "bank"):
        errs.append(f"{key}: sim_model must be copula or bank")
    if "collect_only" in s and not isinstance(s["collect_only"], bool):
        errs.append(f"{key}: collect_only must be a bool")
    for kname, k in (s.get("kinds") or {}).items():
        if "max_per_game" in k and not (isinstance(k["max_per_game"], int) and not isinstance(k["max_per_game"], bool)
                                        and k["max_per_game"] >= 0):
            errs.append(f"{key}.{kname}: max_per_game must be a non-negative integer")
        if "field_pair_rate" in k and not (_num(k["field_pair_rate"]) and 0 <= k["field_pair_rate"] < 1):
            errs.append(f"{key}.{kname}: field_pair_rate must be a number in [0, 1)")
        if "field_pair_source" in k and not isinstance(k["field_pair_source"], str):
            errs.append(f"{key}.{kname}: field_pair_source must be a string")
        if "max_hitters_per_team" in k and not (isinstance(k["max_hitters_per_team"], int)
                                                and not isinstance(k["max_hitters_per_team"], bool)
                                                and k["max_hitters_per_team"] >= 0):
            errs.append(f"{key}.{kname}: max_hitters_per_team must be a non-negative integer")   # W4b (MLB)
    gtn = s.get("game_type_names")
    if gtn is not None and not (isinstance(gtn, dict) and all(isinstance(n, str) and n and v in (s.get("kinds") or {})
                                                              for n, v in gtn.items())):
        errs.append(f"{key}: game_type_names must map game type names to kinds")                  # W4b (MLB)
    for tname, t in (((s.get("scoring") or {}).get("tables")) or {}).items():
        if not isinstance(t, dict):
            errs.append(f"{key}: scoring table {tname} must be an object")
            continue
        for k in t:
            if k not in TABLE_KEYS:
                errs.append(f"{key}: scoring table {tname} has unknown key {k!r}")
        for k, allowed in (("win_bonus", WIN_BONUS_KEYS), ("hole_outcomes", HOLE_KEYS),
                           ("round_bonuses", ROUND_BONUS_KEYS), ("tournament_bonuses", TOURNAMENT_BONUS_KEYS)):
            if k in t:
                v = t[k]
                if not isinstance(v, dict) or not set(v) <= allowed or not all(_num(x) for x in v.values()):
                    errs.append(f"{key}: {tname}.{k} must map {sorted(allowed)} to numbers")
        if "quick_win" in t:
            q = t["quick_win"]
            if not (isinstance(q, dict) and _num(q.get("seconds")) and q["seconds"] > 0 and _num(q.get("pts"))):
                errs.append(f"{key}: {tname}.quick_win needs seconds > 0 and pts")
        if "finish_points" in t:
            fp = t["finish_points"]
            ok = isinstance(fp, list) and all(isinstance(r, list) and len(r) == 3 and all(_num(x) for x in r)
                                              and 1 <= r[0] <= r[1] for r in fp)
            if ok:
                ok = all(a[1] < b[0] for a, b in zip(fp, fp[1:]))
            if not ok:
                errs.append(f"{key}: {tname}.finish_points must be ascending [lo, hi, pts] rows")
        if "tie_rule" in t and t["tie_rule"] not in ("full", "average"):
            errs.append(f"{key}: {tname}.tie_rule must be full or average")
    sc = s.get("scoring") or {}
    if "start_basis" in sc and sc["start_basis"] not in ("official_lineup",):
        errs.append(f"{key}: scoring.start_basis must be official_lineup")
    if "nuances" in sc and not (isinstance(sc["nuances"], dict)
                                and all(isinstance(v, str) for v in sc["nuances"].values())):
        errs.append(f"{key}: scoring.nuances must map names to strings")
    cr = s.get("cut_rules")
    if cr is not None:
        d = cr.get("default") if isinstance(cr, dict) else None
        if not (isinstance(d, dict) and isinstance(d.get("top"), int) and d["top"] > 0):
            errs.append(f"{key}: cut_rules.default.top must be a positive integer")
        for e in (cr.get("events") or []) if isinstance(cr, dict) else []:
            import re as _re
            try:
                _re.compile(str(e.get("match", "")))
                good = bool(e.get("match")) and isinstance(e.get("top"), int) and e["top"] > 0
            except _re.error:
                good = False
            if not good:
                errs.append(f"{key}: cut_rules event {e.get('match')!r} needs a valid regex and a positive top")
    return errs


def _switch_errors(key: str, s: dict) -> list[str]:
    """Versioned behaviour switches (Wave 2; their legacy values reproduce 46b8231)."""
    errs = []
    own, proj, simc = s.get("ownership") or {}, s.get("projection") or {}, s.get("sim") or {}
    if "showdown_split" in own and not isinstance(own["showdown_split"], bool):
        errs.append(f"{key}: ownership.showdown_split must be a bool")
    if "field_version" in s and s["field_version"] not in (1, 2):
        errs.append(f"{key}: field_version must be 1 or 2")
    for k, lo in (("cpt_temperature", 0.0), ("field_gumbel_t", 0.0)):
        if k in own and not (_num(own[k]) and own[k] > lo):
            errs.append(f"{key}: ownership.{k} must be a number > 0")
    if own.get("cpt_cap") is not None and not (_num(own["cpt_cap"]) and 0 < own["cpt_cap"] <= 100):
        errs.append(f"{key}: ownership.cpt_cap must be null or in (0, 100]")
    for sw in ("sigma_refit", "early_prior", "bonus_calibration"):
        if sw in proj and not isinstance(proj[sw], bool):
            errs.append(f"{key}: projection.{sw} must be a bool")
    fast = simc.get("fast")
    if fast is not None and not (isinstance(fast, dict) and all(isinstance(fast.get(k), int) and fast[k] > 0
                                                                for k in ("lineups", "sims"))):
        errs.append(f"{key}: sim.fast must be null or {{lineups, sims}} positive integers")
    return errs


def merge(base, over):
    """Deep merge (dicts recursively; anything else replaced). Used for overlays."""
    if not isinstance(base, dict) or not isinstance(over, dict):
        return over
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out.get(k), v)
    return out


def load(path: Path | None = None, overlay: str | None = None) -> dict:
    """The registry, validated. SIGMA_REGISTRY_OVERLAY (or `overlay`) names a JSON
    file ({"registry": {...}}) deep-merged on top: the legacy overlay pins earlier
    behaviour for regression replays (tests/fixtures/sports/legacy_overlay_*.json)."""
    reg = json.loads(Path(path or REGISTRY_PATH).read_text(encoding="utf-8"))
    ov = overlay if overlay is not None else os.environ.get("SIGMA_REGISTRY_OVERLAY", "")
    if ov:
        doc = json.loads(Path(ov).read_text(encoding="utf-8"))
        reg = merge(reg, doc.get("registry", doc))
    errs = validate(reg)
    if errs:
        raise RegistryError("; ".join(errs))
    # W4.5 self-invalidation: `scoring.verified` is effective everywhere the pipeline reads
    # it (meta.scoring.verified, sports.json scoring_verified): true only while
    # `verified_hash` equals the current rules hash (pipeline/sports/rulecheck.py)
    from . import rulecheck
    for s in reg["sports"].values():
        sc = s.get("scoring")
        if isinstance(sc, dict) and sc.get("verified"):
            sc["verified"] = rulecheck.effective_verified_of(s)
    return reg


REGISTRY = load()


def get(code: str, reg: dict | None = None) -> dict:
    sports = (reg or REGISTRY)["sports"]
    if code not in sports:
        raise KeyError(f"unknown sport {code!r}")
    return sports[code]


def codes(reg: dict | None = None) -> list[str]:
    return list((reg or REGISTRY)["sports"])


def enabled(reg: dict | None = None, env: str | None = None) -> list[str]:
    """Sports that run. SIGMA_SPORTS (comma list) overrides the registry's
    `enabled` flags; unknown codes are ignored. NBA is the kill-switch default:
    SIGMA_SPORTS=NBA restores the single-sport pipeline exactly."""
    reg = reg or REGISTRY
    raw = os.environ.get("SIGMA_SPORTS", "") if env is None else env
    if raw.strip():
        want = [c.strip().upper() for c in raw.split(",") if c.strip()]
        return [c for c in want if c in reg["sports"]]
    return [c for c, s in reg["sports"].items() if s.get("enabled")]


def _md(s: str) -> tuple[int, int]:
    m, d = s.split("-")
    return int(m), int(d)


def in_season(code: str, when: datetime | date, reg: dict | None = None) -> bool:
    """Is `when` (ET date) inside one of the sport's season windows? A window may
    wrap the new year (NFL 09-01 .. 02-15)."""
    s = get(code, reg)
    d = when.astimezone(ET).date() if isinstance(when, datetime) else when
    md = (d.month, d.day)
    for lo, hi in (s.get("season") or {}).get("windows") or []:
        a, b = _md(lo), _md(hi)
        if (a <= md <= b) if a <= b else (md >= a or md <= b):
            return True
    return False


def kind_for_game_type(code: str, game_type_id, reg: dict | None = None) -> dict | None:
    """{'kind', 'csv_ct'} for a DraftKings GameTypeId, or None if not built for."""
    return (get(code, reg).get("game_types") or {}).get(str(game_type_id))
