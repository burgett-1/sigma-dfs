"""NHL line and power-play unit inference.

Primary: shift charts. Over a team's last few games, even-strength co-ice seconds
between every pair of skaters (outside both teams' power-play windows) are
summed. Forward lines F1-F4 are greedy triples by co-ice time (the strongest
pair, then the forward with the most time alongside both). Defence pairs D1-D3
are greedy pairs. PP1 / PP2 are the 5 skaters each with the most power-play ice
time (4 forwards + 1 defenceman by preference).

Fallback when there are no shift charts: forwards ranked by recent TOI go to lines
in groups of 3, D in pairs, and PP1 is the top 5 by power-play goals plus TOI.
Output: {player_id: {"line", "pp_unit", "confidence"}} and the source used.
"""
from __future__ import annotations

from collections import defaultdict

FWD_LINES, D_PAIRS = 4, 3


def _overlap(a: list, b: list, exclude: list) -> int:
    """Seconds both players were on the ice, minus any time inside `exclude` windows."""
    tot, i, j = 0, 0, 0
    a, b = sorted(a), sorted(b)
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            seg = hi - lo
            for x0, x1 in exclude:
                seg -= max(0, min(hi, x1) - max(lo, x0))
            tot += max(0, seg)
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def _inside(shifts: list, windows: list) -> int:
    return sum(max(0, min(b, y) - max(a, x)) for a, b in shifts for x, y in windows)


def infer_from_shifts(games: list[dict], positions: dict) -> dict:
    """games: [{"shifts": {pid: {"team", "shifts"}}, "pp": {team: [[s, e]]}}];
    positions: {pid: "C"/"W"/"D"/"G"}. Returns {pid: {line, pp_unit, confidence}}."""
    ev = defaultdict(float)
    pp = defaultdict(float)
    team_of: dict[int, str] = {}
    for g in games:
        sh = g.get("shifts") or {}
        windows = g.get("pp") or {}
        all_pp = [w for ws in windows.values() for w in ws]
        by_team = defaultdict(list)
        for pid, rec in sh.items():
            if positions.get(pid) in ("C", "W", "D"):
                by_team[rec["team"]].append(pid)
                team_of[pid] = rec["team"]
        for team, pids in by_team.items():
            for k, a in enumerate(pids):
                pp[a] += _inside(sh[a]["shifts"], windows.get(team, []))
                for b in pids[k + 1:]:
                    t = _overlap(sh[a]["shifts"], sh[b]["shifts"], all_pp)
                    if t:
                        ev[(a, b)] += t
                        ev[(b, a)] += t
    out: dict[int, dict] = {}
    teams = defaultdict(list)
    for pid, t in team_of.items():
        teams[t].append(pid)
    for team, pids in teams.items():
        fwd = [p for p in pids if positions.get(p) in ("C", "W")]
        dmen = [p for p in pids if positions.get(p) == "D"]
        for n, unit in enumerate(_groups(fwd, ev, 3, FWD_LINES), 1):
            conf = _cohesion(unit, ev)
            for p in unit:
                out[p] = {"line": f"F{n}", "pp_unit": "", "confidence": conf}
        for n, unit in enumerate(_groups(dmen, ev, 2, D_PAIRS), 1):
            conf = _cohesion(unit, ev)
            for p in unit:
                out[p] = {"line": f"D{n}", "pp_unit": "", "confidence": conf}
        ranked_f = sorted((p for p in fwd if pp[p] > 0), key=lambda p: -pp[p])
        ranked_d = sorted((p for p in dmen if pp[p] > 0), key=lambda p: -pp[p])
        for unit_no in (1, 2):
            members = ranked_f[(unit_no - 1) * 4: unit_no * 4] + ranked_d[unit_no - 1: unit_no]
            for p in members:
                out.setdefault(p, {"line": "", "pp_unit": "", "confidence": 0.0})["pp_unit"] = str(unit_no)
    return out


def _groups(pids: list, ev: dict, size: int, n_groups: int) -> list[list]:
    left = set(pids)
    groups = []
    while len(left) >= size and len(groups) < n_groups:
        pairs = [(ev.get((a, b), 0.0), a, b) for a in left for b in left if a < b]
        if not pairs:
            break
        best, a, b = max(pairs)
        if best <= 0:
            break
        unit = [a, b]
        while len(unit) < size:
            cand = [(sum(ev.get((c, u), 0.0) for u in unit), c) for c in left if c not in unit]
            if not cand:
                break
            unit.append(max(cand)[1])
        groups.append(unit)
        left -= set(unit)
    return groups


def _cohesion(unit: list, ev: dict) -> float:
    """Share of each member's even-strength time spent with the rest of the unit."""
    if len(unit) < 2:
        return 0.0
    inner = sum(ev.get((a, b), 0.0) for a in unit for b in unit if a != b)
    tot = sum(v for (a, b), v in ev.items() if a in unit)
    return round(inner / tot, 3) if tot else 0.0


def infer_from_toi(players: list[dict]) -> dict:
    """Fallback: players [{player_id, team, position, toi_s (recent mean), pp_g}]."""
    out: dict = {}
    by_team = defaultdict(list)
    for p in players:
        by_team[p["team"]].append(p)
    for team, ps in by_team.items():
        fwd = sorted((p for p in ps if p["position"] in ("C", "W")), key=lambda p: -p["toi_s"])
        dmen = sorted((p for p in ps if p["position"] == "D"), key=lambda p: -p["toi_s"])
        for k, p in enumerate(fwd[:FWD_LINES * 3]):
            out[p["player_id"]] = {"line": f"F{k // 3 + 1}", "pp_unit": "", "confidence": 0.0}
        for k, p in enumerate(dmen[:D_PAIRS * 2]):
            out[p["player_id"]] = {"line": f"D{k // 2 + 1}", "pp_unit": "", "confidence": 0.0}
        pp_rank = sorted(fwd, key=lambda p: (-p.get("pp_g", 0), -p["toi_s"]))[:4] + dmen[:1]
        for p in pp_rank:
            out.setdefault(p["player_id"], {"line": "", "pp_unit": "", "confidence": 0.0})["pp_unit"] = "1"
    return out
