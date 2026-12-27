"""The 30 MLB clubs: DraftKings team code <-> StatsAPI team id (W4.14.1).

DK's codes are canonical here (they are what the salary CSV carries). StatsAPI's own
`abbreviation` differs for one club (AZ vs DK's ARI), so every StatsAPI team is mapped
by its numeric id, never by its abbreviation. Checked against all 30 teams in the
2025-26 schedules (tests/test_mlb_lineups.py)."""
from __future__ import annotations

# DK code: (StatsAPI id, StatsAPI abbreviation, venue key in parks.json)
TEAMS: dict[str, tuple[int, str, str]] = {
    "ARI": (109, "AZ", "ARI"), "ATH": (133, "ATH", "ATH"), "ATL": (144, "ATL", "ATL"), "BAL": (110, "BAL", "BAL"),
    "BOS": (111, "BOS", "BOS"), "CHC": (112, "CHC", "CHC"), "CIN": (113, "CIN", "CIN"), "CLE": (114, "CLE", "CLE"),
    "COL": (115, "COL", "COL"), "CWS": (145, "CWS", "CWS"), "DET": (116, "DET", "DET"), "HOU": (117, "HOU", "HOU"),
    "KC": (118, "KC", "KC"), "LAA": (108, "LAA", "LAA"), "LAD": (119, "LAD", "LAD"), "MIA": (146, "MIA", "MIA"),
    "MIL": (158, "MIL", "MIL"), "MIN": (142, "MIN", "MIN"), "NYM": (121, "NYM", "NYM"), "NYY": (147, "NYY", "NYY"),
    "PHI": (143, "PHI", "PHI"), "PIT": (134, "PIT", "PIT"), "SD": (135, "SD", "SD"), "SEA": (136, "SEA", "SEA"),
    "SF": (137, "SF", "SF"), "STL": (138, "STL", "STL"), "TB": (139, "TB", "TB"), "TEX": (140, "TEX", "TEX"),
    "TOR": (141, "TOR", "TOR"), "WSH": (120, "WSH", "WSH"),
}
BY_ID: dict[int, str] = {v[0]: k for k, v in TEAMS.items()}
# DK spellings seen in other feeds / older CSVs -> canonical DK code
ALIASES = {"AZ": "ARI", "OAK": "ATH", "CHW": "CWS", "WAS": "WSH", "KCR": "KC", "SDP": "SD", "SFG": "SF",
           "TBR": "TB", "TBD": "TB", "ANA": "LAA"}


def dk_code(code: str) -> str | None:
    """Canonical DK code for a DK/StatsAPI abbreviation, or None (fail closed)."""
    c = str(code or "").strip().upper()
    c = ALIASES.get(c, c)
    return c if c in TEAMS else None


def from_statsapi_id(team_id) -> str | None:
    try:
        return BY_ID.get(int(team_id))
    except (TypeError, ValueError):
        return None


def statsapi_id(code: str) -> int | None:
    c = dk_code(code)
    return TEAMS[c][0] if c else None
