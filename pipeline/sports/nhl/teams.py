"""The 32 NHL teams: DraftKings / NHL API code (the same; canonical in the
pipeline), ESPN code and full name."""
from __future__ import annotations

# (dk / nhl api, espn, name)
_TEAMS = [
    ("ANA", "ANA", "Anaheim Ducks"), ("BOS", "BOS", "Boston Bruins"), ("BUF", "BUF", "Buffalo Sabres"),
    ("CGY", "CGY", "Calgary Flames"), ("CAR", "CAR", "Carolina Hurricanes"), ("CHI", "CHI", "Chicago Blackhawks"),
    ("COL", "COL", "Colorado Avalanche"), ("CBJ", "CBJ", "Columbus Blue Jackets"), ("DAL", "DAL", "Dallas Stars"),
    ("DET", "DET", "Detroit Red Wings"), ("EDM", "EDM", "Edmonton Oilers"), ("FLA", "FLA", "Florida Panthers"),
    ("LAK", "LA", "Los Angeles Kings"), ("MIN", "MIN", "Minnesota Wild"), ("MTL", "MTL", "Montreal Canadiens"),
    ("NSH", "NSH", "Nashville Predators"), ("NJD", "NJ", "New Jersey Devils"), ("NYI", "NYI", "New York Islanders"),
    ("NYR", "NYR", "New York Rangers"), ("OTT", "OTT", "Ottawa Senators"), ("PHI", "PHI", "Philadelphia Flyers"),
    ("PIT", "PIT", "Pittsburgh Penguins"), ("SJS", "SJ", "San Jose Sharks"), ("SEA", "SEA", "Seattle Kraken"),
    ("STL", "STL", "St. Louis Blues"), ("TBL", "TB", "Tampa Bay Lightning"), ("TOR", "TOR", "Toronto Maple Leafs"),
    ("UTA", "UTA", "Utah Mammoth"), ("VAN", "VAN", "Vancouver Canucks"), ("VGK", "VGK", "Vegas Golden Knights"),
    ("WSH", "WSH", "Washington Capitals"), ("WPG", "WPG", "Winnipeg Jets"),
]
TEAMS = [{"dk": d, "nhl": d, "espn": e, "name": n} for d, e, n in _TEAMS]
DK = {t["dk"] for t in TEAMS}
_BY_ESPN = {t["espn"]: t["dk"] for t in TEAMS}
_ALT = {"LA": "LAK", "SJ": "SJS", "NJ": "NJD", "TB": "TBL", "UTAH": "UTA", "WAS": "WSH", "MON": "MTL", "CLB": "CBJ",
        "NAS": "NSH", "LV": "VGK", "VEG": "VGK", "WIN": "WPG", "CAL": "CGY", "ARI": "UTA"}


def dk(code: str | None, source: str = "dk") -> str:
    """Canonical (DraftKings / NHL API) code; '' if unknown."""
    c = (code or "").strip().upper()
    if not c:
        return ""
    if source == "espn" and c in _BY_ESPN:
        return _BY_ESPN[c]
    if c in DK:
        return c
    return _ALT.get(c, "")


def from_name(name: str) -> str:
    n = (name or "").strip().lower()
    return next((t["dk"] for t in TEAMS if t["name"].lower() == n or t["name"].lower().endswith(" " + n)), "")
