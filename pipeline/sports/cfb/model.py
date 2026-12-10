"""CFB projections: the NFL football model (pipeline/sports/nfl/model.py) with CFB
parameters (scoring table cfb-v1, recency half-life 3 games, default implied
total 27.5, priors from CFB position means), plus a post-season opt-out guard:
in bowl season a player with no touches in his team's last game while the team
played is scaled by 0.5 and flagged."""
from __future__ import annotations

import pandas as pd

from .. import get
from ..nfl import model as NM

OPT_OUT_MULT = 0.5


def project(players: list[dict], hist: pd.DataFrame, ctx: dict, season: int, week: int,
            dist: dict | None = None, postseason: bool = False) -> list[dict]:
    proj = get("CFB").get("projection") or {}
    rows = NM.project(players, hist, ctx, season, week, dist, sport="CFB",
                      half_life=float(proj.get("half_life", 3.0)), default_implied=float(proj.get("default_implied", 27.5)))
    if postseason and len(hist):
        _opt_out_guard(rows, hist, season, week, dist)
    return rows


def _opt_out_guard(rows: list[dict], hist: pd.DataFrame, season: int, week: int, dist) -> None:
    h = hist[(hist["season"] == season) & (hist["week"] < week)]
    if h.empty:
        return
    last_game = h.sort_values("week").groupby("team")["game_id"].last()
    touched = h[(h["carries"] + h["rec"] + h["attempts"]) > 0]
    seen = set(zip(touched["game_id"], touched["player_id"].astype(str)))
    for r in rows:
        gid = last_game.get(r["team"])
        if gid is None or not r.get("player_id") or r.get("mean", 0) <= 0:
            continue
        if (gid, str(r["player_id"])) not in seen:
            r.update(NM._curve(r["mean"] * OPT_OUT_MULT, r["position"].split("/")[0], dist, r.get("salary") or 0, "CFB"))
            r["opt_out_risk"] = True
