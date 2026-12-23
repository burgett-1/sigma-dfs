"""MMA (UFC) data from ESPN's public APIs.

- Site scoreboard (`/mma/ufc/scoreboard?dates=YYYYMMDD`): the card, its bouts, the
  fighters (ESPN athlete ids), weight class, scheduled rounds, bout order, winner,
  final round and clock, and odds when ESPN has them. Its `leagues[0].calendar`
  lists the season's cards.
- Core API (sports.core.api.espn.com): per bout, the `status` resource (method of
  victory, e.g. "KO/TKO", "Submission", "Decision - Unanimous") and each
  competitor's `statistics` (knockdowns, total and significant strikes landed,
  takedowns, reversals, control time in seconds).

ufcstats.com is not used: it serves a JavaScript bot challenge (verified
2026-12-06), which this project never circumvents.

Raw responses are cached one file per request under <cache>/{scoreboard,status,
stats}/ (SIGMA_CACHE_DIR/mma), so backfills are resumable and never refetch.
History: data/mma/history/fights.csv.gz, one row per fighter-fight.

    python -m pipeline.sports.mma.data backfill --cache DIR --from 2024-12-01 --to 2026-12-06 \
        --max-calls 3600 [--manifest data/.devcache/manifest.jsonl]
    python -m pipeline.sports.mma.data build --cache DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .. import scoring
from ..base import CachedClient, TooManyRequests  # noqa: F401
from ..paths import paths

log = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")
SITE = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc"
CORE = "https://sports.core.api.espn.com/v2/sports/mma/leagues/ufc"
SCOREBOARD_URL = SITE + "/scoreboard?dates={ymd}"
STATUS_URL = CORE + "/events/{event}/competitions/{comp}/status"
STATS_URL = CORE + "/events/{event}/competitions/{comp}/competitors/{athlete}/statistics"
ATTRIBUTION = "ESPN (UFC scoreboards and fight statistics)"
ROUND_S = 300

HISTORY_COLUMNS = ["event_id", "event", "date", "bout_id", "bout_order", "weight_class", "sched_rounds", "fighter_id",
                   "name", "opp_id", "opp_name", "result", "method", "finish_round", "finish_time_s", "fight_s",
                   "win", "decision", "strikes", "sig_strikes", "td", "rev", "kd", "control_s", "has_stats", "dk_fp"]
STAT_MAP = {"totalStrikesLanded": "strikes", "sigStrikesLanded": "sig_strikes", "takedownsLanded": "td",
            "reversals": "rev", "knockDowns": "kd", "timeInControl": "control_s"}


class Client(CachedClient):
    def __init__(self, cache: Path | None = None, get_json=None, pace: float = 0.0, max_calls: int | None = None,
                 **kw):
        super().__init__(Path(cache) if cache else paths("MMA").cache, get_json, pace, max_calls, **kw)


def _valid_board(d) -> bool:
    return isinstance(d, dict) and isinstance(d.get("events"), list)


def _valid_status(d) -> bool:
    return isinstance(d, dict) and "type" in d


def _valid_stats(d) -> bool:
    return isinstance(d, dict) and isinstance((d.get("splits") or {}).get("categories"), list)


# ── parsing ─────────────────────────────────────────────────────────────────
def calendar(board: dict) -> list[dict]:
    """[{event_id, label, start (UTC datetime)}] from a scoreboard's calendar."""
    out = []
    for c in ((board.get("leagues") or [{}])[0].get("calendar") or []):
        ref = ((c.get("event") or {}).get("$ref") or "")
        m = re.search(r"/events/(\d+)", ref)
        try:
            st = datetime.fromisoformat(c["startDate"].replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        if m:
            out.append({"event_id": m.group(1), "label": c.get("label", ""), "start": st})
    return out


def card_date(start: datetime) -> str:
    """ESPN scoreboard date key for a card: the ET date of its start."""
    return start.astimezone(ET).strftime("%Y%m%d")


def bouts(board: dict) -> list[dict]:
    """One dict per bout on the scoreboard's card(s)."""
    out = []
    for e in board.get("events") or []:
        for k, c in enumerate(e.get("competitions") or []):
            fs = sorted(c.get("competitors") or [], key=lambda x: x.get("order") or 0)
            if len(fs) != 2:
                continue
            st = c.get("status") or {}
            out.append({
                "event_id": str(e.get("id")), "event": e.get("name", ""), "bout_id": str(c.get("id")),
                "date": (c.get("date") or e.get("date") or "")[:10], "start": c.get("date") or e.get("date"),
                "order": k, "weight_class": ((c.get("type") or {}).get("abbreviation") or ""),
                "sched_rounds": int(((c.get("format") or {}).get("regulation") or {}).get("periods") or 3),
                "completed": bool(((st.get("type") or {}).get("completed"))),
                "period": int(st.get("period") or 0), "clock": float(st.get("clock") or 0.0),
                "fighters": [{"id": str(f.get("id")), "name": (f.get("athlete") or {}).get("displayName", ""),
                              "winner": bool(f.get("winner")),
                              "record": next((r.get("summary") for r in f.get("records") or []
                                              if r.get("type") == "total"), "")} for f in fs],
                "odds": c.get("odds") or [],
            })
    return out


def method_of(status: dict | None) -> str:
    """KO, SUB, DEC, DQ, NC, DRAW or '' from a core status resource."""
    name = (((status or {}).get("result") or {}).get("name") or "").lower()
    disp = (((status or {}).get("result") or {}).get("displayName") or "").lower()
    txt = name + " " + disp
    if "draw" in txt:
        return "DRAW"
    if "no contest" in txt or "no-contest" in txt or "overturned" in txt:
        return "NC"
    if "decision" in txt:
        return "DEC"
    if "disqual" in txt:
        return "DQ"
    if "sub" in txt:
        return "SUB"
    if "ko" in txt or "tko" in txt or "knockout" in txt or "doctor" in txt or "stoppage" in txt:
        return "KO"
    return ""


def fight_stats(doc: dict | None) -> dict:
    out = {v: 0.0 for v in STAT_MAP.values()}
    if not doc:
        return out
    for cat in (doc.get("splits") or {}).get("categories") or []:
        for st in cat.get("stats") or []:
            k = STAT_MAP.get(st.get("name"))
            if k:
                out[k] = float(st.get("value") or 0.0)
    return out


def fight_rows(b: dict, status: dict | None, stats: dict) -> list[dict]:
    """Two rows (one per fighter) for a completed bout. stats: {athlete id: doc}."""
    method = method_of(status)
    period = int((status or {}).get("period") or b["period"] or 0)
    clock = float((status or {}).get("clock") or b["clock"] or 0.0)
    fight_s = max(0, period - 1) * ROUND_S + clock
    dec = method in ("DEC", "DRAW") or (method == "" and period == b["sched_rounds"] and clock >= ROUND_S - 1)
    rows = []
    for i, f in enumerate(b["fighters"]):
        o = b["fighters"][1 - i]
        win = int(f["winner"] and method not in ("NC", "DRAW"))
        s = fight_stats(stats.get(f["id"]))
        r = {"event_id": b["event_id"], "event": b["event"], "date": b["date"], "bout_id": b["bout_id"],
             "bout_order": b["order"], "weight_class": b["weight_class"], "sched_rounds": b["sched_rounds"],
             "fighter_id": f["id"], "name": f["name"], "opp_id": o["id"], "opp_name": o["name"],
             "result": "W" if win else ("NC" if method == "NC" else ("D" if method == "DRAW" else "L")),
             "method": method or ("DEC" if dec else ""), "finish_round": 0 if dec else period,
             "finish_time_s": 0.0 if dec else fight_s, "fight_s": fight_s, "win": win, "decision": int(dec),
             "has_stats": int(stats.get(f["id"]) is not None), **s}
        rows.append(r)
    return rows


def frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in HISTORY_COLUMNS:
        if c not in df:
            df[c] = 0
    df["dk_fp"] = scoring.score(df, scoring.table_for("MMA")) if len(df) else []
    return df[HISTORY_COLUMNS]


# ── backfill and history ────────────────────────────────────────────────────
def cards(client: Client, start: date, end: date) -> list[dict]:
    """Cards between start and end (newest first), from each year's calendar."""
    seen, out = set(), []
    for y in range(end.year, start.year - 1, -1):
        key = f"{y}0701"
        board = client.fetch("scoreboard", key, SCOREBOARD_URL.format(ymd=key), _valid_board)
        for c in calendar(board or {}):
            d = c["start"].astimezone(ET).date()
            if start <= d <= end and c["event_id"] not in seen:
                seen.add(c["event_id"])
                out.append(c)
    return sorted(out, key=lambda c: c["start"], reverse=True)


def backfill(client: Client, start: date, end: date) -> dict:
    """Newest-first: each card's scoreboard, then per completed bout its status and
    both fighters' statistics. Stops when the client's budget runs out."""
    done = bouts_seen = 0
    cs = cards(client, start, end)
    for c in cs:
        if not client.budget_left():
            break
        key = card_date(c["start"])
        board = client.fetch("scoreboard", key, SCOREBOARD_URL.format(ymd=key), _valid_board)
        for b in [b for b in bouts(board or {}) if b["event_id"] == c["event_id"] and b["completed"]]:
            bouts_seen += 1
            if not client.budget_left():
                break
            ok = client.fetch("status", f"{b['event_id']}_{b['bout_id']}",
                              STATUS_URL.format(event=b["event_id"], comp=b["bout_id"]), _valid_status) is not None
            for f in b["fighters"]:
                if not client.budget_left():
                    ok = False
                    break
                ok &= client.fetch("stats", f"{b['event_id']}_{b['bout_id']}_{f['id']}",
                                   STATS_URL.format(event=b["event_id"], comp=b["bout_id"], athlete=f["id"]),
                                   _valid_stats) is not None
            done += ok
    return {"cards": len(cs), "bouts": bouts_seen, "complete": done, "calls": client.calls, "by_host": client.counts,
            "errors": client.errors[:20]}


def build_history(client: Client, start: date, end: date) -> pd.DataFrame:
    """History from the cache only (no network: client max_calls 0)."""
    rows = []
    for c in cards(client, start, end):
        board = client.cached("scoreboard", card_date(c["start"]))
        for b in [b for b in bouts(board or {}) if b["event_id"] == c["event_id"] and b["completed"]]:
            status = client.cached("status", f"{b['event_id']}_{b['bout_id']}")
            if status is None:
                continue
            stats = {f["id"]: client.cached("stats", f"{b['event_id']}_{b['bout_id']}_{f['id']}") for f in b["fighters"]}
            stats = {k: v for k, v in stats.items() if v is not None}
            rows += fight_rows(b, status, stats)
    return frame(rows) if rows else frame([])


def history_path(root: Path | None = None) -> Path:
    return (root or paths("MMA").history) / "fights.csv.gz"


def save_history(df: pd.DataFrame, root: Path | None = None) -> Path:
    p = history_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    df.sort_values(["date", "bout_id", "fighter_id"]).to_csv(tmp, index=False, compression="gzip")
    tmp.replace(p)
    return p


def load_history(root: Path | None = None) -> pd.DataFrame:
    p = history_path(root)
    if not p.exists():
        return frame([])
    df = pd.read_csv(p, dtype={"event_id": str, "bout_id": str, "fighter_id": str, "opp_id": str})
    df["method"] = df["method"].fillna("")
    return df


# ── odds ────────────────────────────────────────────────────────────────────
def name_index(hist: pd.DataFrame) -> dict:
    """norm_name -> [(fighter_id, latest weight class)] over the history (N4)."""
    from ...names import norm_name
    out: dict = {}
    if hist is None or not len(hist):
        return out
    last = hist.sort_values("date").drop_duplicates("fighter_id", keep="last")
    for n, f, wc in zip(last["name"], last["fighter_id"], last["weight_class"]):
        out.setdefault(norm_name(str(n)), []).append((str(f), str(wc or "")))
    return out


def join_name(index: dict, name: str, weight_class: str = "") -> str:
    """W4.6 N4 collision guard: a name with one history id joins; a name shared by
    several ids joins only on a unique weight-class match, otherwise "" (the
    fighter drops to low_history)."""
    from ...names import norm_name
    ids = index.get(norm_name(name)) or []
    if len({f for f, _ in ids}) == 1:
        return ids[0][0]
    hit = {f for f, wc in ids if wc and weight_class and wc == weight_class}
    return hit.pop() if len(hit) == 1 else ""


def american_to_prob(odds) -> float | None:
    try:
        o = float(odds)
    except (TypeError, ValueError):
        return None
    if o == 0:
        return None
    return 100.0 / (o + 100.0) if o > 0 else -o / (-o + 100.0)


def devig(p_a: float, p_b: float) -> tuple[float, float]:
    t = p_a + p_b
    return p_a / t, p_b / t


def bout_odds(b: dict) -> tuple[float, float] | None:
    """De-vigged (p fighter 0, p fighter 1) from ESPN odds, if present."""
    for o in b.get("odds") or []:
        a = american_to_prob(((o.get("awayAthleteOdds") or o.get("awayTeamOdds") or {}).get("moneyLine")))
        h = american_to_prob(((o.get("homeAthleteOdds") or o.get("homeTeamOdds") or {}).get("moneyLine")))
        if a and h:
            # ESPN lists the bout's order-1 fighter as "home"
            return devig(h, a)
    return None


ODDS_API_URL = ("https://api.the-odds-api.com/v4/sports/mma_mixed_martial_arts/odds/"
                "?regions=us&markets=h2h&oddsFormat=american&apiKey={key}")


def odds_api_pairs(doc) -> dict:
    """{(norm name a, norm name b): (p_a, p_b)} de-vigged from an Odds API h2h response
    (first bookmaker that lists both sides)."""
    from ...names import norm_name
    out = {}
    for ev in doc or []:
        for bk in ev.get("bookmakers") or []:
            mk = next((m for m in bk.get("markets") or [] if m.get("key") == "h2h"), None)
            oc = (mk or {}).get("outcomes") or []
            if len(oc) == 2:
                pa, pb = american_to_prob(oc[0].get("price")), american_to_prob(oc[1].get("price"))
                if pa and pb:
                    out[(norm_name(oc[0]["name"]), norm_name(oc[1]["name"]))] = devig(pa, pb)
                    break
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MMA (UFC) data: ESPN backfill and history build")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("backfill", "build"):
        x = sub.add_parser(name)
        x.add_argument("--cache", required=True)
        x.add_argument("--from", dest="start", required=True)
        x.add_argument("--to", dest="end", required=True)
        if name == "backfill":
            x.add_argument("--pace", type=float, default=1.0)
            x.add_argument("--max-calls", type=int, default=3600)
            x.add_argument("--manifest")
        else:
            x.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    if a.cmd == "backfill":
        client = Client(Path(a.cache), pace=a.pace, max_calls=a.max_calls, manifest=a.manifest)
        t0 = datetime.now(timezone.utc)
        try:
            res = backfill(client, start, end)
        except TooManyRequests as e:
            print(json.dumps({"stopped": "3 consecutive 429s", "at": str(e), "calls": client.calls,
                              "by_host": client.counts}))
            return 2
        res["window"] = [t0.isoformat(timespec="seconds"), datetime.now(timezone.utc).isoformat(timespec="seconds")]
        print(json.dumps(res, default=str))
        return 0
    df = build_history(Client(Path(a.cache), max_calls=0), start, end)
    save_history(df, Path(a.out))
    print(json.dumps({"rows": int(len(df)), "bouts": int(df["bout_id"].nunique()) if len(df) else 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
