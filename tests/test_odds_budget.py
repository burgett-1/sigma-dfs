"""OA-2m: the MLB Odds API ledger (fake headers only; ZERO real odds requests).
AC21: the ledger never exceeds the monthly cap; fails closed; the key is only
SIGMA_ODDS_KEY_MLB (never ODDS_API_KEY); no key -> no request, no ledger file, label
"model totals (no market)"; the blend is labelled "not backtested"."""
import json
from datetime import datetime, timezone

import pytest

from pipeline import odds_budget as OB

NOW = datetime(2027, 4, 10, 15, 0, tzinfo=timezone.utc)


class FakeOdds:
    def __init__(self, last=2, remaining=19000, doc=None):
        self.calls, self.last, self.remaining, self.doc = [], last, remaining, doc

    def __call__(self, url):
        assert url.startswith("https://api.the-odds-api.com/v4/")
        self.calls.append(url)
        h = {"x-requests-remaining": str(self.remaining)}
        if self.last is not None:
            h["x-requests-last"] = str(self.last)
        return (self.doc if self.doc is not None else []), h


def test_no_key_refuses_without_request_or_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "nba-key-must-not-be-used")
    led = OB.Ledger(tmp_path / "odds_ledger.json")
    fake = FakeOdds()
    with pytest.raises(OB.BudgetRefused):
        OB.mlb_game_lines(led, fake, NOW)
    assert fake.calls == [] and not (tmp_path / "odds_ledger.json").exists()
    assert OB.market_label("MLB") == "model totals (no market)"


def test_cap_never_exceeded(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", "k123")
    led = OB.Ledger(tmp_path / "l.json", cap=1800)
    fake = FakeOdds(last=2)
    n = 0
    while True:
        try:
            OB.mlb_game_lines(led, fake, NOW)
            n += 1
        except OB.BudgetRefused:
            break
    assert led.used(NOW) == 1800 and n == 900 and len(fake.calls) == 900
    # the provider bills more than estimated: the ledger counts the header and still stops at the cap
    led2 = OB.Ledger(tmp_path / "l2.json", cap=10)
    fake2 = FakeOdds(last=4)
    with pytest.raises(OB.BudgetRefused):
        for _ in range(10):
            OB.mlb_game_lines(led2, fake2, NOW)
    assert led2.used(NOW) <= 10 + 4 - 2 and len(fake2.calls) == 3
    assert OB.market_label("MLB") == "market blend (not backtested)"


def test_missing_header_counts_estimate_and_key_not_stored(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", "secret-key-xyz")
    led = OB.Ledger(tmp_path / "l.json")
    OB.mlb_k_props(led, "ev1", FakeOdds(last=None), NOW)
    doc = json.loads((tmp_path / "l.json").read_text())
    assert doc["used"] == 1 and "secret-key-xyz" not in (tmp_path / "l.json").read_text()


def test_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", "k")
    p = tmp_path / "l.json"
    p.write_text("{not json")
    fake = FakeOdds()
    with pytest.raises(OB.BudgetRefused):
        OB.mlb_game_lines(OB.Ledger(p), fake, NOW)
    p.write_text(json.dumps({"month": "2099-01", "used": 0}))
    with pytest.raises(OB.BudgetRefused):
        OB.mlb_game_lines(OB.Ledger(p), fake, NOW)
    p.write_text(json.dumps({"month": "2027-04", "used": 0, "provider_remaining": 1}))
    with pytest.raises(OB.BudgetRefused):
        OB.mlb_game_lines(OB.Ledger(p), fake, NOW)                       # provider says 1 credit left
    assert fake.calls == []


def test_month_rollover(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", "k")
    p = tmp_path / "l.json"
    p.write_text(json.dumps({"month": "2027-03", "used": 1800}))
    led = OB.Ledger(p)
    OB.mlb_game_lines(led, FakeOdds(), NOW)
    doc = json.loads(p.read_text())
    assert doc["month"] == "2027-04" and doc["used"] == 2 and doc["previous"] == {"2027-03": 1800}


def test_parse_lines_and_props():
    ev = [{"id": "e1", "home_team": "New York Yankees", "away_team": "Boston Red Sox", "bookmakers": [
        {"markets": [{"key": "totals", "outcomes": [{"name": "Over", "point": 8.5, "price": -110}]},
                     {"key": "h2h", "outcomes": [{"name": "New York Yankees", "price": -150},
                                                 {"name": "Boston Red Sox", "price": 130}]}]}]}]
    ln = OB.parse_game_lines(ev)[0]
    assert ln["total"] == 8.5 and ln["home_runs"] > ln["away_runs"] and abs(ln["home_runs"] + ln["away_runs"] - 8.5) < 1e-6
    kp = OB.parse_k_props({"bookmakers": [{"markets": [{"key": "pitcher_strikeouts", "outcomes": [
        {"name": "Over", "description": "Nyy SP A", "point": 6.5}]}]}]})
    assert kp == {"Nyy SP A": 6.5}
    assert OB.blend(4.0, 5.0) == 4.5 and OB.blend(4.0, None) == 4.0


def test_runner_blend_with_fake_odds(tmp_path, monkeypatch):
    """With the key and a fake provider: one lines call + one K-prop call per listed game,
    the blend moves team runs / SP strikeouts and the label says not backtested."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from pipeline import config
    from test_mlb_runner import _two_game_setup, _runner, _run       # noqa: PLC0415
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    r0 = _runner(_two_game_setup(), tmp_path / "a")
    _run(r0)
    base = {x["name"]: x for x in r0.rows[501]}
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "b" / "data")
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", "k")
    from test_mlb_runner import T1                                   # noqa: PLC0415
    ev = [{"id": "e1", "home_team": "Boston Red Sox", "away_team": "New York Yankees",
           "commence_time": T1.isoformat(), "bookmakers": [   # A4B-2: lines match by commence time too
        {"markets": [{"key": "totals", "outcomes": [{"name": "Over", "point": 14.5}]}]}]}]
    calls = []

    def fake(url):
        calls.append(url)
        if "/events/" in url:
            return {"bookmakers": [{"markets": [{"key": "pitcher_strikeouts", "outcomes": [
                {"name": "Over", "description": "Nyy SP A", "point": 11.5}]}]}]}, {"x-requests-last": "1"}
        return ev, {"x-requests-last": "2"}
    r = _runner(_two_game_setup(), tmp_path / "b")
    r.odds_get = fake
    _run(r)
    assert len(calls) == 2
    rows = {x["name"]: x for x in r.rows[501]}
    assert rows["Bos C D"]["proj"] > base["Bos C D"]["proj"] and rows["Bos C D"].get("market_blend")
    assert rows["Nyy SP A"]["k_proj"] > base["Nyy SP A"]["k_proj"]
    assert rows["Lad C D"]["proj"] == base["Lad C D"]["proj"]               # no line for that game
    meta = json.loads((tmp_path / "b" / "data" / "mlb" / "meta.json").read_text())
    assert meta["market"] == "market blend (not backtested)"
    led = json.loads((tmp_path / "b" / "data" / "mlb" / "state" / "odds_ledger.json").read_text())
    assert led["used"] == 3


# ── A4B-2 / A4B-3 / A4B-4 (Builder-4b-4) ────────────────────────────────────
def _line(i, away, home, t, total=8.5):
    return {"id": i, "away": away, "home": home, "commence": t.isoformat(), "total": total,
            "away_runs": total / 2, "home_runs": total / 2}


def test_match_lines_by_commence_time_series_and_doubleheader():
    """A4B-2: same teams on consecutive days, a doubleheader (two ctx games, two events) and an
    event too far from the DK start: each game gets the nearest event within 3 h, never twice."""
    from datetime import timedelta
    from pipeline.sports.mlb.runner import match_lines
    t = datetime(2027, 7, 7, 17, 5, tzinfo=timezone.utc)
    ctx = {"1": {"away": "NYY", "home": "BOS", "dk_start_utc": t.isoformat()},
           "2": {"away": "NYY", "home": "BOS", "dk_start_utc": (t + timedelta(hours=5)).isoformat()},
           "3": {"away": "LAD", "home": "SF", "dk_start_utc": t.isoformat()},
           "4": {"away": "SEA", "home": "TEX", "game_date_utc": t.isoformat()}}       # no DK start: StatsAPI time
    nyy, bos = "New York Yankees", "Boston Red Sox"
    lines = [_line("tomorrow", nyy, bos, t + timedelta(days=1), 2.5),
             _line("g2", nyy, bos, t + timedelta(hours=5, minutes=10), 9.0),
             _line("g1", nyy, bos, t + timedelta(minutes=5), 9.5),
             _line("far", "Los Angeles Dodgers", "San Francisco Giants", t + timedelta(hours=4)),
             _line("sea", "Seattle Mariners", "Texas Rangers", t)]
    got = {c: ln["id"] for c, ln in match_lines(ctx, lines).items()}
    assert got == {"1": "g1", "2": "g2", "4": "sea"}
    one = _line("only", nyy, bos, t + timedelta(hours=2, minutes=40))       # 2:40 after game 1, 2:20 before game 2
    assert match_lines(ctx, [one]) == {"2": one}                             # the nearer game takes it, once


def test_k_props_month_stays_under_cap_with_margin(tmp_path, monkeypatch):
    """A4B-3 arithmetic, run through the real runner and ledger: a 15-game slate, every event of
    today, tomorrow and the day after listed, `context` every 5 minutes for 31 days. Lines cost 2
    and come at most every 120 min (<= 12 x 2 = 24 a day); props cost 1 per slate game that starts
    today, once a day (<= 15). So <= 39 x 31 = 1,209 a month: under 1,800 with margin."""
    from datetime import timedelta
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "mlb"))
    from pipeline import config
    from pipeline.sports.mlb import runner as R
    from test_mlb_runner import _two_game_setup, _runner                      # noqa: PLC0415
    import synthetic_mlb as SY
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", "k")
    teams = SY.TEAMS
    t0 = datetime(2027, 7, 1, 23, 5, tzinfo=timezone.utc)
    games = [(teams[2 * i], teams[2 * i + 1], t0 + timedelta(minutes=10 * i)) for i in range(15)]
    sg = [{"pk": 7000 + i, "away": a, "home": h, "start_utc": t} for i, (a, h, t) in enumerate(games)]
    r = _runner(_two_game_setup(games=games, sched_games=sg), tmp_path)
    led = OB.Ledger(r.P.state / "odds_ledger.json", "MLB")
    calls = {"lines": 0, "props": 0}
    state = {"day0": t0}

    def fake(url):
        if "/events/" in url:
            calls["props"] += 1
            return {"bookmakers": []}, {"x-requests-last": "1"}
        calls["lines"] += 1
        ev = []
        for d in range(3):                         # today's 15 games and the next two days' listed
            for i, (a, h, t) in enumerate(games):
                ev.append({"id": f"d{d}g{i}", "home_team": R._TEAM_NAMES.get(h, h), "away_team": R._TEAM_NAMES.get(a, a),
                           "commence_time": (state["day0"] + timedelta(days=d, minutes=10 * i)).isoformat(),
                           "bookmakers": [{"markets": [{"key": "totals", "outcomes": [{"name": "Over", "point": 8.5}]}]}]})
        return ev, {"x-requests-last": "2"}
    r.odds_get = fake
    start = datetime(2027, 7, 1, 0, 0, tzinfo=timezone.utc)                   # one UTC month
    for day in range(31):
        state["day0"] = t0 + timedelta(days=day)
        ctx = {}
        for i, (a, h, t) in enumerate(games):       # the slate: today's 15 games
            st = state["day0"] + timedelta(minutes=10 * i)
            ctx[str(7000 + i)] = {"game_pk": 7000 + i, "away": a, "home": h, "dk_start_utc": st.isoformat()}
        for m in range(0, 24 * 60, 5):
            now = start + timedelta(days=day, minutes=m)
            r._market(json.loads(json.dumps(ctx)), now)
    used = led.used(datetime(2027, 7, 31, 23, 0, tzinfo=timezone.utc))
    print(f"\nA4B-3 month: lines calls {calls['lines']}, props calls {calls['props']}, credits {used}")
    assert calls["lines"] <= 12 * 31 and calls["props"] <= 15 * 31
    assert used == 2 * calls["lines"] + calls["props"] <= 1209 < 1800


def test_market_failure_backs_off_and_is_redacted(tmp_path, monkeypatch):
    """A failing lines call (401) is not retried before 120 min, and its health text has no key."""
    from datetime import timedelta
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import requests
    from pipeline import config, health
    from pipeline.sports.mlb import runner as R
    from test_mlb_runner import _two_game_setup, _runner, T1                  # noqa: PLC0415
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    key = "fedcba9876543210fedcba9876543210"
    monkeypatch.setenv("SIGMA_ODDS_KEY_MLB", key)
    sent = []

    def fake_get(url, **kw):
        sent.append(url)
        resp = requests.Response()
        resp.status_code, resp.url, resp.reason = 401, url, "Unauthorized"
        return resp
    monkeypatch.setattr(requests, "get", fake_get)
    r = _runner(_two_game_setup(), tmp_path)
    r.odds_get = R._odds_get
    ctx = {"1001": {"game_pk": 1001, "away": "NYY", "home": "BOS", "dk_start_utc": T1.isoformat()}}
    now = T1 - timedelta(hours=6)
    with health.scope("MLB"):
        for m in range(0, 119, 5):
            r._market(dict(ctx), now + timedelta(minutes=m))
        snap = json.dumps(health.snapshot("MLB"))
    assert len(sent) == 1 and key in sent[0]                    # the request itself carries the key
    assert "apiKey=***" in snap and key[:4] not in snap and key[-4:] not in snap
    with pytest.raises(OB.OddsError) as ei:
        R._odds_get(sent[0])
    assert key[:4] not in str(ei.value) and ei.value.__cause__ is None and ei.value.__suppress_context__


def test_nba_odds_api_get_never_raises_the_key(monkeypatch):
    """Security exception (NBA freeze, lead 2026-12-24): odds_api._get re-raises an HTTP or
    connection error without the key; the published health detail and the props log line too."""
    import logging
    import requests
    from pipeline import health, markets
    from pipeline.sources import odds_api
    key = "0123abcd4567ef890123abcd4567ef89"

    class Sess:
        def __init__(self, kind):
            self.kind = kind

        def get(self, url, params=None, timeout=None):
            full = requests.Request("GET", url, params=params).prepare().url
            if self.kind == "conn":
                raise requests.ConnectionError(f"HTTPSConnectionPool(host='api.the-odds-api.com', port=443): "
                                               f"Max retries exceeded with url: {full[30:]}")
            resp = requests.Response()
            resp.status_code, resp.url, resp.reason = 429, full, "Too Many Requests"
            return resp
    for kind in ("http", "conn"):
        monkeypatch.setattr(odds_api, "session", lambda kind=kind: Sess(kind))
        with pytest.raises(odds_api.OddsAPIError) as ei:
            odds_api.game_lines(key)
        msg = str(ei.value)
        assert "apiKey=***" in msg and key not in msg and key[:4] not in msg and key[-4:] not in msg, msg
        assert ei.value.__suppress_context__
    # markets.update: health (published in meta.json) and the props log line
    monkeypatch.setenv("ODDS_API_KEY", key)
    monkeypatch.setattr(odds_api, "session", lambda: Sess("http"))
    recs = []
    h = logging.Handler()
    h.emit = lambda rec: recs.append(rec.getMessage())
    logging.getLogger("pipeline.markets").addHandler(h)
    logging.getLogger("pipeline.markets").setLevel(logging.INFO)
    try:
        st = {"markets": {"day": NOW.date().isoformat(), "games": [{"event_id": "ev1", "home": "BOS", "away": "NYY"}]}}
        markets.refresh(st, NOW, {"BOS", "NYY"}, lambda *a: True)
    finally:
        logging.getLogger("pipeline.markets").removeHandler(h)
    snap = json.dumps(health.snapshot())
    assert "Sharp lines (The Odds API)" in snap and recs                     # both paths really ran
    assert key[:4] not in snap and key[-4:] not in snap and key[:4] not in " ".join(recs)


def test_health_scrubs_any_key_text(monkeypatch):
    """Defence in depth: health.ok / fail replace apiKey= values and any odds-key env value."""
    from pipeline import health
    monkeypatch.setenv("SIGMA_ODDS_KEY_INDIVIDUAL", "mma-golf-key-123456")
    with health.scope("MMA"):
        health.fail("Odds API (MMA)", "401 for url: https://x/odds/?regions=us&apiKey=abcdef123456")
        health.fail("Other", "token mma-golf-key-123456 in a path")
        health.ok("Fine", "12 bouts")
        snap = health.snapshot("MMA")
    assert snap["Odds API (MMA)"]["detail"].endswith("apiKey=***") and "abcdef" not in json.dumps(snap)
    assert snap["Other"]["detail"] == "token *** in a path" and snap["Fine"]["detail"] == "12 bouts"


@pytest.mark.parametrize("kind", ["http", "conn"])
def test_w4b5_redacted_errors_hold_no_original_exception(kind, monkeypatch):
    """W4b-5 (Analyst retest note on A4B-4): the redacted re-raise of odds_api._get (NBA) and the
    MLB runner's _odds_get leaves no unredacted text anywhere on the exception: no __context__,
    no __cause__, and the formatted traceback (chain included) holds no piece of the key."""
    import traceback
    import requests
    from pipeline.sources import odds_api
    from pipeline.sports.mlb import runner as R
    key = "0123abcd4567ef890123abcd4567ef89"

    def fail(full):
        if kind == "conn":
            raise requests.ConnectionError(f"Max retries exceeded with url: {full}")
        resp = requests.Response()
        resp.status_code, resp.url, resp.reason = 401, full, "Unauthorized"
        return resp

    class Sess:
        def get(self, url, params=None, timeout=None):
            return fail(requests.Request("GET", url, params=params).prepare().url)
    monkeypatch.setattr(odds_api, "session", lambda: Sess())
    monkeypatch.setattr(requests, "get", lambda url, **kw: fail(url))
    errs = []
    with pytest.raises(odds_api.OddsAPIError) as ei:
        odds_api.game_lines(key)
    errs.append(ei.value)
    with pytest.raises(OB.OddsError) as ei2:
        R._odds_get(f"{OB.BASE}/sports/baseball_mlb/odds?regions=us&apiKey={key}")
    errs.append(ei2.value)
    for e in errs:
        assert e.__context__ is None and e.__cause__ is None and e.__suppress_context__
        text = " ".join([str(e), repr(e), "".join(traceback.format_exception(e)), repr(vars(e)), repr(e.args)])
        assert "apiKey=***" in str(e)
        assert not any(key[i:i + 6] in text for i in range(len(key) - 5)), text


def test_w4b5_log_scrub_filter_on_urllib3_loggers(monkeypatch):
    """A4BR-1: every urllib3 logger carries the scrub filter (installed by pipeline.http on import,
    and by run.py / live.py after basicConfig). A record's message, args and traceback text lose
    any apiKey value and any odds-key env value; text without a key is untouched; installing
    twice adds no second filter."""
    import logging
    from pipeline import health, http  # noqa: F401  (the import installs the filter)
    key = "fedcba9876543210fedcba9876543210"
    monkeypatch.setenv("SIGMA_ODDS_KEY_INDIVIDUAL", key)
    health.install_log_scrub()
    for name in health.LOG_SCRUB_LOGGERS:
        assert sum(isinstance(f, health.ScrubFilter) for f in logging.getLogger(name).filters) == 1, name
    recs = []
    h = logging.Handler(logging.DEBUG)
    h.emit = lambda rec: recs.append(h.format(rec))
    h.setFormatter(logging.Formatter("%(name)s %(message)s"))
    lgs = [logging.getLogger(n) for n in ("urllib3.connectionpool", "urllib3.util.retry")]
    old = [(lg.level, lg.propagate) for lg in lgs]
    for lg in lgs:
        lg.addHandler(h)
        lg.setLevel(logging.DEBUG)
    try:
        cp, rt = lgs
        cp.warning("Retrying (%r) after connection broken by '%r': %s", "Retry(total=2)", "reset",
                   f"/v4/sports/basketball_nba/odds?regions=us&apiKey={key}&markets=h2h")
        cp.debug('%s://%s:%s "%s %s %s" %s %s', "https", "api.the-odds-api.com", 443, "GET",
                 f"/v4/sports/mma_mixed_martial_arts/odds/?apiKey=other-key-999&regions=us", "HTTP/1.1", 200, 10)
        rt.debug("Incremented Retry for (url='%s'): %r", f"/x?api_key={key}", "Retry(total=1)")
        try:
            raise ValueError(f"boom /odds?apiKey={key}")
        except ValueError:
            cp.exception("failed %s", "now")
        cp.info("plain %s %d", "text", 3)
    finally:
        for lg, (lvl, prop) in zip(lgs, old):
            lg.removeHandler(h)
            lg.setLevel(lvl)
    blob = "\n".join(recs)
    assert len(recs) == 5 and "apiKey=***" in blob and "api_key=***" in blob
    assert key[:6] not in blob and key[-6:] not in blob and "other-key-999" not in blob, blob
    assert recs[-1] == "urllib3.connectionpool plain text 3"


def test_w4b5_log_scrub_installed_by_run_and_live():
    """A4BR-1: the production entry points install the filter right after logging.basicConfig."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "pipeline"
    for f in ("run.py", "live.py"):
        src = (root / f).read_text()
        i = src.index("logging.basicConfig(")
        assert "health.install_log_scrub()" in src[i:i + 400], f
    assert "health.install_log_scrub()" in (root / "http.py").read_text()
