"""MLB model (B6): log5, shrinkage, platoon, park factors from prior seasons only, weather
(AC9: dome / closed roof no effect, wind-out monotone), Savant priors from the prior season,
and the zero-inflated outcome curve."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.sports.mlb import model as M

FIX = Path(__file__).parent / "fixtures" / "mlb"
sys.path.insert(0, str(FIX))
import synthetic_mlb as SY  # noqa: E402


def _rates(day="2027-07-07", hist=None, season=None):
    h = SY.history() if hist is None else hist
    from pipeline.sports.mlb import data as D
    F = M.Features(h, day, D.handedness(SY.people_doc()))
    return F, M.Rates(F, {}, season)


def test_log5_identity_and_direction():
    lg = M._vec(M.LEAGUE_DEFAULT)
    assert np.allclose(M.log5(lg, lg, lg), lg, atol=1e-9)
    hot = lg.copy()
    hot[3] *= 1.5
    hot = M._norm_out(hot)
    assert M.log5(hot, lg, lg)[3] > lg[3] and M.log5(lg, hot, lg)[3] > lg[3]
    assert abs(M.log5(hot, lg, lg).sum() - 1) < 1e-9


def test_shrink_toward_league():
    F, R = _rates()
    pid = SY.roster("NYY")[3]["player_id"]
    v = R.hitter(pid)
    assert abs(v.sum() - 1) < 1e-9
    # ~150 decayed PA vs k = 200: between his own rates and the league
    own = R.hit.loc[pid]
    own_hr = own["hr"] / own["pa"]
    assert min(own_hr, R.lg[3]) - 1e-9 <= v[3] <= max(own_hr, R.lg[3]) + 1e-9
    assert np.allclose(R.hitter(None), R.lg) and np.allclose(R.hitter(999999), R.lg)
    assert np.allclose(R.pitcher(None), R.sp_lg)


def test_no_lookahead():
    h = SY.history()
    F, R = _rates("2027-06-20", h)
    assert F.h["date"].max() < "2027-06-20"
    pid = SY.roster("NYY")[3]["player_id"]
    h2 = h.copy()
    h2.loc[(h2["player_id"] == pid) & (h2["date"] >= "2027-06-20"), "hr"] += 3     # the future changes
    _, R2 = _rates("2027-06-20", h2)
    assert np.allclose(R.hitter(pid), R2.hitter(pid))


def test_park_factors_prior_seasons_only():
    h = SY.history()
    h26 = h.copy()
    h26["season"] = 2026
    h26["date"] = h26["date"].str.replace("2027", "2026")
    h25 = h.copy()
    h25["season"] = 2025
    h25["date"] = h25["date"].str.replace("2027", "2025")
    both = pd.concat([h25, h26])
    _, R = _rates("2026-08-01", both, 2026)
    base = R.parks["BOS"].copy()
    spike = both.copy()
    spike.loc[(spike["season"] == 2026) & (spike["park"] == "BOS") & (spike["role"] == "H"), "hr"] += 2
    _, R2 = _rates("2026-08-01", spike, 2026)
    assert np.allclose(base, R2.parks["BOS"])                       # current-season data never enters
    spike25 = both.copy()
    spike25.loc[(spike25["season"] == 2025) & (spike25["park"] == "BOS") & (spike25["role"] == "H"), "hr"] += 2
    _, R3 = _rates("2026-08-01", spike25, 2026)
    assert R3.parks["BOS"][3] > base[3]                             # the prior season does
    _, R4 = _rates("2025-08-01", h25, 2025)
    assert R4.parks == {}                                           # no prior season: no park factors


def test_weather_dome_closed_and_wind_monotone():
    wx = {"temp_f": 90.0, "wind_mph": 15.0, "wind_dir": 255.0, "precip_mm": 0.0}
    assert np.allclose(M.weather_mult(wx, "dome", 75), 1.0)
    assert np.allclose(M.weather_mult(wx, "retractable", 75, roof_text="closed"), 1.0)
    assert np.allclose(M.weather_mult(wx, "open", 75, roof_text="dome"), 1.0)
    hot = M.weather_mult(wx, "open", 75)
    assert hot[3] > 1.0
    # wind FROM 255 deg toward 75 deg (= the CF bearing): blowing straight out
    assert abs(M.wind_out(15.0, 255.0, 75) - 15.0) < 1e-9 and abs(M.wind_out(15.0, 75.0, 75) + 15.0) < 1e-9
    hr = [M.weather_mult({"temp_f": 70.0, "wind_mph": s, "wind_dir": 255.0}, "open", 75)[3] for s in range(0, 25, 3)]
    assert all(b > a for a, b in zip(hr, hr[1:]))                   # monotone in wind out
    half = M.weather_mult(wx, "retractable", 75)
    assert 1.0 < half[3] < hot[3]                                   # roof state unknown: half effect


def test_platoon_and_sb_and_bf():
    F, R = _rates()
    assert set(R.platoon) == {"same", "opp"}
    att, succ = R.sb(SY.roster("NYY")[3]["player_id"])
    assert 0 < att < 1 and 0 < succ <= 1
    assert 10 < R.sp_bf(SY.roster("NYY")[0]["player_id"]) < 35


def test_savant_priors_use_the_prior_season(tmp_path):
    (tmp_path / "savant").mkdir()
    csv = '"last_name, first_name",player_id,year,pa,est_woba\n"A, B",1,2026,600,0.400\n"C, D",2,2026,600,0.300\n'
    (tmp_path / "savant" / "expected_statistics_batter_2026.json").write_text(json.dumps({"csv": csv}))
    assert M.savant_priors(tmp_path, 2026) == {}                    # 2026 board would look ahead in 2026
    pri = M.savant_priors(tmp_path, 2027)
    assert pri[("H", 1)] > 1.0 > pri[("H", 2)]


def test_curve_zero_inflated():
    x = np.random.default_rng(1).gamma(2.0, 4.0, 5000)
    c = M.curve_from_samples(x, 0.6, 5000)
    assert abs(c["mean"] - 0.6 * x.mean()) < 0.01
    assert c["q"][0] == 0.0 and c["q"][8] == 0.0                     # u = 0.35 sits in the 40% zero mass
    assert c["q"] == sorted(c["q"])
    z = M.curve_from_samples(x, 0.0, 5000)
    assert z["proj"] == 0.0 and z["bust"] == 1.0
