"""GOLF skill model (W3.14 AC31): skills recover the true ordering, thin golfers
get the salary-rank prior (low_history), the trailing baseline, the course level."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.sports.golf import model as M

FIX = Path(__file__).parent / "fixtures" / "golf"
sys.path.insert(0, str(FIX))
import synthetic_golf as H  # noqa: E402


@pytest.fixture(scope="module")
def hist():
    return pd.DataFrame(H.history_rows())


def test_skills_recover_ordering(hist):
    sk = M.fit(hist)
    ids = [H.gid(i) for i in range(H.N) if H.gid(i) in sk]
    est = np.array([sk[g]["skill"] for g in ids])
    true = np.array([H.skill(int(g) - 9_100_000) for g in ids])
    assert np.corrcoef(est, true)[0, 1] > 0.9
    assert all(1.0 < sk[g]["sigma"] < 5.0 for g in ids)


def test_before_date_only(hist):
    early = M.fit(hist, before="2025-03-01")
    full = M.fit(hist)
    assert sum(v["n"] for v in early.values()) < sum(v["n"] for v in full.values())


def test_thin_golfers_get_salary_prior(hist):
    sk = M.fit(hist)
    field = [{"golfer_id": H.gid(i), "salary": H.salary(i)} for i in range(40)]
    field += [{"golfer_id": "new1", "salary": 11000}, {"golfer_id": "new2", "salary": 6000}]
    out = {f["golfer_id"]: f for f in M.field_skills(field, sk)}
    assert out["new1"]["low_history"] and out["new2"]["low_history"]
    assert out["new1"]["skill"] > out["new2"]["skill"]
    assert not out[H.gid(0)]["low_history"]


def test_trailing_baseline_and_course_level(hist):
    base = M.trailing_baseline(hist, "2026-12-31")
    assert base[H.gid(0)] > base[H.gid(100)]
    lvl, src = M.course_level(hist, "Synthetic CC", None, M.fit(hist))
    assert src == "course history" and -1.0 < lvl < 3.0
    lvl2, src2 = M.course_level(hist, "Elsewhere GC", None, {})
    assert src2 == "tour average"
