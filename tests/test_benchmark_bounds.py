"""Regression: level_correction bounds saved as strings (json default=str) must not crash."""
from datetime import date

import numpy as np

from pipeline import model
from pipeline.model import Context


def _row(proj):
    return {"proj": proj, "q": list(np.linspace(proj * 0.5, proj * 1.5, len(model.distribution.U_SAMPLE))),
            "name": "Test Player", "team": "AAA"}


def test_string_bounds_from_saved_report_apply_without_error():
    ctx = Context(today=date(2026, 12, 10))
    ctx.benchmark = {"level_correction": [{"lo": "10", "hi": "20", "ratio": 1.087},
                                          {"lo": "20", "hi": "200", "ratio": 1.0}]}
    r = _row(15.0)
    model.apply_benchmark(r, ctx)
    assert r["live_correction"] == 1.087


def test_numeric_bounds_still_work_and_out_of_range_is_untouched():
    ctx = Context(today=date(2026, 12, 10))
    ctx.benchmark = {"level_correction": [{"lo": 10.0, "hi": 20.0, "ratio": 1.087}]}
    r = _row(25.0)
    model.apply_benchmark(r, ctx)
    assert "live_correction" not in r
