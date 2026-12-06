"""NHL line / power-play inference (W2.12 AC26): shift charts reproduce the
fixture's true units for >= 90% of players; the TOI fallback is used and labelled
when shift charts are missing; the real-format shift sample parses."""
import json
import sys
from pathlib import Path

from pipeline.sports.nhl import data as D
from pipeline.sports.nhl import lines as LN

FIX = Path(__file__).parent / "fixtures" / "nhl"
sys.path.insert(0, str(FIX))
import synthetic_nhl as H  # noqa: E402


def _positions():
    return {H.pid(t, s[0]): s[1] for t in H.TEAMS for s in H.SKATERS}


def _games(n=3):
    return [{"shifts": D.shifts_by_player(H.shift_chart(seed=k)), "pp": D.pp_windows(H.pbp_stub())} for k in range(n)]


def test_shift_chart_inference_matches_true_units():
    found = LN.infer_from_shifts(_games(), _positions())
    truth = {k: v for k, v in H.true_units().items() if k in found and found[k]}
    bos = {H.pid("BOS", s[0]) for s in H.SKATERS}
    # line labels are a partition: compare as sets of linemates rather than F1..F4 names
    def groups(m, key):
        out = {}
        for pid, v in m.items():
            if pid in bos and v.get(key):
                out.setdefault(v[key], set()).add(pid)
        return {frozenset(g) for g in out.values()}
    true_lines = groups(H.true_units(), "line")
    got_lines = groups(found, "line")
    ok = sum(len(g) for g in got_lines if g in true_lines)
    assert ok / len(bos) >= 0.90
    # PP1 = the fixture's PP1 for BOS (the team with power-play windows)
    pp1_true = {pid for pid in bos if H.true_units()[pid]["pp_unit"] == "1"}
    pp1_got = {pid for pid in bos if found.get(pid, {}).get("pp_unit") == "1"}
    assert len(pp1_true & pp1_got) / len(pp1_true) >= 0.8
    assert truth


def test_line_labels_are_well_formed():
    found = LN.infer_from_shifts(_games(), _positions())
    for pid, v in found.items():
        assert v["line"] in {"", "F1", "F2", "F3", "F4", "D1", "D2", "D3"}
        assert v["pp_unit"] in {"", "1", "2"}
        assert 0.0 <= float(v.get("confidence", 0)) <= 1.0
        if _positions()[pid] == "D":
            assert v["line"] in {"", "D1", "D2", "D3"}


def test_toi_fallback():
    players = [{"player_id": H.pid("BOS", s[0]), "team": "BOS", "position": s[1], "toi_s": s[4] * 60,
                "pp_g": 3 if s[3] == "1" else 0} for s in H.SKATERS]
    out = LN.infer_from_toi(players)
    assert out[H.pid("BOS", "C A")]["line"] == "F1"
    assert out[H.pid("BOS", "D A")]["line"] == "D1"
    assert sum(1 for v in out.values() if v["pp_unit"] == "1") == 5
    assert all(v["confidence"] == 0.0 for v in out.values())


def test_real_format_shift_sample_parses():
    doc = json.loads((FIX / "nhl_shifts_sample.json").read_text())
    sh = D.shifts_by_player(doc)
    assert sh
    for rec in sh.values():
        assert rec["team"] and all(b > a for a, b in rec["shifts"])


def test_pp_windows_from_penalties():
    w = D.pp_windows(H.pbp_stub())
    assert set(w) == {"BOS"}
    assert len(w["BOS"]) == len(H.PP_WINDOWS)
    for (per, a, b), (x, y) in zip(H.PP_WINDOWS, w["BOS"]):
        assert x == (per - 1) * 1200 + a and y - x == 120
