"""Wave 4a framework: OA-5 registry, N4 collision guard, NAS scheduling."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from pipeline import scheduler, sports
from pipeline.sports.mma import data as MD
from pipeline.sports.nas import data as ND

OVERLAY = Path(__file__).parent / "fixtures" / "sports" / "legacy_overlay_a6af804.json"


def test_oa5_registry_and_legacy_overlay():
    k = sports.get("MMA")["kinds"]["classic"]
    assert "max_per_game" not in k and k["field_pair_rate"] == 0.025 and k["field_pair_source"]
    leg = sports.load(overlay=str(OVERLAY))["sports"]["MMA"]["kinds"]["classic"]
    assert leg["max_per_game"] == 1 and leg["field_pair_rate"] == 0


def test_nas_enabled_bank_sport():
    s = sports.get("NAS")
    assert s["enabled"] and s["sim_model"] == "bank" and s["scoring"]["id"] == "nas-v1"
    assert s["scoring"]["verified"] is False and s["ownership"]["calibrated"] is False
    assert list(s["kinds"]) == ["classic"]                       # no showdown kind (never assume one)
    assert "NAS" in sports.enabled(env="")


def _hist(rows):
    return pd.DataFrame([{"date": d, "fighter_id": f, "name": n, "weight_class": wc} for d, f, n, wc in rows])


def test_n4_collision_needs_weight_class():
    idx = MD.name_index(_hist([("2025-01-01", "1", "Joe Fighter", "LW"), ("2025-02-01", "2", "Joe Fighter", "HW"),
                               ("2025-03-01", "3", "Solo Name", "FLW")]))
    assert MD.join_name(idx, "Solo Name") == "3"
    assert MD.join_name(idx, "Joe Fighter") == ""                    # 2 ids, no weight class -> low_history
    assert MD.join_name(idx, "Joe Fighter", "MW") == ""               # no match -> low_history
    assert MD.join_name(idx, "Joe Fighter", "HW") == "2"              # unique match -> joined


def test_n4_rule_for_nas_joins():
    entry = {"driver aa": [1], "driver ab": [2, 3]}
    j = ND.join_names(["Driver Aa", "Driver Ab", "Driver Zz"], entry)
    assert j == {"Driver Aa": 1}


class _Fake:
    def __init__(self, st):
        self.st = st

    def status(self, now):
        return self.st

    def opt_candidates(self, now):
        return [1]

    def opt_needed(self, dg):
        return True


def test_nas_cadence_rows():
    cfg = sports.get("NAS")
    now = datetime(2027, 2, 19, 15, tzinfo=timezone.utc)
    for state, proj in (("pre_qualifying", 60), ("grid_set", 60), ("lock_lt_3h", 10), ("lock_24_144h", 240)):
        row = scheduler.cadence_row(cfg, {"groups": 1, "cadence_state": state, "next_lock": None}, now, True)
        assert row["project"] == proj
    assert scheduler.cadence_row(cfg, {"groups": 0}, now, False)["lobby"] == 1440
    # other sports ignore the key (no cadence_state rows of theirs)
    nfl = sports.get("NFL")
    assert scheduler.cadence_row(nfl, {"groups": 1, "cadence_state": "grid_set", "next_lock": None}, now, True) == \
        scheduler.cadence_row(nfl, {"groups": 1, "next_lock": None}, now, True)


def test_nas_audit_tuesday_window():
    s = scheduler.Scheduler.__new__(scheduler.Scheduler)
    cfg = sports.get("NAS")["cadence"]["audit"]
    st = {"jobs": {"NAS:audit": {"last": "2027-02-09T15:00:00+00:00"}}}
    tue = datetime(2027, 2, 16, 15, 30, tzinfo=timezone.utc)          # Tuesday 10:30 ET
    mon = datetime(2027, 2, 15, 15, 30, tzinfo=timezone.utc)
    assert scheduler.Scheduler._audit_due(s, st, "NAS", tue, cfg)
    assert not scheduler.Scheduler._audit_due(s, st, "NAS", mon, cfg)


def test_nas_runner_registered():
    assert type(scheduler.make_runner("NAS")).__name__ == "NASRunner"
    assert json.loads(json.dumps(sports.get("NAS")["model"]))["coefs"]


def test_b8_sports_doc_never_lists_cfb_even_if_sigma_sports_names_it(tmp_path):
    """W4a-B8 (owner rule): CFB never appears on the site. A scheduler built with
    CFB in its codes (as SIGMA_SPORTS=NBA,CFB would) still leaves it out of sports.json;
    the default doc and the NBA kill switch are unchanged."""
    class Stub:
        def status(self, now):
            return {"groups": {}, "slates": 0}
    now = datetime(2026, 12, 14, 15, tzinfo=timezone.utc)
    assert sports.enabled(env="NBA,CFB") == ["NBA", "CFB"]              # the env can name it ...
    sch = scheduler.Scheduler(["NBA", "CFB", "NFL"], data_dir=tmp_path, runners={"CFB": Stub(), "NFL": Stub()}, collect=[])
    assert sch.codes == ["CFB", "NFL"]                                   # ... CFB may still run (collect / cache)
    codes = [s["code"] for s in sch.sports_doc(now)["sports"]]
    assert codes == ["NBA", "NFL"]                                       # ... but sports.json never lists it
    assert [s["code"] for s in scheduler.Scheduler(["NBA"], data_dir=tmp_path, runners={}, collect=[])
            .sports_doc(now)["sports"]] == ["NBA"]                       # kill switch: NBA only
    assert "CFB" in scheduler.SITE_HIDDEN


# ── Critic C3: the superseding MMA pair vectors (conformance_w4.json) ────────
def _mma_lineup(v, sp):
    from pipeline.sports import slots
    n = len(v["salaries"])
    ids = v.get("ids") or list(range(1, n + 1))
    bouts = v.get("bouts") or [f"b{i}" for i in range(n)]
    pos = v.get("slots") or ["F"] * n
    return [{"id": ids[i], "code": slots.pos_code(pos[i], sp), "salary": v["salaries"][i], "team": f"F{ids[i]}",
             "opp": "", "game": bouts[i]} for i in range(n)]


def test_c3_mma_pair_vectors_under_production_spec():
    import dataclasses
    from pipeline.sports import slots
    fix = json.loads((Path(__file__).parent / "fixtures" / "sports" / "conformance_w4.json").read_text())
    vecs = fix["mma_pairs"]
    assert len(vecs) == 4
    sp = slots.spec("MMA", "classic")
    assert not sp.max_per_game                                    # OA-5: no opponent rule in production
    for v in vecs:
        lu = _mma_lineup(v, sp)
        assert slots.lineup_legal(lu, sp) is v["legal"], v["name"]
        assert slots.lineup_legal(lu, sp, stack=False) is v["legal"], v["name"]
    # the legacy overlay (max_per_game 1) still rejects pairs as a build preference, never as a DK rule
    leg = dataclasses.replace(sp, max_per_game=1)
    for v in vecs:
        lu = _mma_lineup(v, leg)
        paired = len(set(x["game"] for x in lu)) < len(lu)
        assert slots.lineup_legal(lu, leg, stack=False) is v["legal"], v["name"]
        assert slots.lineup_legal(lu, leg) is (v["legal"] and not paired), v["name"]
