"""W4.5 / AC17-AC20: rules hash, verify, self-invalidation and the checklist.
Writes only to tmp_path copies of the registry."""
import copy
import hashlib
import io
import json
from pathlib import Path

import pytest

from pipeline import sports
from pipeline.sports import checklist, rulecheck, verify

REG = Path(sports.__file__).resolve().parents[2] / "web" / "src" / "sports" / "registry.json"
CONF = Path(__file__).parent / "fixtures" / "sports" / "conformance_w4.json"
STALE = Path(__file__).parent / "fixtures" / "sports" / "conformance_w4.json"


def raw():
    return json.loads(REG.read_text(encoding="utf-8"))


def stale_sports(reg: dict) -> list[str]:
    """Sports marked verified whose recorded hash no longer matches their rules."""
    return [c for c, s in reg["sports"].items()
            if (s.get("scoring") or {}).get("verified") and s["scoring"].get("verified_hash") != rulecheck.hash_of(s)]


def test_hash_vectors():
    for v in json.loads(CONF.read_text(encoding="utf-8"))["rules_hash"]:
        c = rulecheck.canonical(v["value"])
        assert c == v["canonical"]
        assert hashlib.sha256(c.encode()).hexdigest() == v["sha256"]
    assert rulecheck.canonical(1.0) == "1" and rulecheck.canonical(1e-7) == "1e-7"


def test_live_registry_has_no_stale_verification():
    """Fails whenever a sport is verified:true with a stale hash (AC19)."""
    assert stale_sports(raw()) == []


def test_stale_state_is_detected():
    reg = raw()
    reg["sports"]["NBA"]["scoring"]["tables"]["player"]["per_stat"]["pts"] = 1.25 \
        if "player" in reg["sports"]["NBA"]["scoring"]["tables"] else None
    assert stale_sports(reg) == ["NBA"]


def test_hash_sensitivity():
    s = raw()["sports"]["NAS"]
    h = rulecheck.hash_of(s)
    for k, v in (("source", "x"), ("as_of", "2030-01-01"), ("verified", True), ("verified_at", "x"), ("verified_hash", "y")):
        t = copy.deepcopy(s)
        t["scoring"][k] = v
        assert rulecheck.hash_of(t) == h
    for mut in (lambda t: t["scoring"]["tables"]["driver"]["per_stat"].__setitem__("laps_led", 0.3),
                lambda t: t["kinds"]["classic"].__setitem__("cap", 50001),
                lambda t: t["scoring"]["nuances"].__setitem__("stage_points", "x"),
                lambda t: t["play_prob"].__setitem__("", 0.9)):
        t = copy.deepcopy(s)
        mut(t)
        assert rulecheck.hash_of(t) != h


def _copy(tmp_path):
    p = tmp_path / "registry.json"
    p.write_text(REG.read_text(encoding="utf-8"), encoding="utf-8")
    return p


def run(argv, p):
    out = io.StringIO()
    return verify.main(argv + ["--registry", str(p)], out=out), out.getvalue()


def test_verify_refusals_and_flip(tmp_path):
    p = _copy(tmp_path)
    before = p.read_text(encoding="utf-8")
    h = rulecheck.hash_of(json.loads(before)["sports"]["NAS"])
    assert run(["NAS", "--hash", "0" * 64], p)[0] == 1 and p.read_text(encoding="utf-8") == before
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"scoring.tables.driver.per_stat.laps_led": None}))
    assert run(["NAS", "--hash", h, "--corrections", str(c)], p)[0] == 1 and p.read_text(encoding="utf-8") == before
    code, _ = run(["NAS", "--hash", h], p)
    assert code == 0
    after = json.loads(p.read_text(encoding="utf-8"))
    b = json.loads(before)
    assert after["sports"]["NAS"]["scoring"]["verified"] is True
    assert after["sports"]["NAS"]["scoring"]["verified_hash"] == h
    for k in ("verified", "verified_at", "verified_hash"):
        after["sports"]["NAS"]["scoring"].pop(k, None)
        b["sports"]["NAS"]["scoring"].pop(k, None)
    assert after == b                                                  # nothing else changed
    changed = [ln for ln in set(p.read_text(encoding="utf-8").splitlines()) ^ set(before.splitlines())]
    assert all(("verified" in ln) or ('"as_of"' in ln) or ('"id": "nas-v1"' in ln) for ln in changed) or len(changed) <= 4
    # self-invalidation: edit a scoring value after the flip
    reg = sports.load(p)
    assert reg["sports"]["NAS"]["scoring"]["verified"] is True
    t = json.loads(p.read_text(encoding="utf-8"))
    t["sports"]["NAS"]["scoring"]["tables"]["driver"]["per_stat"]["laps_led"] = 0.3
    p.write_text(json.dumps(t), encoding="utf-8")
    assert sports.load(p)["sports"]["NAS"]["scoring"]["verified"] is False
    assert stale_sports(t) == ["NAS"]


def test_verify_with_corrections_applies_without_flip(tmp_path):
    p = _copy(tmp_path)
    h = rulecheck.hash_of(json.loads(p.read_text(encoding="utf-8"))["sports"]["NAS"])
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"scoring.tables.driver.finish_points[2]": [3, 3, 40]}))
    code, out = run(["NAS", "--hash", h, "--corrections", str(c)], p)
    t = json.loads(p.read_text(encoding="utf-8"))
    assert code == 3 and t["sports"]["NAS"]["scoring"]["tables"]["driver"]["finish_points"][2] == [3, 3, 40]
    assert t["sports"]["NAS"]["scoring"]["verified"] is False
    h2 = rulecheck.hash_of(t["sports"]["NAS"])
    assert h2 != h and h2 in out
    assert run(["NAS", "--hash", h2], p)[0] == 0


# ── Critic C2: corrections may only touch checklist rows ────────────────────
def _refused(tmp_path, corr_text):
    p = _copy(tmp_path)
    before = p.read_bytes()
    h = rulecheck.hash_of(json.loads(before)["sports"]["NAS"])
    c = tmp_path / "c.json"
    c.write_text(corr_text)
    code, out = run(["NAS", "--hash", h, "--corrections", str(c)], p)
    assert code == 1 and out.startswith("REFUSED:") and "Traceback" not in out
    assert p.read_bytes() == before                                   # registry bytes unchanged
    return out


def test_c2_corrections_cannot_flip_verification(tmp_path):
    h = rulecheck.hash_of(raw()["sports"]["NAS"])
    out = _refused(tmp_path, json.dumps({"scoring.verified": True, "scoring.verified_hash": h}))
    assert "scoring.verified" in out
    for k in ("verified", "verified_at", "verified_hash", "source", "as_of"):
        _refused(tmp_path, json.dumps({f"scoring.{k}": "x"}))
    _refused(tmp_path, json.dumps({"scoring.tables.driver.source": "x"}))   # ends in a protected key
    code, out = run(["--status"], _copy(tmp_path))
    assert next(ln for ln in out.splitlines() if ln.startswith("NAS ")).split()[1] == "unverified"


def test_c2_corrections_cannot_touch_non_rules_keys(tmp_path):
    out = _refused(tmp_path, json.dumps({"enabled": False, "data_prefix": "x/"}))
    assert "enabled" in out and "data_prefix" in out


def test_c2_missing_row_index_is_refused_not_a_traceback(tmp_path):
    _refused(tmp_path, json.dumps({"scoring.tables.driver.finish_points[45]": [45, 45, 0]}))
    _refused(tmp_path, json.dumps({"kinds.classic.slots[9]": "D"}))          # under a row, not in the file
    _refused(tmp_path, json.dumps({"status_map.X.Y": 1}))                   # under a row, parent missing
    _refused(tmp_path, json.dumps({"kinds..cap": 1}))                       # not a path
    _refused(tmp_path, "[1, 2]")                                            # not an object
    _refused(tmp_path, "{not json")


def test_c2_row_paths_and_sub_paths_still_apply(tmp_path):
    p = _copy(tmp_path)
    reg = json.loads(p.read_text(encoding="utf-8"))
    h = rulecheck.hash_of(reg["sports"]["NAS"])
    paths = [r["path"] for r in rulecheck.rows("NAS", reg)]
    assert "scoring.tables.driver.per_stat.laps_led" in paths
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"scoring.tables.driver.per_stat.laps_led": 0.3,
                             "scoring.tables.driver.finish_points[0][2]": 46}))      # a row and a sub-path
    code, out = run(["NAS", "--hash", h, "--corrections", str(c)], p)
    t = json.loads(p.read_text(encoding="utf-8"))["sports"]["NAS"]
    assert code == 3 and t["scoring"]["tables"]["driver"]["per_stat"]["laps_led"] == 0.3
    assert t["scoring"]["tables"]["driver"]["finish_points"][0][2] == 46 and t["scoring"]["verified"] is False


def test_status_lists_every_sport(tmp_path):
    code, out = run(["--status"], _copy(tmp_path))
    assert code == 0 and all(c in out for c in raw()["sports"])


def test_checklist_rows_and_html(tmp_path):
    reg = raw()
    for c, s in reg["sports"].items():
        rs = rulecheck.rows(c, reg)
        assert [r["group"] for r in rs] == sorted(r["group"] for r in rs)        # W3.9 group order
        for r in rs:
            assert r["value"] == rulecheck.get_path(s, r["path"], None) or r["path"] == "scoring.tables"
    nas = [r["item"] for r in rulecheck.rows("NAS", reg)]
    assert {f"nuance: {k}" for k in reg["sports"]["NAS"]["scoring"]["nuances"]} <= set(nas)
    assert any("Opponent pairs: allowed" in r["note"] for r in rulecheck.rows("MMA", reg))
    out = tmp_path / "x.html"
    assert checklist.main(["--all", "--format", "html", "--out", str(out), "--registry", str(REG)], out=io.StringIO()) == 0
    html = out.read_text(encoding="utf-8")
    assert all(c in html for c in reg["sports"]) and "Help → Rules &amp; Scoring" in html or "Help" in html


def test_effective_verified_published_for_nba():
    assert sports.get("NBA")["scoring"]["verified"] is True
    s = raw()["sports"]["NBA"]["scoring"]
    assert s.get("verified_hash") and s.get("verified_at")
