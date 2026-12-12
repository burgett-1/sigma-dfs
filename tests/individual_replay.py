"""Golden replay for the individual sports (MMA, GOLF), plus an allowlist-aware
diff usable for every sport's replay output (W3.14 A2).

    python -B -I tests/individual_replay.py run --sport MMA --code-root <root> --out <dir>
    python -B -I tests/individual_replay.py run --sport GOLF --code-root <root> --out <dir>
    python -B -I tests/individual_replay.py run --sport MMA --code-root <root> --out <dir> --real-dk <csv>
    python tests/individual_replay.py diff A B [--self A2] [--allow-new PATTERN ...]

Synthetic mode drives the sport's runner on its fixture league (fake lobby, fake DK
salary file, ESPN-shaped fixtures, fixed clock): lobby, salaries, context, project,
opt, then a fast and an exact owner sim. Real-slate mode (MMA) uses a public DK
salary file (e.g. data/.devcache/dk/mma/sal_168_157887_prelock.csv) with the
synthetic history; it exercises bout pairing on DK's real `Game Info`.

Diff rules are tests/nba_replay.py's (JSON canonicalised with the timestamp keys
ignored, CSV / other bytes exact, main-vs-main noise excluded, generate_seconds
always excluded). `--allow-new` names fnmatch patterns of paths that may exist only
in B (the W3 allowlist: `*/state/salaries_prelock/*.csv`, `*/reconcile.json`,
`*/banks/*.json`); every file present in A must still be identical.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
W3_ALLOW = ["*/state/salaries_prelock/*.csv", "*/reconcile.json", "*/banks/*.json"]


def _prepare(code_root: Path, out: Path, overlay: str | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k, sub in (("SIGMA_DATA_DIR", "data"), ("SIGMA_PRIVATE_DIR", "_private"),
                   ("SIGMA_CONTEST_IMPORT", "_import"), ("SIGMA_CACHE_DIR", "_cache")):
        (out / sub).mkdir(parents=True, exist_ok=True)
        os.environ[k] = str(out / sub)
    for k in ("CONTROL_TOPIC", "NTFY_TOPIC", "NTFY_TOKEN", "NTFY_SERVER", "X_BEARER_TOKEN", "ODDS_API_KEY",
              "SIGMA_DK_USERNAME", "SITE_URL", "SIGMA_ODDS_KEY_INDIVIDUAL"):
        os.environ.pop(k, None)
    if overlay:
        os.environ["SIGMA_REGISTRY_OVERLAY"] = str(Path(overlay).resolve())
    else:
        os.environ.pop("SIGMA_REGISTRY_OVERLAY", None)
    sys.path.insert(0, str(code_root.resolve()))


def _sizes():
    from pipeline.config import SIM
    SIM.update({"lineups": 150, "sims": 10000, "field_lineups": 300, "portfolio_sims": 3000})


def _drive(r, now, dgs) -> None:
    for job in ("lobby", "salaries", "context"):
        getattr(r, job)(now)
    r.project(now)
    for dg in dgs:
        if dg in r.rows:
            r.opt(now, dg)
    r.project(now)
    for dg in dgs:
        for phase in ("fast", "exact"):
            r.sim(now, {"slate_id": dg, "phase": phase, "req": f"r{dg}{phase}"})


def run_mma(code_root: Path, out: Path, overlay: str | None, real_csv: Path | None = None) -> None:
    _prepare(code_root, out, overlay)
    sys.path.insert(0, str(code_root.resolve() / "tests" / "fixtures" / "mma"))
    import synthetic_mma as H
    from pipeline.sports.mma import runner as R
    _sizes()
    H.seed_history()
    text = real_csv.read_text(encoding="utf-8-sig") if real_csv else None
    r = R.MMARunner(get_json=H.fake_get_json, get_text=(lambda u: text) if text else H.fake_dk_text)
    _drive(r, H.NOW, [H.CARD_DG])


def run_golf(code_root: Path, out: Path, overlay: str | None) -> None:
    _prepare(code_root, out, overlay)
    sys.path.insert(0, str(code_root.resolve() / "tests" / "fixtures" / "golf"))
    import synthetic_golf as H
    from pipeline.sports.golf import runner as R
    _sizes()
    from pipeline.sports import get
    get("GOLF")["projection"]["S"] = 2000            # replay size (registry default 5000)
    H.seed_history()
    r = R.GolfRunner(get_json=H.fake_get_json, get_text=H.fake_dk_text)
    _drive(r, H.NOW, [H.CLASSIC_DG])


def compare_allow(a: Path, b: Path, noise: set, allow: list[str]) -> list[str]:
    sys.path.insert(0, str(HERE))
    import nba_replay as NR
    probs = NR.compare(a, b, noise)
    keep = []
    for p in probs:
        if p.startswith("new in B (not allowed): "):
            rel = p.split(": ", 1)[1]
            if any(fnmatch.fnmatch(rel, pat) for pat in allow):
                continue
        keep.append(p)
    return keep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--sport", required=True, choices=["MMA", "GOLF"])
    r.add_argument("--code-root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--registry-overlay")
    r.add_argument("--real-dk", help="a public DK MMA salary CSV (real-slate mode)")
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--self", dest="a2")
    d.add_argument("--allow-new", nargs="*", default=None,
                   help="fnmatch patterns allowed only in B (default: the W3 allowlist)")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        out = Path(a.out)
        if out.exists():
            shutil.rmtree(out)
        if a.sport == "MMA":
            run_mma(Path(a.code_root), out, a.registry_overlay, Path(a.real_dk) if a.real_dk else None)
        else:
            run_golf(Path(a.code_root), out, a.registry_overlay)
        print(f"replay written to {out}")
        return 0
    sys.path.insert(0, str(HERE))
    import nba_replay as NR
    noise = (NR.self_noise(Path(a.a), Path(a.a2)) if a.a2 else set()) | {"key:generate_seconds"}
    for n in sorted(noise):
        print("  ~", n)
    allow = W3_ALLOW if a.allow_new is None else a.allow_new
    probs = compare_allow(Path(a.a), Path(a.b), noise, allow)
    for p in probs:
        print("  DIFF", p)
    print("PASS: zero diffs" if not probs else f"FAIL: {len(probs)} diffs")
    return 0 if not probs else 1


if __name__ == "__main__":
    raise SystemExit(main())
