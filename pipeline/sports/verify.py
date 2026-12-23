"""W4.5 one-step owner verification of a sport's DK rules.

    python -m pipeline.sports.verify <SPORT> --hash <h> [--corrections corrections.json]
    python -m pipeline.sports.verify --status

With a matching hash (and no corrections) it writes `scoring.verified: true`,
`verified_at` and `verified_hash` for that sport into web/src/sports/registry.json,
editing only those three keys in place (the file's own layout is kept). With
corrections ({registry path: DK value}, e.g. from the in-app panel's export) it applies
them, prints the new hash and exits without flipping: the owner then re-runs the
command with the new hash. A correction whose value is null is "still open" (the
owner marked the row wrong but did not say what DK says) and refuses the run.
A correction may only name a checklist row's registry path (or a path under one),
never a verification or provenance key (verified, verified_at, verified_hash,
source, as_of); anything else is refused with `REFUSED:` and exit 1, and the
registry is left byte-for-byte unchanged.
It never touches the network or git; the owner commits the change."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from . import REGISTRY_PATH, rulecheck, validate


# ── a JSON parser that records where every value sits in the text ──────────
class _Spans:
    def __init__(self, text: str):
        self.t, self.i = text, 0
        self.spans: dict[tuple, tuple[int, int]] = {}
        self.obj_end: dict[tuple, int] = {}

    def ws(self):
        while self.i < len(self.t) and self.t[self.i] in " \t\r\n":
            self.i += 1

    def value(self, path: tuple):
        self.ws()
        start, c = self.i, self.t[self.i]
        if c == "{":
            self.i += 1
            self.ws()
            if self.t[self.i] == "}":
                self.i += 1
            else:
                while True:
                    self.ws()
                    k = self.string()
                    self.ws()
                    assert self.t[self.i] == ":"
                    self.i += 1
                    self.value(path + (k,))
                    self.ws()
                    if self.t[self.i] == ",":
                        self.i += 1
                        continue
                    assert self.t[self.i] == "}"
                    self.obj_end[path] = self.i
                    self.i += 1
                    break
        elif c == "[":
            self.i += 1
            self.ws()
            if self.t[self.i] == "]":
                self.i += 1
            else:
                n = 0
                while True:
                    self.value(path + (n,))
                    n += 1
                    self.ws()
                    if self.t[self.i] == ",":
                        self.i += 1
                        continue
                    assert self.t[self.i] == "]"
                    self.i += 1
                    break
        elif c == '"':
            self.string()
        else:
            j = self.i
            while j < len(self.t) and self.t[j] not in ",]} \t\r\n":
                j += 1
            self.i = j
        self.spans[path] = (start, self.i)

    def string(self) -> str:
        assert self.t[self.i] == '"'
        j = self.i + 1
        while self.t[j] != '"':
            j += 2 if self.t[j] == "\\" else 1
        s = json.loads(self.t[self.i:j + 1])
        self.i = j + 1
        return s


def _spans(text: str) -> _Spans:
    p = _Spans(text)
    p.value(())
    return p


def _dump(v) -> str:
    return json.dumps(v, ensure_ascii=False)


def set_in_text(text: str, path: tuple, value) -> str:
    """Set `path` to `value` in the JSON text, changing only that value's span (or
    appending the key to its parent object when it is new)."""
    sp = _spans(text)
    if path in sp.spans:
        a, b = sp.spans[path]
        return text[:a] + _dump(value) + text[b:]
    parent = path[:-1]
    if parent not in sp.obj_end or not isinstance(path[-1], str):
        raise KeyError("/".join(map(str, path)))
    end = sp.obj_end[parent]
    j = end - 1
    while text[j] in " \t\r\n":
        j -= 1
    sep = "" if text[j] == "{" else ","
    pair = f"{_dump(path[-1])}: {_dump(value)}"
    if "\n" in text[sp.spans[parent][0]:end]:          # a multi-line object: a new line at the members' indent
        last = max((k for k in sp.spans if k[:-1] == parent and len(k) == len(path)), key=lambda k: sp.spans[k][0])
        ls = text.rfind("\n", 0, sp.spans[last][0]) + 1
        indent = text[ls:ls + len(text[ls:]) - len(text[ls:].lstrip(" \t"))]
        return text[:j + 1] + sep + "\n" + indent + pair + text[j + 1:]
    return text[:j + 1] + f"{sep} {pair}" + text[j + 1:]


def _full(sport: str, path: str) -> tuple:
    return ("sports", sport, *rulecheck.split_path(path))


# Keys a correction may never write (AC18: only the hash command flips a sport,
# and provenance is not a rule): checked on the last path segment.
PROTECTED = ("verified", "verified_at", "verified_hash", "source", "as_of")


def _no_constant(name: str):
    """json parse_constant hook: NaN / Infinity / -Infinity are not JSON values (the
    site's registry must stay valid JSON), so a correction carrying one is refused."""
    raise ValueError(f"{name} is not a valid value")


def path_problem(path, allowed: list[tuple]) -> str | None:
    """Why a correction path is refused, or None. A path must be a checklist row's
    registry path (rulecheck.rows) or lie under one, and must not end in a
    verification or provenance key (Critic C2)."""
    if not isinstance(path, str):
        return f"{path!r} is not a registry path"
    try:
        toks = tuple(rulecheck.split_path(path))
    except ValueError:
        return f"{path!r} is not a registry path"
    if str(toks[-1]) in PROTECTED:
        return f"{path!r} is a verification/provenance key (only `verify --hash` writes it)"
    if not any(toks[:len(a)] == a for a in allowed):
        return f"{path!r} is not a rules-check row"
    return None


def apply_corrections(text: str, sport: str, corr: dict) -> str:
    """Apply {row path: DK value}. Raises ValueError (nothing written) for a path
    outside the checklist rows, a protected key, or a path that is not in the file."""
    reg = json.loads(text)
    allowed = [tuple(rulecheck.split_path(r["path"])) for r in rulecheck.rows(sport, reg)]
    bad = [m for p in corr if (m := path_problem(p, allowed))]
    if bad:
        raise ValueError("; ".join(bad))
    for path, v in corr.items():
        try:
            text = set_in_text(text, _full(sport, path), v)
        except (KeyError, IndexError, AssertionError) as e:
            raise ValueError(f"{path!r} does not exist in {sport}'s registry entry") from e
    return text


def flip(text: str, sport: str, h: str, when: str | None = None) -> str:
    when = when or date.today().isoformat()
    text = set_in_text(text, _full(sport, "scoring.verified"), True)
    text = set_in_text(text, _full(sport, "scoring.verified_at"), when)
    return set_in_text(text, _full(sport, "scoring.verified_hash"), h)


def status_rows(reg: dict) -> list[tuple]:
    return [(c, rulecheck.status(s), rulecheck.hash_of(s), (s.get("scoring") or {}).get("verified_at") or "")
            for c, s in reg["sports"].items()]


def main(argv=None, path: Path | None = None, out=sys.stdout) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.sports.verify")
    ap.add_argument("sport", nargs="?")
    ap.add_argument("--hash")
    ap.add_argument("--corrections")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--registry", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    path = Path(a.registry or path or REGISTRY_PATH)
    text = path.read_text(encoding="utf-8")
    reg = json.loads(text)
    if a.status:
        print(f"{'sport':6} {'status':10} {'verified_at':11} rules hash", file=out)
        for c, st, h, at in status_rows(reg):
            print(f"{c:6} {st:10} {at:11} {h}", file=out)
        return 0
    sport = (a.sport or "").upper()
    if sport not in reg["sports"]:
        print(f"unknown sport {a.sport!r}; one of {', '.join(reg['sports'])}", file=out)
        return 2
    cur = rulecheck.hash_of(reg["sports"][sport])
    if not a.hash or a.hash != cur:
        print(f"REFUSED: the hash does not match {sport}'s current rules ({cur}). Re-run the checklist.", file=out)
        return 1
    if a.corrections:
        try:
            corr = json.loads(Path(a.corrections).read_text(encoding="utf-8"), parse_constant=_no_constant)
        except (OSError, ValueError) as e:
            print(f"REFUSED: cannot read the corrections file: {e}", file=out)
            return 1
        corr = corr.get("corrections", corr) if isinstance(corr, dict) else corr
        if not isinstance(corr, dict):
            print("REFUSED: corrections must be a JSON object {registry path: DK value}", file=out)
            return 1
        open_rows = [p for p, v in corr.items() if v is None]
        if open_rows:
            print(f"REFUSED: {len(open_rows)} correction(s) still open (no DK value): {', '.join(open_rows)}", file=out)
            return 1
        if corr:
            try:
                new = apply_corrections(text, sport, corr)
            except ValueError as e:
                print(f"REFUSED: {e}. Nothing was written.", file=out)
                return 1
            try:                                     # retest-2 N2: everything is checked before a byte is written
                reg2 = json.loads(new, parse_constant=_no_constant)
                errs = validate(reg2)
                h2 = None if errs else rulecheck.hash_of(reg2["sports"][sport])
            except (ValueError, TypeError) as e:
                print(f"REFUSED: the corrected registry is invalid: {e}. Nothing was written.", file=out)
                return 1
            if errs:
                print("REFUSED: the corrected registry is invalid: " + "; ".join(errs), file=out)
                return 1
            path.write_text(new, encoding="utf-8")
            print(f"Applied {len(corr)} correction(s) to {sport}. Not verified yet: re-check, then run\n"
                  f"  python -m pipeline.sports.verify {sport} --hash {h2}", file=out)
            return 3
    path.write_text(flip(text, sport, cur), encoding="utf-8")
    print(f"{sport} verified (rules hash {cur}). Commit web/src/sports/registry.json.", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
