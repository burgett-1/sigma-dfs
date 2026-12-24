"""W4.5 owner rules checklist, rendered from the registry.

    python -m pipeline.sports.checklist --all --format html --out ~/Desktop/sigma_rules_check.html
    python -m pipeline.sports.checklist --sport NAS --format md

Per sport: the status (verified, unverified or stale), the rules hash, where to find
DK's rules in the DK client, and the side-by-side table
(Item | Our value | DK rules section | DK says | match). Rows follow DK's rules page
(W3.9 groups 1-6). Read-only: no network, no writes except --out."""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

from . import REGISTRY_PATH, rulecheck

STATUS_TEXT = {"verified": "VERIFIED", "unverified": "UNVERIFIED", "stale": "STALE (rules changed since verification)"}


def _raw_registry(path=None) -> dict:
    import json
    return json.loads(Path(path or REGISTRY_PATH).read_text(encoding="utf-8"))


def sport_block(code: str, s: dict) -> dict:
    return {"code": code, "label": s.get("label", code), "status": rulecheck.status(s), "hash": rulecheck.hash_of(s),
            "enabled": bool(s.get("enabled")), "collect_only": bool(s.get("collect_only")),
            "nav": rulecheck.NAV.format(label=s.get("label", code)), "rows": rulecheck.rows(s)}


def blocks(reg: dict, codes: list[str]) -> list[dict]:
    return [sport_block(c, reg["sports"][c]) for c in codes]


def _note(b: dict) -> str:
    if b["code"] == "CFB":
        return "Disabled (collect-only); checking it is optional."
    if not b["enabled"]:
        return "Not live yet; rows show the current draft."
    return ""


def render_md(bs: list[dict]) -> str:
    out = ["# SigmaDFS: DraftKings rules check", ""]
    for b in bs:
        out += [f"## {b['label']} ({b['code']}): {STATUS_TEXT[b['status']]}", "",
                f"- Rules hash: `{b['hash']}`", f"- Where: {b['nav']}"]
        if _note(b):
            out.append(f"- {_note(b)}")
        out += ["", "| Group | Item | Our value | DK rules section | DK says | ✓/✗ |", "|---|---|---|---|---|---|"]
        for r in b["rows"]:
            val = r["display"].replace("|", "\\|") + (f" ({r['note']})" if r["note"] else "")
            out.append(f"| {r['group']}. {r['group_name']} | {r['item']} | {val} | {r['dk_section']} |  |  |")
        out += ["", f"Verify: `python -m pipeline.sports.verify {b['code']} --hash {b['hash']}`", ""]
    return "\n".join(out)


CSS = """body{font:13px/1.4 -apple-system,Segoe UI,sans-serif;margin:24px;color:#111}
table{border-collapse:collapse;width:100%;margin:8px 0 24px}th,td{border:1px solid #bbb;padding:3px 6px;vertical-align:top}
th{background:#eee;text-align:left}td.v{font-family:ui-monospace,Menlo,monospace;word-break:break-all}
td.blank{width:14%}td.m{width:3em}.st{font-weight:600}.verified{color:#067d17}.unverified{color:#a15c00}.stale{color:#b00020}
h2{page-break-before:always}h2:first-of-type{page-break-before:avoid}@media print{a{color:#111}}"""


def render_html(bs: list[dict]) -> str:
    e = html.escape
    toc = "".join(f'<li><a href="#{e(b["code"])}">{e(b["label"])}</a>: '
                  f'<span class="st {b["status"]}">{e(STATUS_TEXT[b["status"]])}</span></li>' for b in bs)
    body = []
    for b in bs:
        body.append(f'<h2 id="{e(b["code"])}">{e(b["label"])} ({e(b["code"])}): '
                    f'<span class="st {b["status"]}">{e(STATUS_TEXT[b["status"]])}</span></h2>')
        body.append(f'<p>Rules hash: <code>{e(b["hash"])}</code><br>Where: {e(b["nav"])}'
                    + (f"<br>{e(_note(b))}" if _note(b) else "") + "</p>")
        body.append("<table><tr><th>Group</th><th>Item</th><th>Our value</th><th>DK rules section</th>"
                    "<th>DK says</th><th>✓/✗</th></tr>")
        for r in b["rows"]:
            note = f'<br><i>{e(r["note"])}</i>' if r["note"] else ""
            body.append(f'<tr><td>{r["group"]}. {e(r["group_name"])}</td><td>{e(r["item"])}</td>'
                        f'<td class="v">{e(r["display"])}{note}</td><td>{e(r["dk_section"])}</td>'
                        f'<td class="blank"></td><td class="m"></td></tr>')
        body.append(f'</table><p>Verify: <code>python -m pipeline.sports.verify {e(b["code"])} --hash {e(b["hash"])}</code></p>')
    return (f"<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>SigmaDFS rules check</title>"
            f"<style>{CSS}</style></head><body><h1>SigmaDFS: DraftKings rules check</h1>"
            f"<p>Compare each table with DraftKings' own rules page. Mark ✗ and write what DK says where they differ; "
            f"then send corrections, or run the verify command when everything matches.</p><ol>{toc}</ol>"
            + "".join(body) + "</body></html>")


def main(argv=None, out=sys.stdout) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.sports.checklist")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sport")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--format", choices=("md", "html"), default="md")
    ap.add_argument("--out")
    ap.add_argument("--registry", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    reg = _raw_registry(a.registry)
    codes = list(reg["sports"]) if a.all else [a.sport.upper()]
    if any(c not in reg["sports"] for c in codes):
        print(f"unknown sport {a.sport!r}", file=sys.stderr)
        return 2
    text = (render_html if a.format == "html" else render_md)(blocks(reg, codes))
    if a.out:
        p = Path(a.out).expanduser()
        p.write_text(text, encoding="utf-8")
        print(f"wrote {p}", file=out)
    else:
        print(text, file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
