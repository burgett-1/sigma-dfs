// Analyst, Wave 4a (JS half). Independent checks of the Builder's Wave 4a browser code:
// - OA-5 / R3: engine.sampleField's calibrated MMA opponent-pair rate, judged by an
//   independent validator (bouts from the CSV's own Game Info, not from the engine),
//   on the synthetic card, on a card with skewed ownership (natural pairs common),
//   and on the real 157887 CSV when the dev cache has it (skip otherwise);
// - "never assume a kind" (the production black-screen class): specFor for every
//   registry sport and every kind name, including kinds a sport does not have;
// - rules-hash parity edges with the Python twin (pipeline/sports/rulecheck.py); the
//   JS outputs here are the reference the Python xfails in test_analyst_wave4a.py
//   compare against;
// - live-registry hash parity with Python when a python with the repo's deps runs
//   (skip otherwise).
// Node, no deps, no network, no writes.
import { existsSync, readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import * as SP from "../src/sports.js";
import * as E from "../src/engine.js";
import * as RC from "../src/rulescheck.js";

const root = new URL("../../", import.meta.url);
const read = (p) => readFileSync(new URL(p, root), "utf8");
const REG = JSON.parse(read("web/src/sports/registry.json"));
let ok = true;
const check = (c, m) => { if (!c) { ok = false; console.log("FAIL", m); } else console.log("ok  ", m); };

// ── independent DK MMA validator: 6 unique fighters, <= $50,000, ids from the CSV ──
function card(text) {
  const lines = text.replace(/^﻿/, "").trim().split(/\r?\n/), h = lines[0].split(",");
  const col = (r, k) => r[h.indexOf(k)];
  return lines.slice(1).map((line) => {
    const r = line.split(","), proj = Number(col(r, "AvgPointsPerGame")) || 20;
    const gi = col(r, "Game Info").split(" ")[0];
    return { name: col(r, "Name"), team: col(r, "Name"), opp: "", positions: [col(r, "Roster Position") || col(r, "Position")],
      corrGame: gi, bout: gi, gameStart: "2099-01-01T00:00:00Z", proj, mean: proj, stdDev: proj * 0.6, own: 25,
      dkId: Number(col(r, "ID")), salary: Number(col(r, "Salary")) };
  });
}
function fieldStats(pl, field) {
  const ids = new Set(pl.map((p) => p.dkId));
  let bad = 0, pairs = 0;
  for (const lu of field) {
    const P = lu.map(([i]) => pl[i]);
    if (P.length !== 6 || new Set(P.map((p) => p.dkId)).size !== 6 || P.reduce((s, p) => s + p.salary, 0) > 50000
        || !P.every((p) => ids.has(p.dkId))) bad++;
    if (new Set(P.map((p) => p.bout)).size < 6) pairs++;
  }
  return { bad, rate: pairs / Math.max(field.length, 1) };
}
function bankFor(pl, K, seed) {   // one winner per bout per row (the bank's mutual exclusivity)
  const P = pl.length, rows = new Float32Array(K * P), rng = E.rngFrom(seed);
  const byBout = new Map();
  pl.forEach((p, i) => { if (!byBout.has(p.bout)) byBout.set(p.bout, []); byBout.get(p.bout).push(i); });
  for (let k = 0; k < K; k++) for (const ix of byBout.values()) {
    const w = ix[Math.floor(rng() * ix.length)];
    for (const i of ix) rows[k * P + i] = i === w ? 60 + 60 * rng() : 25 * rng();
  }
  return { players: pl.map((p) => p.dkId), K, rows };
}
const mspec = SP.specFor(REG, "MMA", "classic");
check(mspec.maxPerGame === 0 && mspec.fieldPairRate === 0.025, "MMA spec: no per-bout cap, field_pair_rate 0.025 (OA-5)");
function pairRun(label, pl, seeds, lo, hi) {
  const sim = E.attachBank(E.buildSim(pl, Date.parse("2026-12-10T15:00:00Z"), mspec), pl, bankFor(pl, 300, 3));
  let n = 0, pairs = 0, bad = 0;
  for (const s of seeds) {
    const f = E.sampleField(sim, pl, "classic", 2000, E.rngFrom(s), mspec), st = fieldStats(pl, f);
    n += f.length; pairs += st.rate * f.length; bad += st.bad;
  }
  const rate = pairs / n;
  check(n >= 1900 * seeds.length && bad === 0 && rate >= lo && rate <= hi,
    `${label}: ${n} field lineups, ${bad} illegal, opponent-pair rate ${(100 * rate).toFixed(2)}% (want ${(100 * lo).toFixed(1)}-${(100 * hi).toFixed(1)}%)`);
}
const syn = card(read("tests/fixtures/mma/dk_classic.csv"));
pairRun("synthetic card, 3 seeds", syn, [11, 12, 13], 0.015, 0.035);
// skewed ownership: both fighters of the two cheapest bouts heavily owned, so an
// unconstrained draw would pair them often; the Bernoulli split must still hold ~2.5%
{
  const sk = syn.map((p) => ({ ...p }));
  const bouts = [...new Set(sk.map((p) => p.bout))].slice(0, 2);
  for (const p of sk) p.own = bouts.includes(p.bout) ? 70 : 12;
  pairRun("synthetic card, skewed ownership", sk, [21, 22], 0.012, 0.04);
}
const realCsv = new URL("data/.devcache/dk/mma/sal_168_157887_prelock.csv", root);
if (existsSync(realCsv)) {
  const real = card(readFileSync(realCsv, "utf8")).filter((p) => p.salary > 0);
  pairRun("real 157887 card", real, [31, 32], 0.012, 0.04);
} else console.log("skip real 157887 (no dev cache)");

// ── never assume a kind (production black-screen class, W4.9 lead note) ──
{
  let threw = null, wrong = [];
  for (const [code, s] of Object.entries(REG.sports)) {
    for (const kind of ["classic", "showdown", "single_round", "captain", "tiers"]) {
      try {
        const sp = SP.specFor(REG, code, kind), has = !!(s.kinds || {})[kind];
        if (!!sp !== has) wrong.push(`${code}.${kind}`);
      } catch (e) { threw = `${code}.${kind}: ${e.message}`; }
    }
  }
  check(threw === null && wrong.length === 0, `specFor never throws and returns a spec only for kinds a sport has (${threw || wrong.join(",") || "ok"})`);
  check(!REG.sports.NAS.kinds.showdown && !REG.sports.MMA.kinds.showdown && !!REG.sports.NAS.kinds.classic, "NAS and MMA have no showdown kind (UI must not assume one)");
}

// ── rules-hash parity edges (reference outputs; Python must match) ──
check(RC.canonical(123456789012345680000) === "123456789012345680000", "JS canonical: integral float >= 2^53 uses shortest digits");
check(RC.canonical({ "\u{1F600}": 1, "€": 2, "！": 3 }) === '{"€":2,"😀":1,"！":3}', "JS canonical: keys in UTF-16 code-unit order");
check(RC.canonical(1e-7) === "1e-7" && RC.canonical(1.0) === "1" && RC.canonical(1e21) === "1e+21" && RC.canonical(-0) === "0", "JS canonical: 1e-7, 1.0, 1e21, -0");

// ── live registry: JS hash == Python hash for every sport (needs python + repo deps) ──
{
  const py = ["python3", "python"].find((p) => { try { execFileSync(p, ["-c", "import pandas"], { stdio: "ignore" }); return true; } catch { return false; } });
  let out = null;
  if (py) {
    try {
      out = JSON.parse(execFileSync(py, ["-B", "-c",
        "import json,sys;sys.path.insert(0,'.');from pipeline.sports import rulecheck as R;r=json.load(open('web/src/sports/registry.json'));print(json.dumps({c:R.hash_of(s) for c,s in r['sports'].items()}))"],
        { cwd: new URL(".", root).pathname, encoding: "utf8", env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } }));
    } catch { out = null; }
  }
  if (!out) console.log("skip live-registry Python parity (no python with the repo's deps)");
  else {
    const eff = await RC.effectiveAll(REG);
    const diff = Object.keys(REG.sports).filter((c) => eff[c].hash !== out[c]);
    check(diff.length === 0, `live registry: JS and Python rules hashes agree for ${Object.keys(REG.sports).length} sports (${diff.join(",") || "all"})`);
  }
}

console.log(ok ? "\nanalyst wave4a tests passed" : "\nanalyst wave4a: FAILURES");
process.exit(ok ? 0 : 1);
