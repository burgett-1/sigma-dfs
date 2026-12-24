// Analyst (Phase 3 Wave 3): browser engine legality for MMA and GOLF, checked by an
// independent validator that reads the raw DK CSV (6 unique, <= $50k, CSV ids, and for MMA
// no two fighters of one bout from the `A@B` Game Info token). Synthetic fixtures; optional
// real MMA file via ANALYST_MMA_CSV. Synthetic ids only.
import { readFileSync, existsSync } from "node:fs";
import * as E from "../src/engine.js";
import * as PG from "../src/poolgen.js";
import * as SP from "../src/sports.js";
const root = new URL("../../", import.meta.url);
const REG = JSON.parse(readFileSync(new URL("web/src/sports/registry.json", root), "utf8"));
let fails = 0;
const check = (ok, msg) => { console.log((ok ? "ok   " : "FAIL ") + msg); if (!ok) fails++; };
function raw(text) {
  const lines = text.replace(/^﻿/, "").replace(/\r/g, "").trim().split("\n"), h = lines[0].split(","), by = new Map();
  for (const l of lines.slice(1)) { const r = l.split(","), g = (k) => r[h.indexOf(k)];
    by.set(Number(g("ID")), { salary: Number(g("Salary")), bout: g("Game Info").split(" ")[0], name: g("Name"), slot: g("Roster Position"), avg: Number(g("AvgPointsPerGame")) || 0, team: g("TeamAbbrev") }); }
  return by;
}
function viol(ids, by, label, onePerBout) {
  if (ids.length !== 6 || new Set(ids).size !== 6 || ids.some((i) => !by.has(i))) return ["size/ids"];
  const P = ids.map((i) => by.get(i)), v = [];
  if (P.some((p) => p.slot !== (onePerBout ? "F" : "G"))) v.push("slot");
  if (P.reduce((a, p) => a + p.salary, 0) > 50000) v.push("cap");
  // W4.1 (OA-5): DK allows opponent pairs, so a pair is not a violation
  return v;
}
const now = Date.parse("2026-12-10T15:00:00Z");
function run(label, sport, text, onePerBout) {
  const spec = SP.specFor(REG, sport, "classic"), by = raw(text);
  const pl = [...by].map(([id, r]) => ({ name: r.name, team: r.team, opp: "", positions: [sport === "MMA" ? "F" : "G"], salary: r.salary, proj: Math.max(r.avg, 1),
    stdDev: Math.max(r.avg, 1) * 0.6, own: 2 + r.salary / 1000 * 1.5, dkId: id, corrGame: r.bout, gameStart: "2099-01-01T00:00:00Z" }));
  const pool = PG.generatePool(pl, { kind: "classic", spec, lineups: 100, sims: 600, fieldSample: 300, seed: 3, now });
  const bad = pool.lineups.map((l) => viol(l.ids, by, label, onePerBout)).filter((x) => x.length);
  check(pool.lineups.length >= 30 && bad.length === 0, `${sport} ${label}: generatePool ${pool.lineups.length}, ${bad.length} illegal ${JSON.stringify(bad.slice(0, 2))}`);
  const sim = E.buildSim(pl, now, spec);
  const field = E.sampleField(sim, pl, "classic", 2000, E.rngFrom(5), spec);
  const fb = field.map((lu) => viol(lu.map(([p]) => pl[p].dkId), by, label, onePerBout)).filter((x) => x.length);
  const rate = field.filter((lu) => new Set(lu.map(([p]) => by.get(pl[p].dkId).bout)).size < 6).length / Math.max(field.length, 1);
  check(field.length >= 2000 && fb.length === 0 && (!onePerBout || (rate >= 0.01 && rate <= 0.05)),
    `${sport} ${label}: sampleField ${field.length}/2000, ${fb.length} illegal, pair rate ${(100 * rate).toFixed(1)}% (W4.1 R3: 1-5% for MMA)`);
}
run("synthetic", "MMA", readFileSync(new URL("tests/fixtures/mma/dk_classic.csv", root), "utf8"), true);
run("synthetic", "GOLF", readFileSync(new URL("tests/fixtures/golf/dk_classic.csv", root), "utf8"), false);
const real = process.env.ANALYST_MMA_CSV;
if (real && existsSync(real)) run("real", "MMA", readFileSync(real, "utf8"), true); else console.log("skip real MMA (ANALYST_MMA_CSV not set)");
if (fails) { console.log(`${fails} FAILED`); process.exit(1); }
console.log("analyst wave3 tests passed");
