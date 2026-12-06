// Golden hash of the browser engine for a registry sport (NFL, NHL).
//   node web/tests/sport_golden.mjs <srcDir> --sport NFL [--overlay tests/fixtures/sports/legacy_overlay_46b8231.json]
// srcDir is a web/src folder (the branch, or a baseline from `git archive`); its own
// sports/registry.json is used, deep-merged with the overlay when given. One
// SHA-256 over generatePool (classic and showdown), sampleScores (seeded),
// sampleField, simulateContest and runLateSwap on the synthetic fixture slate.
import { createHash } from "node:crypto";
import { readFileSync, existsSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const src = resolve(args[0] || new URL("../src", import.meta.url).pathname);
const opt = (k) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : null; };
const sport = (opt("--sport") || "NFL").toUpperCase();
const overlayPath = opt("--overlay");
const root = new URL("../../", import.meta.url);
const load = (f) => import(pathToFileURL(resolve(src, f)).href);
const E = await load("engine.js");
const PG = await load("poolgen.js");
const LS = await load("lateswap.js");
const SP = await load("sports.js");

function merge(a, b) {
  if (b === null || typeof b !== "object" || Array.isArray(b)) return b;
  const out = { ...(a && typeof a === "object" && !Array.isArray(a) ? a : {}) };
  for (const [k, v] of Object.entries(b)) out[k] = merge(out[k], v);
  return out;
}
let REG = JSON.parse(readFileSync(resolve(src, "sports/registry.json"), "utf8"));
if (overlayPath) {
  const ov = JSON.parse(readFileSync(resolve(overlayPath), "utf8"));
  REG = merge(REG, ov.registry || ov);
}
const C = SP.specFor(REG, sport, "classic"), S = SP.specFor(REG, sport, "showdown");

const FIX = { NFL: ["tests/fixtures/nfl/dk_classic_4g.csv", "tests/fixtures/nfl/dk_showdown.csv"],
  NHL: ["tests/fixtures/nhl/dk_classic.csv", "tests/fixtures/nhl/dk_showdown.csv"] }[sport];
function players(text, spec, extra) {
  const lines = text.replace(/^﻿/, "").replace(/\r/g, "").trim().split("\n"), h = lines[0].split(",");
  const col = (r, k) => r[h.indexOf(k)];
  const by = new Map();
  for (const line of lines.slice(1)) {
    const r = line.split(",");
    const name = col(r, "Name"), team = col(r, "TeamAbbrev"), info = col(r, "Game Info").split(" ")[0];
    const [away, home] = info.split("@");
    const p = by.get(name) || { name, team, opp: team === away ? home : away, positions: [(spec.aliases || {})[col(r, "Position")] || col(r, "Position")],
      corrGame: info, gameStart: "2099-01-01T00:00:00Z", proj: Number(col(r, "AvgPointsPerGame")),
      own: 3 + (name.length % 9) * 2.5 };
    if (extra) Object.assign(p, extra(p));
    if (col(r, "Roster Position") === "CPT") { p.cptId = Number(col(r, "ID")); p.cptSalary = Number(col(r, "Salary")); }
    else { p.dkId = Number(col(r, "ID")); p.salary = Number(col(r, "Salary")); }
    p.stdDev = p.proj * 0.55;
    by.set(name, p);
  }
  return [...by.values()].filter((p) => spec.slots.some((s) => s.mult) || E.posCode(p.positions, spec));
}
const out = [];
const put = (label, v) => out.push(label + "=" + JSON.stringify(v, (k, x) => (x instanceof Float32Array || x instanceof Float64Array ? Array.from(x) : x)));
const now = Date.parse("2026-11-26T15:00:00Z");
const line = (p) => (sport === "NHL" ? { line: p.name.endsWith("A") ? "F1" : "F2", pp_unit: p.name.endsWith("A") ? "1" : "" } : {});
const cl = players(readFileSync(new URL(FIX[0], root), "utf8"), C, sport === "NHL" ? line : null);
const sd = players(readFileSync(new URL(FIX[1], root), "utf8"), S, sport === "NHL" ? line : null);

const simC = E.buildSim(cl, now, C);
put("codes", Array.from(simC.code));
put("scores", Array.from(E.sampleScores(simC, 300, E.rngFrom(3)).subarray(0, 3000)).map((v) => Math.round(v * 1e4)));
put("fieldC", E.sampleField(simC, cl, "classic", 150, E.rngFrom(5), C));
const pool = PG.generatePool(cl, { kind: "classic", spec: C, lineups: 60, sims: 400, fieldSample: 150, seed: 3, now });
put("poolC", pool.lineups.map((l) => [l.ids, l.win, l.mean, l.salary]));
const simS = E.buildSim(sd, now, S);
put("fieldS", E.sampleField(simS, sd, "showdown", 150, E.rngFrom(6), S));
const poolS = PG.generatePool(sd, { kind: "showdown", spec: S, lineups: 40, sims: 400, fieldSample: 150, seed: 4, now });
put("poolS", poolS.lineups.map((l) => [l.ids, l.win, l.mean, l.salary]));
put("contest", E.simulateContest(simS, sd, [[[0, 1.5], [1, 1], [2, 1], [3, 1], [4, 1], [5, 1]]],
  { sims: 800, fieldSize: 500, entryFee: 20, firstPct: 20, kind: "showdown", spec: S, seed: 7 })
  .map((r) => Object.fromEntries(Object.entries(r).map(([k, v]) => [k, Math.round(v * 1e6)]))));
if (pool.lineups.length) {
  const labels = C.slots.map((s) => s.label);
  const ids = pool.lineups[0].ids;
  const byId = new Map(cl.map((p) => [p.dkId, p]));
  const hdr = ["Entry ID", "Contest Name", "Contest ID", "Entry Fee", ...labels].join(",");
  const row = ["4100001", "GPP", "999", "$20", ...ids.map((i) => `${byId.get(i).name} (${i})`)].join(",");
  const doc = LS.parseEntries(hdr + "\n" + row, [C, S]);
  const started = cl.map((p, i) => (i % 3 === 0 ? { ...p, gameStart: "2026-11-26T14:00:00Z", liveFP: 6, progress: 0.4 } : p));
  const res = LS.runLateSwap(started, doc, { now, spec: C, sims: 400, fieldSize: 2000, entryFee: 20, candidateSims: 20 });
  put("lateswap", res.entries.map((e) => [e.changed, e.after && e.after.players]));
}
console.log(createHash("sha256").update(out.join("\n")).digest("hex"));
if (!existsSync(new URL(FIX[0], root))) process.exit(1);
