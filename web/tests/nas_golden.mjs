// Golden hash of the browser engine for NAS (W4.11 item 4), same method as
// individual_golden.mjs.
//   node web/tests/nas_golden.mjs <srcDir> [--csv <DK NAS salary csv>]
// srcDir is a web/src folder; its own sports/registry.json is used. One SHA-256
// over a seeded scenario bank (decoded through datautil.decodeBank), bank
// sampling, bestFill, sampleField, generatePool on the synthetic fixture slate
// (tests/fixtures/nas/dk_classic.csv) or, with --csv, a real DK NAS CSV (the
// owner's Sonoma file is local-only and never committed).
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const src = resolve(args[0] && !args[0].startsWith("--") ? args[0] : new URL("../src", import.meta.url).pathname);
const opt = (k) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : null; };
const root = new URL("../../", import.meta.url);
const load = (f) => import(pathToFileURL(resolve(src, f)).href);
const E = await load("engine.js");
const PG = await load("poolgen.js");
const SP = await load("sports.js");
const DU = await load("datautil.js");
const REG = JSON.parse(readFileSync(resolve(src, "sports/registry.json"), "utf8"));
const spec = (SP.specFor(REG, "NAS", "classic"));
const text = (opt("--csv") ? readFileSync(opt("--csv"), "utf8") : readFileSync(new URL("tests/fixtures/nas/dk_classic.csv", root), "utf8"))
  .replace(/^﻿/, "").replace(/\r/g, "").trim();
const lines = text.split("\n"), h = lines[0].split(",");
const col = (r, k) => r[h.indexOf(k)];
const players = lines.slice(1).map((line) => {
  const r = line.split(",");
  const proj = Number(col(r, "AvgPointsPerGame")) || 20;
  return { name: col(r, "Name"), team: col(r, "Name"), opp: "", positions: [col(r, "Roster Position")],
    corrGame: "RACE", gameStart: "2099-01-01T00:00:00Z", proj, mean: proj, stdDev: proj * 0.6,
    own: 600 / (lines.length - 1), dkId: Number(col(r, "ID")), salary: Number(col(r, "Salary")) };
});
const K = 500, P = players.length, rng = E.rngFrom(13), buf = new Int16Array(K * P);
for (let k = 0; k < K; k++) {
  for (let i = 0; i < P; i++) buf[k * P + i] = Math.round(players[i].proj * (0.2 + 1.6 * rng()) * 10);
  const dom = Math.floor(rng() * Math.min(P, 8));              // a dominator per draw (laps led / fastest)
  buf[k * P + dom] += 300;
}
const bytes = new Uint8Array(buf.buffer);
let bin = ""; for (const x of bytes) bin += String.fromCharCode(x);
const bank = DU.decodeBank({ version: 1, players: players.map((p) => p.dkId), K, scale: 10,
  data: Buffer.from(bin, "binary").toString("base64") });
const out = [];
const put = (label, v) => out.push(label + "=" + JSON.stringify(v, (k, x) => (x instanceof Float32Array || x instanceof Float64Array ? Array.from(x) : x)));
const now = Date.parse("2027-02-19T15:00:00Z");
const sim = E.attachBank(E.buildSim(players, now, spec), players, bank);
const X = E.sampleScores(sim, 200, E.rngFrom(3));
put("scores", Array.from(X.subarray(0, 2000)).map((v) => Math.round(v * 100)));
put("fill", E.bestFill(Float64Array.from(X.subarray(0, P)), sim, players, [], E.slotsFor("classic", spec), {}));
put("field", E.sampleField(sim, players, "classic", 150, E.rngFrom(5), spec));
const pool = PG.generatePool(players, { kind: "classic", spec, lineups: 40, sims: 300, fieldSample: 150, seed: 3, now, bank });
put("pool", pool.lineups.map((l) => [l.ids, l.win, l.mean, l.salary]));
if (args.includes("--check")) {
  const sal = new Map(players.map((p) => [p.dkId, p.salary]));
  const legal = (ids) => ids.length === 6 && new Set(ids).size === 6 && ids.every((x) => sal.has(x)) && ids.reduce((s, x) => s + sal.get(x), 0) <= 50000;
  const f = E.sampleField(sim, players, "classic", 2000, E.rngFrom(7), spec).map((lu) => lu.map(([i]) => players[i].dkId));
  console.error(`field ${f.length}/2000 legal ${f.filter(legal).length}; pool ${pool.lineups.filter((l) => legal(l.ids)).length}/${pool.lineups.length}`);
}
console.log(createHash("sha256").update(out.join("\n")).digest("hex"));
