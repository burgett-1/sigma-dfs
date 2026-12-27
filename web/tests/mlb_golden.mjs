// Golden hash of the browser engine for MLB (W4b B11), same method as nas_golden.mjs.
//   node web/tests/mlb_golden.mjs <srcDir> [--csv <DK MLB salary csv>] [--check]
// srcDir is a web/src folder; its own sports/registry.json is used. One SHA-256 over a
// seeded scenario bank with game_void rows (decoded through datautil.decodeBank), bank
// sampling, bestFill (build preferences), the late-swap fill (DK rules only), the
// stack-template sampleField and generatePool, on the synthetic fixture slate
// (tests/fixtures/mlb/dk_classic.csv) or, with --csv, a real DK MLB CSV (the owner's
// 2025 files are local-only and never committed). --check prints DK legality counts.
// Ownership follows salary (salary / 500 + id % 7); pitchers averaging < 8 DK points (relievers)
// get 0.05%, as the runner's pruned RPs.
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
const spec = SP.specFor(REG, "MLB", "classic");
const text = (opt("--csv") ? readFileSync(opt("--csv"), "utf8") : readFileSync(new URL("tests/fixtures/mlb/dk_classic.csv", root), "utf8"))
  .replace(/^﻿/, "").replace(/\r/g, "").trim();
const lines = text.split("\n"), h = lines[0].split(",");
const col = (r, k) => r[h.indexOf(k)];
const players = lines.slice(1).map((line) => {
  const r = line.split(",");
  const gi = col(r, "Game Info"), team = col(r, "TeamAbbrev");
  const [aw, rest] = gi.split("@"), hm = (rest || "").split(" ")[0];
  const proj = Number(col(r, "AvgPointsPerGame")) || 4;
  return { name: col(r, "Name"), team, opp: team === aw ? hm : aw, positions: col(r, "Roster Position").split("/"),
    corrGame: `${aw}@${hm}`, gameStart: "2099-01-01T00:00:00Z", proj, mean: proj, stdDev: proj * 0.9,
    own: col(r, "Roster Position") === "P" && proj < 8 ? 0.05 : Number(col(r, "Salary")) / 500 + (Number(col(r, "ID")) % 7), dkId: Number(col(r, "ID")), salary: Number(col(r, "Salary")) };
}).filter((p) => p.salary > 0);
const games = [...new Set(players.map((p) => p.corrGame))];
const K = 500, P = players.length, rng = E.rngFrom(17), buf = new Int16Array(K * P);
for (let k = 0; k < K; k++) {
  const tf = games.map(() => 0.6 + 0.8 * rng());                  // a game-level factor per draw
  const voidG = rng() < 0.05 ? Math.floor(rng() * games.length) : -1;   // game_void: the whole game scores 0
  for (let i = 0; i < P; i++) {
    const g = games.indexOf(players[i].corrGame);
    buf[k * P + i] = g === voidG ? 0 : Math.round(players[i].proj * tf[g] * (0.1 + 1.8 * rng()) * 10);
  }
}
const bytes = new Uint8Array(buf.buffer);
let bin = ""; for (const x of bytes) bin += String.fromCharCode(x);
const bank = DU.decodeBank({ version: 1, players: players.map((p) => p.dkId), K, scale: 10,
  data: Buffer.from(bin, "binary").toString("base64") });
const out = [];
const put = (label, v) => out.push(label + "=" + JSON.stringify(v, (k, x) => (x instanceof Float32Array || x instanceof Float64Array ? Array.from(x) : x)));
const now = Date.parse("2027-07-07T15:00:00Z");
const sim = E.attachBank(E.buildSim(players, now, spec), players, bank);
const X = E.sampleScores(sim, 200, E.rngFrom(3));
put("scores", Array.from(X.subarray(0, 2000)).map((v) => Math.round(v * 100)));
const open = E.slotsFor("classic", spec);
const fill = E.bestFill(Float64Array.from(X.subarray(0, P)), sim, players, [], open, {});
put("fill", fill);
// late swap: the first 4 slots of that build locked, the rest filled under DK rules only
const fixed = (fill || []).slice(0, 4).map((p, j) => ({ slot: open[j], p }));
put("swap", fill ? E.bestFill(Float64Array.from(X.subarray(P, 2 * P)), sim, players, fixed, open.slice(4), { stack: false, dkOnly: true }) : null);
put("field", E.sampleField(sim, players, "classic", 150, E.rngFrom(5), spec));
const pool = PG.generatePool(players, { kind: "classic", spec, lineups: 40, sims: 300, fieldSample: 150, seed: 3, now, bank });
put("pool", pool.lineups.map((l) => [l.ids, l.win, l.mean, l.salary]));
if (args.includes("--check")) {
  const byId = new Map(players.map((p) => [p.dkId, p]));
  const legal = (ids) => {
    if (ids.length !== 10 || new Set(ids).size !== 10 || !ids.every((x) => byId.has(x))) return false;
    const ps = ids.map((x) => byId.get(x));
    if (ps.reduce((s, p) => s + p.salary, 0) > 50000) return false;
    if (new Set(ps.map((p) => p.corrGame)).size < 2 || new Set(ps.map((p) => p.team)).size < 2) return false;
    const hit = {}; ps.filter((p) => !p.positions.includes("P")).forEach((p) => { hit[p.team] = (hit[p.team] || 0) + 1; });
    return Math.max(...Object.values(hit)) <= 5;
  };
  const f = E.sampleField(sim, players, "classic", 2000, E.rngFrom(7), spec).map((lu) => lu.map(([i]) => players[i].dkId));
  console.error(`field ${f.length}/2000 legal ${f.filter(legal).length}; pool ${pool.lineups.filter((l) => legal(l.ids)).length}/${pool.lineups.length}`);
}
console.log(createHash("sha256").update(out.join("\n")).digest("hex"));
