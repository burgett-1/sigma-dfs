// Golden hash of the browser engine for the individual sports (MMA, GOLF).
//   node web/tests/individual_golden.mjs <srcDir> --sport MMA|GOLF
// srcDir is a web/src folder; its own sports/registry.json is used. One SHA-256
// over a seeded scenario bank (decoded through datautil.decodeBank), bank
// sampling, bestFill, sampleField, generatePool and simulateContest on the
// synthetic fixture slate (tests/fixtures/{mma,golf}/dk_classic.csv).
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const src = resolve(args[0] || new URL("../src", import.meta.url).pathname);
const opt = (k) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : null; };
const sport = (opt("--sport") || "MMA").toUpperCase();
const root = new URL("../../", import.meta.url);
const load = (f) => import(pathToFileURL(resolve(src, f)).href);
const E = await load("engine.js");
const PG = await load("poolgen.js");
const SP = await load("sports.js");
const DU = await load("datautil.js");
const REG = JSON.parse(readFileSync(resolve(src, "sports/registry.json"), "utf8"));
const spec = SP.specFor(REG, sport, "classic");
const text = readFileSync(new URL(`tests/fixtures/${sport.toLowerCase()}/dk_classic.csv`, root), "utf8").trim();
const lines = text.split("\n"), h = lines[0].split(",");
const col = (r, k) => r[h.indexOf(k)];
const players = lines.slice(1).map((line) => {
  const r = line.split(",");
  const proj = Number(col(r, "AvgPointsPerGame"));
  return { name: col(r, "Name"), team: col(r, "Name"), opp: "", positions: [col(r, "Position")],
    corrGame: sport === "MMA" ? col(r, "Game Info").split(" ")[0] : "EVENT", gameStart: "2099-01-01T00:00:00Z",
    proj, mean: proj, stdDev: proj * 0.5, own: 600 / (lines.length - 1), dkId: Number(col(r, "ID")),
    salary: Number(col(r, "Salary")) };
});
// a seeded bank in the published format (int16 base64), then decoded like the app does
const K = 500, P = players.length, rng = E.rngFrom(11), buf = new Int16Array(K * P);
for (let k = 0; k < K; k++) for (let i = 0; i < P; i++) {
  if (sport === "MMA" && i % 2 === 1) continue;
  if (sport === "MMA") {
    const a = rng() < 0.5, w = 60 + 80 * rng(), l = 30 * rng();
    buf[k * P + i] = Math.round((a ? w : l) * 10); buf[k * P + i + 1] = Math.round((a ? l : w) * 10);
  } else buf[k * P + i] = Math.round(players[i].proj * (0.3 + 1.4 * rng()) * 10);
}
const bytes = new Uint8Array(buf.buffer);
let bin = ""; for (const x of bytes) bin += String.fromCharCode(x);
const bank = DU.decodeBank({ version: 1, players: players.map((p) => p.dkId), K, scale: 10,
  data: Buffer.from(bin, "binary").toString("base64") });
const out = [];
const put = (label, v) => out.push(label + "=" + JSON.stringify(v, (k, x) => (x instanceof Float32Array || x instanceof Float64Array ? Array.from(x) : x)));
const now = Date.parse("2026-12-10T15:00:00Z");
const sim = E.attachBank(E.buildSim(players, now, spec), players, bank);
const X = E.sampleScores(sim, 200, E.rngFrom(3));
put("scores", Array.from(X.subarray(0, 2000)).map((v) => Math.round(v * 100)));
put("fill", E.bestFill(Float64Array.from(X.subarray(0, P)), sim, players, [], E.slotsFor("classic", spec), {}));
put("field", E.sampleField(sim, players, "classic", 150, E.rngFrom(5), spec));
const pool = PG.generatePool(players, { kind: "classic", spec, lineups: 40, sims: 300, fieldSample: 150, seed: 3, now, bank });
put("pool", pool.lineups.map((l) => [l.ids, l.win, l.mean, l.salary]));
console.log(createHash("sha256").update(out.join("\n")).digest("hex"));
