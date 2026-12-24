// Analyst (Phase 3 Wave 3, Retest 1): F3 (late swap applies DK rules only) and F6
// (individual sports hide Team / Opp). Independent validator from the raw DK CSV:
// 6 unique, <= $50,000, CSV ids, locked slots unchanged. Players are shaped like
// the published MMA slate CSV (Team = fighter, Opp = opponent, CorrGame = "A vs B").
// Synthetic ids only. Optional: ANALYST_B510_SRC = a 510ca32 web/src for the static
// header check.
import { readFileSync, existsSync } from "node:fs";
import * as E from "../src/engine.js";
import * as PG from "../src/poolgen.js";
import * as SP from "../src/sports.js";
import * as LS from "../src/lateswap.js";
import { lineupHeaders, showTeamFilter } from "../src/datautil.js";
const root = new URL("../../", import.meta.url);
const read = (p) => readFileSync(new URL(p, root), "utf8");
const REG = JSON.parse(read("web/src/sports/registry.json"));
let fails = 0;
const check = (ok, msg) => { console.log((ok ? "ok   " : "FAIL ") + msg); if (!ok) fails++; };

// ── raw CSV (validator side) ────────────────────────────────────────────────
const text = read("tests/fixtures/mma/dk_classic.csv");
const lines = text.replace(/^﻿/, "").replace(/\r/g, "").trim().split("\n"), h = lines[0].split(",");
const by = new Map(), bouts = new Map();
for (const l of lines.slice(1)) {
  const r = l.split(","), g = (k) => r[h.indexOf(k)];
  const tok = g("Game Info").split(" ")[0];
  by.set(Number(g("ID")), { salary: Number(g("Salary")), tok, name: g("Name"), avg: Number(g("AvgPointsPerGame")) || 0 });
  if (!bouts.has(tok)) bouts.set(tok, []);
  bouts.get(tok).push(Number(g("ID")));
}
const boutList = [...bouts.values()];
const dkLegal = (ids) => ids.length === 6 && new Set(ids).size === 6 && ids.every((i) => by.has(i)) &&
  ids.reduce((a, i) => a + by.get(i).salary, 0) <= 50000;
const pairs = (ids) => { const c = {}; ids.forEach((i) => { const t = by.get(i).tok; c[t] = (c[t] || 0) + 1; }); return Object.values(c).filter((n) => n > 1).length; };

// ── players shaped like the published slate ─────────────────────────────────
const T_LOCK = "2026-12-12T23:00:00Z", T_OPEN = "2026-12-13T03:00:00Z";
const now = Date.parse("2026-12-12T23:30:00Z");
const lockedBouts = new Set([0, 1, 2].map((k) => [...bouts.keys()][k]));
const spec = SP.specFor(REG, "MMA", "classic");
const pl = [];
for (const [tok, ids] of bouts) {
  const [a, b] = ids.map((i) => by.get(i));
  const key = `${a.name} vs ${b.name}`;
  ids.forEach((id, j) => {
    const p = by.get(id), o = j ? a : b, locked = lockedBouts.has(tok);
    pl.push({ name: p.name, team: p.name, opp: o.name, positions: ["F"], pos: "F", salary: p.salary, proj: Math.max(p.avg, 1),
      stdDev: Math.max(p.avg, 1) * 0.6, own: 2 + p.salary / 1000 * 1.5, dkId: id, corrGame: key,
      gameStart: locked ? T_LOCK : T_OPEN, liveFP: locked ? 15 + (id % 7) : null, progress: locked ? 0.4 : null });
  });
}
const idx = new Map(pl.map((p, i) => [p.dkId, i]));
const cell = (id) => `${by.get(id).name} (${id})`;
const B = boutList;   // B[k] = [idA, idB]

// ── F3: entries with opponent pairs ─────────────────────────────────────────
// Bouts 0-2 locked. A: locked pair (bout 0) + 4 open. C: locked pair + locked single +
// 3 open. D: open pair (bout 5) + 4 open. E: all six locked incl. a pair (nothing to
// swap). F: artificial "one of the pair locked, the other open" (bout 6, fighter A
// re-timed to lock): late swap may keep or swap the opponent, result must be DK-legal.
pl[idx.get(B[6][0])] = { ...pl[idx.get(B[6][0])], gameStart: T_LOCK, liveFP: 10, progress: 0.4 };
const E1 = [B[0][0], B[0][1], B[3][0], B[4][0], B[7][0], B[8][1]];
const E2 = [B[0][0], B[0][1], B[1][0], B[9][0], B[10][1], B[11][0]];
const E3 = [B[2][0], B[5][0], B[5][1], B[7][1], B[9][1], B[10][0]];
// E4: six of the seven locked fighters, cheapest set that still holds a pair and fits the cap
const lockedIds = [...B[0], ...B[1], ...B[2], B[6][0]];
const E4 = lockedIds.map((_, k) => lockedIds.filter((__, j) => j !== k))
  .filter((c) => dkLegal(c) && pairs(c) > 0).sort((a, b) => pairs(b) - pairs(a))[0];
const E5 = [B[6][0], B[6][1], B[1][1], B[3][1], B[8][0], B[11][1]];
const entries = [E1, E2, E3, E4, E5];
entries.forEach((e, k) => { if (!dkLegal(e)) console.log("note: entry", k + 1, "starts over the cap (allowed only if DK accepted it)"); });
const hdr = ["Entry ID", "Contest Name", "Contest ID", "Entry Fee", "F", "F", "F", "F", "F", "F"].join(",");
const rows = entries.map((e, k) => [String(70001 + k), "Synthetic GPP", "99", "$5", ...e.map(cell)].join(","));
const doc = LS.parseEntries([hdr, ...rows].join("\n"), [spec]);
check(doc && doc.entries && doc.entries.length === 5, `parseEntries reads 5 MMA entries (${doc && doc.entries && doc.entries.length})`);
const res = LS.runLateSwap(pl, doc, { now, spec, sims: 300, fieldSize: 2000, entryFee: 5, candidateSims: 40, seed: 11 });
const lockedIdx = (p) => Date.parse(pl[p].gameStart) <= now;
let pairAfter = 0;
res.entries.forEach((e, k) => {
  const before = entries[k];
  const after = e.after ? e.after.players.map((p) => pl[p].dkId) : null;
  const keptLocks = after && before.every((id, s) => !lockedIdx(idx.get(id)) || after[s] === id);
  check(after && dkLegal(after) && keptLocks && e.unknown === false,
    `entry ${k + 1}: late swap returns a DK-legal lineup, locked slots unchanged (open ${e.openSlots}, pairs before ${pairs(before)} after ${after ? pairs(after) : "-"})`);
  if (after) pairAfter += pairs(after) > 0;
});
check(res.entries[0].after && pairs(res.entries[0].after.players.map((p) => pl[p].dkId)) >= 1, "entry 1: the locked pair is kept (not 'no fill')");
check(res.entries[1].openSlots === 3 && res.entries[3].openSlots === 0, "open-slot counts: 3 for entry 2, 0 for the fully locked entry");
check(res.entries[3].after && res.entries[3].after.players.map((p) => pl[p].dkId).join() === E4.join(), `entry 4 (all locked, ${pairs(E4)} pairs) kept as is`);
console.log(`info: ${pairAfter} of 5 swapped lineups contain an opponent pair`);

// rulesOk directly: the pair is rejected for builds, accepted for late swap
const sim = E.buildSim(pl, Date.parse("2026-12-10T15:00:00Z"), spec);
const luPair = E1.map((id) => idx.get(id));
check(E.rulesOk(luPair, sim, {}) === true && E.rulesOk(luPair, sim, { stack: false }) === true && E.rulesOk(luPair, sim, { stack: false, dkOnly: true }) === true,
  "rulesOk: W4.1 (OA-5) pair DK-legal for builds, the field and late swap");

// builds and the field still keep one fighter per bout (frozen W3 expectation; R3 not shipped)
const pre = pl.map((p) => ({ ...p, gameStart: "2099-01-01T00:00:00Z", liveFP: null, progress: null }));
const pool = PG.generatePool(pre, { kind: "classic", spec, lineups: 120, sims: 600, fieldSample: 300, seed: 3, now: Date.parse("2026-12-10T15:00:00Z") });
const poolPairs = pool.lineups.filter((l) => pairs(l.ids.map(Number)) > 0).length;
check(pool.lineups.length >= 30 && pool.lineups.every((l) => dkLegal(l.ids.map(Number))),   // W4.1: pairs allowed in builds
  `generatePool: ${pool.lineups.length} lineups, ${poolPairs} with an opponent pair, all DK-legal`);
const sim2 = E.buildSim(pre, Date.parse("2026-12-10T15:00:00Z"), spec);
const field = E.sampleField(sim2, pre, "classic", 2000, E.rngFrom(9), spec);
const fieldPairs = field.filter((lu) => pairs(lu.map(([p]) => pre[p].dkId)) > 0).length;
check(field.length >= 2000 && field.every((lu) => dkLegal(lu.map(([p]) => pre[p].dkId))) && fieldPairs >= 0.01 * field.length && fieldPairs <= 0.05 * field.length,
  `sampleField: ${field.length}/2000 DK-legal, ${fieldPairs} with an opponent pair (W4.1 R3: 1-5%)`);

// JS twin of slots.lineup_legal: Python(stack=False) now accepts a pair; report the JS verdict
const code = 1 << spec.positions.indexOf("F");
const twin = E1.map((id, k) => ({ id, code, salary: by.get(id).salary, team: "", opp: "", game: by.get(id).tok }));
const jsDk = SP.lineupLegal(twin, spec, { stack: false });
console.log(`info: sports.lineupLegal(pair, {stack:false}) = ${jsDk} (Python slots.lineup_legal(stack=False) = true)`);

// ── Retest 1b (W3R1-B1): late swap samples the scenario bank ───────────────
{
  const { decodeBank } = await import("../src/datautil.js");
  const bank = decodeBank(JSON.parse(read("tests/fixtures/mma/bank_980001.json")));
  check(bank && bank.players.every((id) => by.has(Number(id))), "bank fixture decodes; its players are the CSV ids");
  const corrOf = (X, P, i, j, n) => { let a = 0, b = 0, ab = 0, aa = 0, bb = 0;
    for (let k = 0; k < n; k++) { const x = X[k * P + i], y = X[k * P + j]; a += x; b += y; ab += x * y; aa += x * x; bb += y * y; }
    return (ab / n - (a / n) * (b / n)) / Math.sqrt((aa / n - (a / n) ** 2) * (bb / n - (b / n) ** 2)); };
  // the bank itself (rows K x P), opponents from the raw CSV tokens
  const bi = new Map(bank.players.map((id, k) => [Number(id), k]));
  const bankC = B.map(([x, y]) => corrOf(bank.rows, bank.players.length, bi.get(x), bi.get(y), bank.K));
  const pre = pl.map((p) => ({ ...p, gameStart: "2099-01-01T00:00:00Z", liveFP: null, progress: null }));
  const opts = { now: Date.parse("2026-12-10T15:00:00Z"), spec, bank };
  check(typeof LS.lateSwapSim === "function", "lateswap.js exports lateSwapSim");
  const lsim = LS.lateSwapSim(pre, opts), nS = 4000;
  const X = E.sampleScores(lsim, nS, E.rngFrom(21), undefined);
  const lsC = B.map(([x, y]) => corrOf(X, lsim.P, idx.get(x), idx.get(y), nS));
  const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
  const X0 = E.sampleScores(LS.lateSwapSim(pre, { ...opts, bank: undefined }), nS, E.rngFrom(21), undefined);
  const noC = mean(B.map(([x, y]) => corrOf(X0, lsim.P, idx.get(x), idx.get(y), nS)));
  check(mean(lsC) < -0.3 && Math.abs(mean(lsC) - mean(bankC)) < 0.05,
    `late-swap sim opponent correlation ${mean(lsC).toFixed(3)} vs bank ${mean(bankC).toFixed(3)} (no bank: ${noC.toFixed(3)})`);
  // my 5 entries (with pairs) and 5 pair-free entries; bank attached
  const res2 = LS.runLateSwap(pl, doc, { now, spec, sims: 300, fieldSize: 2000, entryFee: 5, candidateSims: 40, seed: 11, bank });
  let added = 0;
  res2.entries.forEach((e, k) => {
    const after = e.after && e.after.players.map((p) => pl[p].dkId);
    const keptLocks = after && entries[k].every((id, s) => !lockedIdx(idx.get(id)) || after[s] === id);
    check(after && dkLegal(after) && keptLocks, `bank: entry ${k + 1} DK-legal, locks kept (pairs ${pairs(entries[k])} -> ${after ? pairs(after) : "-"})`);
    if (after && pairs(after) > pairs(entries[k])) added++;
  });
  check(added === 0, `bank: late swap adds a pair to ${added} of 5 pair-holding entries`);
  const free = [[B[0][0], B[3][0], B[4][0], B[7][0], B[8][1], B[9][0]], [B[1][0], B[2][1], B[5][0], B[6][1], B[10][1], B[11][0]],
    [B[0][1], B[1][1], B[3][1], B[5][1], B[7][1], B[9][1]], [B[2][0], B[4][1], B[6][1], B[8][0], B[10][0], B[11][1]],
    [B[0][0], B[1][0], B[2][0], B[4][0], B[6][1], B[8][1]]].filter(dkLegal);
  const doc2 = LS.parseEntries([hdr, ...free.map((e, k) => [String(71001 + k), "Synthetic GPP", "99", "$5", ...e.map(cell)].join(","))].join("\n"), [spec]);
  let addB = 0, addN = 0, legal = 0;
  for (const [o, cnt] of [[{ bank }, "b"], [{}, "n"]]) {
    const r = LS.runLateSwap(pl, doc2, { now, spec, sims: 300, fieldSize: 2000, entryFee: 5, candidateSims: 40, seed: 11, ...o });
    r.entries.forEach((e) => { const a = e.after && e.after.players.map((p) => pl[p].dkId);
      if (a && dkLegal(a)) legal++; if (a && pairs(a) > 0) { if (cnt === "b") addB++; else addN++; } });
  }
  check(addB === 0 && legal === 2 * free.length, `bank: ${addB} of ${free.length} pair-free entries gain a pair (without the bank: ${addN}); all DK-legal`);
  const tools = read("web/src/tools.jsx"), worker = read("web/src/simWorker.js");
  check(/type === "lateswap"\) && payload && payload\.opts/.test(tools) && /runLateSwap\(players, doc, opts, progress\)/.test(worker),
    "worker hook sends the active bank with lateswap jobs; the worker passes opts to runLateSwap");
  // W3R1-B2: JS twin agrees with Python on pairs
  const twin2 = E1.map((id) => ({ id, code: 1 << spec.positions.indexOf("F"), salary: by.get(id).salary, team: "", opp: "", game: by.get(id).tok }));
  check(SP.lineupLegal(twin2, spec, { stack: false }) === true && SP.lineupLegal(twin2, spec) === true && SP.lineupLegal(twin2, spec, {}) === true,
    "lineupLegal: W4.1 (OA-5) pair legal with and without stack:false (= Python)");
  const over = twin2.map((p, k) => ({ ...p, salary: 8400, game: "g" + k }));
  const dupl = twin2.slice(0, 5).concat([twin2[0]]);
  check(!SP.lineupLegal(over, spec, { stack: false }) && !SP.lineupLegal(dupl, spec, { stack: false }), "lineupLegal stack:false still enforces cap and duplicates");
}

// ── F6: columns per sport ───────────────────────────────────────────────────
const ORIG = ["Slot", "Player", "Pos", "Team", "Salary", "Proj", "Own%", "Boom%", "Bust%", "Ceiling", "Floor"];
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const ts = (c) => REG.sports[c].team_sport !== false;        // App passes sportCfg.team_sport !== false
for (const c of ["NBA", "NFL", "NHL"]) check(same(lineupHeaders(ts(c)), ORIG) && showTeamFilter(ts(c)), `${c}: original lineup headers and Team filter`);
for (const c of ["MMA", "GOLF"]) check(same(lineupHeaders(ts(c)), ORIG.filter((x) => x !== "Team")) && !showTeamFilter(ts(c)), `${c}: no Team column, no Team filter`);
check(same(lineupHeaders(undefined), ORIG) && same(lineupHeaders(null), ORIG), "headers default to the team-sport list when the flag is missing");
const app = read("web/src/App.jsx");
check(/indiv&&p\.opp\?[^]*?"vs "\+p\.opp/.test(app) && /var indiv=teamSport===false;/.test(app), "App: 'vs <opponent>' only for individual sports");
check(/teams=\{sportCfg\.team_sport===false\?\[\]:/.test(app), "App: quick-filter team chips empty for individual sports");
check(/spCode==="GOLF"\?<span[^>]*>\{"Final 02:00 ET · live from 08:00 ET"\}/.test(app), "App: GOLF run-window chip (R5)");
check(!/"Opp"/.test(app), "App: no 'Opp' column header anywhere");
const b510 = process.env.ANALYST_B510_SRC;
if (b510 && existsSync(b510 + "/App.jsx")) {
  const old = readFileSync(b510 + "/App.jsx", "utf8");
  const m = old.match(/var headers=(\[[^\]]*\]);/);
  check(m && same(JSON.parse(m[1]), lineupHeaders(true)), "510ca32 App.jsx header literal equals lineupHeaders(true)");
} else console.log("skip 510ca32 static header check (ANALYST_B510_SRC not set)");

if (fails) { console.log(`${fails} FAILED`); process.exit(1); }
console.log("analyst wave3 retest-1 tests passed");
