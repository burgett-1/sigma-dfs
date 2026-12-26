// Wave 3 (JS half): the MMA / GOLF conformance fixture shared with
// tests/test_wave3_framework.py, validators, the scenario bank decoder and
// sampler, and the MMA opponent rule in bestFill / sampleField / poolgen.
// Node, no deps.
import { readFileSync } from "node:fs";
import * as SP from "../src/sports.js";
import * as E from "../src/engine.js";
import * as PG from "../src/poolgen.js";
import { decodeBank, lineupHeaders, showTeamFilter } from "../src/datautil.js";

const root = new URL("../../", import.meta.url);
const read = (p) => readFileSync(new URL(p, root), "utf8");
const REG = JSON.parse(read("web/src/sports/registry.json"));
const FIX = JSON.parse(read("tests/fixtures/sports/conformance_w3.json"));
let ok = true;
const check = (c, m) => { if (!c) { ok = false; console.log("FAIL", m); } else console.log("ok  ", m); };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

check(SP.validateRegistry(REG).length === 0, "registry (MMA, GOLF, NFL W3 switches, CFB collect_only) validates");
for (const c of FIX.malformed_mutations) {
  const reg = JSON.parse(JSON.stringify(REG));
  let node = reg.sports[c.sport];
  for (const k of c.path.slice(0, -1)) { if (node[k] === undefined) node[k] = {}; node = node[k]; }
  node[c.path[c.path.length - 1]] = c.value;
  check(SP.validateRegistry(reg).length > 0, "rejects: " + c.label);
}

let el = 0;
for (const c of FIX.eligibility) {
  const r = SP.eligibility(c.roster_position, c.position, SP.specFor(REG, c.sport, c.kind));
  if (same(r ? r.slots : null, c.slots)) el++; else console.log("  eligibility mismatch", c, r);
}
check(el === FIX.eligibility.length, `MMA/GOLF eligibility ${el}/${FIX.eligibility.length}`);
let lg = 0;
for (const c of FIX.legality) {
  const sp0 = SP.specFor(REG, c.sport, c.kind);
  const sp = c.sport === "MMA" ? { ...sp0, maxPerGame: 1 } : sp0;   // W4.1: W3 build-mode vectors run under legacy_overlay_a6af804 (superseded in conformance_w4.json)
  const players = c.players.map((p) => ({ ...p, code: SP.posCodeFor(p.pos, sp) }));
  if (SP.lineupLegal(players, sp) === c.legal) lg++; else console.log("  legality mismatch", c.label);
}
check(lg === FIX.legality.length, `MMA/GOLF legality ${lg}/${FIX.legality.length}`);

// ── bank decoder: identical to the Python decode of the fixture vector ───────
const b = decodeBank(FIX.bank.doc);
const rowsOut = [];
for (let k = 0; k < b.K; k++) rowsOut.push(Array.from(b.rows.slice(k * b.players.length, (k + 1) * b.players.length)).map((v) => Math.round(v * 10) / 10));
check(same(rowsOut, FIX.bank.expected), "bank decode == Python decode (fixture vector)");
check(decodeBank({ ...FIX.bank.doc, K: 99 }) === null && decodeBank({ version: 2 }) === null, "malformed banks rejected");

// ── MMA: players from the fixture CSV (A@B bouts), bank sampling, opponent rule ─
function players(text) {
  const lines = text.trim().split("\n"), h = lines[0].split(",");
  const col = (r, k) => r[h.indexOf(k)];
  return lines.slice(1).map((line) => {
    const r = line.split(",");
    const proj = Number(col(r, "AvgPointsPerGame"));
    return { name: col(r, "Name"), team: col(r, "Name"), opp: "", positions: [col(r, "Position")],
      corrGame: col(r, "Game Info").split(" ")[0], gameStart: "2099-01-01T00:00:00Z", proj, mean: proj, stdDev: proj * 0.6,
      own: 25, dkId: Number(col(r, "ID")), salary: Number(col(r, "Salary")) };
  });
}
const mspec = SP.specFor(REG, "MMA", "classic");
const mma = players(read("tests/fixtures/mma/dk_classic.csv"));
const sim = E.buildSim(mma, Date.parse("2026-12-10T15:00:00Z"), mspec);
const bout = (p) => sim.game[p];
// a synthetic bank: each bout has exactly one winner per row
const K = 400, P = mma.length, rows = new Float32Array(K * P), rng = E.rngFrom(3);
for (let k = 0; k < K; k++) for (let i = 0; i < P; i += 2) {
  const a = rng() < 0.5, w = 60 + 80 * rng(), l = 30 * rng();
  rows[k * P + i] = a ? w : l; rows[k * P + i + 1] = a ? l : w;
}
E.attachBank(sim, mma, { players: mma.map((p) => p.dkId), K, rows });
const X = E.sampleScores(sim, 300, E.rngFrom(4));
let exclusive = true;
for (let s = 0; s < 300; s++) for (let i = 0; i < P; i += 2) if ((X[s * P + i] >= 60) === (X[s * P + i + 1] >= 60)) exclusive = false;
check(exclusive, "bank sampling keeps whole rows (one winner per bout)");
let pairFree = true, filled = 0, legal = 0;
for (let s = 0; s < 100; s++) {
  const score = Float64Array.from(X.subarray(s * P, (s + 1) * P));
  const lu = E.bestFill(score, sim, mma, [], E.slotsFor("classic", mspec), {});
  if (!lu) continue;
  filled++;
  // LD-4 (Critic 4a follow-up 4): DK-legal = 6 distinct fighters within the $50,000 cap (pairs allowed, W4.1)
  if (lu.length === 6 && new Set(lu).size === 6 && lu.reduce((t, i) => t + mma[i].salary, 0) <= 50000) legal++;
  if (new Set(lu.map(bout)).size !== lu.length) pairFree = false;
}
check(filled > 90 && legal === filled, `bestFill fills DK-legal lineups (${filled}/100 filled, ${legal} legal; W4.1: pairs allowed, pair-free ${pairFree})`);
const field = E.sampleField(sim, mma, "classic", 300, E.rngFrom(5), mspec);
{ const f2 = E.sampleField(sim, mma, "classic", 2000, E.rngFrom(5), mspec);
  const pr = f2.filter((lu) => new Set(lu.map(([p]) => bout(p))).size < 6).length / Math.max(f2.length, 1);
  check(f2.length >= 2000 && f2.every((lu) => new Set(lu.map(([p]) => p)).size === 6 && lu.reduce((s, [p]) => s + mma[p].salary, 0) <= 50000) && pr >= 0.01 && pr <= 0.05,
    `sampleField: ${f2.length} DK-legal, opponent pair rate ${(100 * pr).toFixed(1)}% (W4.1 R3: 1-5%)`); }
const pool = PG.generatePool(mma, { kind: "classic", spec: mspec, lineups: 30, sims: 300, fieldSample: 200, seed: 2,
  now: Date.parse("2026-12-10T15:00:00Z"), bank: { players: mma.map((p) => p.dkId), K, rows } });
const byId = new Map(mma.map((p, i) => [p.dkId, i]));
check(pool.lineups.length > 0 && pool.lineups.every((l) => new Set(l.ids).size === 6 && l.ids.reduce((s, id) => s + mma[byId.get(id)].salary, 0) <= 50000),
  `poolgen: ${pool.lineups.length} lineups, DK-legal (W4.1: pairs allowed)`);

// ── F3: MMA late swap applies DK rules only (an entry may hold both fighters of a bout) ─
{
  const LS = await import("../src/lateswap.js");
  const now = Date.parse("2026-12-12T23:30:00Z");
  // bouts 0-2 started (locked), the rest not
  const live = mma.map((p, i) => ({ ...p, gameStart: i < 6 ? "2026-12-12T23:00:00Z" : "2026-12-13T03:00:00Z",
    liveFP: i < 6 ? 20 : null, progress: i < 6 ? 0.3 : null }));
  const ids = live.map((p) => p.dkId);
  const name = (i) => `${live[i].name} (${ids[i]})`;
  const hdr = ["Entry ID", "Contest Name", "Contest ID", "Entry Fee", "F", "F", "F", "F", "F", "F"].join(",");
  const rowA = ["1", "GPP", "9", "$5", name(0), name(1), name(6), name(8), name(10), name(12)].join(",");   // locked pair 0/1
  const rowB = ["2", "GPP", "9", "$5", name(2), name(6), name(7), name(9), name(11), name(13)].join(",");  // open pair 6/7
  const doc = LS.parseEntries(hdr + "\n" + rowA + "\n" + rowB, [mspec]);
  const res = LS.runLateSwap(live, doc, { now, spec: mspec, sims: 300, fieldSize: 2000, entryFee: 5, candidateSims: 30 });
  const ok1 = res.entries.length === 2 && res.entries.every((e) => e.after && e.after.players.length === 6);
  const legalDK = (pl) => new Set(pl).size === 6 && pl.reduce((s, p) => s + live[p].salary, 0) <= 50000;
  const a = res.entries[0].after.players;
  check(ok1 && a.includes(0) && a.includes(1) && res.entries.every((e) => legalDK(e.after.players)),
    "late swap keeps a locked opponent pair and fills legally under DK rules");
  const b = res.entries[1];
  check(b.after && b.openSlots === 5 && legalDK(b.after.players), "late swap with an open opponent pair returns a DK-legal lineup");
}

// ── W3R1-B1: late swap samples the slate's scenario bank (MMA opponents anticorrelated) ─
{
  const LS = await import("../src/lateswap.js");
  const bank = decodeBank(JSON.parse(read("tests/fixtures/mma/bank_980001.json")));   // the pipeline's bank for this fixture
  const now = Date.parse("2026-12-12T23:30:00Z");
  const live = mma.map((p, i) => ({ ...p, gameStart: i < 6 ? "2026-12-12T23:00:00Z" : "2026-12-13T03:00:00Z",
    liveFP: i < 6 ? 20 : null, progress: i < 6 ? 0.3 : null }));
  const oppCorr = (X, n) => {             // mean opponent correlation over the 12 bouts (fighters i, i+1)
    const cs = [];
    for (let i = 0; i < P; i += 2) {
      let sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
      for (let s = 0; s < n; s++) { const a = X[s * P + i], c = X[s * P + i + 1]; sa += a; sb += c; saa += a * a; sbb += c * c; sab += a * c; }
      const ma = sa / n, mb = sb / n;
      cs.push((sab / n - ma * mb) / Math.sqrt((saa / n - ma * ma) * (sbb / n - mb * mb)));
    }
    return cs.reduce((x, y) => x + y, 0) / cs.length;
  };
  const rBank = oppCorr(bank.rows, bank.K);
  const rSwap = oppCorr(E.sampleScores(LS.lateSwapSim(live, { now, spec: mspec, bank }), 4000, E.rngFrom(5)), 4000);
  const rNone = oppCorr(E.sampleScores(LS.lateSwapSim(live, { now, spec: mspec }), 4000, E.rngFrom(5)), 4000);
  check(rBank < -0.3 && rSwap < -0.3 && Math.abs(rSwap - rBank) < 0.05,
    `late-swap sim opponent correlation ${rSwap.toFixed(3)} matches the bank ${rBank.toFixed(3)} (without the bank: ${rNone.toFixed(3)})`);
  const ids = live.map((p) => p.dkId), name = (i) => `${live[i].name} (${ids[i]})`;
  const hdr = ["Entry ID", "Contest Name", "Contest ID", "Entry Fee", "F", "F", "F", "F", "F", "F"].join(",");
  const ents = [[0, 2, 6, 8, 10, 12], [1, 3, 7, 9, 11, 13], [0, 3, 4, 12, 16, 20], [2, 6, 9, 15, 17, 20], [5, 7, 8, 11, 21, 22]];
  const pairs = (pl) => { const c = {}; pl.forEach((p) => { c[bout(p)] = (c[bout(p)] || 0) + 1; }); return Object.values(c).filter((n) => n > 1).length; };
  const legalDK = (pl) => new Set(pl).size === 6 && pl.reduce((s, p) => s + live[p].salary, 0) <= 50000;
  check(ents.every((e) => legalDK(e) && pairs(e) === 0), "B1 entries: DK-legal, no opponent pairs before the swap");
  const text = hdr + "\n" + ents.map((e, k) => [String(k + 1), "GPP", "9", "$5", ...e.map(name)].join(",")).join("\n");
  const run = (b) => LS.runLateSwap(live, LS.parseEntries(text, [mspec]), { now, spec: mspec, sims: 400, fieldSize: 2000,
    entryFee: 5, candidateSims: 60, bank: b || undefined }).entries.map((e) => e.after && e.after.players);
  const withBank = run(bank), noBank = run(null);
  const gained = (afters) => afters.filter((a) => a && pairs(a) > 0).length;
  check(withBank.every((a) => a && legalDK(a)) && gained(withBank) === 0,
    `late swap with the bank adds no opponent pairs (0 of 5; independent-opponent sim would add ${gained(noBank)})`);
}

check(/type === "lateswap"\) && payload/.test(read("web/src/tools.jsx")), "worker hook sends the active bank with lateswap jobs");

// ── W3R1-B2: sports.lineupLegal(stack:false) is DK's own rules (pairs allowed), like slots.lineup_legal ─
{
  const lp = (i) => ({ id: mma[i].dkId, code: 1, salary: mma[i].salary, team: mma[i].team, opp: "", game: bout(i) });
  const pair = [0, 1, 2, 4, 6, 8].map(lp), clean = [0, 2, 4, 6, 8, 10].map(lp);
  const cap = { ...pair[1], salary: 40000 };
  check(SP.lineupLegal(pair, mspec, { stack: false }) && SP.lineupLegal(pair, mspec) && !SP.lineupLegal(pair, { ...mspec, maxPerGame: 1 }) && SP.lineupLegal(clean, mspec) &&
    !SP.lineupLegal([pair[0], cap, ...pair.slice(2)], mspec, { stack: false }) && !SP.lineupLegal([pair[0], pair[0], ...pair.slice(2)], mspec, { stack: false }),
    "lineupLegal: opponent pair legal (W4.1 OA-5), rejected only under the legacy max_per_game 1; cap and duplicates still checked");
}

// ── GOLF: 6 G, cap, no team rules ───────────────────────────────────────────
const gspec = SP.specFor(REG, "GOLF", "classic");
const golf = players(read("tests/fixtures/golf/dk_classic.csv"));
const gsim = E.buildSim(golf, Date.parse("2027-01-13T15:00:00Z"), gspec);
const gscore = Float64Array.from(golf.map((p) => p.proj));
const glu = E.bestFill(gscore, gsim, golf, [], E.slotsFor("classic", gspec), {});
check(glu && glu.length === 6 && glu.reduce((s, p) => s + golf[p].salary, 0) <= 50000, "golf bestFill: 6 golfers under the cap");
check(gspec.teamSport === false && mspec.maxPerGame === 0 && mspec.fieldPairRate === 0.025 && gspec.maxPerGame === 0 && gspec.fieldPairRate === 0, "spec flags (teamSport, maxPerGame, W4.1 fieldPairRate)");

// ── F6: columns per sport (team_sport:false hides Team and the Team filter) ───
const ts = (code) => REG.sports[code].team_sport !== false;
check(same(lineupHeaders(ts("NBA")), ["Slot", "Player", "Pos", "Team", "Salary", "Proj", "Own%", "Boom%", "Bust%", "Ceiling", "Floor"]) &&
  same(lineupHeaders(ts("NFL")), lineupHeaders(ts("NHL"))) && same(lineupHeaders(ts("NFL")), lineupHeaders(true)),
  "team sports keep the Team column");
check(!lineupHeaders(ts("MMA")).includes("Team") && !lineupHeaders(ts("GOLF")).includes("Team") && lineupHeaders(ts("MMA")).length === 10,
  "MMA / GOLF drop the Team column");
check(showTeamFilter(ts("NFL")) && !showTeamFilter(ts("MMA")) && !showTeamFilter(ts("GOLF")), "Team filter hidden for individual sports");

if (!ok) { console.log("\nwave3 tests FAILED"); process.exit(1); }
console.log("\nwave3 tests passed");
