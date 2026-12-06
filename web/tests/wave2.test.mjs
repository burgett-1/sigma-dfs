// Wave 2 (JS half): the NHL/CFB conformance fixture shared with
// tests/test_wave2_framework.py, registry validation of the new keys, attribute-
// scope factor sims, N2 / N4 / R7 helpers. Node, no deps.
import { readFileSync } from "node:fs";
import * as SP from "../src/sports.js";
import * as E from "../src/engine.js";
import { sportsIndexOutcome, debounce } from "../src/datautil.js";

const root = new URL("../../", import.meta.url);
const read = (p) => readFileSync(new URL(p, root), "utf8");
const REG = JSON.parse(read("web/src/sports/registry.json"));
const FIX = JSON.parse(read("tests/fixtures/nhl/conformance_w2.json"));
let ok = true;
const check = (c, m) => { if (!c) { ok = false; console.log("FAIL", m); } else console.log("ok  ", m); };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// ── registry ────────────────────────────────────────────────────────────────
check(SP.validateRegistry(REG).length === 0, "registry (NHL, CFB, NFL switches) validates");
for (const c of FIX.malformed_mutations) {
  const reg = JSON.parse(JSON.stringify(REG));
  let node = reg.sports[c.sport];
  for (const k of c.path.slice(0, -1)) { if (node[k] === undefined) node[k] = {}; node = node[k]; }
  node[c.path[c.path.length - 1]] = c.value;
  check(SP.validateRegistry(reg).length > 0, "rejects: " + c.label);
}

// ── conformance ─────────────────────────────────────────────────────────────
let el = 0;
for (const c of FIX.eligibility) {
  const r = SP.eligibility(c.roster_position, c.position, SP.specFor(REG, c.sport, c.kind));
  if (same(r ? r.slots : null, c.slots)) el++; else console.log("  eligibility mismatch", c, r);
}
check(el === FIX.eligibility.length, `NHL/CFB eligibility ${el}/${FIX.eligibility.length}`);
let lg = 0;
for (const c of FIX.legality) {
  const sp = SP.specFor(REG, c.sport, c.kind);
  const players = c.players.map((p) => ({ ...p, code: SP.posCodeFor(p.pos, sp), cptSalary: p.cpt_salary }));
  if (SP.lineupLegal(players, sp) === c.legal) lg++; else console.log("  legality mismatch", c.label);
}
check(lg === FIX.legality.length, `NHL/CFB legality ${lg}/${FIX.legality.length}`);
for (const c of FIX.implied_corr) {
  const M = SP.impliedCorr(c.players, SP.specFor(REG, c.sport, "classic"));
  let d = 0;
  c.matrix.forEach((row, i) => row.forEach((v, j) => { d = Math.max(d, Math.abs(v - M[i][j])); }));
  check(d <= c.tol, `implied matrix ${c.sport} ${c.label} (max diff ${d.toExponential(1)})`);
}

// ── attribute-scope factors: 20k JS sims ────────────────────────────────────
{
  const c = FIX.implied_corr[0];
  const { rows, idio, keys } = SP.factorLoadings(c.players, SP.specFor(REG, "NHL", "classic").corr);
  const n = 20000, P = c.players.length, K = keys.length, rng = E.rngFrom(5);
  const gauss = () => { let u = 0, v = 0; while (u === 0) u = rng(); v = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const Z = new Float64Array(n * P);
  for (let s = 0; s < n; s++) {
    const F = Array.from({ length: K }, gauss);
    for (let i = 0; i < P; i++) {
      let z = idio[i] * gauss();
      for (const [k, l] of rows[i]) z += l * F[k];
      Z[s * P + i] = z;
    }
  }
  const rho = (a, b) => {
    let sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (let s = 0; s < n; s++) { const x = Z[s * P + a], y = Z[s * P + b]; sa += x; sb += y; saa += x * x; sbb += y * y; sab += x * y; }
    const ma = sa / n, mb = sb / n;
    return (sab / n - ma * mb) / Math.sqrt((saa / n - ma * ma) * (sbb / n - mb * mb));
  };
  for (const [label, a, b] of [["linemates", 0, 1], ["pp mates", 0, 3], ["different line", 0, 2],
    ["G vs opposing skater", 6, 0], ["cross-game", 0, 7]]) {
    const e = rho(a, b);
    check(Math.abs(e - c.matrix[a][b]) <= 0.04, `${label}: empirical ${e.toFixed(3)} vs implied ${c.matrix[a][b].toFixed(3)}`);
  }
  // fold_into keeps the sum of squares for a player without a line
  const p0 = { ...c.players[0] }, p1 = { ...c.players[0], line: "" };
  const L = SP.factorLoadings([p0, p1], SP.specFor(REG, "NHL", "classic").corr).rows.map((r) => r.reduce((s, [, l]) => s + l * l, 0));
  check(Math.abs(L[0] - L[1]) < 1e-12, "fold_into preserves the sum of squared loadings");
}

// ── N2: sports.json outcomes ────────────────────────────────────────────────
const good = JSON.stringify({ sports: [{ code: "NBA" }, { code: "NFL" }] });
check(sportsIndexOutcome(0, "").kind === "keep", "N2 network error keeps the current sport");
check(sportsIndexOutcome(503, "").kind === "keep" && sportsIndexOutcome(500, "x").kind === "keep", "N2 5xx keeps");
check(sportsIndexOutcome(408, "").kind === "keep", "N2 timeout keeps");
check(sportsIndexOutcome(404, "").kind === "absent", "N2 404 is absent");
check(sportsIndexOutcome(200, "{not json").kind === "absent", "N2 malformed JSON is absent");
check(sportsIndexOutcome(200, JSON.stringify({ nope: 1 })).kind === "absent", "N2 schema-invalid body is absent");
check(sportsIndexOutcome(200, good).kind === "ok", "N2 good body is ok");

// ── R7: 5 presses within 250 ms -> one fetch cycle ──────────────────────────
{
  let t = 0, timers = [], fired = 0;
  const setT = (fn, ms) => { const h = { at: t + ms, fn, live: true }; timers.push(h); return h; };
  const clearT = (h) => { h.live = false; };
  const d = debounce(() => { fired++; }, 250, setT, clearT);
  for (let k = 0; k < 5; k++) { d("NFL"); t += 40; }
  t += 300;
  for (const h of timers) if (h.live && h.at <= t) { h.live = false; h.fn(); }
  check(fired === 1, `R7 five presses within 250 ms -> ${fired} switch`);
}

// ── N4: fee 0 gives finite ev / roi ─────────────────────────────────────────
{
  const pos = [["PG"], ["SG"], ["SF"], ["PF"], ["C"], ["PG", "SG"], ["SF", "PF"], ["PF", "C"], ["SG", "SF"], ["C"]];
  const sal = [10400, 8200, 8800, 7000, 8000, 5200, 4600, 3900, 3400, 3000];
  const teams = ["BOS", "LAL", "GSW", "NYK"], players = [], r = E.rngFrom(3);
  for (let t = 0; t < 4; t++) for (let i = 0; i < 10; i++) {
    const proj = sal[i] / 1000 * (4 + r());
    players.push({ name: teams[t] + i, team: teams[t], opp: teams[t ^ 1], positions: pos[i], salary: sal[i], proj, stdDev: proj * 0.3,
      own: 5 + r() * 20, dkId: 100 + players.length, gameStart: "2099-01-01T00:00:00Z" });
  }
  const sim = E.buildSim(players, Date.parse("2026-01-01T00:00:00Z"));
  const score = Float64Array.from(players.map((p) => p.proj));
  const lu = E.bestFill(score, sim, players, [], E.CLASSIC_SLOTS, {}).map((p) => [p, 1]);
  const res = E.simulateContest(sim, players, [lu], { sims: 500, fieldSize: 200, entryFee: 0, kind: "classic" });
  check(Number.isFinite(res[0].ev) && Number.isFinite(res[0].roi) && res[0].ev === 0 && res[0].roi === 0, "N4 entryFee 0 -> ev = roi = 0");
}

// ── NHL engine rules ─────────────────────────────────────────────────────────
{
  const spec = SP.specFor(REG, "NHL", "classic");
  check(same(spec.slots.map((s) => s.label), ["C", "C", "W", "W", "W", "D", "D", "G", "UTIL"]), "NHL classic slots");
  check(spec.aliases && spec.aliases.LW === "W" && spec.aliases.RW === "W", "NHL LW/RW alias to W");
  const cfb = SP.specFor(REG, "CFB", "classic");
  check(same(cfb.slots.map((s) => s.label), ["QB", "RB", "RB", "WR", "WR", "WR", "FLEX", "S-FLEX"]), "CFB classic slots");
}

// ── F2: field v2 draws the captain by published cptOwn (not own) ─────────────
{
  const spec = { ...SP.specFor(REG, "NFL", "showdown"), fieldVersion: 2 };
  const ps = [];
  for (const [t, o] of [["AAA", "BBB"], ["BBB", "AAA"]]) for (let i = 0; i < 8; i++) {
    const proj = 20 - i * 2;
    ps.push({ name: t + i, team: t, opp: o, positions: [i === 0 ? "QB" : i < 3 ? "RB" : "WR"], salary: 4000 + (8 - i) * 900,
      cptSalary: Math.round((4000 + (8 - i) * 900) * 1.5), dkId: ps.length + 1, cptId: 500 + ps.length, proj, stdDev: proj * 0.4,
      own: 40 - i * 4, gameStart: "2099-01-01T00:00:00Z" });
  }
  const withCpt = ps.map((p, i) => ({ ...p, cptOwn: i === 7 ? 60 : 40 / 15 }));      // captain ownership on a cheap WR
  const sim = E.buildSim(withCpt, Date.parse("2026-11-26T15:00:00Z"), spec);
  const count = (players) => {
    const f = E.sampleField(sim, players, "showdown", 400, E.rngFrom(9), spec);
    return f.filter((lu) => lu[0][0] === 7).length / f.length;
  };
  const a = count(withCpt), b = count(ps);
  check(a > 0.4 && a > b + 0.2, `F2 captain drawn by cptOwn (${(a * 100).toFixed(0)}% vs own-only ${(b * 100).toFixed(0)}%)`);
}

if (!ok) { console.log("\nwave2 tests FAILED"); process.exit(1); }
console.log("\nwave2 tests passed");
