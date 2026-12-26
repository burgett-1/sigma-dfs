// Wave 4b (JS half, B1): the MLB registry entry validates, the new-key validators
// match Python's messages, the MLB legality vectors (conformance_w4b.json) agree with
// sports.js lineupLegal, and the 5-hitter DK rule holds in bestFill (builds), the
// late-swap fill (dkOnly), sampleField and poolgen validLineup. An independent
// validator written from DK's rules checks every lineup. Node, no deps.
import { readFileSync } from "node:fs";
import * as SP from "../src/sports.js";
import * as E from "../src/engine.js";
import * as PG from "../src/poolgen.js";

const root = new URL("../../", import.meta.url);
const read = (p) => readFileSync(new URL(p, root), "utf8");
const REG = JSON.parse(read("web/src/sports/registry.json"));
const FIX = JSON.parse(read("tests/fixtures/sports/conformance_w4b.json"));
let ok = true;
const check = (c, m) => { if (!c) { ok = false; console.log("FAIL", m); } else console.log("ok  ", m); };

// ── registry ────────────────────────────────────────────────────────────────
check(SP.validateRegistry(REG).length === 0, "registry (MLB mlb-v1, max_hitters_per_team, game_type_names) validates");
const mlb = REG.sports.MLB;
check(JSON.stringify(Object.keys(mlb.kinds)) === '["classic"]' && mlb.enabled === true, "MLB is classic only (LD-1), enabled at B12");
const bad = JSON.parse(JSON.stringify(REG));
bad.sports.MLB.kinds.classic.max_hitters_per_team = -1;
bad.sports.MLB.game_type_names = { "Showdown Captain Mode": "showdown" };
const errs = SP.validateRegistry(bad);
check(errs.includes("MLB.classic: max_hitters_per_team must be a non-negative integer") &&
      errs.includes("MLB: game_type_names must map game type names to kinds"), "new-key validators (same messages as Python)");
const spec = SP.specFor(REG, "MLB", "classic");
check(spec.maxHittersPerTeam === 5 && spec.size === 10 && spec.cap === 50000, "spec: 10 slots, $50,000, max 5 hitters per team");
check(SP.specFor(REG, "NFL", "classic").maxHittersPerTeam === 0, "no other sport gets the hitter rule");

// ── the independent validator (DK rules, not the code under test) ───────────
const LABELS = ["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF"];
function dkMlbLegal(ps) {   // ps: [{id, positions: ["1B","OF"], team, game, salary}]
  if (ps.length !== 10 || new Set(ps.map((p) => p.id)).size !== 10) return false;
  if (ps.reduce((s, p) => s + p.salary, 0) > 50000) return false;
  if (new Set(ps.map((p) => p.team)).size < 2 || new Set(ps.map((p) => p.game)).size < 2) return false;
  const hc = {};
  for (const p of ps) if (!p.positions.includes("P")) { hc[p.team] = (hc[p.team] || 0) + 1; if (hc[p.team] > 5) return false; }
  const fill = (i, used) => i === 10 || LABELS.some((lab, j) => !used.has(j) && ps[i].positions.includes(lab) && fill(i + 1, new Set([...used, j])));
  return fill(0, new Set());
}

// ── conformance vectors ─────────────────────────────────────────────────────
check(JSON.stringify(FIX.slots) === JSON.stringify(spec.slots.map((s) => s.label)), "conformance slots = the registry's");
for (const c of FIX.mlb_legality) {
  const ps = c.positions.map((pos, k) => ({ id: c.ids[k], code: SP.posCodeFor(pos, spec), salary: c.salaries[k], team: c.teams[k], opp: "", game: c.games[k] }));
  const indep = dkMlbLegal(ps.map((p, k) => ({ ...p, positions: c.positions[k].split("/") })));
  check(indep === c.legal && SP.lineupLegal(ps, spec) === c.legal && SP.lineupLegal(ps, spec, { stack: false }) === c.legal, `vector: ${c.name}`);
}

// ── a synthetic slate where T0's hitters tempt a 6+ stack ───────────────────
let seed = 7;
const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
const players = [];
let did = 1000;
for (let g = 0; g < 4; g++) {
  const a = `T${2 * g}`, h = `T${2 * g + 1}`;
  for (const [team, opp] of [[a, h], [h, a]]) {
    for (const pos of ["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF", "1B/OF", "2B/SS"]) {
      const hit = pos !== "P", proj = (hit ? 14 : 18) * (team === "T0" && hit ? 2.2 : 1) * (0.7 + 0.5 * rnd());
      players.push({ name: `P${++did}`, team, opp, positions: pos.split("/"), corrGame: `${a}@${h}`, gameStart: "2099-01-01T00:00:00Z",
        proj, mean: proj, stdDev: proj * 0.8, own: 1 + 29 * rnd(), dkId: did,
        salary: hit ? 100 * Math.floor(30 + 30 * rnd()) : 100 * Math.floor(60 + 50 * rnd()) });
    }
  }
}
const sim = E.buildSim(players, Date.parse("2027-04-10T15:00:00Z"), spec);
const asDk = (lu) => lu.map((p) => ({ id: players[p].dkId, positions: players[p].positions, team: players[p].team, game: sim.game[p], salary: players[p].salary }));
const open = E.slotsFor("classic", spec);
const X = E.sampleScores(sim, 40, E.rngFrom(11));
const P = players.length;
let built = 0, legalBuilt = 0, tempting = 0;
for (let s = 0; s < 40; s++) {
  const score = Float64Array.from(X.subarray(s * P, (s + 1) * P));
  const top = [...score.keys()].sort((x, y) => score[y] - score[x]).slice(0, 12).filter((p) => !players[p].positions.includes("P"));
  const tc = {}; top.forEach((p) => { tc[players[p].team] = (tc[players[p].team] || 0) + 1; });
  if (Math.max(...Object.values(tc)) > 5) tempting++;
  const lu = E.bestFill(score, sim, players, [], open, {});
  if (!lu) continue;
  built++;
  if (dkMlbLegal(asDk(lu))) legalBuilt++;
}
check(tempting > 0 && built >= 38 && legalBuilt === built, `bestFill builds obey the 5-hitter cap (${legalBuilt}/${built} legal; ${tempting} draws tempt a 6-stack)`);

// late swap: 5 T0 hitters locked in, the fill (dkOnly, stack:false) must not add a 6th
const t0h = players.map((p, i) => i).filter((i) => players[i].team === "T0" && !players[i].positions.includes("P"));
const lockSlots = ["C", "1B", "2B", "3B", "SS"];
const fixed = lockSlots.map((lab) => {
  const slot = open.find((s) => s.label === lab);
  const p = t0h.find((i) => players[i].positions.includes(lab) && players[i].positions.length === 1);
  return { slot, p };
});
const rest = open.filter((s) => !lockSlots.includes(s.label));
let swaps = 0, swapLegal = 0;
for (let s = 0; s < 20; s++) {
  const score = Float64Array.from(X.subarray(s * P, (s + 1) * P));
  const fill = E.bestFill(score, sim, players, fixed, rest, { stack: false, dkOnly: true });
  if (!fill) continue;
  swaps++;
  if (dkMlbLegal(asDk(fixed.map((f) => f.p).concat(fill)))) swapLegal++;
}
check(swaps >= 18 && swapLegal === swaps, `late-swap fill (dkOnly) keeps the cap with 5 locked T0 hitters (${swapLegal}/${swaps})`);

// field
const field = E.sampleField(sim, players, "classic", 300, E.rngFrom(5), spec);
check(field.length >= 285 && field.every((lu) => dkMlbLegal(asDk(lu.map(([p]) => p)))), `sampleField: ${field.length} lineups, all DK-legal`);

// poolgen's validLineup rejects a 6-hitter lineup (rulesOk)
const six = [...players.keys()].filter((i) => players[i].team === "T0" && players[i].positions.includes("P")).slice(0, 2)
  .concat(["C", "1B", "2B", "3B", "SS", "OF"].map((lab) => t0h.find((i) => players[i].positions.includes(lab) && players[i].positions.length === 1)))
  .concat(players.map((p, i) => i).filter((i) => players[i].team === "T3" && players[i].positions[0] === "OF").slice(0, 2));
check(six.length === 10 && !E.rulesOk(six, sim) && !E.rulesOk(six, sim, { stack: false, dkOnly: true }), "rulesOk rejects 6 hitters from one team (builds and dkOnly)");
check(!PG.validLineup(six, players, sim, open, { min_salary: 0 }, spec), "poolgen validLineup rejects it");
const five = six.slice(0, 7).concat(players.map((p, i) => i).filter((i) => players[i].team === "T3" && players[i].positions[0] === "OF").slice(0, 3));
check(E.rulesOk(five, sim, { stack: false }) && E.hittersOk(five, sim), "5 hitters + their 2 pitchers is allowed");


// ── B8: build preferences (AC17, JS half) ───────────────────────────────────
{
  const isP = (p) => players[p].positions.includes("P");
  let nb = 0, st4 = 0, vsOwn = 0;
  for (let s = 0; s < 40; s++) {
    const score = Float64Array.from(X.subarray(s * P, (s + 1) * P));
    const lu = E.bestFill(score, sim, players, [], open, {});
    if (!lu) continue;
    nb++;
    const tc = {};
    lu.filter((p) => !isP(p)).forEach((p) => { tc[players[p].team] = (tc[players[p].team] || 0) + 1; });
    if (Math.max(...Object.values(tc)) >= 4) st4++;
    const pt = new Set(lu.filter(isP).map((p) => players[p].team));
    if (lu.some((p) => !isP(p) && pt.has(players[p].opp))) vsOwn++;
  }
  check(nb >= 38 && st4 / nb >= 0.9 && vsOwn === 0, `builds: primary stack >= 4 in ${st4}/${nb}, hitter vs own P ${vsOwn}`);
  // late swap: a locked T1 pitcher facing 5 locked T0 hitters is DK-legal and must still fill
  const pSlot = open.find((s) => s.label === "P");
  const t1p = players.map((p, i) => i).find((i) => players[i].team === "T1" && isP(i));
  const fixed2 = fixed.concat([{ slot: pSlot, p: t1p }]);
  const rest2 = rest.filter((s) => s !== pSlot);
  let f2 = 0, f2legal = 0;
  for (let s = 0; s < 10; s++) {
    const score = Float64Array.from(X.subarray(s * P, (s + 1) * P));
    const fill = E.bestFill(score, sim, players, fixed2, rest2, { stack: false, dkOnly: true });
    if (!fill) continue;
    f2++;
    if (dkMlbLegal(asDk(fixed2.map((f) => f.p).concat(fill)))) f2legal++;
  }
  check(f2 >= 9 && f2legal === f2, `late swap fills around a locked hitter-vs-own-P pair (DK rules only, ${f2legal}/${f2})`);
}

// ── B8: stack-template field (AC16, JS half): legal, shares within 3 points, fill >= 95% ──
{
  const tpl = spec.fieldStackTemplates;
  const n = 3000, f = E.sampleField(sim, players, "classic", n, E.rngFrom(21), spec);
  const got = {};
  for (const lu of f) { const k = E.templateSignature(lu.map(([p]) => p), sim); got[k] = (got[k] || 0) + 1 / f.length; }
  const worst = Math.max(...Object.keys(tpl).map((k) => Math.abs((got[k] || 0) - tpl[k])));
  const legal = f.every((lu) => dkMlbLegal(asDk(lu.map(([p]) => p))));
  check(tpl && f.length >= 0.95 * n && legal && Object.keys(got).every((k) => k in tpl) && worst <= 0.03,
    `template field: fill ${(f.length / n).toFixed(3)}, legal ${legal}, worst share diff ${worst.toFixed(4)}`);
}

// ── B7: game_void parity on the MLB scenario bank (AC14, JS half) ──────────
{
  const { decodeBank } = await import("../src/datautil.js");
  const doc = JSON.parse(read("tests/fixtures/mlb/bank_void.json"));
  const bank = decodeBank(doc);
  check(bank && bank.K === 1000 && bank.players.length === 24, "MLB bank fixture decodes (K 1000, 24 players)");
  const players = doc.players.map((id) => ({ dkId: id }));
  const sim = E.attachBank({ P: players.length }, players, bank);
  const n = 100000;
  const out = E.sampleScores(sim, n, E.rngFrom(7), {});
  const games = {};
  doc.players.forEach((id, i) => { (games[doc.games[String(id)]] ||= []).push(i); });
  let together = true;
  for (const [pk, cols] of Object.entries(games)) {
    let v = 0;
    for (let s = 0; s < n; s++) {
      const zero = cols.every((i) => out[s * players.length + i] === 0);
      if (zero) v++;
    }
    const rate = v / n, ppd = doc.ppd[pk];
    check(Math.abs(rate - ppd) <= 0.005, `game ${pk}: void rate ${rate.toFixed(4)} vs PPD ${ppd} (within 0.005; Python checks the same bank)`);
  }
  // voided rows: every player of the game is 0 at once (rows of the bank, not draws)
  for (const cols of Object.values(games)) {
    for (let r = 0; r < bank.K; r++) {
      const z = cols.filter((i) => bank.rows[r * bank.players.length + i] === 0).length;
      const sp = cols.some((i) => bank.rows[r * bank.players.length + i] !== 0);
      if (z === cols.length) continue;
      if (!sp) together = false;
    }
  }
  check(together, "voided players all score 0 together (no partial-zero game rows)");
}

// ── A4B-7: the two MLB rows in the in-app rules check; every other sport unchanged ──
{
  const RC = await import("../src/rulescheck.js");
  const W4 = JSON.parse(read("tests/fixtures/sports/conformance_w4.json")).registry_snapshot;
  for (const [code, snap] of Object.entries(FIX.rules_rows)) {
    const s = REG.sports[code], h = await RC.rulesHash(s);
    const js = RC.rows(s).map((r) => [r.group, r.item, r.path, r.display]);
    check(h === snap.hash && JSON.stringify(js) === JSON.stringify(snap.rows),
      `${code}: JS rules rows = Python rulecheck rows (${js.length}), hash ${h.slice(0, 8)}`);
    if (code !== "MLB")
      check(h === W4[code].hash && JSON.stringify(js) === JSON.stringify(W4[code].rows),
        `${code}: rows and hash identical to the Wave 4a snapshot`);
  }
  const paths = RC.rows(REG.sports.MLB).map((r) => r.path);
  check(paths.includes("kinds.classic.max_hitters_per_team") && paths.includes("game_type_names"),
    "MLB: the 5-hitter row and the game-types-by-name row are in the panel");
  // byte-identity against the feb8041b module (local baseline copy only; absent on CI)
  const base = new URL("data/.devcache/baselines/feb8041b/src/web/src/rulescheck.js", root);
  const { existsSync } = await import("node:fs");
  if (existsSync(base)) {
    const OLD = await import(base.href);
    let same = true;
    for (const code of Object.keys(REG.sports).filter((c) => c !== "MLB")) {
      const a = JSON.stringify(OLD.rows(REG.sports[code])), b = JSON.stringify(RC.rows(REG.sports[code]));
      if (a !== b || (await OLD.rulesHash(REG.sports[code])) !== (await RC.rulesHash(REG.sports[code]))) same = false;
    }
    check(same, "every non-MLB sport: full row objects and hash byte-identical to feb8041b's rulescheck.js");
  } else console.log("skip feb8041b byte-identity (local baseline copy absent)");
}

// ── W4b-6 (Critic C4B-1, C4B-2): the MLB labels and the history gate in the UI ──
{
  const app = read("web/src/App.jsx"), ins = read("web/src/insights.jsx");
  check(JSON.stringify(mlb.ui.badges) === JSON.stringify(["First season: small edge over trailing averages",
    "Ownership in-sample: recalibrate on March exports"]), "C4B-2: MLB ui.badges (AC18, AC15 labels)");
  check(app.includes("(sportCfg.ui&&sportCfg.ui.badges)||[]") && mlb.scoring.verified === false,
    "C4B-2: rendered by the existing header badge path; scoring stays unverified");
  check(app.includes('ch("mk",typeof mk==="string"&&mk?mk:"model totals (no market)"'), "the 'model totals (no market)' chip is kept");
  check(/function SportAccuracy[\s\S]*audit\.sport === "MLB" && audit\.note \? "MLB model accuracy"[\s\S]*text=\{audit\.note/.test(ins),
    "C4B-2: the Accuracy tab shows MLB's audit note instead of 'not available yet'");
  check(app.includes('m.modelled===false&&m.note?ch("nm",m.note'), "C4B-1: the MLB header shows 'Not modelled (history building: n%)'");
  // W4b-7 (A4BS-1): the same chip shows the runner's budget note verbatim; its tooltip names the backfill
  check(app.includes("95% in its history and their backfill (Savant, handedness, postponement table) is done"), "A4BS-1: the MLB gate chip tooltip names the backfill");
  const others = Object.keys(REG.sports).filter((c) => c !== "MLB" && REG.sports[c].ui && REG.sports[c].ui.badges);
  check(others.every((c) => !REG.sports[c].ui.badges.some((b) => b.includes("First season") || b.includes("in-sample"))),
    "no other sport gets the MLB badges");
}

if (!ok) { console.log("wave4b: FAILED"); process.exit(1); }
console.log("wave4b: all checks passed");
