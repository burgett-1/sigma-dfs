// Analyst, Wave 4b (MLB classic, JS half). Adversarial DK-legality vectors for every
// browser path (bestFill builds, the real runLateSwap, sampleField, generatePool), written
// against an independent validator from DK's rules: 10 slots by eligibility, <= $50,000,
// >= 2 games and 2 teams, <= 5 hitters per team (pitchers excluded). Fake ids only.
import * as SP from "../src/sports.js";
import * as E from "../src/engine.js";
import * as PG from "../src/poolgen.js";
import * as LS from "../src/lateswap.js";
import { readFileSync } from "node:fs";

const root = new URL("../../", import.meta.url);
const REG = JSON.parse(readFileSync(new URL("web/src/sports/registry.json", root), "utf8"));
const spec = SP.specFor(REG, "MLB", "classic");
let ok = true;
const check = (c, m) => { if (!c) { ok = false; console.log("FAIL", m); } else console.log("ok  ", m); };

const LABELS = ["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF"];
function dkLegal(ps) {
  if (ps.length !== 10 || new Set(ps.map((p) => p.dkId)).size !== 10) return "size";
  if (ps.reduce((s, p) => s + p.salary, 0) > 50000) return "cap";
  if (new Set(ps.map((p) => p.corrGame)).size < 2) return "games";
  if (new Set(ps.map((p) => p.team)).size < 2) return "teams";
  const hc = {};
  for (const p of ps) if (!p.positions.includes("P")) hc[p.team] = (hc[p.team] || 0) + 1;
  if (Math.max(0, ...Object.values(hc)) > 5) return "hitters";
  const fill = (i, used) => i === 10 || LABELS.some((lab, j) => !used.has(j) && ps[i].positions.includes(lab) && fill(i + 1, new Set([...used, j])));
  return fill(0, new Set()) ? "" : "slots";
}

// a slate: nGames games; `hot` = { game: g } or { team: "G1A" } projects far above the rest
function slate(nGames, hot, seed0, starts) {
  let seed = seed0;
  const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
  const players = [];
  let did = 900000;
  for (let g = 0; g < nGames; g++) {
    const a = `G${g}A`, h = `G${g}H`;
    for (const [team, opp] of [[a, h], [h, a]]) {
      for (const pos of ["P", "P", "C", "1B", "2B", "3B", "SS", "OF", "OF", "OF", "OF", "1B/OF", "2B/SS"]) {
        const hit = pos !== "P";
        const boost = (hot.game === g) || (hot.team === team && hit) ? 4 : 1;
        const proj = (hit ? 12 : 16) * boost * (0.8 + 0.4 * rnd());
        players.push({ name: `n${++did}`, team, opp, positions: pos.split("/"), corrGame: `${a}@${h}`,
          gameStart: (starts && starts[g]) || "2099-01-01T00:00:00Z", proj, mean: proj, stdDev: proj * 0.3,
          own: 1 + 19 * rnd(), dkId: did, salary: hit ? 3600 + 100 * Math.floor(12 * rnd()) : 7600 + 100 * Math.floor(20 * rnd()) });
      }
    }
  }
  return players;
}

const NOW = Date.parse("2027-04-10T15:00:00Z");
function paths(players, label) {
  const sim = E.buildSim(players, NOW, spec), open = E.slotsFor("classic", spec), P = players.length;
  const X = E.sampleScores(sim, 30, E.rngFrom(3));
  const bad = [];
  let built = 0;
  for (let s = 0; s < 30; s++) {
    const score = Float64Array.from(X.subarray(s * P, (s + 1) * P));
    for (const opts of [{}, { stack: false, dkOnly: true }]) {
      const lu = E.bestFill(score, sim, players, [], open, opts);
      if (!lu) continue;
      built++;
      const why = dkLegal(lu.map((p) => players[p]));
      if (why) bad.push(`bestFill ${JSON.stringify(opts)} ${why}`);
    }
  }
  const field = E.sampleField(sim, players, "classic", 300, E.rngFrom(9), spec);
  for (const lu of field) { const why = dkLegal(lu.map(([p]) => players[p])); if (why) bad.push(`field ${why}`); }
  let pool = null;
  try { pool = PG.generatePool(players, { kind: "classic", spec, lineups: 30, sims: 200, fieldSample: 100, seed: 5, now: NOW }); } catch (e) { bad.push(`pool threw ${e.message}`); }
  const byId = new Map(players.map((p) => [p.dkId, p]));
  if (pool) for (const l of pool.lineups) { const why = dkLegal(l.ids.map((x) => byId.get(x))); if (why) bad.push(`pool ${why}`); }
  check(bad.length === 0 && built >= 50 && field.length >= 285 && pool && pool.lineups.length >= 20,
    `${label}: bestFill ${built}, field ${field.length}, pool ${pool ? pool.lineups.length : 0}, illegal ${bad.length} ${bad.slice(0, 3).join("; ")}`);
}

paths(slate(2, { game: 0 }, 11), "2-game slate, game 0 x4 (single-game temptation)");
paths(slate(3, { team: "G1A" }, 12), "3-game slate, G1A hitters x4 (6-stack temptation)");
paths(slate(6, { team: "G4H" }, 13), "6-game slate, G4H hitters x4");

// 2 P + 5 hitters of one team is legal (pitchers are not counted) and must not be refused
{
  const players = slate(2, { team: "G0A" }, 14);
  players.forEach((p) => { p.salary = 4500; });       // the cap is not what these vectors test
  const sim = E.buildSim(players, NOW, spec);
  const pick = (team, pos, k = 0) => players.map((p, i) => i).filter((i) => players[i].team === team && players[i].positions.join("/") === pos)[k];
  const lu = [pick("G0A", "P", 0), pick("G0A", "P", 1), pick("G0A", "C"), pick("G0A", "1B"), pick("G0A", "2B"),
    pick("G0A", "3B"), pick("G0A", "SS"), pick("G1A", "OF", 0), pick("G1A", "OF", 1), pick("G1H", "OF", 0)];
  check(dkLegal(lu.map((p) => players[p])) === "" && E.rulesOk(lu, sim, { stack: false, dkOnly: true }) && E.hittersOk(lu, sim),
    "2 P + 5 hitters of one team: legal in the validator and in rulesOk (dkOnly)");
  const six = lu.slice(0, 9).concat([pick("G0A", "OF", 0)]);
  check(dkLegal(six.map((p) => players[p])) === "hitters" && !E.rulesOk(six, sim, { stack: false, dkOnly: true }), "6 hitters of one team: refused");
  const oneGame = [pick("G0A", "P", 0), pick("G0H", "P", 0), pick("G0A", "C"), pick("G0A", "1B"), pick("G0A", "2B"),
    pick("G0A", "3B"), pick("G0A", "SS"), pick("G0H", "OF", 0), pick("G0H", "OF", 1), pick("G0H", "OF", 2)];
  check(dkLegal(oneGame.map((p) => players[p])) === "games" && !E.rulesOk(oneGame, sim, { stack: false, dkOnly: true }) &&
    !PG.validLineup(oneGame, players, sim, E.slotsFor("classic", spec), { min_salary: 0 }, spec), "a one-game lineup (5 + 3 hitters, 2 P): refused everywhere");
}

// the real late swap (runLateSwap): game 0 has started; the entries hold G0 players (locked)
// and G1/G2 players (open); G1A's hitters project x4 so the re-fill is tempted to a 6-stack
{
  const players = slate(3, { team: "G1A" }, 15, ["2027-04-10T14:00:00Z", "2099-01-01T00:00:00Z", "2099-01-01T00:00:00Z"]);
  const idx = (team, pos, k = 0) => players.map((p, i) => i).filter((i) => players[i].team === team && players[i].positions.join("/") === pos)[k];
  const mk = (ids) => ({ entryId: "1", contest: "x", fee: 1, row: 1,
    slots: LABELS.map((lab, k) => ({ label: lab, col: k, cell: "", id: players[ids[k]].dkId })) });
  const e1 = mk([idx("G0A", "P"), idx("G2H", "P"), idx("G0A", "C"), idx("G0A", "1B"), idx("G2A", "2B"), idx("G2A", "3B"),
    idx("G2A", "SS"), idx("G0H", "OF"), idx("G2H", "OF"), idx("G2H", "OF", 1)]);
  const e2 = mk([idx("G2A", "P"), idx("G2H", "P"), idx("G1H", "C"), idx("G1A", "1B"), idx("G1A", "2B"), idx("G1A", "3B"),
    idx("G1A", "SS"), idx("G1A", "OF"), idx("G0A", "OF"), idx("G0H", "OF")]);
  e2.entryId = "2";
  const res = LS.runLateSwap(players, { kind: "classic", entries: [e1, e2] }, { spec, now: NOW, seed: 7, candidateSims: 40, fieldSize: 500, fieldSample: 200, sims: 200 });
  const all = res.entries;
  const outs = (Array.isArray(all) ? all : []).map((r) => r.after && r.after.players).filter(Boolean);
  const bad = outs.map((lu) => dkLegal(lu.map((p) => players[p]))).filter(Boolean);
  console.log("  late swap changed:", all.map((r) => r.changed).join(","), "orig legal:", [e1, e2].map((e) => dkLegal(e.slots.map((s) => players.find((p) => p.dkId === s.id))) || "yes").join(","));
  const lockedKept = (Array.isArray(all) ? all : []).every((r, ei) => r.slots.every((s, k) => !s.locked || r.after.players[k] === ([e1, e2][ei].slots[k].id && players.findIndex((p) => p.dkId === [e1, e2][ei].slots[k].id))));
  check(outs.length === 2 && bad.length === 0 && lockedKept, `runLateSwap: ${outs.length} entries swapped, illegal ${bad.length} (${bad.join(",")}), locked kept ${lockedKept}`);
}

console.log(ok ? "ALL OK" : "SOME FAILED");
process.exit(ok ? 0 : 1);
