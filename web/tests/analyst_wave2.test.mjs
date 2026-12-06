// Analyst (Phase 3 Wave 2): browser engine on NHL DraftKings salary files, checked by an
// independent validator that reads the raw CSV (Roster Position semantics, W2.2 rules).
// Optional: ANALYST_CFB_CSV=<classic csv> to run the CFB classic half. Synthetic ids only.
//   node tests/analyst_wave2.test.mjs
import { readFileSync, existsSync } from "node:fs";
import * as E from "../src/engine.js";
import * as PG from "../src/poolgen.js";
import * as LS from "../src/lateswap.js";
import * as SP from "../src/sports.js";

const root = new URL("../../", import.meta.url);
const REG = JSON.parse(readFileSync(new URL("web/src/sports/registry.json", root), "utf8"));
let fails = 0;
const check = (ok, msg) => { console.log((ok ? "ok   " : "FAIL ") + msg); if (!ok) fails++; };

function raw(text) {
  const lines = text.replace(/^﻿/, "").replace(/\r/g, "").trim().split("\n");
  const h = lines[0].split(","), by = new Map();
  for (const l of lines.slice(1)) {
    const r = l.split(","), g = (k) => r[h.indexOf(k)];
    const gi = g("Game Info").split(" ")[0], [away, home] = gi.split("@"), team = g("TeamAbbrev");
    by.set(Number(g("ID")), { pos: g("Position"), slots: new Set(g("Roster Position").split("/")), salary: Number(g("Salary")),
      team, opp: team === away ? home : away, game: gi, name: g("Name").trim(), avg: Number(g("AvgPointsPerGame")) || 0 });
  }
  return by;
}
function players(by, kind, spec) {
  const m = new Map();
  for (const [id, r] of by) {
    const key = r.name + "|" + r.team;
    const base = [...r.slots].filter((s) => spec.positions.includes(s));
    const p = m.get(key) || { name: r.name, team: r.team, opp: r.opp, corrGame: r.game, gameStart: "2099-01-01T00:00:00Z",
      positions: kind === "showdown" ? (r.pos === "LW" || r.pos === "RW" ? ["W"] : [r.pos]) : base,
      proj: Math.max(r.avg, 0.5), stdDev: Math.max(r.avg, 0.5) * 0.8, own: 2 + r.salary / 1000 * 2 };
    if (r.slots.has("CPT")) { p.cptId = id; p.cptSalary = r.salary; } else { p.dkId = id; p.salary = r.salary; }
    m.set(key, p);
  }
  return [...m.values()].filter((p) => (kind === "showdown" ? p.cptId && p.dkId : E.posCode(p.positions, spec)));
}
const NHL = ["C", "C", "W", "W", "W", "D", "D", "G", "UTIL"];
function nhlViol(ids, by, stack = true) {
  if (ids.length !== 9 || new Set(ids).size !== 9 || ids.some((i) => !by.has(i))) return ["size/ids"];
  const P = ids.map((i) => by.get(i)), v = [];
  P.forEach((p, k) => { if (!p.slots.has(NHL[k])) v.push(`${p.pos} in ${NHL[k]}`); });
  if (P.filter((p) => p.slots.has("G")).length !== 1) v.push("goalies");
  if (P.reduce((a, p) => a + p.salary, 0) > 50000) v.push("cap");
  if (new Set(P.map((p) => p.team)).size < 3) v.push("teams<3");
  if (new Set(P.map((p) => p.game)).size < 2) v.push("games<2");
  const g = P.find((p) => p.slots.has("G")), sk = P.filter((p) => !p.slots.has("G"));
  if (g && sk.some((p) => p.team === g.opp)) v.push("skater faces own goalie");
  const c = {}; sk.forEach((p) => { c[p.team] = (c[p.team] || 0) + 1; });
  if (stack && Math.max(...Object.values(c)) < 3) v.push("no 3-stack");
  return v;
}
function sdViol(ids, by, flex) {
  if (ids.length !== 6 || new Set(ids).size !== 6 || ids.some((i) => !by.has(i))) return ["size/ids"];
  const P = ids.map((i) => by.get(i)), v = [];
  if (!P[0].slots.has("CPT") || P.slice(1).some((p) => !p.slots.has(flex))) v.push("rows");
  if (new Set(P.map((p) => p.name + p.team)).size !== 6) v.push("captain repeated");
  const fr = [...by.values()].find((p) => p.slots.has(flex) && p.name === P[0].name && p.team === P[0].team);
  if (!fr || P[0].salary !== Math.round(1.5 * fr.salary)) v.push("CPT salary");
  if (P.reduce((a, p) => a + p.salary, 0) > 50000) v.push("cap");
  if (new Set(P.map((p) => p.team)).size < 2) v.push("one team");
  return v;
}
const now = Date.parse("2026-11-28T15:00:00Z");

// ── NHL classic ────────────────────────────────────────────────────────────
{
  const C = SP.specFor(REG, "NHL", "classic");
  const by = raw(readFileSync(new URL("tests/fixtures/nhl/dk_classic.csv", root), "utf8"));
  const pl = players(by, "classic", C);
  check(pl.length === by.size, `NHL classic: ${pl.length}/${by.size} players eligible (LW/RW -> W via Roster Position)`);
  const pool = PG.generatePool(pl, { kind: "classic", spec: C, lineups: 120, sims: 800, fieldSample: 300, seed: 5, now });
  const bad = pool.lineups.map((l) => nhlViol(l.ids, by)).filter((x) => x.length);
  check(pool.lineups.length >= 40 && bad.length === 0, `NHL generatePool: ${pool.lineups.length} lineups, ${bad.length} illegal ${JSON.stringify(bad.slice(0, 2))}`);
  const sim = E.buildSim(pl, now, C);
  const field = E.sampleField(sim, pl, "classic", 300, E.rngFrom(2), C);
  const fb = field.map((lu) => { const ix = E.assignSlots(lu.map((x) => x[0]), C.slots, pl, sim); return ix ? nhlViol(ix.map((p) => pl[p].dkId), by, false) : ["unassignable"]; })
    .filter((x) => x.length);
  check(field.length >= 150 && fb.length === 0, `NHL sampleField: ${field.length} lineups, ${fb.length} illegal ${JSON.stringify(fb.slice(0, 2))}`);
  // late swap on a legal pool lineup with the first game started
  const lu = pool.lineups[0].ids, nameOf = (id) => pl.find((p) => p.dkId === id).name;
  const hdr = "Entry ID,Contest Name,Contest ID,Entry Fee," + NHL.join(",") + ",,Instructions";
  const doc = LS.parseEntries([hdr, ["9200000001", "Synthetic NHL", "9900002", "$5", ...lu.map((id) => `${nameOf(id)} (${id})`), "", ""].join(",")].join("\n"),
    [C, SP.specFor(REG, "NHL", "showdown")]);
  check(doc && doc.kind === "classic" && doc.entries.length === 1, "NHL classic entries header detected");
  const g0 = by.get(lu[0]).game;
  const started = pl.map((p) => (p.corrGame === g0 ? { ...p, gameStart: "2026-11-28T00:00:00Z", liveFP: 6, progress: 0.4 } : p));
  const res = LS.runLateSwap(started, doc, { now, spec: C, sims: 500, fieldSize: 1000, entryFee: 5, candidateSims: 30 });
  const e = res.entries[0];
  const fixed = e.slots.every((s, k) => !s.locked || e.after.players[k] === e.before.players[k]);
  check(fixed && nhlViol(e.after.players.map((p) => started[p].dkId), by, false).length === 0, "NHL late swap: started players fixed, result DK-legal");
}
// ── NHL showdown ───────────────────────────────────────────────────────────
{
  const S = SP.specFor(REG, "NHL", "showdown");
  const by = raw(readFileSync(new URL("tests/fixtures/nhl/dk_showdown.csv", root), "utf8"));
  const pl = players(by, "showdown", S);
  for (const p of pl) if (p.positions[0] === "G" && p.salary >= 7000) p.proj = 40;      // make a goalie the top value
  const pool = PG.generatePool(pl, { kind: "showdown", spec: S, lineups: 80, sims: 600, fieldSample: 300, seed: 4, now });
  const bad = pool.lineups.map((l) => sdViol(l.ids, by, "FLEX")).filter((x) => x.length);
  const gUsed = pool.lineups.some((l) => l.ids.some((i) => by.get(i).pos === "G"));
  check(pool.lineups.length >= 30 && bad.length === 0 && gUsed, `NHL showdown pool: ${pool.lineups.length} lineups, ${bad.length} illegal, goalie used ${gUsed}`);
  const sim = E.buildSim(pl, now, S);
  const field = E.sampleField(sim, pl, "showdown", 400, E.rngFrom(3), S);
  const fb = field.map((lu) => sdViol(lu.map(([p], k) => (k === 0 ? pl[p].cptId : pl[p].dkId)), by, "FLEX")).filter((x) => x.length);
  check(field.length >= 380 && fb.length === 0, `NHL showdown field: ${field.length}/400, ${fb.length} illegal`);
  const one = E.simulateContest(sim, pl, [[[0, 1.5], [1, 1], [2, 1], [3, 1], [4, 1], [5, 1]]], { sims: 3000, fieldSize: 500, entryFee: 5, kind: "showdown", spec: S, seed: 2 });
  const exp = 1.5 * sim.mu[0] + [1, 2, 3, 4, 5].reduce((a, i) => a + sim.mu[i] * sim.pplay[i], 0);
  check(Math.abs(one[0].mean / exp - 1) < 0.06, `NHL contest sim captain 1.5x (mean ${one[0].mean.toFixed(2)} vs ${exp.toFixed(2)})`);
}
// ── CFB classic (optional CSV) ─────────────────────────────────────────────
const cfbCsv = process.env.ANALYST_CFB_CSV;
if (cfbCsv && existsSync(cfbCsv)) {
  const C = SP.specFor(REG, "CFB", "classic"), ORDER = ["QB", "RB", "RB", "WR", "WR", "WR", "FLEX", "S-FLEX"];
  const by = raw(readFileSync(cfbCsv, "utf8"));
  const pl = players(by, "classic", C);
  const pool = PG.generatePool(pl, { kind: "classic", spec: C, lineups: 120, sims: 800, fieldSample: 300, seed: 5, now });
  const viol = (ids) => { const P = ids.map((i) => by.get(i)); const v = [];
    if (ids.length !== 8 || new Set(ids).size !== 8 || P.some((p) => !p)) return ["size"];
    P.forEach((p, k) => { if (!p.slots.has(ORDER[k])) v.push(`${p.pos} in ${ORDER[k]}`); });
    if (P.reduce((a, p) => a + p.salary, 0) > 50000) v.push("cap");
    if (new Set(P.map((p) => p.game)).size < 2) v.push("games");
    if (!P.some((q) => q.pos === "QB" && P.some((o) => o !== q && o.team === q.team && o.pos === "WR"))) v.push("no QB stack");
    return v; };
  const bad = pool.lineups.map((l) => viol(l.ids)).filter((x) => x.length);
  const twoQb = pool.lineups.filter((l) => l.ids.filter((i) => by.get(i).pos === "QB").length === 2).length;
  check(pool.lineups.length >= 40 && bad.length === 0, `CFB generatePool: ${pool.lineups.length} lineups, ${bad.length} illegal ${JSON.stringify(bad.slice(0, 2))}; 2-QB ${twoQb}`);
} else console.log("skip CFB (ANALYST_CFB_CSV not set)");
// ── real NHL (optional): published slate CSVs + the raw public DK files they came from ──
const pub = process.env.ANALYST_NHL_PUB, rawDir = process.env.ANALYST_NHL_DK;
if (pub && rawDir && existsSync(pub) && existsSync(rawDir)) {
  for (const [f, rf, kind] of [["157687.csv", "sal_125_157687.csv", "classic"], ["157686.csv", "sal_127_157686.csv", "showdown"]]) {
    if (!existsSync(`${pub}/${f}`) || !existsSync(`${rawDir}/${rf}`)) continue;
    const spec = SP.specFor(REG, "NHL", kind), by = raw(readFileSync(`${rawDir}/${rf}`, "utf8"));
    const lines = readFileSync(`${pub}/${f}`, "utf8").trim().split("\n"), h = lines[0].split(",");
    const pl = lines.slice(1).map((l) => { const c = l.split(","), g = (k) => c[h.indexOf(k)];
      return { name: g("Name"), salary: +g("Salary"), positions: g("Position").split("/"), team: g("Team"), opp: g("Opp"), proj: +g("Proj"),
        stdDev: +g("StdDev"), own: +g("Own"), dkId: +g("DKID"), cptId: +g("CptID") || null, cptSalary: +g("CptSalary") || null,
        gameStart: "2099-01-01T00:00:00Z", corrGame: g("CorrGame"), line: h.includes("Line") ? g("Line") : "", pp: h.includes("PP") ? g("PP") : "",
        pStart: h.includes("PStart") && g("PStart") !== "" ? +g("PStart") : null }; }).filter((p) => p.proj > 0);
    const pool = PG.generatePool(pl, { kind, spec, lineups: 100, sims: 800, fieldSample: 300, seed: 6, now });
    const v = (ids) => (kind === "classic" ? nhlViol(ids, by) : sdViol(ids, by, "FLEX"));
    const bad = pool.lineups.map((l) => v(l.ids)).filter((x) => x.length);
    check(pool.lineups.length >= 30 && bad.length === 0, `real NHL ${kind} ${f}: generatePool ${pool.lineups.length}, ${bad.length} illegal ${JSON.stringify(bad.slice(0, 2))}`);
    const sim = E.buildSim(pl, now, spec);
    const field = E.sampleField(sim, pl, kind, 400, E.rngFrom(7), spec);
    const fb = field.map((lu) => { if (kind === "showdown") return sdViol(lu.map(([p], k) => (k === 0 ? pl[p].cptId : pl[p].dkId)), by, "FLEX");
      const ix = E.assignSlots(lu.map((x) => x[0]), spec.slots, pl, sim); return ix ? nhlViol(ix.map((p) => pl[p].dkId), by, false) : ["unassignable"]; }).filter((x) => x.length);
    check(field.length >= 380 && fb.length === 0, `real NHL ${kind}: sampleField ${field.length}/400, ${fb.length} illegal`);
    if (kind === "classic") {
      const lu = pool.lineups[0].ids, nameOf = (id) => pl.find((p) => p.dkId === id).name;
      const hdr = "Entry ID,Contest Name,Contest ID,Entry Fee," + NHL.join(",") + ",,Instructions";
      const doc = LS.parseEntries([hdr, ["9200000002", "Synthetic NHL", "9900003", "$5", ...lu.map((id) => `${nameOf(id)} (${id})`), "", ""].join(",")].join("\n"), [spec]);
      const g0 = by.get(lu[0]).game;
      const started = pl.map((p) => (p.corrGame === g0 || by.get(p.dkId)?.game === g0 ? { ...p, gameStart: "2026-12-05T00:00:00Z", liveFP: 5, progress: 0.4 } : p));
      const res = LS.runLateSwap(started, doc, { now, spec, sims: 500, fieldSize: 1000, entryFee: 5, candidateSims: 30 });
      const e = res.entries[0];
      const fixed = e.slots.every((s, k) => !s.locked || e.after.players[k] === e.before.players[k]);
      check(fixed && nhlViol(e.after.players.map((p) => started[p].dkId), by, false).length === 0, "real NHL late swap: locked fixed, result DK-legal");
    }
  }
} else console.log("skip real NHL (ANALYST_NHL_PUB / ANALYST_NHL_DK not set)");
// ── N4: fee 0 is finite ──────────────────────────────────────────────────────
{
  const pl = Array.from({ length: 40 }, (_, i) => ({ name: "p" + i, team: ["A", "B", "C", "D"][i % 4], opp: ["B", "A", "D", "C"][i % 4], positions: [["PG", "SG", "SF", "PF", "C"][i % 5]], salary: 4000 + 150 * i, proj: 10 + i, stdDev: 5, own: 10, dkId: 100 + i, gameStart: "2099-01-01T00:00:00Z" }));
  const sim = E.buildSim(pl, 0);
  const lu = E.bestFill(Float64Array.from(pl.map((p) => p.proj)), sim, pl, [], E.CLASSIC_SLOTS, {}).map((p) => [p, 1]);
  const r = E.simulateContest(sim, pl, [lu], { sims: 300, fieldSize: 100, kind: "classic", seed: 1 });
  check(Number.isFinite(r[0].ev) && Number.isFinite(r[0].roi), `N4: fee 0 -> ev ${r[0].ev}, roi ${r[0].roi}`);
}
if (fails) { console.log(`${fails} FAILED`); process.exit(1); }
console.log("analyst wave2 tests passed");
