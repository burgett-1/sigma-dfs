// Sigma DFS browser simulation engine (used by Late Swap and the Single Lineup
// Simulator; runs inside a Web Worker). Same model as the server engine:
// correlated, right-skewed player outcomes (game + team factors, gamma
// marginals), Questionable players can sit, field drafted from projected
// ownership, DraftKings-style payout curve.
//
// Every roster rule can come from a sport spec (sports.js specFor). Without one,
// the NBA constants below apply exactly as before. Specs with a factor
// correlation model (NFL) sample with per-position factor loadings instead of
// the two-scalar game/team model.
import { factorLoadings } from "./sports.js";

export const CLASSIC_SLOTS = [
  { label: "PG", mask: 1 }, { label: "SG", mask: 2 }, { label: "SF", mask: 4 }, { label: "PF", mask: 8 },
  { label: "C", mask: 16 }, { label: "G", mask: 3 }, { label: "F", mask: 12 }, { label: "UTIL", mask: 31 },
];
export const SHOWDOWN_SLOTS = [
  { label: "CPT", mask: 31, mult: 1.5 }, { label: "UTIL", mask: 31 }, { label: "UTIL", mask: 31 },
  { label: "UTIL", mask: 31 }, { label: "UTIL", mask: 31 }, { label: "UTIL", mask: 31 },
];
export const SALARY_CAP = 50000;
const POS = ["PG", "SG", "SF", "PF", "C"];
const PLAY_PROB = { Questionable: 0.7, Probable: 0.97 };

// position bitmask; unknown or missing positions give 0, which fits no slot (fail closed)
export function posCode(positions, spec) {
  const pos = spec ? spec.positions : POS;
  let c = 0;
  for (const p of positions || []) { const i = pos.indexOf(p); if (i >= 0) c |= 1 << i; }
  return c;
}
export function slotsFor(kind, spec) {
  if (spec && spec.slots) return spec.slots;
  return kind === "showdown" ? SHOWDOWN_SLOTS : CLASSIC_SLOTS;
}
export function slotSalary(p, slot) { return slot.mult ? (p.cptSalary || Math.round(p.salary * 1.5)) : p.salary; }
export function slotId(p, slot) { return slot.mult ? p.cptId : p.dkId; }

// ── random numbers ──────────────────────────────────────────────────────────
export function rngFrom(seed) {
  let a = seed >>> 0 || 1;
  const next = () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  let spare = null;
  next.normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    let u = 0, v = 0; while (u === 0) u = next(); v = next();
    const r = Math.sqrt(-2 * Math.log(u)); spare = r * Math.sin(2 * Math.PI * v); return r * Math.cos(2 * Math.PI * v);
  };
  next.gumbel = () => -Math.log(-Math.log(next() || 1e-12));
  return next;
}

// ── players → simulation arrays ─────────────────────────────────────────────
// players: parsed projection rows. Players already playing (late swap) use
// their live points so far plus the projection for the rest of the game.
export function buildSim(players, now, spec) {
  const teams = {}, games = {};
  const playProb = spec && spec.playProb ? spec.playProb : PLAY_PROB;
  const P = players.length;
  const mu = new Float64Array(P), sd = new Float64Array(P), pplay = new Float64Array(P);
  // per-player outcome percentiles at U_SAMPLE (learned from history), when published
  const Q = new Array(P).fill(null);
  const team = new Int32Array(P), game = new Int32Array(P), locked = new Uint8Array(P), code = new Int32Array(P);
  players.forEach((p, i) => {
    const t = (p.team || "").toUpperCase(), o = (p.opp || "").toUpperCase();
    if (!(t in teams)) teams[t] = Object.keys(teams).length;
    const gk = p.corrGame || [t, o].sort().join("@");
    if (!(gk in games)) games[gk] = Object.keys(games).length;
    team[i] = teams[t]; game[i] = games[gk];
    code[i] = posCode(p.positions, spec);
    const started = p.gameStart && now >= Date.parse(p.gameStart);
    locked[i] = started ? 1 : 0;
    const mean = p.mean != null && !isNaN(p.mean) ? p.mean : p.proj;   // proj is the median
    const s = p.stdDev > 0 ? p.stdDev : mean * 0.3;
    if (started && p.liveFP != null && !isNaN(p.liveFP)) {
      const left = Math.max(0, 1 - (p.progress || 0));
      mu[i] = p.liveFP + mean * left; sd[i] = s * Math.sqrt(left); pplay[i] = 1;
    } else {
      mu[i] = Math.max(0, mean); sd[i] = Math.max(s, 0.15 * mean);
      pplay[i] = started ? 1 : (playProb[p.injury] || 1);
      if (!started && p.pStart != null && !Number.isNaN(p.pStart)) pplay[i] *= Math.max(0, Math.min(1, p.pStart));   // NHL goalies
      if (Array.isArray(p.q) && p.q.length === U_SAMPLE.length && p.q.every((v) => !isNaN(v))) Q[i] = p.q;
    }
  });
  const sim = { P, mu, sd, pplay, Q, team, game, locked, code, nTeam: Object.keys(teams).length, nGame: Object.keys(games).length };
  if (spec) {
    sim.spec = spec;
    const opp = new Int32Array(P);
    players.forEach((p, i) => { const o = (p.opp || "").toUpperCase(); opp[i] = o in teams ? teams[o] : -1; });
    sim.opp = opp;
    if (spec.corr && spec.corr.model === "factor") {
      const f = factorLoadings(players.map((p) => ({
        position: (p.positions || [])[0] || "", team: (p.team || "").toUpperCase(), opp: (p.opp || "").toUpperCase(),
        game: p.corrGame || [(p.team || "").toUpperCase(), (p.opp || "").toUpperCase()].sort().join("@"),
        line: p.line || "", pp_unit: p.pp_unit || "",
      })), spec.corr);
      sim.load = f.rows; sim.idio = f.idio; sim.nFactor = f.keys.length;
    }
    if (players.some((p) => p.line)) {     // (team, line) groups for NHL line stacks
      const keys = {};
      sim.line = Int32Array.from(players.map((p) => (p.line ? (keys[(p.team || "").toUpperCase() + "|" + p.line] ??= Object.keys(keys).length) : -1)));
    }
  }
  return sim;
}

// percentiles the pipeline publishes (distribution.U_SAMPLE)
export const U_SAMPLE = [0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6,
  0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 0.999];
export function normCdf(z) {   // Abramowitz-Stegun 7.1.26, error < 2e-7
  const x = Math.abs(z) / Math.SQRT2, t = 1 / (1 + 0.3275911 * x);
  const e = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-x * x);
  return 0.5 * (1 + (z < 0 ? -e : e));
}
export function fromCurve(q, u) {
  let lo = 0, hi = U_SAMPLE.length - 1;
  if (u >= U_SAMPLE[hi]) return q[hi];
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (U_SAMPLE[m] <= u) lo = m; else hi = m; }
  const w = (u - U_SAMPLE[lo]) / (U_SAMPLE[hi] - U_SAMPLE[lo]);
  return q[lo] + w * (q[hi] - q[lo]);
}

// n correlated simulated slates: Float32Array of n*P
export function sampleScores(sim, n, rng, corr) {
  if (sim.bank) return sampleScoresBank(sim, n, rng);
  if (sim.load) return sampleScoresFactor(sim, n, rng);
  const { P, mu, sd, pplay, Q, team, game, nTeam, nGame } = sim;
  const rg = Math.min(Math.max((corr && corr.opp) || 0.04, 0), 0.3);
  const rt = Math.min(Math.max(((corr && corr.team) || 0.04) - rg, 0), 0.3);
  const a = Math.sqrt(rg), b = Math.sqrt(rt), c = Math.sqrt(Math.max(1e-6, 1 - rg - rt));
  const k = new Float64Array(P), h = new Float64Array(P);
  for (let i = 0; i < P; i++) { const kk = sd[i] > 0 && mu[i] > 0 ? Math.max((mu[i] / sd[i]) ** 2, 1) : 1e9; k[i] = kk; h[i] = 1 / (9 * kk); }
  const out = new Float32Array(n * P);
  const G = new Float64Array(nGame), T = new Float64Array(nTeam);
  for (let s = 0; s < n; s++) {
    for (let g = 0; g < nGame; g++) G[g] = rng.normal();
    for (let t = 0; t < nTeam; t++) T[t] = rng.normal();
    const base = s * P;
    for (let i = 0; i < P; i++) {
      if (mu[i] <= 0) { out[base + i] = 0; continue; }
      if (pplay[i] < 1 && rng() > pplay[i]) { out[base + i] = 0; continue; }
      const z = a * G[game[i]] + b * T[team[i]] + c * rng.normal();
      if (Q && Q[i]) { out[base + i] = fromCurve(Q[i], normCdf(z)); continue; }
      const w = Math.max(1 - h[i] + z * Math.sqrt(h[i]), 0);
      out[base + i] = sd[i] > 0 ? mu[i] * w * w * w : mu[i];
    }
  }
  return out;
}

// W3 scenario bank (MMA / GOLF): each sim is one random row of the published bank,
// so the browser keeps the pipeline's joint distribution (bout exclusivity, golf
// cut / waves / finish). Players missing from the bank score 0.
export function attachBank(sim, players, bank) {
  if (!bank || !bank.rows || !bank.K) return sim;
  const pos = new Map(bank.players.map((id, i) => [Number(id), i]));
  sim.bank = { rows: bank.rows, K: bank.K, P: bank.players.length,
    col: Int32Array.from(players.map((p) => (pos.has(Number(p.dkId)) ? pos.get(Number(p.dkId)) : -1))) };
  return sim;
}

function sampleScoresBank(sim, n, rng) {
  const { P } = sim, { rows, K, P: PB, col } = sim.bank;
  const out = new Float32Array(n * P);
  for (let s = 0; s < n; s++) {
    const r = Math.min(K - 1, Math.floor(rng() * K)) * PB, base = s * P;
    for (let i = 0; i < P; i++) out[base + i] = col[i] >= 0 ? rows[r + col[i]] : 0;
  }
  return out;
}

// factor copula: z = sum_k load[i][k] * F_k + idio_i * e_i (same model as sim.py)
function sampleScoresFactor(sim, n, rng) {
  const { P, mu, sd, pplay, Q, load, idio, nFactor } = sim;
  const k = new Float64Array(P), h = new Float64Array(P);
  for (let i = 0; i < P; i++) { const kk = sd[i] > 0 && mu[i] > 0 ? Math.max((mu[i] / sd[i]) ** 2, 1) : 1e9; k[i] = kk; h[i] = 1 / (9 * kk); }
  const out = new Float32Array(n * P);
  const F = new Float64Array(nFactor);
  for (let s = 0; s < n; s++) {
    for (let f = 0; f < nFactor; f++) F[f] = rng.normal();
    const base = s * P;
    for (let i = 0; i < P; i++) {
      if (mu[i] <= 0) { out[base + i] = 0; continue; }
      if (pplay[i] < 1 && rng() > pplay[i]) { out[base + i] = 0; continue; }
      let z = idio[i] * rng.normal();
      const row = load[i];
      for (let j = 0; j < row.length; j++) z += row[j][1] * F[row[j][0]];
      if (Q && Q[i]) { out[base + i] = fromCurve(Q[i], normCdf(z)); continue; }
      const w = Math.max(1 - h[i] + z * Math.sqrt(h[i]), 0);
      out[base + i] = sd[i] > 0 ? mu[i] * w * w * w : mu[i];
    }
  }
  return out;
}

// the spec's lineup rules on a set of player indices (slot fit is checked
// separately with canAssign): DraftKings' team/game minimums plus the registry
// stack rules; `stack: false` keeps only what a public lineup must satisfy.
// W4b (MLB) build preference: no hitter facing a pitcher of the same lineup
function pitcherPrefOk(lu, sim) {
  const spec = sim.spec, pb = spec.positions.includes("P") ? 1 << spec.positions.indexOf("P") : 0;
  if (!pb || !sim.opp) return true;
  const ps = lu.filter((p) => sim.code[p] & pb);
  return !lu.some((p) => !(sim.code[p] & pb) && ps.some((k) => sim.team[p] === sim.opp[k]));
}

export function rulesOk(lu, sim, opts) {
  const spec = sim.spec;
  if (!spec || !spec.enforceRules) return true;
  const ids = new Set(lu);
  if (ids.size !== lu.length) return false;
  // max_per_game (MMA: one fighter per bout) is a build preference, not a DK rule:
  // late swap (dkOnly) applies DK's rules only (W3 F3)
  if (spec.maxPerGame && !(opts && opts.dkOnly)) {
    const c = {};
    for (const p of lu) { c[sim.game[p]] = (c[sim.game[p]] || 0) + 1; if (c[sim.game[p]] > spec.maxPerGame) return false; }
  }
  // W4b (MLB): max N hitters (no P eligibility) per team is a DK rule: builds, field and late swap alike
  if (spec.maxHittersPerTeam && !hittersOk(lu, sim)) return false;
  if (spec.teamSport === false) return true;
  if (new Set(lu.map((p) => sim.team[p])).size < spec.minTeams) return false;
  if (spec.slots.some((s) => s.mult)) return true;
  if (new Set(lu.map((p) => sim.game[p])).size < spec.minGames) return false;
  const sr = spec.stackRules;
  if (!sr) return true;
  const bit = (pos) => (spec.positions.includes(pos) ? 1 << spec.positions.indexOf(pos) : 0);
  const qb = bit("QB"), dst = bit("DST"), catcher = bit("WR") | bit("TE"), skill = catcher | bit("RB");
  const qbs = lu.filter((p) => sim.code[p] & qb);
  if (sr.no_dst_vs_qb && dst && sim.opp) {
    for (const d of lu.filter((p) => sim.code[p] & dst)) if (qbs.some((q) => sim.opp[q] === sim.team[d])) return false;
  }
  const mlb = !!sr.mlb_pitcher_rules, g = mlb ? bit("P") : bit("G");   // W4b: P plays the goalie role (MLB)
  const skaters = lu.filter((p) => !(g && (sim.code[p] & g)));
  const pref = mlb && opts && (opts.dkOnly || opts.stack === false);  // MLB: a build preference, not in late swap / field
  if (sr.no_goalie_vs_skaters && g && sim.opp && !pref) {
    for (const k of lu.filter((p) => sim.code[p] & g)) if (skaters.some((p) => sim.team[p] === sim.opp[k])) return false;
  }
  if (opts && opts.stack === false) return true;
  const ts = sr.team_stack_min || 0, ls = sr.line_stack_min || 0, ss = sr.secondary_stack_min || 0;
  if (ts || ss) {
    const c = {}; skaters.forEach((p) => { c[sim.team[p]] = (c[sim.team[p]] || 0) + 1; });
    const counts = Object.values(c).sort((x, y) => y - x).concat([0, 0]);
    if (counts[0] < ts || (ss && counts[1] < ss)) return false;
  }
  if (ls) {
    const c = {}; skaters.filter((p) => sim.line && sim.line[p] >= 0).forEach((p) => { c[sim.line[p]] = (c[sim.line[p]] || 0) + 1; });
    if (!Object.keys(c).length || Math.max(...Object.values(c)) < ls) return false;
  }
  const m = sr.qb_stack_min || 0, b = sr.bring_back_min || 0;
  const qbOk = (q) => !(m && lu.filter((p) => p !== q && (sim.code[p] & catcher) && sim.team[p] === sim.team[q]).length < m) &&
    !(b && lu.filter((p) => (sim.code[p] & skill) && sim.team[p] === sim.opp[q]).length < b);
  if (sr.qb_stack_each === false) return !qbs.length || qbs.some(qbOk);
  for (const q of qbs) if (!qbOk(q)) return false;
  return true;
}

// W4b (MLB): at most spec.maxHittersPerTeam non-pitchers per team (works on partial lineups)
export function hittersOk(lu, sim) {
  const spec = sim.spec, cap = spec && spec.maxHittersPerTeam;
  if (!cap) return true;
  const pb = spec.positions.includes("P") ? 1 << spec.positions.indexOf("P") : 0;
  const c = {};
  for (const p of lu) {
    if (sim.code[p] & pb) continue;
    c[sim.team[p]] = (c[sim.team[p]] || 0) + 1;
    if (c[sim.team[p]] > cap) return false;
  }
  return true;
}

// ── payouts ─────────────────────────────────────────────────────────────────
// Same curve as the original Sigma optimizer: geometric decay from 1st place
// down to the entry fee, prize pool = 90% of entry fees.
export function payoutTable({ fieldSize, entryFee, firstPct, table }) {
  if (table && table.length) {
    const mx = table[table.length - 1].place, P = new Array(mx).fill(0);
    table.forEach((r) => { P[r.place - 1] = r.prize; }); return P;
  }
  const pool = fieldSize * entryFee * 0.9, pct = firstPct || 20;
  const paid = Math.max(1, Math.min(Math.round(fieldSize * pct / 100), fieldSize));
  const fp = pool * (pct / 100), rr = paid > 1 ? Math.pow(entryFee / fp, 1 / (paid - 1)) : 1;
  const raw = []; let sm = 0;
  for (let i = 0; i < paid; i++) { raw.push(fp * Math.pow(rr, i)); sm += raw[i]; }
  return raw.map((x) => (x * pool) / Math.max(sm, 1e-9));
}

// ── legality ────────────────────────────────────────────────────────────────
const fillCache = new Map();
// can players with these position codes occupy these slot masks (one each)?
export function canAssign(codes, masks) {
  const key = codes.slice().sort((x, y) => x - y).join(",") + "|" + masks.slice().sort((x, y) => x - y).join(",");
  if (fillCache.has(key)) return fillCache.get(key);
  const match = new Array(masks.length).fill(-1);
  const tryP = (i, seen) => {
    for (let s = 0; s < masks.length; s++) {
      if (seen[s] || !(codes[i] & masks[s])) continue;
      seen[s] = 1;
      if (match[s] < 0 || tryP(match[s], seen)) { match[s] = i; return true; }
    }
    return false;
  };
  let ok = codes.length <= masks.length;
  for (let i = 0; ok && i < codes.length; i++) ok = tryP(i, new Array(masks.length).fill(0));
  if (fillCache.size > 50000) fillCache.clear();
  fillCache.set(key, ok);
  return ok;
}

// assign chosen players to the open slots (late games into flex slots)
export function assignSlots(chosen, openSlots, players, sim) {
  const order = chosen.slice().sort((x, y) => (Date.parse(players[y].gameStart || 0) || 0) - (Date.parse(players[x].gameStart || 0) || 0));
  const idx = openSlots.map((s, k) => k).sort((x, y) => popcount(openSlots[y].mask) - popcount(openSlots[x].mask));
  const res = new Array(openSlots.length).fill(-1);
  const used = new Set();
  const bt = (k) => {
    if (k === idx.length) return true;
    const s = openSlots[idx[k]];
    for (const p of order) {
      if (used.has(p) || !(sim.code[p] & s.mask)) continue;
      used.add(p); res[idx[k]] = p;
      if (bt(k + 1)) return true;
      used.delete(p);
    }
    return false;
  };
  return bt(0) ? res : null;
}
function popcount(x) { let c = 0; while (x) { c += x & 1; x >>= 1; } return c; }

// ── fill open slots to maximise a score vector ──────────────────────────────
// fixed: [{slot, p}] already in the lineup (locked or user-locked).
// open: slot objects to fill. Returns array of player indices for `open` (slot order) or null.
// Showdown CPT is handled by evaluating each candidate captain.
export function bestFill(score, sim, players, fixed, open, opts = {}) {
  const cap = opts.cap || (sim.spec && sim.spec.cap) || SALARY_CAP;
  const exclude = opts.exclude || new Set();
  const usedFixed = new Set(fixed.map((f) => f.p));
  let budget = cap;
  fixed.forEach((f) => { budget -= slotSalary(players[f.p], f.slot); });
  const avail = [];
  for (let i = 0; i < sim.P; i++) {
    if (usedFixed.has(i) || exclude.has(i) || (opts.unlockedOnly && sim.locked[i])) continue;
    if (score[i] <= 0) continue;
    avail.push(i);
  }
  if (!open.length) return [];
  const cptSlot = open.findIndex((s) => s.mult);
  if (cptSlot >= 0) {
    // showdown: try the best captains, fill the rest as UTIL
    const rest = open.filter((_, k) => k !== cptSlot);
    let best = null, bestV = -1;
    const cands = avail.slice().sort((x, y) => score[y] - score[x]).slice(0, 12);
    for (const c of cands) {
      const cs = slotSalary(players[c], open[cptSlot]);
      if (cs > budget) continue;
      const fill = fillGeneric(score, sim, players, avail.filter((x) => x !== c), rest, budget - cs, opts);
      if (!fill) continue;
      const v = open[cptSlot].mult * score[c] + fill.reduce((s, p) => s + score[p], 0);
      if (v > bestV) { bestV = v; best = [c, ...fill]; }
    }
    if (!best) return null;
    const out = new Array(open.length); let r = 0;
    open.forEach((s, k) => { out[k] = k === cptSlot ? best[0] : best[1 + r++]; });
    return out;
  }
  let fopts = opts;
  if (sim.spec && sim.spec.enforceRules) {
    // the spec's rules apply to the whole lineup: locked players plus the fill
    const fixedP = fixed.map((f) => f.p).filter((p) => p >= 0);
    const ruleOpts = { stack: opts.stack, dkOnly: opts.dkOnly };
    fopts = { ...opts, fullOk: (lu) => rulesOk(lu.concat(fixedP), sim, ruleOpts),
              seeds: opts.stack === false || fixedP.length ? null : stackSeeds(score, sim, avail) };
    if (sim.spec.maxHittersPerTeam) {                                                        // W4b (MLB)
      const prefs = sim.spec.stackRules && sim.spec.stackRules.mlb_pitcher_rules && sim.spec.stackRules.no_goalie_vs_skaters &&
        !(opts.dkOnly || opts.stack === false);
      fopts.partialOk = (lu) => hittersOk(lu.concat(fixedP), sim) && (!prefs || pitcherPrefOk(lu.concat(fixedP), sim));
    }
  }
  const chosen = fillGeneric(score, sim, players, avail, open, budget, fopts);
  return chosen ? assignSlots(chosen, open, players, sim) : null;
}

// starting players for rule-satisfying fills: the top QBs with their best pass
// catchers (and bring-backs when the spec requires them)
function stackSeeds(score, sim, avail) {
  const spec = sim.spec, sr = spec.stackRules;
  if (sr && (sr.team_stack_min || sr.line_stack_min)) return groupSeeds(score, sim, avail, sr);
  if (!sr || !spec.positions.includes("QB")) return null;
  const bit = (pos) => (spec.positions.includes(pos) ? 1 << spec.positions.indexOf(pos) : 0);
  const qb = bit("QB"), catcher = bit("WR") | bit("TE"), skill = catcher | bit("RB");
  const m = sr.qb_stack_min || 0, b = sr.bring_back_min || 0;
  const byScore = (x, y) => score[y] - score[x];
  const seeds = [];
  for (const q of avail.filter((p) => sim.code[p] & qb).sort(byScore).slice(0, 4)) {
    const mates = avail.filter((p) => (sim.code[p] & catcher) && sim.team[p] === sim.team[q]).sort(byScore);
    const backs = sim.opp ? avail.filter((p) => (sim.code[p] & skill) && sim.team[p] === sim.opp[q]).sort(byScore) : [];
    if (mates.length < m || backs.length < b) continue;
    seeds.push([q, ...mates.slice(0, m), ...backs.slice(0, b)]);
    if (m && mates.length > m) seeds.push([q, ...mates.slice(1, m + 1), ...backs.slice(0, b)]);
  }
  return seeds;
}

// team / line stack seeds: the best m skaters of each of the top groups (as sim.py)
function groupSeeds(score, sim, avail, sr) {
  const spec = sim.spec, gp = sr.mlb_pitcher_rules ? "P" : "G";            // W4b: P plays the goalie role (MLB)
  const gb = spec.positions.includes(gp) ? 1 << spec.positions.indexOf(gp) : 0;
  const useLine = sr.line_stack_min && sim.line, m = useLine ? sr.line_stack_min : sr.team_stack_min;
  const groups = new Map();
  for (const p of avail) {
    if (gb && (sim.code[p] & gb)) continue;
    const k = useLine ? sim.line[p] : sim.team[p];
    if (k < 0) continue;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(p);
  }
  const ranked = [];
  for (const members of groups.values()) {
    members.sort((x, y) => score[y] - score[x]);
    if (members.length >= m) ranked.push([members.slice(0, m).reduce((a, p) => a + score[p], 0), members]);
  }
  ranked.sort((x, y) => y[0] - x[0]);
  const seeds = [];
  for (const [, members] of ranked.slice(0, 4)) {
    seeds.push(members.slice(0, m));
    if (members.length > m) seeds.push(members.slice(0, m - 1).concat([members[m]]));
  }
  return seeds;
}

function fillGeneric(score, sim, players, avail, open, budget, opts) {
  const masks = open.map((s) => s.mask);
  const n = open.length;
  const sal = (p) => players[p].salary;
  const minSal = avail.map(sal).sort((x, y) => x - y);
  const cheapest = (k) => { let s = 0; for (let i = 0; i < k && i < minSal.length; i++) s += minSal[i]; return s; };
  const teamMax = opts.maxPerTeam || 99;
  const teamCount = (lu) => { const c = {}; let m = 0; lu.forEach((p) => { c[sim.team[p]] = (c[sim.team[p]] || 0) + 1; m = Math.max(m, c[sim.team[p]]); }); return m; };
  const baseTeams = opts.fixedTeams || [];
  const fullOk = opts.fullOk;
  // W3 (MMA): no fighter with his opponent in builds; late swap (dkOnly) follows DK only (F3)
  const gameMax = opts.dkOnly ? 0 : (sim.spec && sim.spec.maxPerGame) || 0;
  const gameOk = (lu) => { if (!gameMax) return true; const c = {}; for (const p of lu) { c[sim.game[p]] = (c[sim.game[p]] || 0) + 1; if (c[sim.game[p]] > gameMax) return false; } return true; };
  const legal = (lu) => canAssign(lu.map((p) => sim.code[p]), masks) && teamCount(lu.concat(baseTeams)) <= teamMax &&
    gameOk(lu) && (!opts.partialOk || opts.partialOk(lu)) && (!fullOk || lu.length < n || fullOk(lu));
  let best = null, bestV = -1;
  const starts = [[]].concat(opts.seeds || []);
  for (const seed of starts) for (const mode of ["value", "points"]) {
    if (seed.length && mode === "points") continue;
    if (seed.length && (seed.length > n || !canAssign(seed.map((p) => sim.code[p]), masks))) continue;
    const order = avail.slice().sort((x, y) => mode === "value" ? score[y] / sal(y) - score[x] / sal(x) : score[y] - score[x]);
    let lu = seed.slice(), spent = seed.reduce((a, p) => a + sal(p), 0);
    if (spent + cheapest(n - lu.length) > budget) continue;
    for (const p of order) {
      if (lu.length === n) break;
      if (lu.includes(p)) continue;
      if (spent + sal(p) + cheapest(n - lu.length - 1) > budget) continue;
      if (!legal(lu.concat([p]))) continue;
      lu.push(p); spent += sal(p);
    }
    if (lu.length < n || (fullOk && !fullOk(lu))) continue;
    lu = improve(lu, score, avail, budget, legal, sal, 10);
    const v = lu.reduce((s, p) => s + score[p], 0);
    if (v > bestV) { bestV = v; best = lu; }
  }
  // Greedy fills can paint themselves into a corner on small slates (salary left
  // only for positions that are already filled). Always also start from the
  // cheapest legal lineup, which is feasible whenever any lineup is, and climb.
  const cheap = cheapestLegal(avail, masks, sal, sim, budget, legal);
  if (cheap && (!fullOk || fullOk(cheap))) {
    const lu = improve(cheap, score, avail, budget, legal, sal, 30);
    const v = lu.reduce((s, p) => s + score[p], 0);
    if (v > bestV) { bestV = v; best = lu; }
  }
  return best;
}

function cheapestLegal(avail, masks, sal, sim, budget, legal) {
  // fill the most restrictive slots first with the cheapest eligible player
  const order = masks.map((m, k) => k).sort((a, b) => popcount(masks[a]) - popcount(masks[b]));
  const byPrice = avail.slice().sort((x, y) => sal(x) - sal(y));
  const lu = [];
  for (const k of order) {
    const p = byPrice.find((q) => !lu.includes(q) && (sim.code[q] & masks[k]) && legal(lu.concat([q])));
    if (p == null) return null;
    lu.push(p);
  }
  return lu.reduce((s, p) => s + sal(p), 0) <= budget ? lu : null;
}

function improve(lu, score, avail, budget, legal, sal, maxPass = 10) {
  const inLu = new Set(lu);
  for (let pass = 0; pass < maxPass; pass++) {
    let improved = false;
    let spent = lu.reduce((s, p) => s + sal(p), 0);
    // single swaps
    for (let a = 0; a < lu.length; a++) {
      let bestB = -1, bestG = 1e-9;
      for (const b of avail) {
        if (inLu.has(b) || spent - sal(lu[a]) + sal(b) > budget) continue;
        const g = score[b] - score[lu[a]];
        if (g <= bestG) continue;
        const t = lu.slice(); t[a] = b;
        if (legal(t)) { bestB = b; bestG = g; }
      }
      if (bestB >= 0) { inLu.delete(lu[a]); inLu.add(bestB); spent += sal(bestB) - sal(lu[a]); lu[a] = bestB; improved = true; }
    }
    // pair swaps among the top candidates
    if (!improved && lu.length >= 2) {
      const top = avail.filter((p) => !inLu.has(p)).sort((x, y) => score[y] - score[x]).slice(0, 30);
      let best = null, bestG = 1e-9;
      for (let a = 0; a < lu.length; a++) for (let b = a + 1; b < lu.length; b++) {
        const room = budget - spent + sal(lu[a]) + sal(lu[b]), base = score[lu[a]] + score[lu[b]];
        for (let i = 0; i < top.length; i++) for (let j = i + 1; j < top.length; j++) {
          const g = score[top[i]] + score[top[j]] - base;
          if (g <= bestG || sal(top[i]) + sal(top[j]) > room) continue;
          const t = lu.slice(); t[a] = top[i]; t[b] = top[j];
          if (legal(t)) { best = [a, b, top[i], top[j]]; bestG = g; }
        }
      }
      if (best) { const [a, b, i, j] = best; inLu.delete(lu[a]); inLu.delete(lu[b]); inLu.add(i); inLu.add(j); lu[a] = i; lu[b] = j; improved = true; }
    }
    if (!improved) break;
  }
  return lu;
}

// ── field ───────────────────────────────────────────────────────────────────
export function sampleField(sim, players, kind, n, rng, spec) {
  spec = spec || sim.spec;
  const slots = slotsFor(kind, spec);
  const cap = spec ? spec.cap : SALARY_CAP;
  const size = slots.length, flex = size - 1;
  const w = players.map((p) => Math.log(Math.max(p.own || 0.05, 0.05) / 100));
  const out = [];
  let tries = 0;
  const pairState = spec && spec.fieldPairRate > 0 ? pairSetup(sim, players, spec) : null;
  let tplState = null;
  while (out.length < n && tries < n * 30) {
    tries++;
    if (pairState && pairState.paired === null) pairState.paired = pairState.pairs.length > 0 && rng() < spec.fieldPairRate;
    if (pairState && pairState.paired) pairState.pick = pickPair(pairState, rng);
    const keys = w.map((x) => x + rng.gumbel());
    const order = keys.map((_, i) => i).filter((i) => sim.mu[i] > 0).sort((x, y) => keys[y] - keys[x]);
    if (kind === "showdown" && spec && spec.sport !== "NBA") {
      let ord = order;
      if ((spec.fieldVersion || 1) >= 2) {
        // field v2 (N3/R4): captain drawn by captain ownership (cptOwn, else own), FLEX
        // order by Gumbel-perturbed FLEX ownership
        const cw = order.map((i) => Math.max(players[i].cptOwn != null ? players[i].cptOwn : (players[i].own || 0.05), 0.0001));
        let u = rng() * cw.reduce((a, b) => a + b, 0), k = 0;
        while (k < cw.length - 1 && (u -= cw[k]) > 0) k++;
        const cpt = order[k];
        const gt = spec.fieldGumbelT || 1;     // W3.7 field Gumbel temperature (registry ownership.field_gumbel_t)
        const fk = order.map((i) => [i, Math.log(Math.max((players[i].own || 0.05) - (players[i].cptOwn || 0), 0.05) / 100) + gt * rng.gumbel()]);
        ord = [cpt].concat(fk.filter(([i]) => i !== cpt).sort((a, b) => b[1] - a[1]).map(([i]) => i));
      }
      const lu = targetedShowdown(ord, players, sim, slots, cap, spec.fieldMinSalary, rng);
      if (lu) out.push(lu);
      continue;
    }
    if (kind === "showdown") {
      const minSd = spec ? spec.fieldMinSalary : 45000;
      const cpt = order[0]; let spent = slotSalary(players[cpt], slots[0]); const u = [];
      for (const p of order.slice(1)) { if (u.length === flex) break; if (spent + players[p].salary > cap) continue; u.push(p); spent += players[p].salary; }
      if (u.length === flex && spent >= minSd && new Set([cpt, ...u].map((p) => sim.team[p])).size === 2) out.push([[cpt, slots[0].mult || 1.5], ...u.map((p) => [p, 1])]);
      continue;
    }
    const minCl = spec ? spec.fieldMinSalary : 48500;
    if (spec && spec.fieldPairRate > 0) {   // W4.1 R3 (MMA): calibrated opponent pairs, same algorithm as sim.py _sample_field_pairs
      const lu = pairFieldLineup(sim, players, slots, cap, minCl, order, rng, pairState);
      if (lu) out.push(lu.map((p) => [p, 1]));
      continue;
    }
    if (spec && spec.fieldStackTemplates && sim.opp) {   // W4b B8 (MLB): same algorithm as sim.py _sample_field_templates
      tplState = tplState || tplSetup(sim, players, spec);
      if (!tplState.sigs.length) break;
      if (tplState.cur === null || tplState.curTries >= TEMPLATE_MAX_TRIES) tplState.cur = tplPick(tplState, rng);
      tplState.curTries++;
      const lu = templateFieldLineup(sim, players, slots, cap, minCl, rng, tplState, keys);
      if (lu) { out.push(lu.map((p) => [p, 1])); tplState.cur = null; }
      continue;
    }
    const masks = slots.map((s) => s.mask), lu = []; let spent = 0;
    const minSal = Math.min(...players.map((p) => p.salary));
    for (const p of order) {
      if (lu.length === size) break;
      if (spent + players[p].salary + (flex - lu.length) * minSal > cap) continue;
      if (!canAssign(lu.concat([p]).map((q) => sim.code[q]), masks)) continue;
      if (spec && spec.maxHittersPerTeam && !hittersOk(lu.concat([p]), sim)) continue;   // W4b (MLB), as sim.py
      lu.push(p); spent += players[p].salary;
    }
    if (lu.length === size && spent >= minCl && rulesOk(lu, sim, { stack: false })) out.push(lu.map((p) => [p, 1]));
  }
  return out;
}

// W4b B8 (MLB): the stack-template field. A template ("5-2-1": hitters per team) is drawn from
// the registry shares and kept until that lineup is filled; stack teams by their hitters' summed
// ownership (Gumbel, without replacement); pitchers, each team's hitters and the singletons (one
// per further team) are ownership-Gumbel picks under the cap and slot masks. Accepted only if the
// signature matches, the lineup is DK-legal (stack:false) and spends >= the field minimum.
const TEMPLATE_MAX_TRIES = 60;   // tries per drawn field template before it is redrawn (as sim.py)
function tplSetup(sim, players, spec) {
  const pb = 1 << spec.positions.indexOf("P");
  const hitByTeam = new Map(), pit = [];
  for (let i = 0; i < players.length; i++) {
    if (!(sim.mu[i] > 0)) continue;
    if (sim.code[i] & pb) { pit.push(i); continue; }
    if (!hitByTeam.has(sim.team[i])) hitByTeam.set(sim.team[i], []);
    hitByTeam.get(sim.team[i]).push(i);
  }
  const teams = [...hitByTeam.keys()].sort((a, b) => a - b);
  const sizes = teams.map((t) => hitByTeam.get(t).length).sort((a, b) => b - a);
  // only the templates this slate can hold (enough teams, each part <= that team's hitters)
  const sigs = Object.keys(spec.fieldStackTemplates).sort().filter((k) => {
    const v = k.split("-").map(Number);
    return v.length <= sizes.length && v.every((x, j) => x <= sizes[j]);
  });
  const tot = sigs.reduce((a, k) => a + spec.fieldStackTemplates[k], 0);
  let c = 0;
  const cum = sigs.map((k) => (c += spec.fieldStackTemplates[k] / tot));
  const tOwn = teams.map((t) => Math.log(Math.max(hitByTeam.get(t).reduce((a, i) => a + (players[i].own || 0), 0), 1e-4) / 100));
  return { sigs, cum, pb, hitByTeam, pit, teams, tOwn, cur: null, curTries: 0 };
}
function tplPick(st, rng) {
  const u = rng(); let k = 0;
  while (k < st.cum.length - 1 && st.cum[k] < u) k++;
  st.curTries = 0;
  return st.sigs[k];
}
export function templateSignature(lu, sim) {
  const pb = 1 << sim.spec.positions.indexOf("P"), cnt = new Map();
  for (const p of lu) if (!(sim.code[p] & pb)) cnt.set(sim.team[p], (cnt.get(sim.team[p]) || 0) + 1);
  return [...cnt.values()].sort((a, b) => b - a).join("-");
}
function templateFieldLineup(sim, players, slots, cap, minCl, rng, st, keys) {
  const want = st.cur.split("-").map(Number), size = slots.length, masks = slots.map((s) => s.mask);
  const minSal = Math.min(...players.map((p) => p.salary));
  const lu = []; let spent = 0;
  const take = (cands) => {
    const ord = cands.slice().sort((x, y) => keys[y] - keys[x]);
    for (const p of ord) {
      if (lu.includes(p) || spent + players[p].salary + (size - 1 - lu.length) * minSal > cap) continue;
      if (!canAssign(lu.concat([p]).map((q) => sim.code[q]), masks)) continue;
      lu.push(p); spent += players[p].salary;
      return true;
    }
    return false;
  };
  const nP = size - want.reduce((a, b) => a + b, 0);
  for (let k = 0; k < nP; k++) if (!take(st.pit)) return null;
  const tk = st.tOwn.map((x) => x + rng.gumbel());
  const order = st.teams.map((t, j) => [t, tk[j]]).sort((a, b) => b[1] - a[1]).map(([t]) => t);
  const used = new Set();
  for (const k of want.filter((x) => x >= 2)) {
    const t = order.find((u) => !used.has(u) && st.hitByTeam.get(u).length >= k);
    if (t === undefined) return null;
    used.add(t);
    for (let j = 0; j < k; j++) if (!take(st.hitByTeam.get(t))) return null;
  }
  for (const _ of want.filter((x) => x === 1)) {
    const c = order.filter((u) => !used.has(u)).flatMap((u) => st.hitByTeam.get(u));
    if (!take(c)) return null;
    used.add(sim.team[lu[lu.length - 1]]);
  }
  if (lu.length !== size || spent < minCl || spent > cap) return null;
  if (templateSignature(lu, sim) !== st.cur || !rulesOk(lu, sim, { stack: false })) return null;
  return lu;
}

// W4.1 R3: bouts (two fighters sharing a game) and their ownership-product weights
function pairSetup(sim, players, spec) {
  const byGame = new Map();
  for (let i = 0; i < players.length; i++) { if (!(sim.mu[i] > 0)) continue; const g = sim.game[i]; if (!byGame.has(g)) byGame.set(g, []); byGame.get(g).push(i); }
  const pairs = [...byGame.entries()].sort((a, b) => a[0] - b[0]).map(([, v]) => v).filter((v) => v.length === 2);
  const own = (i) => Math.max(players[i].own || 0, 1e-6);
  const pw = pairs.map(([a, b]) => own(a) * own(b)), tot = pw.reduce((x, y) => x + y, 0);
  return { pairs, cum: pw.map(((s) => (x) => (s += x / tot))(0)), paired: null, pick: null };
}
function pickPair(st, rng) {
  const u = rng(); let k = 0;
  while (k < st.cum.length - 1 && st.cum[k] < u) k++;
  return st.pairs[k];
}
// One field lineup: in the pair branch both fighters of the drawn bout are seeded and
// the rest are one per bout; otherwise the ownership draw must hold no pair (today's rule).
// The branch is kept until a lineup is accepted, so the rate holds whatever the rejections.
function pairFieldLineup(sim, players, slots, cap, minCl, order, rng, st) {
  const size = slots.length, masks = slots.map((s) => s.mask);
  const minSal = Math.min(...players.map((p) => p.salary));
  const paired = st.paired;
  const lu = paired ? st.pick.slice() : [];
  let spent = lu.reduce((s, p) => s + players[p].salary, 0);
  for (const p of order) {
    if (lu.length === size) break;
    if (lu.includes(p) || (paired && lu.some((q) => sim.game[q] === sim.game[p]))) continue;
    if (spent + players[p].salary + (size - 1 - lu.length) * minSal > cap) continue;
    if (!canAssign(lu.concat([p]).map((q) => sim.code[q]), masks)) continue;
    lu.push(p); spent += players[p].salary;
  }
  if (lu.length !== size || spent < minCl || spent > cap || new Set(lu).size !== size) return null;
  const nPairs = size - new Set(lu.map((p) => sim.game[p])).size;
  if (nPairs !== (paired ? 1 : 0) || !rulesOk(lu, sim, { stack: false })) return null;
  st.paired = null;
  return lu;
}

// Registry-sport showdown lineup that spends like the public (same algorithm as
// sim.py _sample_field_showdown_targeted): a spend target cap - |N(0,1)| x 1500
// (at least the field minimum); players are taken in ownership-key order only
// while the cap and the target stay reachable; the last pick adds the second team.
export const FIELD_SPEND_SD = 1500;
function targetedShowdown(order, players, sim, slots, cap, fieldMin, rng) {
  const flex = slots.length - 1, cpt = order[0];
  if (cpt == null) return null;
  const target = Math.max(fieldMin, cap - Math.abs(rng.normal()) * FIELD_SPEND_SD);
  let spent = slotSalary(players[cpt], slots[0]);
  if (spent > cap) return null;
  const asc = order.slice().sort((x, y) => players[x].salary - players[y].salary);
  const extreme = (list, r, used) => { let t = 0, k = 0; for (const j of list) { if (k === r) break; if (!used.has(j)) { t += players[j].salary; k++; } } return k === r ? t : null; };
  const used = new Set([cpt]), u = [];
  for (const p of order.slice(1)) {
    const r = flex - u.length - 1, s2 = spent + players[p].salary;
    used.add(p);
    const lo = extreme(asc, r, used), hi = extreme(asc.slice().reverse(), r, used);
    let ok = lo != null && s2 + lo <= cap && s2 + hi >= target;
    if (ok && r === 0 && new Set([cpt, ...u, p].map((q) => sim.team[q])).size < 2) ok = false;
    if (!ok) { used.delete(p); continue; }
    u.push(p); spent = s2;
    if (u.length === flex) break;
  }
  if (u.length !== flex || spent < fieldMin || new Set([cpt, ...u].map((q) => sim.team[q])).size < 2) return null;
  return [[cpt, slots[0].mult || 1.5], ...u.map((p) => [p, 1])];
}

// ── contest simulation: ROI for each candidate lineup ───────────────────────
// lineups: arrays of [playerIndex, multiplier]. All candidates face the same
// simulated outcomes (fair comparison). Field lineups stand in for the full
// field; ranks are scaled to the contest size.
export function simulateContest(sim, players, lineups, opts, onProgress) {
  const sims = opts.sims || 20000;
  const fieldSize = Math.max(2, opts.fieldSize || 10000);
  const fee = opts.entryFee || 0;
  const rng = rngFrom(opts.seed || 12345);
  const field = opts.field || sampleField(sim, players, opts.kind, Math.min(opts.fieldSample || 2000, fieldSize), rng, opts.spec);
  const pay = payoutTable(opts);
  const F = field.length, L = lineups.length, P = sim.P;
  const sum = new Float64Array(L), sum2 = new Float64Array(L), win = new Float64Array(L), cash = new Float64Array(L),
    top1 = new Float64Array(L), payout = new Float64Array(L);
  const top1cut = Math.max(1, Math.round(fieldSize * 0.01));
  const fs = new Float64Array(F);
  const cum = new Float64Array(fieldSize + 2);      // cumulative prize by rank
  for (let r = 0; r <= fieldSize; r++) cum[r + 1] = cum[r] + (r < pay.length ? pay[r] : 0);
  const batch = 500;
  for (let done = 0; done < sims; done += batch) {
    const n = Math.min(batch, sims - done);
    const X = sampleScores(sim, n, rng, opts.corr);
    for (let s = 0; s < n; s++) {
      const base = s * P;
      for (let f = 0; f < F; f++) { let v = 0; const lu = field[f]; for (let k = 0; k < lu.length; k++) v += X[base + lu[k][0]] * lu[k][1]; fs[f] = v; }
      fs.sort(); // ascending
      for (let l = 0; l < L; l++) {
        let v = 0; const lu = lineups[l]; for (let k = 0; k < lu.length; k++) v += X[base + lu[k][0]] * lu[k][1];
        sum[l] += v; sum2[l] += v * v;
        // number of field lineups beating v (binary search on ascending array)
        let lo = 0, hi = F; while (lo < hi) { const m = (lo + hi) >> 1; if (fs[m] > v) hi = m; else lo = m + 1; }
        // beating b of the F sampled lineups places you, in the real field, somewhere
        // between ranks b*N/F+1 and (b+1)*N/F: average the prize over that range
        const beaten = F - lo;
        // an empty field (F = 0) would give r1 = Infinity and NaN payouts: treat it as one rank band
        const r0 = F ? (beaten * fieldSize) / F : 0, r1 = F ? ((beaten + 1) * fieldSize) / F : fieldSize;
        const a0 = Math.floor(r0), a1 = Math.max(a0 + 1, Math.ceil(r1));
        payout[l] += (cum[Math.min(a1, cum.length - 1)] - cum[Math.min(a0, cum.length - 1)]) / (a1 - a0);
        if (beaten === 0) win[l] += 1 / Math.max(1, r1);          // chance of first within that range
        if (r0 < top1cut) top1[l] += Math.min(1, (top1cut - r0) / (r1 - r0));
        if (r0 < pay.length) cash[l] += Math.min(1, (pay.length - r0) / (r1 - r0));
      }
    }
    if (onProgress) onProgress(Math.min(1, (done + n) / sims));
  }
  return lineups.map((_, l) => {
    const mean = sum[l] / sims;
    const ev = payout[l] / sims;
    return {
      mean, sd: Math.sqrt(Math.max(sum2[l] / sims - mean * mean, 0)),
      win: (win[l] / sims) * 100, top1: (top1[l] / sims) * 100, cash: (cash[l] / sims) * 100,
      ev: fee > 0 ? ev : 0, roi: fee > 0 ? ((ev - fee) / fee) * 100 : 0,   // N4: no NaN when there is no fee
    };
  });
}
