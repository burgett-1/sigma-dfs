// Sport registry helpers (pure ES module, no imports). The registry itself is
// web/src/sports/registry.json, shared with the pipeline (pipeline/sports);
// App.jsx imports it and passes plain spec objects to the engine and worker.
// Every rule here mirrors pipeline/sports/{__init__,slots,corr}.py; the shared
// fixture tests/fixtures/sports/conformance.json checks that both agree.

export const STACK_RULES = ["qb_stack_min", "qb_stack_each", "no_dst_vs_qb", "bring_back_min",
  "no_goalie_vs_skaters", "team_stack_min", "line_stack_min", "secondary_stack_min",
  "mlb_pitcher_rules"];   // W4b (MLB): the "goalie" role is P, and no-hitter-vs-own-P is a build preference
const TITLE = (s) => (s ? s.charAt(0) + s.slice(1).toLowerCase() : "");

// ── validation (same rules, same order, as pipeline.sports.validate) ─────────
export function validateRegistry(reg) {
  const errs = [];
  if (!reg || typeof reg !== "object" || !reg.sports || typeof reg.sports !== "object" || Array.isArray(reg.sports)) {
    return ["registry must be an object with a 'sports' object"];
  }
  const codes = new Set();
  for (const [key, s] of Object.entries(reg.sports)) {
    if (!s || typeof s !== "object" || Array.isArray(s)) { errs.push(`${key}: entry must be an object`); continue; }
    if (s.code !== key) errs.push(`${key}: code ${JSON.stringify(s.code)} must equal its key`);
    if (codes.has(s.code)) errs.push(`${key}: duplicate code`);
    codes.add(s.code);
    for (const gt of Object.keys(s.game_types || {})) {
      if (!/^\d+$/.test(gt)) errs.push(`${key}: game_types key ${JSON.stringify(gt)} is not an integer string`);
    }
    for (const [kname, k] of Object.entries(s.kinds || {})) {
      const pos = k.positions || [];
      if (!(typeof k.cap === "number" && k.cap > 0)) errs.push(`${key}.${kname}: cap must be > 0`);
      for (const sl of k.slots || []) {
        const p = sl.pos;
        if (p !== "*" && (!Array.isArray(p) || !p.length || !p.every((x) => pos.includes(x)))) {
          errs.push(`${key}.${kname}: slot ${sl.label} positions ${JSON.stringify(p)} not within ${JSON.stringify(pos)}`);
        }
      }
      if (kname === "showdown") {
        const nMult = (k.slots || []).filter((sl) => sl.mult).length;
        if (nMult !== 1) errs.push(`${key}.${kname}: showdown needs exactly one multiplier slot (has ${nMult})`);
      }
      for (const [rk, rv] of Object.entries(k.stack_rules || {})) {
        if (!STACK_RULES.includes(rk)) errs.push(`${key}.${kname}: unknown stack rule ${JSON.stringify(rk)}`);
        else if (!(typeof rv === "boolean" || (Number.isInteger(rv) && rv >= 0))) errs.push(`${key}.${kname}: stack rule ${rk} must be a bool or a non-negative integer`);
      }
    }
    if (s.csv_extra !== undefined && s.csv_extra !== null && (!Array.isArray(s.csv_extra) || !s.csv_extra.every((c) => typeof c === "string" && c))) {
      errs.push(`${key}: csv_extra must be a list of column names`);
    }
    errs.push(...switchErrors(key, s));
    errs.push(...w3Errors(key, s));
    {
      const corr0 = s.corr || {};
      const names = {};
      for (const f of corr0.factors || []) names[f.name] = f.scope;
      for (const f of corr0.factors || []) {
        const sc = String(f.scope || "");
        if (sc !== "game" && sc !== "team" && !(sc.startsWith("attr:") && sc.length > 5)) errs.push(`${key}: factor ${f.name} has unknown scope ${JSON.stringify(sc)}`);
        if (f.fold_into != null && (!sc.startsWith("attr:") || !["game", "team"].includes(names[f.fold_into]))) {
          errs.push(`${key}: factor ${f.name} fold_into ${JSON.stringify(f.fold_into)} must name a game/team factor`);
        }
      }
    }
    const corr = s.corr || {};
    if (corr.model === "factor") {
      for (const [p, ld] of Object.entries(corr.loadings || {})) {
        const ss = Object.values(ld).reduce((a, v) => a + Number(v) * Number(v), 0);
        if (ss >= 0.95) errs.push(`${key}: loadings for ${p} have sum of squares ${ss.toFixed(3)} >= 0.95`);
      }
    }
  }
  return errs;
}

// versioned behaviour switches (legacy values reproduce 46b8231); same rules as Python
// Wave 3 keys (same rules and order as pipeline.sports._w3_errors)
const TABLE_KEYS = ["per_stat", "thresholds", "buckets", "multi_cat", "note", "win_bonus", "quick_win", "hole_outcomes",
  "round_bonuses", "tournament_bonuses", "finish_points", "tie_rule", "made_cut_bonus"];
const W3_MAPS = [["win_bonus", ["r1", "r2", "r3", "r4", "r5", "decision"]],
  ["hole_outcomes", ["dbl_eagle", "eagle", "birdie", "par", "bogey", "dbl_bogey", "hole_in_one"]],
  ["round_bonuses", ["streak3", "bogey_free"]], ["tournament_bonuses", ["all_under_70"]]];
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const isInt = (v) => Number.isInteger(v);
function w3Errors(key, s) {
  const errs = [];
  if ("sim_model" in s && !["copula", "bank"].includes(s.sim_model)) errs.push(`${key}: sim_model must be copula or bank`);
  if ("collect_only" in s && typeof s.collect_only !== "boolean") errs.push(`${key}: collect_only must be a bool`);
  for (const [kname, k] of Object.entries(s.kinds || {})) {
    if ("max_per_game" in k && !(isInt(k.max_per_game) && k.max_per_game >= 0)) errs.push(`${key}.${kname}: max_per_game must be a non-negative integer`);
    if ("field_pair_rate" in k && !(typeof k.field_pair_rate === "number" && k.field_pair_rate >= 0 && k.field_pair_rate < 1)) errs.push(`${key}.${kname}: field_pair_rate must be a number in [0, 1)`);
    if ("field_pair_source" in k && typeof k.field_pair_source !== "string") errs.push(`${key}.${kname}: field_pair_source must be a string`);
    if ("max_hitters_per_team" in k && !(isInt(k.max_hitters_per_team) && k.max_hitters_per_team >= 0)) errs.push(`${key}.${kname}: max_hitters_per_team must be a non-negative integer`);   // W4b (MLB)
  }
  const gtn = s.game_type_names;
  if (gtn !== undefined && gtn !== null && !(typeof gtn === "object" && !Array.isArray(gtn) &&
      Object.entries(gtn).every(([n, v]) => typeof n === "string" && n && Object.prototype.hasOwnProperty.call(s.kinds || {}, v))))
    errs.push(`${key}: game_type_names must map game type names to kinds`);   // W4b (MLB)
  const tables = (s.scoring && s.scoring.tables) || {};
  for (const [tname, t] of Object.entries(tables)) {
    if (!t || typeof t !== "object" || Array.isArray(t)) { errs.push(`${key}: scoring table ${tname} must be an object`); continue; }
    for (const k of Object.keys(t)) if (!TABLE_KEYS.includes(k)) errs.push(`${key}: scoring table ${tname} has unknown key ${JSON.stringify(k)}`);
    for (const [k, allowed] of W3_MAPS) {
      if (!(k in t)) continue;
      const v = t[k];
      if (!v || typeof v !== "object" || Array.isArray(v) || !Object.keys(v).every((x) => allowed.includes(x)) || !Object.values(v).every(isNum)) {
        errs.push(`${key}: ${tname}.${k} must map ${JSON.stringify([...allowed].sort())} to numbers`);
      }
    }
    if ("quick_win" in t) {
      const q = t.quick_win;
      if (!(q && isNum(q.seconds) && q.seconds > 0 && isNum(q.pts))) errs.push(`${key}: ${tname}.quick_win needs seconds > 0 and pts`);
    }
    if ("finish_points" in t) {
      const fp = t.finish_points;
      let ok = Array.isArray(fp) && fp.every((r) => Array.isArray(r) && r.length === 3 && r.every(isNum) && r[0] >= 1 && r[0] <= r[1]);
      if (ok) ok = fp.every((r, i) => i === 0 || fp[i - 1][1] < r[0]);
      if (!ok) errs.push(`${key}: ${tname}.finish_points must be ascending [lo, hi, pts] rows`);
    }
    if ("tie_rule" in t && !["full", "average"].includes(t.tie_rule)) errs.push(`${key}: ${tname}.tie_rule must be full or average`);
  }
  const sc = s.scoring || {};
  if ("start_basis" in sc && sc.start_basis !== "official_lineup") errs.push(`${key}: scoring.start_basis must be official_lineup`);
  if ("nuances" in sc && !(sc.nuances && typeof sc.nuances === "object" && !Array.isArray(sc.nuances)
      && Object.values(sc.nuances).every((v) => typeof v === "string"))) errs.push(`${key}: scoring.nuances must map names to strings`);
  const cr = s.cut_rules;
  if (cr !== undefined && cr !== null) {
    const d = cr && cr.default;
    if (!(d && isInt(d.top) && d.top > 0)) errs.push(`${key}: cut_rules.default.top must be a positive integer`);
    for (const e of (cr && cr.events) || []) {
      let good = false;
      try { new RegExp(String(e.match || "")); good = !!e.match && isInt(e.top) && e.top > 0; } catch (x) { good = false; }
      if (!good) errs.push(`${key}: cut_rules event ${JSON.stringify(e.match)} needs a valid regex and a positive top`);
    }
  }
  return errs;
}

function switchErrors(key, s) {
  const errs = [], own = s.ownership || {}, proj = s.projection || {}, sim = s.sim || {};
  if ("showdown_split" in own && typeof own.showdown_split !== "boolean") errs.push(`${key}: ownership.showdown_split must be a bool`);
  if ("field_version" in s && s.field_version !== 1 && s.field_version !== 2) errs.push(`${key}: field_version must be 1 or 2`);
  for (const k of ["cpt_temperature", "field_gumbel_t"]) if (k in own && !(isNum(own[k]) && own[k] > 0)) errs.push(`${key}: ownership.${k} must be a number > 0`);
  if (own.cpt_cap != null && !(isNum(own.cpt_cap) && own.cpt_cap > 0 && own.cpt_cap <= 100)) errs.push(`${key}: ownership.cpt_cap must be null or in (0, 100]`);
  for (const sw of ["sigma_refit", "early_prior", "bonus_calibration"]) if (sw in proj && typeof proj[sw] !== "boolean") errs.push(`${key}: projection.${sw} must be a bool`);
  const f = sim.fast;
  if (f !== undefined && f !== null && !(typeof f === "object" && ["lineups", "sims"].every((k) => Number.isInteger(f[k]) && f[k] > 0))) {
    errs.push(`${key}: sim.fast must be null or {lineups, sims} positive integers`);
  }
  return errs;
}

// ── slot specs ──────────────────────────────────────────────────────────────
function maskOf(pos, positions) {
  if (pos === "*") return (1 << positions.length) - 1;
  let m = 0;
  for (const p of pos) m |= 1 << positions.indexOf(p);
  return m;
}

export function hallNeed(masks, k) {
  const out = {};
  for (let U = 1; U < (1 << k) - 1; U++) out[U] = masks.filter((m) => (m & ~U) === 0).length;
  return out;
}

// Plain-object spec for (sport, kind); the same fields as the Python SlotSpec.
export function specFor(reg, sport, kind) {
  const s = reg && reg.sports && reg.sports[sport];
  if (!s) return null;
  const k = (s.kinds || {})[kind || "classic"];
  if (!k) return null;
  const positions = k.positions.slice();
  const slots = k.slots.map((sl) => {
    const o = { label: sl.label, mask: maskOf(sl.pos, positions) };
    if (sl.mult) o.mult = sl.mult;
    return o;
  });
  const masks = slots.map((x) => x.mask);
  const cpt = slots.find((x) => x.mult);
  const playProb = {};
  for (const [st, p] of Object.entries(s.play_prob || {})) if (st) playProb[TITLE(st)] = p;
  return {
    sport, kind: kind || "classic", positions, slots, size: slots.length, cap: k.cap,
    hallNeed: hallNeed(masks, positions.length), minGames: k.min_games || 1, minTeams: k.min_teams || 1,
    fieldMinSalary: k.field_min_salary || 0, poolMinSalary: k.pool_min_salary || 0,
    stackRules: k.stack_rules || null, lateSwap: k.late_swap || "per_game",
    enforceRules: k.enforce_rules !== false, cptMult: cpt ? cpt.mult : 1, playProb,
    corr: s.corr || null, teamSport: s.team_sport !== false, fieldVersion: s.field_version || 1,
    aliases: s.position_aliases || {},
    maxPerGame: k.max_per_game || 0, simModel: s.sim_model || "copula",
    fieldGumbelT: (s.ownership && s.ownership.field_gumbel_t) || 1,
    fieldPairRate: k.field_pair_rate || 0,   // W4.1 R3 (MMA): calibrated share of field lineups with an opponent pair
    maxHittersPerTeam: k.max_hitters_per_team || 0,   // W4b (MLB DK rule): non-pitchers per team
    ...(s.field_stack_templates && (kind || "classic") === "classic"
      ? { fieldStackTemplates: s.field_stack_templates } : {}),   // W4b B8 (MLB): stack-template field, as sim.py
  };
}

export function posCodeFor(tokens, spec) {
  const list = typeof tokens === "string" ? tokens.toUpperCase().split("/") : (tokens || []);
  let c = 0;
  for (const t of list) { const i = spec.positions.indexOf(String(t).trim().toUpperCase()); if (i >= 0) c |= 1 << i; }
  return c;
}

// Slot eligibility of one salary-CSV row, or null (excluded: fail closed). Same
// rule as pipeline.sports.slots.eligibility.
export function eligibility(rosterPosition, position, spec) {
  const rp = String(rosterPosition || "").split("/").map((t) => t.trim().toUpperCase()).filter(Boolean);
  const labels = new Set(spec.slots.map((s) => s.label));
  const bits = (code) => spec.positions.filter((p, b) => code & (1 << b));
  if (spec.slots.some((s) => s.mult)) {
    const al = spec.aliases || {};
    const code = posCodeFor(String(position || "").toUpperCase().split("/").map((t) => al[t] || t), spec);
    if (!code) return null;
    return { code, base: bits(code), slots: [...labels].sort() };
  }
  const base = rp.filter((t) => spec.positions.includes(t));
  const code = posCodeFor(base, spec);
  if (!code) return null;
  const expected = new Set(spec.slots.filter((s) => s.mask & code).map((s) => s.label));
  const inCsv = new Set(rp.filter((t) => labels.has(t)));
  const unknown = rp.filter((t) => !spec.positions.includes(t) && !labels.has(t));
  if (unknown.length || expected.size !== inCsv.size || [...expected].some((x) => !inCsv.has(x))) return null;
  const order = [];
  for (const s of spec.slots) if (expected.has(s.label) && !order.includes(s.label)) order.push(s.label);
  return { code, base: bits(code), slots: order };
}

// can players with these codes take distinct slots (augmenting paths)?
export function fits(codes, masks) {
  if (codes.length > masks.length) return false;
  const match = new Array(masks.length).fill(-1);
  const tryP = (i, seen) => {
    for (let s = 0; s < masks.length; s++) {
      if (seen[s] || !(codes[i] & masks[s])) continue;
      seen[s] = 1;
      if (match[s] < 0 || tryP(match[s], seen)) { match[s] = i; return true; }
    }
    return false;
  };
  for (let i = 0; i < codes.length; i++) if (!tryP(i, new Array(masks.length).fill(0))) return false;
  return true;
}

// DraftKings legality (+ registry stack rules) of a complete lineup in slot order.
// players: [{id, code, salary, cptSalary?, team, opp, game}]. Same verdicts as
// pipeline.sports.slots.lineup_legal on the conformance fixture.
export function lineupLegal(players, spec, opts = {}) {
  if (!players || players.length !== spec.size) return false;
  if (new Set(players.map((p) => p.id)).size !== players.length) return false;
  let salary = 0;
  for (let k = 0; k < spec.size; k++) {
    const p = players[k], sl = spec.slots[k];
    if (!(p.code & sl.mask)) return false;
    salary += sl.mult ? (p.cptSalary || Math.round(p.salary * sl.mult)) : p.salary;
  }
  if (salary > spec.cap) return false;
  if (!spec.enforceRules) return true;
  if (spec.maxPerGame && opts.stack !== false) {   // W3: build preference (MMA opponents); DK's own rules (stack:false) allow pairs, like slots.lineup_legal
    const gc = {};
    for (const p of players) { gc[p.game] = (gc[p.game] || 0) + 1; if (gc[p.game] > spec.maxPerGame) return false; }
  }
  if (spec.maxHittersPerTeam) {   // W4b (MLB): a DK rule, checked with stack:false too (as slots.lineup_legal)
    const pb = spec.positions.includes("P") ? 1 << spec.positions.indexOf("P") : 0, hc = {};
    for (const p of players) { if (p.code & pb) continue; hc[p.team] = (hc[p.team] || 0) + 1; if (hc[p.team] > spec.maxHittersPerTeam) return false; }
  }
  if (spec.teamSport === false) return true;
  if (new Set(players.map((p) => p.team)).size < spec.minTeams) return false;
  if (spec.slots.some((s) => s.mult)) return true;
  if (new Set(players.map((p) => p.game)).size < spec.minGames) return false;
  const sr = spec.stackRules;
  if (!sr) return true;
  const bit = (pos) => (spec.positions.includes(pos) ? 1 << spec.positions.indexOf(pos) : 0);
  const qb = bit("QB"), dst = bit("DST"), catcher = bit("WR") | bit("TE"), skill = catcher | bit("RB");
  const qbs = players.filter((p) => p.code & qb);
  if (sr.no_dst_vs_qb && dst) {
    for (const d of players.filter((p) => p.code & dst)) if (qbs.some((q) => q.opp === d.team)) return false;
  }
  const mlb = !!sr.mlb_pitcher_rules, g = mlb ? bit("P") : bit("G");
  const goalies = players.filter((p) => g && (p.code & g)), skaters = players.filter((p) => !(g && (p.code & g)));
  if (sr.no_goalie_vs_skaters && (opts.stack !== false || !mlb) && goalies.some((k) => skaters.some((p) => p.team === k.opp))) return false;
  if (opts.stack === false) return true;
  const ts = sr.team_stack_min || 0, ls = sr.line_stack_min || 0, ss = sr.secondary_stack_min || 0;
  if (ts || ss) {
    const c = {}; skaters.forEach((p) => { c[p.team] = (c[p.team] || 0) + 1; });
    const counts = Object.values(c).sort((x, y) => y - x).concat([0, 0]);
    if (counts[0] < ts || (ss && counts[1] < ss)) return false;
  }
  if (ls) {
    const c = {}; skaters.filter((p) => p.line).forEach((p) => { const k = p.team + "|" + p.line; c[k] = (c[k] || 0) + 1; });
    if (!Object.keys(c).length || Math.max(...Object.values(c)) < ls) return false;
  }
  const m = sr.qb_stack_min || 0, b = sr.bring_back_min || 0;
  const qbOk = (q) => !(m && players.filter((p) => p !== q && (p.code & catcher) && p.team === q.team).length < m) &&
    !(b && players.filter((p) => (p.code & skill) && p.team === q.opp).length < b);
  if (sr.qb_stack_each === false) return !qbs.length || qbs.some(qbOk);
  return qbs.every(qbOk);
}

// ── factor correlation (same construction as pipeline.sports.corr) ─────────
// players: [{position, team, opp, game}] -> { keys, rows: [[[k, l], ...]], idio }
export function factorLoadings(players, corr) {
  const scope = {};
  const folds = {};
  for (const f of (corr && corr.factors) || []) { scope[f.name] = f.scope; if (String(f.scope || "").startsWith("attr:")) folds[f.name] = f.fold_into || null; }
  const lds = (corr && corr.loadings) || {};
  const keys = new Map(), rows = [], idio = new Float64Array(players.length);
  players.forEach((p, i) => {
    const pos = String(p.position || "").split("/")[0].toUpperCase();
    const acc = new Map();
    let ld = lds[pos] || {};
    if (Object.keys(folds).length) ld = attrLoadings(ld, p, scope, folds);
    for (const [name, val] of Object.entries(ld)) {
      const opp = name.startsWith("opp:");
      const f = opp ? name.slice(4) : name;
      const sc = scope[f];
      if (!sc) continue;
      const key = sc === "game" ? `game:${p.game}` : sc.startsWith("attr:") ? `attr:${f}:${opp ? p.opp : p.team}:${p[sc.slice(5)]}`
        : `team:${f}:${opp ? p.opp : p.team}`;
      if (!keys.has(key)) keys.set(key, keys.size);
      const k = keys.get(key);
      acc.set(k, (acc.get(k) || 0) + Number(val));
    }
    const row = [...acc.entries()];
    rows.push(row);
    const ss = row.reduce((a, [, l]) => a + l * l, 0);
    idio[i] = Math.sqrt(Math.max(1 - ss, 1e-6));
  });
  return { keys: [...keys.keys()], rows, idio };
}

// attribute-scoped loadings apply only when the player has the attribute; otherwise
// dropped, or moved into fold_into keeping the sum of squares (same as corr.py)
function attrLoadings(ld, p, scope, folds) {
  const out = { ...ld };
  for (const [f, target] of Object.entries(folds)) {
    const field = scope[f].slice(5);
    if (!(f in out) || String(p[field] == null ? "" : p[field]).trim()) continue;
    const lv = out[f]; delete out[f];
    if (target) { const t = out[target] || 0; out[target] = Math.sign(t || lv) * Math.sqrt(t * t + lv * lv); }
  }
  return out;
}

export function impliedCorr(players, spec) {
  const { rows } = factorLoadings(players, spec.corr || spec);
  const n = players.length, C = [];
  for (let i = 0; i < n; i++) {
    C.push(new Array(n).fill(0));
    for (let j = 0; j < n; j++) {
      if (i === j) { C[i][j] = 1; continue; }
      let v = 0;
      for (const [k, l] of rows[i]) for (const [k2, l2] of rows[j]) if (k === k2) v += l * l2;
      C[i][j] = v;
    }
  }
  return C;
}

// ── entries files, data paths, sports.json ──────────────────────────────────
// {sport, kind} whose slot labels equal the header's slot columns (as a multiset)
export function detectEntriesSport(headerCells, reg) {
  const cells = (headerCells || []).map((c) => String(c).trim().toUpperCase());
  if (!cells.includes("ENTRY ID") || !reg || !reg.sports) return null;
  const order = Object.keys(reg.sports);
  // enabled sports first, so a shared header (e.g. CPT + 5 UTIL: NBA and CFB) resolves to a live sport
  order.sort((a, b) => (reg.sports[b].enabled ? 1 : 0) - (reg.sports[a].enabled ? 1 : 0));
  for (const code of order) {
    for (const kind of Object.keys(reg.sports[code].kinds || {})) {
      const sp = specFor(reg, code, kind);
      if (sp && slotColumnsMatch(cells, sp)) return { sport: code, kind };
    }
  }
  return null;
}

export function slotColumnsMatch(cells, spec) {
  const labels = new Set(spec.slots.map((s) => s.label));
  const got = cells.filter((c) => labels.has(c)).sort();
  const want = spec.slots.map((s) => s.label).sort();
  return got.length === want.length && got.every((x, i) => x === want[i]);
}

export function sportBase(reg, code) {
  const s = reg && reg.sports && reg.sports[code];
  return s ? (s.data_prefix || "") : "";
}

// Sports the site never shows (lead decision: CFB never appears on the site, even if
// SIGMA_SPORTS names it; the Python checklist / verify CLI still cover it)
export const SITE_HIDDEN = ["CFB"];

// data/sports.json -> [{code, label, base, status, ...}] for the switcher. Absent,
// empty or malformed -> NBA only (the switcher then hides and NBA runs as before).
export function sportsIndex(doc, reg) {
  const nbaOnly = [{ code: "NBA", label: "NBA", base: "", status: "live", enabled: true, scoring_verified: true }];
  if (!doc || typeof doc !== "object" || !Array.isArray(doc.sports)) return nbaOnly;
  const known = (reg && reg.sports) || {};
  const out = [];
  for (const s of doc.sports) {
    if (!s || typeof s !== "object" || typeof s.code !== "string" || !(s.code in known)) continue;
    if (SITE_HIDDEN.includes(s.code)) continue;
    if (out.some((o) => o.code === s.code)) continue;
    out.push({
      code: s.code, label: typeof s.label === "string" ? s.label : known[s.code].label,
      base: s.code === "NBA" ? "" : sportBase(reg, s.code),
      status: ["live", "no_slate", "off_season"].includes(s.status) ? s.status : "no_slate",
      enabled: s.enabled !== false, in_season: !!s.in_season, slates: Number(s.slates) || 0,
      next_lock_utc: typeof s.next_lock_utc === "string" ? s.next_lock_utc : null,
      season_note: typeof s.season_note === "string" ? s.season_note : "",
      scoring_verified: s.scoring_verified !== false,
    });
  }
  if (!out.some((o) => o.code === "NBA")) out.unshift(nbaOnly[0]);
  return out;
}

// The sport a page opens on: ?sport= first, then the saved choice, then NBA.
// Only enabled registry sports count (a disabled stub such as MLB never opens).
export function pickInitialSport(urlParam, saved, reg) {
  const ok = (c) => !!(c && reg && reg.sports && reg.sports[c] && reg.sports[c].enabled);
  const u = urlParam ? String(urlParam).trim().toUpperCase() : "";
  if (ok(u)) return u;
  const s = saved ? String(saved).trim().toUpperCase() : "";
  if (ok(s)) return s;
  return "NBA";
}

// `code` if the loaded sports index lists it, else "NBA" (index absent or
// malformed = NBA only), so a viewer is never left on a sport with no switcher.
export function listedSport(code, list) {
  if (!code || code === "NBA") return "NBA";
  return Array.isArray(list) && list.length > 1 && list.some((s) => s && s.code === code) ? code : "NBA";
}
