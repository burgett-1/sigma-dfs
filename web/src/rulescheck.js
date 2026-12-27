// W4.5 owner rules check (browser twin of pipeline/sports/rulecheck.py): the canonical
// JSON and rules hash, effective verification, and the checklist rows. Read-only: it
// reads the registry only (no network, no writes).
export const RULE_KEYS = ["kinds", "scoring", "game_types", "status_map", "play_prob", "not_playing"];
const SCORING_EXCLUDE = ["verified", "verified_at", "verified_hash", "source", "as_of"];
export const GROUPS = { 1: "Lineup requirements", 2: "Contest-specific", 3: "Scoring", 4: "Bonuses",
  5: "Sport-specific tables", 6: "Flagged nuances (unverified)" };

// Numbers: an integral value is an integer; anything else is JS's own shortest
// round-trip form (Python reproduces the ECMAScript layout).
function num(x) {
  if (!Number.isFinite(x)) throw new Error("non-finite number in the rules subtree");
  if (Number.isInteger(x) && Math.abs(x) < 1e21) return String(Math.trunc(x)).replace(/^-0$/, "0");
  return String(x);
}

export function canonical(v) {
  if (v === null || v === undefined) return "null";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") return num(v);
  if (typeof v === "string") return JSON.stringify(v);
  if (Array.isArray(v)) return "[" + v.map(canonical).join(",") + "]";
  if (typeof v === "object") {
    const keys = Object.keys(v).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    return "{" + keys.map((k) => JSON.stringify(k) + ":" + canonical(v[k])).join(",") + "}";
  }
  throw new Error("not JSON: " + typeof v);
}

export function rulesSubtree(s) {
  const out = {};
  for (const k of RULE_KEYS) out[k] = s[k] === undefined ? null : JSON.parse(JSON.stringify(s[k]));
  if (out.scoring && typeof out.scoring === "object") for (const k of SCORING_EXCLUDE) delete out.scoring[k];
  return out;
}

async function sha256hex(text) {
  const c = globalThis.crypto && globalThis.crypto.subtle;
  if (!c) throw new Error("Web Crypto unavailable");
  const buf = await c.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export async function rulesHash(s) { return sha256hex(canonical(rulesSubtree(s))); }

// "verified" | "unverified" | "stale", given the sport's current hash
export function statusFor(s, hash) {
  const sc = s.scoring || {};
  if (!sc.verified) return "unverified";
  return sc.verified_hash === hash ? "verified" : "stale";
}

// Sports the site never shows (one list, in sports.js)
import { SITE_HIDDEN } from "./sports.js";
export { SITE_HIDDEN };
export function panelSports(reg) {
  return Object.keys((reg && reg.sports) || {}).filter((c) => !SITE_HIDDEN.includes(c));
}

// { code: { hash, status, effective } } for every sport; computed once per registry load
export async function effectiveAll(reg) {
  const out = {};
  for (const [code, s] of Object.entries((reg && reg.sports) || {})) {
    const hash = await rulesHash(s), status = statusFor(s, hash);
    out[code] = { hash, status, effective: status === "verified" };
  }
  return out;
}

// ── checklist rows (same order, items and paths as rulecheck.rows) ─────────
export function show(v) {
  if (v === null || v === undefined) return "none";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "number") return num(v);
  if (typeof v === "string") return v;
  return canonical(v);
}
const SECTION = { 1: "Lineup Requirements", 2: "Contest Rules (Captain / Late Swap)", 3: "Scoring", 4: "Scoring: Bonuses",
  5: "Scoring: sport tables", 6: "Rules & Scoring (various)" };
const BONUS_KEYS = ["thresholds", "multi_cat", "round_bonuses", "tournament_bonuses", "quick_win"];
const TABLE5_KEYS = ["buckets", "win_bonus", "hole_outcomes", "finish_points", "tie_rule", "made_cut_bonus", "start_basis"];
const row = (group, item, path, value, note) => ({ group, group_name: GROUPS[group], item, path,
  value: value === undefined ? null : value, display: show(value), dk_section: SECTION[group], note: note || "" });

export function rows(s) {
  const out = [], kinds = s.kinds || {};
  for (const [kn, k] of Object.entries(kinds)) {
    const p = `kinds.${kn}`;
    out.push(row(1, `${kn}: roster slots`, `${p}.slots`, k.slots));
    out.push(row(1, `${kn}: salary cap`, `${p}.cap`, k.cap));
    out.push(row(1, `${kn}: minimum teams`, `${p}.min_teams`, k.min_teams, "none = no minimum"));
    out.push(row(1, `${kn}: minimum games`, `${p}.min_games`, k.min_games, "none = no minimum"));
    out.push(row(1, `${kn}: opponent rule (max per game / bout)`, `${p}.max_per_game`, k.max_per_game,
      s.code === "MMA" ? "Opponent pairs: allowed (owner-confirmed OA-5, 2026-12-12)" : "none = no opponent rule"));
    // W4b (MLB, A4B-7): the 5-hitter rule; only where the key exists, so other sports' rows are unchanged
    if ("max_hitters_per_team" in k) out.push(row(1, `${kn}: max hitters from one team (pitchers excluded)`, `${p}.max_hitters_per_team`, k.max_hitters_per_team));
    if (k.stack_rules && Object.keys(k.stack_rules).length) out.push(row(1, `${kn}: lineup rules`, `${p}.stack_rules`, k.stack_rules));
  }
  for (const gt of Object.keys(s.game_types || {}).sort()) out.push(row(1, `game type ${gt}`, `game_types.${gt}`, s.game_types[gt]));
  // W4b (MLB, A4B-7): game types learned by name (outside the rules hash, as in Python)
  if (s.game_type_names && Object.keys(s.game_type_names).length)
    out.push(row(1, "game types learned by name", "game_type_names", s.game_type_names, "other names are ignored (not modelled)"));
  for (const [kn, k] of Object.entries(kinds)) {
    (k.slots || []).forEach((sl, i) => {
      if ("mult" in sl) out.push(row(2, `${kn}: ${sl.label} multiplier (points and salary)`, `kinds.${kn}.slots[${i}].mult`, sl.mult));
    });
    out.push(row(2, `${kn}: late swap`, `kinds.${kn}.late_swap`, k.late_swap));
  }
  const sc = s.scoring || {}, tables = sc.tables || {};
  for (const [tn, t] of Object.entries(tables))
    for (const [st, pts] of Object.entries(t.per_stat || {})) out.push(row(3, `${tn}: ${st}`, `scoring.tables.${tn}.per_stat.${st}`, pts));
  if (!Object.keys(tables).length) out.push(row(3, "scoring table", "scoring.tables", null, "not modelled yet"));
  for (const [tn, t] of Object.entries(tables))
    for (const key of BONUS_KEYS) {
      const v = t[key];
      if (Array.isArray(v)) v.forEach((x, i) => out.push(row(4, `${tn}: ${key} ${i + 1}`, `scoring.tables.${tn}.${key}[${i}]`, x)));
      else if (v && typeof v === "object") for (const [kk, x] of Object.entries(v)) out.push(row(4, `${tn}: ${key} ${kk}`, `scoring.tables.${tn}.${key}.${kk}`, x));
    }
  for (const [tn, t] of Object.entries(tables))
    for (const key of TABLE5_KEYS) {
      if (!(key in t)) continue;
      const v = t[key];
      if (Array.isArray(v) && (key === "finish_points" || key === "buckets")) v.forEach((x, i) => out.push(row(5, `${tn}: ${key} ${i + 1}`, `scoring.tables.${tn}.${key}[${i}]`, x)));
      else if (v && typeof v === "object" && !Array.isArray(v)) for (const [kk, x] of Object.entries(v)) out.push(row(5, `${tn}: ${key} ${kk}`, `scoring.tables.${tn}.${key}.${kk}`, x));
      else out.push(row(5, `${tn}: ${key}`, `scoring.tables.${tn}.${key}`, v));
    }
  for (const key of ["position_tables", "kind_tables", "default_table", "start_basis"]) if (key in sc) out.push(row(5, `scoring: ${key}`, `scoring.${key}`, sc[key]));
  for (const [tn, t] of Object.entries(tables)) if ("note" in t) out.push(row(6, `${tn}: note`, `scoring.tables.${tn}.note`, t.note));
  for (const [kk, v] of Object.entries(sc.nuances || {})) out.push(row(6, `nuance: ${kk}`, `scoring.nuances.${kk}`, v));
  if ("notes" in sc) out.push(row(6, "scoring notes", "scoring.notes", sc.notes));
  out.push(row(6, "player status map", "status_map", s.status_map));
  out.push(row(6, "not playing", "not_playing", s.not_playing));
  out.push(row(6, "play probability by status", "play_prob", s.play_prob));
  return out;
}

// ── panel helpers ───────────────────────────────────────────────────────────
export const storageKey = (code, hash) => `sigma.rulescheck.${code}.${hash}`;

// {registry path: DK value} from the rows marked ✗ (an empty "DK says" stays open: null)
export function correctionsFrom(rowsList, marks) {
  const out = {};
  for (const r of rowsList) {
    const m = marks[r.path];
    if (!m || m.ok !== false) continue;
    const said = (m.dk || "").trim();
    if (!said) { out[r.path] = null; continue; }
    try { out[r.path] = JSON.parse(said); } catch { out[r.path] = said; }
  }
  return out;
}

export const verifyCommand = (code, hash, withCorrections) =>
  `python -m pipeline.sports.verify ${code} --hash ${hash}` + (withCorrections ? " --corrections corrections.json" : "");
