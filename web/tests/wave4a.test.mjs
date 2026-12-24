// Wave 4a (JS half): rules-hash vectors and live-registry parity with the Python
// rulecheck (conformance_w4.json), the panel helpers, NAS legality in bestFill /
// sampleField / poolgen, the Python-encoded bank decoding identically, and the MMA
// legacy-overlay golden (a patched copy of web/src reproduces a6af804's hash).
// Node, no deps.
import { createHash } from "node:crypto";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { execFileSync } from "node:child_process";
import * as SP from "../src/sports.js";
import * as E from "../src/engine.js";
import * as PG from "../src/poolgen.js";
import * as RC from "../src/rulescheck.js";
import { decodeBank } from "../src/datautil.js";

const root = new URL("../../", import.meta.url);
const read = (p) => readFileSync(new URL(p, root), "utf8");
const REG = JSON.parse(read("web/src/sports/registry.json"));
const FIX = JSON.parse(read("tests/fixtures/sports/conformance_w4.json"));
let ok = true;
const check = (c, m) => { if (!c) { ok = false; console.log("FAIL", m); } else console.log("ok  ", m); };

check(SP.validateRegistry(REG).length === 0, "registry (NAS nas-v1, start_basis, nuances, MMA OA-5) validates");
for (const v of FIX.rules_hash) {
  const c = RC.canonical(v.value);
  check(c === v.canonical && createHash("sha256").update(c).digest("hex") === v.sha256, `hash vector ${JSON.stringify(v.value).slice(0, 40)}`);
}
for (const [code, snap] of Object.entries(FIX.registry_snapshot)) {
  const h = await RC.rulesHash(REG.sports[code]);
  if (h !== snap.hash) { console.log(`skip ${code}: rules changed since the snapshot (re-run the Python snapshot)`); continue; }
  const js = RC.rows(REG.sports[code]).map((r) => [r.group, r.item, r.path, r.display]);
  check(JSON.stringify(js) === JSON.stringify(snap.rows), `${code}: JS rows equal the Python checklist rows (${js.length}) and hash ${h.slice(0, 8)}`);
}
{ // hash sensitivity / insensitivity
  const s = JSON.parse(JSON.stringify(REG.sports.NAS)), h0 = await RC.rulesHash(s);
  s.scoring.source = "x"; s.scoring.as_of = "y"; s.scoring.verified = true; s.scoring.verified_at = "z"; s.scoring.verified_hash = "w";
  check(await RC.rulesHash(s) === h0, "source / as_of / verified keys do not change the hash");
  s.scoring.tables.driver.per_stat.laps_led = 0.3;
  check(await RC.rulesHash(s) !== h0, "a scoring value changes the hash");
  check(RC.statusFor({ scoring: { verified: true, verified_hash: h0 } }, await RC.rulesHash(s)) === "stale", "edited after a flip -> stale (badge unverified)");
}
const eff = await RC.effectiveAll(REG);
check(eff.NBA.effective === true && eff.NAS.status === "unverified", "effectiveAll: NBA verified (hash matches), NAS unverified");
{ // lead decision: CFB never appears on the site (the Python checklist / verify CLI still cover it)
  const ps = RC.panelSports(REG);
  check(!ps.includes("CFB") && ["NBA", "NFL", "NHL", "MMA", "GOLF", "NAS"].every((c) => ps.includes(c)), `rules panel sports exclude CFB (${ps.join(",")})`);
  const srcDir = new URL("../src/", import.meta.url);
  const { readdirSync } = await import("node:fs");
  const hits = [];
  for (const f of readdirSync(srcDir).filter((x) => /\.(jsx?|json)$/.test(x))) {
    const code = readFileSync(new URL(f, srcDir), "utf8").split("\n").map((l) => l.replace(/\/\/.*$/, "")).join("\n");
    const n = (code.match(/["'`]CFB["'`]/g) || []).length;
    if (n && !(f === "sports.js" && n === 1)) hits.push(`${f}:${n}`);
  }
  check(hits.length === 0, `no web UI list names CFB (only sports.js SITE_HIDDEN): ${hits.join(" ") || "none"}`);
  // W4a-B8: a sports.json that lists CFB (SIGMA_SPORTS named it) still gives no CFB tab
  const doc = { version: 1, sports: ["NBA", "CFB", "NFL", "NAS"].map((code) => ({ code, status: "no_slate", enabled: true })) };
  const idx = SP.sportsIndex(doc, REG).map((s) => s.code);
  check(JSON.stringify(idx) === JSON.stringify(["NBA", "NFL", "NAS"]), `sportsIndex drops CFB from sports.json (${idx.join(",")})`);
  check(SP.sportsIndex(null, REG).map((s) => s.code).join() === "NBA" && RC.SITE_HIDDEN === SP.SITE_HIDDEN,
    "absent sports.json -> NBA only; one SITE_HIDDEN list");
}
{ // panel helpers
  const rows = RC.rows(REG.sports.NAS);
  const marks = { [rows[0].path]: { ok: false, dk: "52000" }, [rows[1].path]: { ok: true }, [rows[2].path]: { ok: false } };
  const c = RC.correctionsFrom(rows, marks);
  check(c[rows[0].path] === 52000 && c[rows[2].path] === null && !(rows[1].path in c), "correctionsFrom: ✗ rows only, open rows null");
  check(RC.verifyCommand("NAS", "abc", true) === "python -m pipeline.sports.verify NAS --hash abc --corrections corrections.json", "verify command");
  check(RC.storageKey("NAS", "h") === "sigma.rulescheck.NAS.h", "localStorage key per (sport, hash)");
  check(rows.some((r) => r.path === "scoring.nuances.fastest_laps") && RC.rows(REG.sports.MMA).some((r) => /Opponent pairs: allowed/.test(r.note)),
    "NAS nuance rows and the MMA pair row");
}
// Critic C3: the superseding MMA pair vectors (conformance_w4.json mma_pairs) under the production spec
{
  const mspec = SP.specFor(REG, "MMA", "classic");
  check(FIX.mma_pairs.length === 4 && mspec && !mspec.maxPerGame, "MMA production spec: no opponent rule (OA-5); 4 pair vectors");
  const lineup = (v, spec) => v.salaries.map((sal, i) => {
    const id = v.ids ? v.ids[i] : i + 1;
    return { id, code: SP.posCodeFor([(v.slots || [])[i] || "F"], spec), salary: sal, team: "F" + id, opp: "",
      game: v.bouts ? v.bouts[i] : "b" + i };
  });
  for (const v of FIX.mma_pairs) {
    const lu = lineup(v, mspec);
    check(SP.lineupLegal(lu, mspec) === v.legal && SP.lineupLegal(lu, mspec, { stack: false }) === v.legal, "MMA pair vector: " + v.name);
    const leg = { ...mspec, maxPerGame: 1 }, paired = new Set(lu.map((p) => p.game)).size < lu.length;
    check(SP.lineupLegal(lu, leg, { stack: false }) === v.legal && SP.lineupLegal(lu, leg) === (v.legal && !paired),
      "MMA pair vector under the legacy overlay (build preference only): " + v.name);
  }
}
// NAS legality (AC21)
const nspec = SP.specFor(REG, "NAS", "classic");
check(nspec && nspec.cap === 50000 && nspec.slots.length === 6 && !SP.specFor(REG, "NAS", "showdown"), "NAS classic spec: 6 D, $50,000, no showdown kind");
for (const v of FIX.nas_legality) {
  const legal = v.ids.length === 6 && new Set(v.ids).size === 6 && v.salaries.reduce((a, b) => a + b, 0) <= nspec.cap;
  check(legal === v.legal, "NAS vector: " + v.name);
}
const text = read("tests/fixtures/nas/dk_classic.csv").trim().split("\n"), hd = text[0].split(",");
const nas = text.slice(1).map((l) => { const r = l.split(","), g = (k) => r[hd.indexOf(k)];
  const proj = Number(g("AvgPointsPerGame"));
  return { name: g("Name"), team: g("Name"), opp: "", positions: [g("Roster Position")], corrGame: "RACE", gameStart: "2099-01-01T00:00:00Z",
    proj, mean: proj, stdDev: proj * 0.6, own: 600 / (text.length - 1), dkId: Number(g("ID")), salary: Number(g("Salary")) }; });
const B = JSON.parse(read("tests/fixtures/nas/bank_sample.json"));
const dec = decodeBank(B.bank);
check(dec.rows.length === 20 * 6 && B.decoded.flat().every((x, i) => Math.abs(dec.rows[i] - x) < 1e-4), "a Python-encoded bank decodes identically in JS");
const K = 300, P = nas.length, rr = E.rngFrom(4), rows = new Float32Array(K * P);
for (let i = 0; i < rows.length; i++) rows[i] = nas[i % P].proj * (0.3 + 1.4 * rr());
const sim = E.attachBank(E.buildSim(nas, Date.parse("2027-03-05T15:00:00Z"), nspec), nas, { players: nas.map((p) => p.dkId), K, rows });
const legal = (ids) => ids.length === 6 && new Set(ids).size === 6 && ids.reduce((s, i) => s + nas[i].salary, 0) <= 50000;
const field = E.sampleField(sim, nas, "classic", 2000, E.rngFrom(5), nspec);
const spend = field.map((lu) => lu.reduce((s, [i]) => s + nas[i].salary, 0)).sort((a, b) => a - b);
check(field.length >= 1900 && field.every((lu) => legal(lu.map(([i]) => i))) && spend[spend.length >> 1] >= 48000,
  `NAS sampleField: ${field.length}/2000 DK-legal, median spend ${spend[spend.length >> 1]}`);
const pool = PG.generatePool(nas, { kind: "classic", spec: nspec, lineups: 30, sims: 300, fieldSample: 200, seed: 2,
  now: Date.parse("2027-03-05T15:00:00Z"), bank: { players: nas.map((p) => p.dkId), K, rows } });
const byId = new Map(nas.map((p, i) => [p.dkId, i]));
check(pool.lineups.length > 0 && pool.lineups.every((l) => legal(l.ids.map((x) => byId.get(x)))), `NAS poolgen: ${pool.lineups.length} lineups, DK-legal`);
// MMA legacy overlay: a copy of web/src with a6af804's MMA rules reproduces its golden hash (AC8)
{
  const dir = mkdtempSync(join(tmpdir(), "w4a-")), srcDir = join(dir, "src");
  try {
    cpSync(new URL("../src", import.meta.url), srcDir, { recursive: true });
    writeFileSync(join(dir, "package.json"), '{"type":"module"}');   // real Node 20 needs this to load src/*.js as ESM
    const reg = JSON.parse(JSON.stringify(REG)), ov = JSON.parse(read("tests/fixtures/sports/legacy_overlay_a6af804.json"));
    const k = reg.sports.MMA.kinds.classic, o = (ov.registry || ov).sports.MMA.kinds.classic;
    Object.assign(k, o);
    writeFileSync(join(srcDir, "sports/registry.json"), JSON.stringify(reg));
    const h = execFileSync(process.execPath, [new URL("individual_golden.mjs", import.meta.url).pathname, srcDir, "--sport", "MMA"],
      { env: process.env, encoding: "utf8" }).trim();
    check(h === "3d5679f9637b2a889644215fefc05b5262e8ca82c024d6de7218be436acf6c1e", "MMA legacy overlay reproduces a6af804's individual_golden");
  } finally { rmSync(dir, { recursive: true, force: true }); }
}
// Critic round: the NAS accuracy note is the Critic's site wording verbatim; NAS chips follow the slate's own race
{
  const ins = read("web/src/insights.jsx"), app = read("web/src/App.jsx"), tools = read("web/src/tools.jsx");
  const care = "NASCAR model, first season: read with care.\" Tested on 2023–26 Cup races (5,402 driver-races). Overall it beats a trailing-average baseline on DK-points error (about 3% lower, a thin margin), correlation, finish order, 20+ laps led and DNFs. It is closer to the baseline on road and short tracks, weaker than the baseline at ordering superspeedway finishes, and no better than a simple median at predicting fastest laps. The front-row drivers' scores may be less negatively linked in the sim than on track. Ownership is uncalibrated (no NASCAR contest data yet). Scoring is unverified until checked against DraftKings' rules.";
  const [h, t] = care.split("\" ");
  check(ins.includes('NAS_CARE_HEAD = "' + h + '"') && ins.includes('NAS_CARE_TEXT = "' + t + '"') && /audit\.sport === "NAS" \? <div[^>]*nas-read-with-care/.test(ins),
    "NAS Accuracy view carries the Critic's site wording verbatim");
  check(app.includes("nasHeaderChips(meta,curSlate)") && /"exhibition"/.test(app) && /s\.nas && s\.nas\.exhibition/.test(tools),
    "NAS header chips and slate picker show each slate's own race and the exhibition label");
  check(/field not set: "\+sn\.entrants\+" entrants for "\+sn\.field_size\+" spots/.test(app) && /pStart:d\.PQual/.test(app) && /"TrackType","PQual"\]/.test(app) && /"P\(start\) "\+pc\(ps\)/.test(app)
    && /FIELD NOT SET/.test(tools) && REG.sports.NAS.csv_extra[REG.sports.NAS.csv_extra.length - 1] === "PQual",
    "W4.4.2: field-not-set chip, P(start) shown in the Start column, PQual CSV column");
}
console.log(ok ? "\nwave4a: all passed" : "\nwave4a: FAILURES");
process.exit(ok ? 0 : 1);
