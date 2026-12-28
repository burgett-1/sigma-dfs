// Wave 4c (F2, C5): the MLB Accuracy panel in insights.jsx. Source-text tests (as in 4a/4b):
// the MLB route sits before SportAccuracy, the note renders audit.note verbatim, the
// "Scoring unverified" chip is conditioned on scoring.verified === false, the panel shows the
// pinned 2026 / 2025 / pooled blocks with their labels and the rolling window, and every
// non-MLB component's source is byte-identical to ca8a83ad (local baseline copy only). Node, no deps.
import { readFileSync, existsSync } from "node:fs";

const root = new URL("../../", import.meta.url);
const read = (p) => readFileSync(new URL(p, root), "utf8");
let ok = true;
const check = (c, m) => { if (!c) { ok = false; console.log("FAIL", m); } else console.log("ok  ", m); };

const ins = read("web/src/insights.jsx");
// top-level blocks: each starts at a line beginning with "function", "export function" or "export const"
function blocks(src) {
  const out = {};
  const re = /^(?:export )?(?:function ([A-Za-z0-9_]+)|const ([A-Za-z0-9_]+) =)/gm;
  const hits = [...src.matchAll(re)];
  // a block's trailing comment / blank lines belong to the next block's heading, so they are dropped
  hits.forEach((m, i) => { out[m[1] || m[2]] = src.slice(m.index, i + 1 < hits.length ? hits[i + 1].index : src.length).replace(/(\n(\/\/[^\n]*)?)*\n?$/, "\n"); });
  return out;
}
const B = blocks(ins);
const route = 'if (audit.sport === "MLB") return <MlbAccuracy audit={audit} />;';
const acc = B.ModelAccuracy || "";

check(acc.includes(route) && acc.indexOf(route) < acc.indexOf("<SportAccuracy audit={audit} />"),
  "the MLB route sits before SportAccuracy in ModelAccuracy");
check(acc.indexOf('audit.sport === "NAS") return <IndividualAccuracy') < acc.indexOf(route), "individual sports still route first");
const mlb = B.MlbAccuracy || "";
check(/data-testid="mlb-read-with-care"[^>]*>\{audit\.note \|\| ""\}/.test(mlb), "mlb-read-with-care renders audit.note verbatim");
check(/const badge = sc\.verified === false \? <span[^\n]*>\{"Scoring unverified"\}<\/span> : null;/.test(mlb) && mlb.includes("const sc = audit.scoring || {};"),
  "the 'Scoring unverified' chip is conditioned on audit.scoring.verified === false");
check(mlb.includes("right={badge}") && (mlb.match(/right=\{badge\}/g) || []).length === 2, "the chip shows with and without a reference block");
check(mlb.includes('["2026", "2025", "all"].map(block)') && mlb.includes("audit.reference && audit.reference.metrics"),
  "the panel shows the pinned 2026, 2025 and pooled blocks from audit.reference");
const tag = B.MLB_SEASON_TAG || "";
check(tag.includes('"2026": "out of sample"') && tag.includes('"2025": "in-sample for the 2027 constants"') && tag.includes('"all": "pooled, for reference"'),
  "SD-1 labels: 2026 out of sample, 2025 in-sample for the constants, pooled for reference");
for (const k of ["Hitter DK RMSE", "Hitter base, plain", "Hitter base, order-adj.", "Pitcher DK RMSE", "Pitcher base", "SP strikeouts MAE",
  "Team runs MAE", "Team runs bias", "Hitter bias", "q10 share below", "q50 share below", "q90 share below", "PPD Brier"])
  check(mlb.includes(k), "KPI: " + k);
// A4C-1: every number the panel showed before is still shown, one per tile, with short sub-lines (no ellipsis at 360 / 1280 px)
for (const x of ["h.rmse,", "h.rmse_base_plain", "h.rmse_base,", "n(h.n)", "p.rmse,", "p.rmse_base", "n(p.n)", "p.k_mae,", "p.k_mae_base",
  "t.mae,", "t.mae_base", "sg(t.bias", "sg(h.bias", 'cov["0.1"]', 'cov["0.5"]', 'cov["0.9"]', "ppd.brier,", "ppd.brier_base"])
  check(mlb.includes(x), "KPI value still shown: " + x);
const subs = [...mlb.matchAll(/sub="([^"]*)"/g)].map((m) => m[1]).filter((t) => t !== "The weekly backtest has not run yet." && t !== "Walk-forward backtest · DK starters");
check(subs.length >= 8 && subs.every((t) => t.length <= 18), "MLB KPI sub-lines are short (<= 18 chars): " + JSON.stringify(subs));
check(/w && audit\.metrics && audit\.metrics\.all \?[\s\S]*data-testid="mlb-window"[\s\S]*w\.label/.test(mlb), "the rolling-window strip shows only with audit.window, with its label");

// non-MLB components: byte-identical to ca8a83ad (ModelAccuracy differs by the one routing line only)
const base = new URL("data/.devcache/baselines/ca8a83ad/src/web/src/insights.jsx", root);
if (existsSync(base)) {
  const O = blocks(readFileSync(base, "utf8"));
  const names = Object.keys(B).filter((k) => k !== "MlbAccuracy" && k !== "MLB_SEASON_TAG");
  check(JSON.stringify(Object.keys(O)) === JSON.stringify(names), "the same top-level components as ca8a83ad, plus MlbAccuracy / MLB_SEASON_TAG");
  const bad = names.filter((k) => (k === "ModelAccuracy" ? B[k].replace("  " + route + "\n", "") : B[k]) !== O[k]);
  check(bad.length === 0, "every non-MLB component's source equals ca8a83ad" + (bad.length ? " (differs: " + bad.join(", ") + ")" : ""));
} else console.log("skip ca8a83ad byte-identity (local baseline copy absent)");

if (!ok) { console.log("wave4c: FAILED"); process.exit(1); }
console.log("wave4c: all checks passed");
