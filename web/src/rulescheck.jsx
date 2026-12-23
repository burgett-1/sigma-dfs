// W4.5.5 in-app "Rules check (owner)" panel (Accuracy view). Reads the registry only:
// no network, no writes beyond the owner's own ✓/✗ marks in localStorage (keyed by
// sport and rules hash, so a rules change starts a fresh check).
import { useEffect, useMemo, useState } from "react";
import { MU, GR, RE, YE, ACC, alpha } from "./theme.js";
import { rows as ruleRows, rulesHash, statusFor, storageKey, correctionsFrom, verifyCommand, panelSports } from "./rulescheck.js";

const PILL = { verified: GR, unverified: YE, stale: RE };

function loadMarks(key) {
  try { const v = JSON.parse(globalThis.localStorage.getItem(key) || "{}"); return v && typeof v === "object" ? v : {}; }
  catch { return {}; }
}

export function RulesCheckPanel({ registry, initialSport }) {
  const sports = useMemo(() => panelSports(registry), [registry]);
  const [code, setCode] = useState(sports.includes(initialSport) ? initialSport : sports[0]);
  const s = (registry && registry.sports && registry.sports[code]) || {};
  const [hash, setHash] = useState("");
  const [marks, setMarks] = useState({});
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    let live = true;
    setHash("");
    rulesHash(s).then((h) => { if (live) { setHash(h); setMarks(loadMarks(storageKey(code, h))); } }).catch(() => {});
    return () => { live = false; };
  }, [code, registry]); // eslint-disable-line react-hooks/exhaustive-deps
  const list = useMemo(() => ruleRows(s), [s]);
  const status = hash ? statusFor(s, hash) : "unverified";
  const save = (next) => {
    setMarks(next);
    try { globalThis.localStorage.setItem(storageKey(code, hash), JSON.stringify(next)); } catch { /* private mode */ }
  };
  const mark = (path, patch) => save({ ...marks, [path]: { ...(marks[path] || {}), ...patch } });
  const corr = correctionsFrom(list, marks);
  const nCorr = Object.keys(corr).length;
  const exportCorr = () => {
    const blob = new Blob([JSON.stringify(corr, null, 1)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "corrections.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const cmd = hash ? verifyCommand(code, hash, nCorr > 0) : "";
  const copy = () => {
    const done = () => { setCopied(true); setTimeout(() => setCopied(false), 1500); };
    if (navigator.clipboard) navigator.clipboard.writeText(cmd).then(done).catch(() => {});
  };
  const disabled = s.enabled === false;
  return (
    <div className="panel" style={{ marginTop: 14 }}>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", marginBottom: 10 }}>
        <b>{"Rules check (owner)"}</b>
        <select value={code} onChange={(e) => setCode(e.target.value)} aria-label="Sport">
          {sports.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
        <span className="chip" style={{ background: alpha(PILL[status], 14), color: PILL[status] }}>{status}</span>
        {disabled ? <span className="chip" style={{ background: alpha(MU, 14), color: MU }}>{"disabled, check optional"}</span> : null}
        <span className="num" style={{ fontSize: 10, color: MU, wordBreak: "break-all" }} title="Rules hash">{hash ? hash.slice(0, 16) + "…" : "…"}</span>
      </div>
      <div style={{ fontSize: 11, color: MU, marginBottom: 8 }}>
        {"Compare each row with the DraftKings client: Help → Rules & Scoring → " + (s.label || code) + ". Mark ✓ or ✗; for ✗ type what DK says."}
      </div>
      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", fontSize: 11, borderCollapse: "collapse" }}>
          <thead><tr><th style={{ textAlign: "left" }}>{"Item"}</th><th style={{ textAlign: "left" }}>{"Our value"}</th>
            <th style={{ textAlign: "left" }}>{"DK rules section"}</th><th>{"✓/✗"}</th><th style={{ textAlign: "left" }}>{"DK says"}</th></tr></thead>
          <tbody>
            {list.map((r) => {
              const m = marks[r.path] || {};
              return (
                <tr key={r.path + r.item} style={{ borderTop: "1px solid " + alpha(MU, 20) }}>
                  <td title={r.path}>{r.item}{r.note ? <div style={{ color: MU, fontSize: 10 }}>{r.note}</div> : null}</td>
                  <td style={{ wordBreak: "break-word", maxWidth: 260 }}>{r.display}</td>
                  <td style={{ color: MU }}>{r.dk_section}</td>
                  <td style={{ whiteSpace: "nowrap", textAlign: "center" }}>
                    <button aria-label="matches DK" onClick={() => mark(r.path, { ok: m.ok === true ? undefined : true })}
                      style={{ color: m.ok === true ? GR : MU, background: "none", border: "none", cursor: "pointer", fontSize: 14 }}>{"✓"}</button>
                    <button aria-label="differs from DK" onClick={() => mark(r.path, { ok: m.ok === false ? undefined : false })}
                      style={{ color: m.ok === false ? RE : MU, background: "none", border: "none", cursor: "pointer", fontSize: 14 }}>{"✗"}</button>
                  </td>
                  <td>{m.ok === false ? <input value={m.dk || ""} onChange={(e) => mark(r.path, { dk: e.target.value })}
                    placeholder="DK value" style={{ width: "100%", minWidth: 80, fontSize: 11 }} /> : null}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 10, alignItems: "center" }}>
        <button onClick={exportCorr} disabled={!nCorr} style={{ color: nCorr ? ACC : MU }}>{"Export corrections.json" + (nCorr ? " (" + nCorr + ")" : "")}</button>
        <button onClick={copy} disabled={!hash} style={{ color: ACC }}>{copied ? "Copied" : "Copy verify command"}</button>
        <code style={{ fontSize: 10, color: MU, wordBreak: "break-all" }}>{cmd}</code>
      </div>
    </div>
  );
}
