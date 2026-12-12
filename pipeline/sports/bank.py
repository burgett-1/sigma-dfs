"""Scenario banks (W3.3.1) for individual sports.

A structural sport simulator (MMA bouts, golf tournaments) produces S joint
scenarios of DK points (S x P float32). Python sims draw rows of it uniformly with
replacement (`resample`), and the pipeline publishes K rows per slate as
`<sport>/banks/{dg}.json`, which the browser decodes and resamples the same way,
so both share one joint distribution without a JS port of the structural model.

Encoding: points x scale (10), rounded, clipped to int16, little-endian, base64,
row-major K x P. Max error 0.05 points (|x| < 3276.7).
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

VERSION = 1
SCALE = 10
KEEP_DAYS = 7


def encode(scen: np.ndarray, scale: int = SCALE) -> str:
    q = np.clip(np.rint(np.asarray(scen, dtype=np.float64) * scale), -32768, 32767).astype("<i2")
    return base64.b64encode(q.tobytes()).decode("ascii")


def decode(data: str, k: int, p: int, scale: int = SCALE) -> np.ndarray:
    q = np.frombuffer(base64.b64decode(data), dtype="<i2")
    if q.size != k * p:
        raise ValueError(f"bank has {q.size} values, expected {k} x {p}")
    return (q.reshape(k, p).astype(np.float32) / scale).astype(np.float32)


def doc(dg: int, players: list, scen: np.ndarray, k: int, rng: np.random.Generator, inputs: str = "",
        now: datetime | None = None) -> dict:
    """The published bank: K rows drawn without replacement from S (all when S <= K)."""
    s = scen.shape[0]
    rows = scen if s <= k else scen[np.sort(rng.choice(s, size=k, replace=False))]
    return {"version": VERSION, "dg": int(dg), "players": [int(x) for x in players], "K": int(rows.shape[0]),
            "scale": SCALE, "data": encode(rows), "inputs": inputs,
            "generated_at": (now or datetime.now(timezone.utc)).isoformat()}


def load(d: dict) -> tuple[list[int], np.ndarray]:
    if int(d.get("version", 0)) != VERSION:
        raise ValueError(f"unsupported bank version {d.get('version')}")
    players = [int(x) for x in d["players"]]
    return players, decode(d["data"], int(d["K"]), len(players), int(d.get("scale", SCALE)))


def resample(scen: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n rows drawn uniformly with replacement (float32)."""
    return scen[rng.integers(0, scen.shape[0], size=n)].astype(np.float32, copy=False)


def columns(bank_players: list, pool_ids) -> np.ndarray:
    """Column index in the bank for each pool player id (-1 when absent)."""
    pos = {int(x): i for i, x in enumerate(bank_players)}
    return np.array([pos.get(int(i), -1) for i in pool_ids], dtype=np.int64)


def inputs_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def write(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(d, separators=(",", ":")))
    tmp.replace(path)


def prune(folder: Path, locked_before: dict[int, datetime] | None = None, now: datetime | None = None,
          keep_days: int = KEEP_DAYS, keep: set | None = None) -> list[str]:
    """Delete banks of slates that locked (or, unknown, were written) more than
    keep_days ago; slates in `keep` (still listed) are never pruned. Returns the
    removed file names."""
    now = now or datetime.now(timezone.utc)
    gone = []
    for f in sorted(Path(folder).glob("*.json")) if Path(folder).exists() else []:
        try:
            dg = int(f.stem)
        except ValueError:
            continue
        if keep and dg in keep:
            continue
        lock = (locked_before or {}).get(dg)
        stamp = lock if lock is not None else datetime.fromtimestamp(f.stat().st_mtime, timezone.utc)
        if now - stamp > timedelta(days=keep_days):
            f.unlink()
            gone.append(f.name)
    return gone


def summary(scen: np.ndarray) -> dict:
    """Per-player mean and q10/q50/q90 (for checks)."""
    return {"mean": scen.mean(axis=0), "q10": np.quantile(scen, 0.1, axis=0), "q50": np.quantile(scen, 0.5, axis=0),
            "q90": np.quantile(scen, 0.9, axis=0)}


def now_ms() -> int:
    return int(time.time() * 1000)


def curve(points: np.ndarray, salary: int, boom_multiple: float = 5.0, bust_multiple: float = 3.0) -> dict:
    """Projection fields for one player from his scenario column (mean, median,
    q at distribution.U_SAMPLE, spread, boom / bust vs salary)."""
    from ..distribution import U_SAMPLE
    x = np.asarray(points, dtype=np.float64)
    if not len(x) or float(x.max()) <= 0:
        return {"mean": 0.0, "proj": 0.0, "q": [0.0] * len(U_SAMPLE), "std_dev": 0.0, "ceiling": 0.0, "floor": 0.0,
                "boom": 0.0, "bust": 1.0 if salary else 0.0, "value": 0.0}
    q = np.maximum.accumulate(np.quantile(x, U_SAMPLE))
    k = salary / 1000.0 if salary else 0.0
    med = float(np.quantile(x, 0.5))
    return {"mean": round(float(x.mean()), 2), "proj": round(med, 2), "q": [round(float(v), 2) for v in q],
            "std_dev": round(float(x.std()), 2), "ceiling": round(float(np.quantile(x, 0.85)), 2),
            "floor": round(float(np.quantile(x, 0.15)), 2),
            "boom": round(float((x >= boom_multiple * k).mean()), 4) if k else 0.0,
            "bust": round(float((x < bust_multiple * k).mean()), 4) if k else 0.0,
            "value": round(med / k, 3) if k else 0.0}
