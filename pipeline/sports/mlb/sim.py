"""MLB game simulation (W4.14.3): a plate-appearance base-out simulation, vectorised over
S scenarios (S = 10,000 per game in production).

Per game, each team bats a 9-slot lineup. Each PA draws one of OUT7 (1B, 2B, 3B, HR,
BB+HBP, K, other out) from the batter's matchup vector against the pitcher on the mound:
the opposing starter until his batters-faced budget is used (or he has allowed
HOOK_RUNS), then the opposing bullpen. Baserunning uses simple advancement tables
(below), stolen-base attempts by the runner on first with second open, double plays and
sacrifice-style runs on outs. Extra innings start with a runner on second. A walk-off
ends the bottom half as soon as the home team leads.

Credited: hitters' 1B/2B/3B/HR/BB(+HBP)/R/RBI/SB; the starter's outs, H, BB+HBP, K, ER
(every run is earned; no errors are simulated), W, CG / shutout / no-hitter. The W is
simplified and flagged: the starter gets it when he records 15+ outs, his team leads
when he leaves and never loses the lead afterwards, and his team wins; otherwise a team
win goes to the bullpen (not a DK player we project).
"""
from __future__ import annotations

from dataclasses import dataclass

import json
from pathlib import Path

import numpy as np

MAX_PA_PER_HALF = 30
MAX_INNINGS = 13
# F1 (Wave 4c): the fitted mechanics constants (home field, exit centring, the September term,
# reached-on-error and the out-dependent advancement) live in mechanics.json, fitted offline on
# 2024-25 aggregates by calibrate.py. Identity / the 4b values reproduce the Wave 4b sim exactly.
MECHANICS_PATH = Path(__file__).with_name("mechanics.json")
MECH = json.loads(MECHANICS_PATH.read_text())["constants"]
HOME_MULT = np.array([float(MECH["home_mult"][k]) for k in ("1b", "2b", "3b", "hr", "bb", "k")])  # away: 1 / home
SUB_CENTRE = bool(MECH["sub_centre"])
SEPT_SUB_MULT = float(MECH["sept_sub_mult"])
# baserunning (probabilities); flagged as simple tables, not fitted per park
P_2ND_SCORES_ON_1B = 0.66             # < 2 outs
P_2ND_SCORES_ON_1B_2OUT = float(MECH["P_2ND_SCORES_ON_1B_2OUT"])    # 2 outs: running on contact
P_1ST_SCORES_ON_2B = 0.45             # < 2 outs
P_1ST_SCORES_ON_2B_2OUT = float(MECH["P_1ST_SCORES_ON_2B_2OUT"])
P_1ST_TO_3RD_ON_1B = 0.32
P_OUT_AT_HOME = 0.05                  # a runner sent home on a hit is thrown out
P_3RD_SCORES_ON_OUT = float(MECH["P_3RD_SCORES_ON_OUT"])            # < 2 outs: sacrifice fly / productive out
P_DOUBLE_PLAY = 0.24                  # < 2 outs, runner on first, ball in play out
P_1ST_TO_2ND_ON_OUT = float(MECH["P_1ST_TO_2ND_ON_OUT"])
P_2ND_TO_3RD_ON_OUT = float(MECH["P_2ND_TO_3RD_ON_OUT"])
P_ERROR = float(MECH["P_ERROR"])      # an "other out" is an error instead: batter safe, runners up one
P_WILD_PITCH = 0.020                  # per PA with runners on: every runner up one base
P_OUT_ON_BASES = 0.012                # per PA with runners on: the lead runner is out (pickoff, caught advancing)
SB_PER_PA = 0.95                      # share of a runner's per-opportunity attempt rate tried in one PA
HOOK_RUNS = 6
LEASH_BF = 5
PTS_O = np.array([3.0, 5.0, 8.0, 10.0, 2.0, 0.0, 0.0, 0.0])   # by outcome code 0..7 (7: reached on error)
NPA = 8                               # B9d ledger: PA indices 0..7 (an 8th+ PA is booked on index 7)
HITTER_PTS = {"1b": 3, "2b": 5, "3b": 8, "hr": 10, "r": 2, "rbi": 2, "bb": 2, "sb": 5}


@dataclass
class Side:
    bat_sp: np.ndarray        # 9 x 7: this team's batters vs the opposing starter
    bat_pen: np.ndarray       # 9 x 7: vs the opposing bullpen
    sb_att: np.ndarray        # 9: attempt rate per time on first
    sb_succ: np.ndarray       # 9
    sp_bf: float              # THIS team's starter: mean batters-faced budget (vs the other side)
    exit_p: np.ndarray | None = None   # B9d, 9 x 8: a substitute takes the slot's last j = 0..6 PAs / stays.
    #   None: the starter bats every PA of his slot (dk_h = the slot total). Given: dk_h is the
    #   STARTER's (the DK player); hitters[...] stay the slot's, plus starter_pa / starter_hr.
    # each field may carry a leading S axis (S x 9 x 7, S x 9, S) to batch many games in one call


def _cum(v: np.ndarray) -> np.ndarray:
    c = np.cumsum(v, axis=-1)
    c[..., -1] = 1.0
    return c


def simulate(away: Side, home: Side, S: int, rng: np.random.Generator, counters: dict | None = None) -> dict:
    """Joint outcomes of one game over S scenarios. Returns per side ("away", "home"):
    hitters: {stat: S x 9}, dk_h: S x 9, pa: S x 9; sp: {outs, h, bb, k, er, w, cg, sho, nh, dk};
    runs: S; plus "outs_by_inning" for the invariants test and "innings".
    `counters` (F1 calibration only): a dict filled per side (0 away, 1 home) with S-arrays of
    left on base, reached on error, runs scored on outs, outs made and extra-inning ghost
    runners. Bookkeeping only: no random draw and no output changes."""
    sides = (away, home)
    cnt = None
    if counters is not None:
        cnt = [{k: np.zeros(S, np.int32) for k in ("lob", "roe", "roo", "outs", "ghost")} for _ in range(2)]
        counters["sides"] = cnt
    # per-game inputs (9 x 7) or per-scenario inputs (S x 9 x 7: many games batched in one call)
    per = [np.ndim(s.bat_sp) == 3 for s in sides]
    cum_sp = [_cum(s.bat_sp) for s in sides]          # batting side b faces pitcher of side 1-b
    cum_pen = [_cum(s.bat_pen) for s in sides]
    sb_att = [np.broadcast_to(s.sb_att, (S, 9)) if np.ndim(s.sb_att) == 2 else np.broadcast_to(s.sb_att, (S, 9))
              for s in sides]
    sb_succ = [np.broadcast_to(s.sb_succ, (S, 9)) for s in sides]
    stats = [{k: np.zeros((S, 9), np.int16) for k in ("1b", "2b", "3b", "hr", "bb", "k", "r", "rbi", "sb", "cs", "pa")}
             for _ in sides]
    # B9d: the starter's exit. Every hitter point is booked by the slot's PA index (a runner's
    # R / SB under the PA on which he reached); after the game a substitute takes the slot's
    # last j PAs (j drawn from exit_p), and the starter keeps the points of the earlier ones.
    use_exit = [s.exit_p is not None for s in sides]
    led = [np.zeros((S, 9, NPA), np.float32) if use_exit[i] else None for i in range(2)]
    led_hr = [np.zeros((S, 9, NPA), np.int8) if use_exit[i] else None for i in range(2)]

    def _led(b, g, c, pts, k=None):
        """Book `pts` for global scenario rows g, slots c: under PA index k (the batter's
        current PA), or, for a runner, the PA on which he reached (the slot's PA count - 1)."""
        if g.size:
            if k is None:
                k = np.clip(stats[b]["pa"][g, c] - 1, 0, NPA - 1)
            led[b][g, c, k] += pts
    sp = [{k: np.zeros(S, np.int16) for k in ("outs", "h", "bb", "k", "er", "bf")} for _ in sides]
    sp_in = [np.ones(S, bool), np.ones(S, bool)]
    # starter budgets: normal around the mean, clipped
    budget = [np.clip(np.rint(rng.normal(np.asarray(s.sp_bf, float), 4.0, S)), 9, 36).astype(np.int16) for s in sides]
    lead_at_exit = [np.zeros(S, bool), np.zeros(S, bool)]
    exited_with_15 = [np.zeros(S, bool), np.zeros(S, bool)]
    lead_kept = [np.ones(S, bool), np.ones(S, bool)]
    exited = [np.zeros(S, bool), np.zeros(S, bool)]
    score = np.zeros((S, 2), np.int16)
    idx = np.zeros((S, 2), np.int16)                    # next batter slot per side
    over = np.zeros(S, bool)
    innings_played = np.zeros(S, np.int16)
    outs_log = []
    ar = np.arange(S)
    # A4B-1 (speed): each half-inning works only on its live scenarios (`rows`, compacted after
    # every PA). Every random draw is still rng.random(S), taken in the same order under the
    # same conditions and read at the live rows, so the output is bit-identical to the
    # full-width loop (pinned by tests/test_mlb_sim.py::test_simulate_output_pinned).
    for inning in range(1, MAX_INNINGS + 1):
        for b in (0, 1):                                # 0: top (away bats), 1: bottom (home bats)
            f = 1 - b                                   # fielding side
            active = ~over.copy()
            if b == 1 and inning >= 9:
                active &= ~(score[:, 1] > score[:, 0])  # home already ahead: no bottom half
            if not active.any():
                continue
            innings_played[active] = inning
            outs_g = np.zeros(S, np.int16)              # the half's outs, written back as rows finish
            rows = np.nonzero(active)[0]
            n = rows.size
            outs = np.zeros(n, np.int16)
            base = np.full((n, 3), -1, np.int16)        # occupant slot (-1 empty)
            resp = np.zeros((n, 3), bool)               # True: put on by the fielding starter
            if inning >= 10:                            # extra innings: the previous batter starts on second
                base[:, 1] = (idx[rows, b] - 1) % 9
                resp[:, 1] = False
                if cnt is not None:
                    cnt[b]["ghost"][rows] += 1
            st_b, sp_f = stats[b], sp[f]
            for _ in range(MAX_PA_PER_HALF):
                if not rows.size:
                    break
                # every row is live here (outs < 3)
                # the pitcher: the starter until his budget or the hook, then the bullpen
                # leash: a starter with 12-14 outs and a lead may face up to LEASH_BF more to finish the 5th
                spo, spbf, bud = sp_f["outs"][rows], sp_f["bf"][rows], budget[f][rows]
                sf, sb_ = score[rows, f], score[rows, b]
                leash = (spo >= 12) & (spo < 15) & (sf > sb_) & (spbf < bud + LEASH_BF)
                spin = sp_in[f][rows]
                pulled = spin & (((spbf >= bud) & ~leash) | (sp_f["er"][rows] >= HOOK_RUNS))
                if pulled.any():
                    gp = rows[pulled]
                    sp_in[f][gp] = False
                    exited[f][gp] = True
                    lead_at_exit[f][gp] = sf[pulled] > sb_[pulled]
                    exited_with_15[f][gp] = spo[pulled] >= 15
                    spin = spin & ~pulled
                live = np.ones(rows.size, bool)
                use_sp = spin.copy()
                slot = idx[rows, b]
                # stolen-base attempt: runner on first, second open, < 3 outs
                runner = base[:, 0]
                can = (runner >= 0) & (base[:, 1] < 0)
                if can.any():
                    rs = np.where(can, runner, 0)
                    att = can & (rng.random(S)[rows] < SB_PER_PA * sb_att[b][rows, rs])
                    if att.any():
                        ok = att & (rng.random(S)[rows] < sb_succ[b][rows, rs])
                        st_b["sb"][rows[ok], rs[ok]] += 1
                        if use_exit[b]:
                            _led(b, rows[ok], rs[ok], 5.0)
                        base[ok, 1], resp[ok, 1] = base[ok, 0], resp[ok, 0]
                        base[ok, 0] = -1
                        cs = att & ~ok
                        st_b["cs"][rows[cs], rs[cs]] += 1
                        base[cs, 0] = -1
                        outs[cs] += 1
                        sp_f["outs"][rows[cs & use_sp]] += 1
                        live = outs < 3
                        use_sp = use_sp & live
                if not live.any():
                    outs_g[rows] = outs
                    if cnt is not None:
                        cnt[b]["lob"][rows] += (base >= 0).sum(1)
                        cnt[b]["outs"][rows] += outs
                    rows = rows[:0]
                    break
                if per[b]:
                    cp = np.where(use_sp[:, None], cum_sp[b][rows, slot], cum_pen[b][rows, slot])
                else:
                    cp = np.where(use_sp[:, None], cum_sp[b][slot], cum_pen[b][slot])
                o = (rng.random(S)[rows][:, None] > cp).sum(1)
                o = np.where(live, o, -1)
                bs = slot
                if use_exit[b]:
                    pidx = np.clip(st_b["pa"][rows, bs], 0, NPA - 1)     # B9d: this PA's index in its slot
                st_b["pa"][rows[live], bs[live]] += 1
                sp_f["bf"][rows[use_sp]] += 1
                runs = np.zeros(rows.size, np.int16)
                er_sp = np.zeros(rows.size, np.int16)

                def score_runner(mask, j):
                    occ = base[:, j]
                    m = mask & (occ >= 0)
                    g = rows[m]
                    st_b["r"][g, occ[m]] += 1
                    if use_exit[b]:
                        _led(b, g, occ[m], 2.0)
                    runs[m] += 1
                    er_sp[m & resp[:, j]] += 1
                    base[m, j] = -1
                    resp[m, j] = False
                    return m

                # HR
                m = o == 3
                if m.any():
                    for j in (2, 1, 0):
                        score_runner(m, j)
                    st_b["r"][rows[m], bs[m]] += 1
                    runs[m] += 1
                    er_sp[m & use_sp] += 1
                # 3B
                m = o == 2
                if m.any():
                    for j in (2, 1, 0):
                        score_runner(m, j)
                    base[m, 2], resp[m, 2] = bs[m], use_sp[m]
                # 2B
                m = o == 1
                if m.any():
                    score_runner(m, 2)
                    score_runner(m, 1)
                    from1 = m & (base[:, 0] >= 0)
                    sc = from1 & (rng.random(S)[rows] < np.where(outs == 2, P_1ST_SCORES_ON_2B_2OUT, P_1ST_SCORES_ON_2B))
                    score_runner(sc, 0)
                    mv = from1 & ~sc
                    base[mv, 2], resp[mv, 2] = base[mv, 0], resp[mv, 0]
                    base[mv, 0] = -1
                    base[m, 1], resp[m, 1] = bs[m], use_sp[m]
                # 1B
                m = o == 0
                if m.any():
                    score_runner(m, 2)
                    from2 = m & (base[:, 1] >= 0)
                    send = from2 & (rng.random(S)[rows] < np.where(outs == 2, P_2ND_SCORES_ON_1B_2OUT, P_2ND_SCORES_ON_1B))
                    thrown = send & (rng.random(S)[rows] < P_OUT_AT_HOME)
                    score_runner(send & ~thrown, 1)
                    base[thrown, 1] = -1
                    resp[thrown, 1] = False
                    outs[thrown] += 1
                    sp_f["outs"][rows[thrown & use_sp]] += 1
                    mv = from2 & ~send
                    base[mv, 2], resp[mv, 2] = base[mv, 1], resp[mv, 1]
                    base[mv, 1] = -1
                    f1 = m & (base[:, 0] >= 0)
                    to3 = f1 & (base[:, 2] < 0) & (rng.random(S)[rows] < P_1ST_TO_3RD_ON_1B)
                    base[to3, 2], resp[to3, 2] = base[to3, 0], resp[to3, 0]
                    f1 = f1 & ~to3
                    base[f1, 1], resp[f1, 1] = base[f1, 0], resp[f1, 0]
                    base[m, 0], resp[m, 0] = bs[m], use_sp[m]
                # BB / HBP: forced advances
                m = o == 4
                if m.any():
                    full1 = m & (base[:, 0] >= 0)
                    full2 = full1 & (base[:, 1] >= 0)
                    full3 = full2 & (base[:, 2] >= 0)
                    score_runner(full3, 2)
                    base[full2, 2], resp[full2, 2] = base[full2, 1], resp[full2, 1]
                    base[full1, 1], resp[full1, 1] = base[full1, 0], resp[full1, 0]
                    base[m, 0], resp[m, 0] = bs[m], use_sp[m]
                # K
                m = o == 5
                outs[m] += 1
                sp_f["outs"][rows[m & use_sp]] += 1
                # other out
                err = (o == 6) & (rng.random(S)[rows] < P_ERROR)
                if err.any():                      # reached on error: no hit, no out, runners up one (unearned)
                    sc3 = err & (base[:, 2] >= 0)
                    occ = base[:, 2]
                    st_b["r"][rows[sc3], occ[sc3]] += 1
                    if use_exit[b]:
                        _led(b, rows[sc3], occ[sc3], 2.0)
                    runs[sc3] += 1
                    base[err, 2], resp[err, 2] = base[err, 1], False
                    base[err, 1], resp[err, 1] = base[err, 0], False
                    base[err, 0], resp[err, 0] = bs[err], False
                    o = np.where(err, 7, o)
                    if cnt is not None:
                        cnt[b]["roe"][rows[err]] += 1
                m = o == 6
                if m.any():
                    lt2 = m & (outs < 2)
                    dp = lt2 & (base[:, 0] >= 0) & (rng.random(S)[rows] < P_DOUBLE_PLAY)
                    base[dp, 0] = -1
                    resp[dp, 0] = False
                    add = np.where(dp, 2, 1).astype(np.int16) * m
                    outs_after = outs + add
                    sac = lt2 & ~dp & (base[:, 2] >= 0) & (rng.random(S)[rows] < P_3RD_SCORES_ON_OUT) & (outs_after < 3)
                    score_runner(sac, 2)
                    if cnt is not None:
                        cnt[b]["roo"][rows[sac]] += 1
                    adv = lt2 & ~dp & (base[:, 1] >= 0) & (base[:, 2] < 0) & \
                        (rng.random(S)[rows] < P_2ND_TO_3RD_ON_OUT) & (outs_after < 3)
                    base[adv, 2], resp[adv, 2] = base[adv, 1], resp[adv, 1]
                    base[adv, 1] = -1
                    adv1 = lt2 & ~dp & (base[:, 0] >= 0) & (base[:, 1] < 0) & \
                        (rng.random(S)[rows] < P_1ST_TO_2ND_ON_OUT) & (outs_after < 3)
                    base[adv1, 1], resp[adv1, 1] = base[adv1, 0], resp[adv1, 0]
                    base[adv1, 0] = -1
                    rec = np.minimum(add, 3 - outs)
                    mu = m & use_sp
                    sp_f["outs"][rows[mu]] += rec[mu]
                    outs = np.minimum(outs_after, 3).astype(np.int16)
                # credit
                for k, code in (("1b", 0), ("2b", 1), ("3b", 2), ("hr", 3), ("bb", 4), ("k", 5)):
                    mm = o == code
                    if mm.any():
                        st_b[k][rows[mm], bs[mm]] += 1
                hit = (o >= 0) & (o <= 3) & use_sp
                sp_f["h"][rows[hit]] += 1
                sp_f["bb"][rows[(o == 4) & use_sp]] += 1
                sp_f["k"][rows[(o == 5) & use_sp]] += 1
                rb = live & (o != 7)
                st_b["rbi"][rows[rb], bs[rb]] += runs[rb]
                if use_exit[b]:                    # the batter's own points of this PA, booked once (B9d)
                    oo = np.clip(o, 0, 7)
                    bat = PTS_O[oo] + np.where(rb, 2.0 * runs, 0.0) + np.where(o == 3, 2.0, 0.0)
                    bm = live & (bat > 0)
                    _led(b, rows[bm], bs[bm], bat[bm], pidx[bm])
                    hrm = o == 3
                    if hrm.any():
                        led_hr[b][rows[hrm], bs[hrm], pidx[hrm]] += 1
                on = (base >= 0).any(1)
                wp = live & (outs < 3) & on & (rng.random(S)[rows] < P_WILD_PITCH)
                if wp.any():                       # wild pitch / passed ball: every runner up one (no RBI)
                    score_runner(wp, 2)
                    base[wp, 2], resp[wp, 2] = base[wp, 1], resp[wp, 1]
                    base[wp, 1], resp[wp, 1] = base[wp, 0], resp[wp, 0]
                    base[wp, 0] = -1
                    on = (base >= 0).any(1)
                oob = live & ~wp & (outs < 3) & on & (rng.random(S)[rows] < P_OUT_ON_BASES)
                if oob.any():
                    lead = np.where(base[:, 2] >= 0, 2, np.where(base[:, 1] >= 0, 1, 0))
                    base[oob, lead[oob]] = -1
                    resp[oob, lead[oob]] = False
                    outs[oob] += 1
                    sp_f["outs"][rows[oob & use_sp]] += 1
                sp_f["er"][rows] += er_sp
                score[rows, b] += runs
                gl = rows[live]
                idx[gl, b] = (idx[gl, b] + 1) % 9
                # the fielding team's starter has left: a lost lead takes his W away (rows outside
                # this half cannot change: their scores and exits are unchanged since they were last checked)
                lead_kept[f][rows] &= ~(exited[f][rows] & (score[rows, f] <= score[rows, b]))
                # walk-off
                outs_true = outs
                if b == 1 and inning >= 9:
                    if cnt is not None:
                        outs_true = outs.copy()
                    outs[score[rows, 1] > score[rows, 0]] = 3
                done = outs >= 3
                if done.any():
                    outs_g[rows[done]] = outs[done]
                    if cnt is not None:
                        cnt[b]["lob"][rows[done]] += (base[done] >= 0).sum(1)
                        cnt[b]["outs"][rows[done]] += outs_true[done]
                    keep = ~done
                    rows, outs, base, resp = rows[keep], outs[keep], base[keep], resp[keep]
            if rows.size:
                outs_g[rows] = outs
                if cnt is not None:
                    cnt[b]["lob"][rows] += (base >= 0).sum(1)
                    cnt[b]["outs"][rows] += outs
            outs_log.append((inning, b, np.where(active, outs_g, -1)))
        # game over after a complete inning >= 9 with a leader
        if inning >= 9:
            over |= score[:, 0] != score[:, 1]
        if over.all():
            break
    tie = ~over                                          # still tied after MAX_INNINGS: a coin flip run
    if tie.any():
        w = rng.random(S) < 0.5
        for side, m in ((0, tie & w), (1, tie & ~w)):
            score[m, side] += 1
            np.add.at(stats[side]["r"], (ar[m], ((idx[m, side] - 1) % 9)), 1)   # credited, no RBI
            if use_exit[side]:
                sl = ((idx[:, side] - 1) % 9).astype(np.int64)
                _led(side, ar[m], sl[m], 2.0)
    out = {"innings": innings_played, "outs_log": outs_log, "score": score}
    for b, name in ((0, "away"), (1, "home")):
        st = stats[b]
        dk = sum(HITTER_PTS[k] * st[k].astype(np.float32) for k in HITTER_PTS)
        if use_exit[b]:                                  # B9d: the starter's own points (the DK player)
            ep = np.broadcast_to(np.asarray(sides[b].exit_p, float), (S, 9, 8))
            c = np.cumsum(ep, axis=-1)
            c[..., -1] = 1.0
            j = (rng.random((S, 9))[..., None] > c).sum(-1)
            j = np.where(j >= 7, 0, j)                   # category 7: the starter stays
            cut = np.maximum(st["pa"].astype(np.int32) - j, 0)
            keep = np.arange(NPA)[None, None, :] < np.minimum(cut, NPA)[..., None]
            keep[..., NPA - 1] |= cut > NPA - 1          # index 7 also holds PAs 9+
            dk = (led[b] * keep).sum(-1).astype(np.float32)
            st = {**st, "starter_pa": np.minimum(st["pa"], cut).astype(np.int16),
                  "starter_hr": (led_hr[b] * keep).sum(-1).astype(np.int16)}
        win = score[:, b] > score[:, 1 - b]
        # a starter still in at the end pitched the whole game
        cg = sp_in[b].copy()
        never_left_or_ok = np.where(exited[b], exited_with_15[b] & lead_at_exit[b] & lead_kept[b],
                                    sp[b]["outs"] >= 15)
        w_sp = win & never_left_or_ok
        sho = cg & (score[:, 1 - b] == 0)
        nh = cg & (sp[b]["h"] == 0)
        p = sp[b]
        dk_p = (0.75 * p["outs"] + 2 * p["k"] + 4 * w_sp - 2 * p["er"] - 0.6 * (p["h"] + p["bb"])
                + 2.5 * cg + 2.5 * sho + 5 * nh).astype(np.float32)
        out[name] = {"hitters": st, "dk_h": dk, "runs": score[:, b].astype(np.int16),
                     "sp": {**p, "w": w_sp, "cg": cg, "sho": sho, "nh": nh, "dk": dk_p},
                     "team_win": win, "bullpen_w": win & ~w_sp}
    return out
