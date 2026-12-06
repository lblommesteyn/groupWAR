"""CAUSAL.md C7: fatigue. Back-to-back x quarter (primary), stint continuous-time gradient (secondary).
RATINGS_DIR=c3_ratings python causal_c7.py   (PC)"""
import json
from collections import defaultdict
from datetime import date, timedelta

import numpy as np

import causal_common as cc
import causal_feas as cf
import ms_stint_eval as se
import next_common as nc
import pickle
import ms_spm as sp


def cont_seconds():
    """Per Data row: (mean continuous on-floor seconds at stint start, offense five; same for defense five)."""
    out = []
    for f in ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl'):
        d = pickle.load(open(sp.OUT / f, 'rb'))
        byg = defaultdict(list)
        for s in d['stints']:
            byg[s['game_id']].append(s)
        val = {}
        for g, st in byg.items():
            entry = {}
            prev = (set(), set())
            for s in sorted(st, key=lambda s: s['t0']):
                if abs(s['t0'] - 1440) < 1e-9:
                    entry = {}  # halftime reset
                for k in (0, 1):
                    for p in s['lineup'][k]:
                        if p not in prev[k] or p not in entry:
                            entry[p] = s['t0']
                val[id(s)] = [np.mean([s['t0'] - entry[p] for p in s['lineup'][k]]) for k in (0, 1)]
                prev = (set(s['lineup'][0]), set(s['lineup'][1]))
        for s in d['stints']:
            for k in (0, 1):
                if s['poss_team'][k] > 0:
                    out.append((val[id(s)][k], val[id(s)][1 - k]))
    return np.array(out)


def wls(A, y, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]


def main():
    Dt = nc.NData(); Dk = se.load_darko_od()
    R = cc.row_index(); assert len(R) == len(Dt.Y)
    CS = cont_seconds(); assert len(CS) == len(Dt.Y)
    TM = nc.games_table()
    played = defaultdict(set)
    for g, (h, a, d) in TM.items():
        played[h].add(d); played[a].add(d)
    t0 = np.array([r[1] for r in R], float)
    Q = np.minimum((t0 // 720).astype(int) + 1, 4)  # OT counted with Q4
    res = np.zeros(len(R)); inb = np.zeros(len(R), bool)
    for f, season, b0 in nc.blocks('test'):
        B = nc.Block(Dt, f, season, b0); M = cc.Models(Dt, Dk, B)
        res[B.tr] = Dt.Y[B.tr] - M.pred_duncan; inb[B.tr] = True
    rows = np.flatnonzero(inb)
    gid = np.array(Dt.gids)[Dt.GI]
    # (game, quarter) home net residual
    cell = defaultdict(lambda: [0.0, 0.0])
    for i in rows:
        c = cell[(gid[i], Q[i])]
        c[0] += (1 if Dt.H[i] == 1 else -1) * Dt.W[i] * res[i] / 100; c[1] += Dt.W[i] / 2
    keys = list(cell); games = sorted({k[0] for k in keys}); gix = {g: j for j, g in enumerate(games)}
    def b2b(team, d):
        return int(str(date.fromisoformat(d) - timedelta(days=1)) in played[team])
    bd = {g: b2b(TM[g][0], TM[g][2]) - b2b(TM[g][1], TM[g][2]) for g in games}
    y = np.array([100 * cell[k][0] / cell[k][1] for k in keys]); w = np.array([cell[k][1] for k in keys])
    q = np.array([k[1] for k in keys]); x = np.array([bd[k[0]] for k in keys]); kg = np.array([gix[k[0]] for k in keys])
    A = np.column_stack([(q == j).astype(float) for j in (1, 2, 3, 4)] + [(q == j) * x for j in (1, 2, 3, 4)])
    # secondary: row-level stint fatigue
    F = (CS[rows, 0] - CS[rows, 1]) / 60
    A2 = np.column_stack([(Q[rows] == j).astype(float) for j in (1, 2, 3, 4)] + [F])
    rg = np.array([gix.get(gid[i], -1) for i in rows])

    def stat(mult):
        ww = w * mult[kg]; c = wls(A, y, ww); bq = c[4:]
        wq = np.array([(ww * (q == j) * (x != 0)).sum() for j in (1, 2, 3, 4)])
        m2 = mult[rg] * Dt.W[rows]
        c2 = wls(A2, res[rows], m2)
        return dict(b_q1=bq[0], b_q2=bq[1], b_q3=bq[2], b_q4=bq[3], q4_minus_q1=bq[3] - bq[0],
                    mean_b=(bq * wq).sum() / wq.sum(), stint_fatigue_per_min=c2[4])
    point = stat(np.ones(len(games)))
    rng = np.random.default_rng(0)
    draws = [stat(np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games)).astype(float)) for _ in range(2000)]
    ci = {k: [round(float(np.percentile([d[k] for d in draws], p)), 3) for p in (2.5, 97.5)] for k in point}
    out = dict(games=len(games), b2b_games=int(sum(v != 0 for v in bd.values())),
               point={k: round(float(v), 3) for k, v in point.items()}, ci95=ci,
               F_sd_min=round(float(F.std()), 2))
    print(json.dumps(out, indent=1))
    json.dump(out, open(cf.OUTD / 'c7.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
