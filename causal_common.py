"""Shared pieces for the CAUSAL.md tests: foul-benching events with the replacement player, the Data row index
(gid, t0, t1, offense side), and per-block mapped predictions for DUNCAN (duncan2) and DARKO on the test rows.
"""
import os, pickle
from collections import defaultdict

import numpy as np

import causal_feas as cf
import ms_spm as sp
import ms_stint_eval as se
import next_common as nc


def bench_events(qmax=3):
    """Foul benchings (player leaves <= 30 s after a personal foul) in Q1..qmax, as causal_feas.part_a.
    Returns dicts: gid, x (benched player), r (single entrant replacing him at the exit, or None), side (0 home),
    ex, end (min(return, period end)), trouble, q, foulno, t_foul, ret (return time or None)."""
    S, G, fouls = cf.load()
    out = []
    for gid, fl in fouls.items():
        st = S[gid]; iv = cf.on_court(st); cnt = defaultdict(int); gend = st[-1]['t1']
        for t, q, p, _ in fl:
            cnt[p] += 1
            if q > qmax or p not in iv:
                continue
            cur = [x for x in iv[p] if x[0] < t <= x[1] + 1e-9]
            if not cur or cur[0][1] >= gend - 1e-9 or cur[0][1] - t > 30:
                continue
            ex = cur[0][1]
            nxt = [x[0] for x in iv[p] if x[0] >= ex]
            end = min(nxt[0] if nxt else gend, cf.pend(q))
            if end <= ex:
                continue
            before = next((s for s in st if abs(s['t1'] - ex) < 1e-9), None)
            after = next((s for s in st if abs(s['t0'] - ex) < 1e-9), None)
            side = 0 if p in st[0]['lineup'][0] or any(p in s['lineup'][0] for s in st) else 1
            r = None
            if before is not None and after is not None:
                ent = set(after['lineup'][side]) - set(before['lineup'][side])
                if len(ent) == 1:
                    r = ent.pop()
            out.append(dict(gid=gid, x=p, r=r, side=side, ex=ex, end=end, trouble=int(cnt[p] == q + 1), q=q,
                            foulno=cnt[p], t_foul=t, ret=nxt[0] if nxt else None, season=G[gid]['season']))
    return out


def row_index():
    """Per Data row: (gid, t0, t1, k) with k the offense side (0 home), in sp.Data's order."""
    R = []
    for f in ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl'):
        d = pickle.load(open(sp.OUT / f, 'rb'))
        for s in d['stints']:
            for k in (0, 1):
                if s['poss_team'][k] > 0:
                    R.append((s['game_id'], s['t0'], s['t1'], k))
    return R


class Models:
    """Per test block: mapped stint predictions and the per-player mapped contributions, for DUNCAN and DARKO.
    For row i: pred_M[i] = a_M + c_M * (sum offense contribs) + e_M * (sum defense contribs) + h_M * H.
    off_M[p], def_M[p] are the per-player contributions on the points-per-100 scale after the map."""

    def __init__(self, Dt, Dk, B, z=None):
        z = z if z is not None else np.load(nc.NEXT / os.environ.get('RATINGS_DIR', 'duncan2_ratings') / f'{B.b0}.npz')
        n = Dt.n
        pv = Dt.pred_rows(z['thv'], z['bv'], B.vr)
        cd = se.lin_fit([pv, Dt.H[B.vr]], Dt.Y[B.vr], Dt.W[B.vr])           # y = c0 + c1 pred + c2 H
        th, b = z['th'], z['b']
        self.duncan_off = cd[1] * th[:n]; self.duncan_def = cd[1] * th[n:]
        pt = Dt.pred_rows(th, b, B.tr)
        self.pred_duncan = se.lin_pred(cd, [pt, Dt.H[B.tr]])
        o, d = se.darko_vec(Dk, Dt.pids, B.vcut_s); o2, d2 = se.darko_vec(Dk, Dt.pids, B.b0)
        fv = [o[Dt.O[B.vr]].sum(1), d[Dt.D[B.vr]].sum(1), Dt.H[B.vr]]
        ck = se.lin_fit(fv, Dt.Y[B.vr], Dt.W[B.vr])                         # y = k0 + k1 sum o + k2 sum d + k3 H
        self.darko_off = ck[1] * o2; self.darko_def = ck[2] * d2
        self.pred_darko = se.lin_pred(ck, [o2[Dt.O[B.tr]].sum(1), d2[Dt.D[B.tr]].sum(1), Dt.H[B.tr]])
        self.pred_blend = 0.5 * (self.pred_duncan + self.pred_darko)
        self.blend_off = 0.5 * (self.duncan_off + self.darko_off); self.blend_def = 0.5 * (self.duncan_def + self.darko_def)
