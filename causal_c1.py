"""CAUSAL.md test C1 (protocol frozen in 261829a): rating accuracy on foul-shock lineups vs ordinary lineups.

Per test block (next_common harness): duncan2 ratings saved by next_ref.py (results/next/duncan2_ratings/{b0}.npz),
DARKO at b0 / validation cut via darko_vec, linear stint maps fit on the validation stints (as Block.score /
Block.darko), blend = mean of the two mapped predictions. Rows are labelled shock / placebo / ordinary from the
foul-benching windows. Output: results/causal/c1.json.   python causal_c1.py   (PC)
"""
import json, os, pickle
from collections import defaultdict

import numpy as np

import causal_feas as cf
import ms_spm as sp
import ms_stint_eval as se
import next_common as nc


def bench_windows():
    """(gid, start, end, trouble) for Q1-Q3 foul benchings (<= 30 s after the foul), as causal_feas.part_a."""
    S, G, fouls = cf.load()
    out = []
    for gid, fl in fouls.items():
        iv = cf.on_court(S[gid]); cnt = defaultdict(int); gend = S[gid][-1]['t1']
        for t, q, p, _ in fl:
            cnt[p] += 1
            if q > 3 or p not in iv:
                continue
            cur = [x for x in iv[p] if x[0] < t <= x[1] + 1e-9]
            if not cur or cur[0][1] >= gend - 1e-9 or cur[0][1] - t > 30:
                continue
            ex = cur[0][1]
            nxt = [x[0] for x in iv[p] if x[0] >= ex]
            end = min(nxt[0] if nxt else gend, cf.pend(q))
            if end > ex:
                out.append((gid, ex, end, int(cnt[p] == q + 1)))
    return out


def row_index():
    """Per Data row: (gid, t0, t1), rebuilt in sp.Data's order (same files, same skip rule)."""
    R = []
    for f in ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl'):
        d = pickle.load(open(sp.OUT / f, 'rb'))
        for s in d['stints']:
            for k in (0, 1):
                if s['poss_team'][k] > 0:
                    R.append((s['game_id'], s['t0'], s['t1']))
    return R


def main():
    Dt = nc.NData(); Dk = se.load_darko_od()
    R = row_index(); assert len(R) == len(Dt.Y), (len(R), len(Dt.Y))
    gid_r = np.array([r[0] for r in R]); assert (gid_r == np.array(Dt.gids)[Dt.GI]).all()
    t0 = np.array([r[1] for r in R], float); t1 = np.array([r[2] for r in R], float)
    W = bench_windows()
    by_g = defaultdict(list)
    for g, a, b, tr in W:
        by_g[g].append((a, b, tr))
    lab = np.zeros(len(R), int)  # 0 ordinary, 1 shock, 2 placebo (non-trouble benching), shock wins overlaps
    for i, (g, a, b) in enumerate(R):
        for (x, y, tr) in by_g.get(g, ()):
            if a >= x - 1e-9 and b <= y + 1e-9:
                lab[i] = 1 if tr else (lab[i] if lab[i] == 1 else 2)
    print('windows', len(W), 'trouble', sum(w[3] for w in W), 'rows shock', (lab == 1).sum(), 'placebo', (lab == 2).sum(), flush=True)

    rec = defaultdict(list)  # per test game: arrays to bootstrap
    for f, season, b0 in nc.blocks('test'):
        B = nc.Block(Dt, f, season, b0)
        z = np.load(nc.NEXT / os.environ.get('RATINGS_DIR', 'duncan2_ratings') / f'{b0}.npz')
        assert list(z['pids']) == list(Dt.pids)
        pv_d, pt_d = Dt.pred_rows(z['thv'], z['bv'], B.vr), Dt.pred_rows(z['th'], z['b'], B.tr)
        o, d = se.darko_vec(Dk, Dt.pids, B.vcut_s); o2, d2 = se.darko_vec(Dk, Dt.pids, B.b0)
        fv = [o[Dt.O[B.vr]].sum(1), d[Dt.D[B.vr]].sum(1), Dt.H[B.vr]]
        ft = [o2[Dt.O[B.tr]].sum(1), d2[Dt.D[B.tr]].sum(1), Dt.H[B.tr]]
        yv, wv = Dt.Y[B.vr], Dt.W[B.vr]
        pk = se.lin_pred(se.lin_fit(fv, yv, wv), ft)
        pd_ = se.lin_pred(se.lin_fit([pv_d, Dt.H[B.vr]], yv, wv), [pt_d, Dt.H[B.tr]])
        pb = 0.5 * (pk + pd_)
        y, w, L = Dt.Y[B.tr], Dt.W[B.tr], lab[B.tr]
        for gi in np.unique(B.tgi):
            m = B.tgi == gi
            rec['y'].append(y[m]); rec['w'].append(w[m]); rec['lab'].append(L[m])
            rec['duncan'].append(pd_[m]); rec['darko'].append(pk[m]); rec['blend'].append(pb[m])
        print(season, b0, 'shock rows', int((L == 1).sum()), flush=True)

    G = len(rec['y']); models = ('duncan', 'darko', 'blend')
    # per game, per label, per model: weighted SSE, weight sum; plus slope ingredients
    stats = {}
    for lv in (0, 1, 2):
        w_g = np.array([(rec['w'][g] * (rec['lab'][g] == lv)).sum() for g in range(G)])
        stats[(lv, 'w')] = w_g
        for mdl in models:
            stats[(lv, mdl)] = np.array([(rec['w'][g] * (rec['lab'][g] == lv) * (rec['y'][g] - rec[mdl][g]) ** 2).sum()
                                         for g in range(G)])

    def mse(idx, lv, mdl):
        return stats[(lv, mdl)][idx].sum() / stats[(lv, 'w')][idx].sum()

    def quantities(idx):
        q = {}
        for lv, nm in ((1, 'shock'), (0, 'ordinary'), (2, 'placebo')):
            for mdl in models:
                q[f'{nm}_mse_{mdl}'] = mse(idx, lv, mdl)
            q[f'{nm}_duncan_minus_darko'] = q[f'{nm}_mse_duncan'] - q[f'{nm}_mse_darko']
        q['contrast_shock'] = q['shock_duncan_minus_darko'] - q['ordinary_duncan_minus_darko']
        q['contrast_placebo'] = q['placebo_duncan_minus_darko'] - q['ordinary_duncan_minus_darko']
        q['contrast_shock_blend'] = (q['shock_mse_blend'] - q['shock_mse_darko']) - (q['ordinary_mse_blend'] - q['ordinary_mse_darko'])
        return q
    allidx = np.arange(G)
    point = quantities(allidx)
    rng = np.random.default_rng(0); bs = rng.integers(0, G, (2000, G))
    draws = [quantities(b) for b in bs]
    ci = {k: [float(np.percentile([d[k] for d in draws], 2.5)), float(np.percentile([d[k] for d in draws], 97.5))]
          for k in point}

    # secondary: calibration slopes (weighted LS of y on mapped prediction) per label and model
    Y = np.concatenate(rec['y']); Wt = np.concatenate(rec['w']); Lb = np.concatenate(rec['lab'])
    slopes = {}
    for lv, nm in ((1, 'shock'), (0, 'ordinary'), (2, 'placebo')):
        m = Lb == lv
        for mdl in models:
            P = np.concatenate(rec[mdl])[m]
            c = se.lin_fit([P], Y[m], Wt[m])
            slopes[f'{nm}_{mdl}'] = round(float(c[1]), 3)
    out = dict(games=G, rows={nm: int((Lb == lv).sum()) for lv, nm in ((1, 'shock'), (0, 'ordinary'), (2, 'placebo'))},
               poss={nm: round(float(Wt[Lb == lv].sum())) for lv, nm in ((1, 'shock'), (0, 'ordinary'), (2, 'placebo'))},
               point={k: round(float(v), 3) for k, v in point.items()}, ci95={k: [round(a, 3), round(b, 3)] for k, (a, b) in ci.items()},
               slopes=slopes)
    print(json.dumps(out, indent=1))
    json.dump(out, open(cf.OUTD / os.environ.get('C1_OUT', 'c1.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
