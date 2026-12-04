"""DUNCAN_NEXT.md M3: context-aware player-level blend of DUNCAN (duncan2 ratings, incl. the mover pull) and DARKO.

  r_i = w_i ours_i + (1 - w_i) darko_i,   w_i = sigma(g0 + g1 mover_i + g2 log1p(minutes_i / 1000))
for both the offense and the defense rating; mover_i = the duncan2 mover flag at that cutoff, minutes_i = decayed
minutes (box_features) at that cutoff. DARKO o/d DPM (darko_vec, dated before the cutoff, unrated -1) mapped to
DUNCAN's scale with the ms_stint_eval linear maps fit on the 30-day validation stints before b0 (DARKO:
y ~ 1 + sum o + sum d + home; DUNCAN: y ~ 1 + prediction + home; darko_o -> (c_o / c_ours) o, darko_d -> (c_d / c_ours) d),
then shifted by a constant per side so its possession-weighted lineup sum on the validation rows equals DUNCAN's (a
constant is absorbed by the calibration; it only matters through the varying weights). The same map is used for the
blend at the validation cutoff and at b0. Intercepts / home term: duncan2's.
g = (g0, g1, g2) fit by pooled calibrated game log likelihood on the tuning blocks (grid -3..3 step 1, then
Nelder-Mead from the best grid point), frozen. Compared to duncan2, darko_cal and the plain 50/50 probability blend.
Guard: the 168 as-published games (darko_pub_rescore.py, block 2026-03-20): M3 recomputed with each published
player's DARKO o and d both shifted by half the gap between the published net DPM and the reconstructed one.
  python next_m3.py tune | test | summary      (PC)
"""
import bisect, json, sys, time
from datetime import date, timedelta
from itertools import product
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

import ms_stint_eval as se
import next_common as nc

FROZEN = nc.NEXT / 'm3_frozen.json'
sig = lambda x: 1 / (1 + np.exp(-x))


def game_matrix(Dt, rows, gs):
    """margin(theta, b) = M @ theta + h @ b for the games gs (as Data.margins)."""
    pos = {Dt.gix[g]: i for i, g in enumerate(gs)}
    gi = np.array([pos[x] for x in Dt.GI[rows]], int); s = np.where(Dt.H[rows] == 1, 1, -1) * Dt.W[rows] / 100
    cols = np.concatenate([Dt.O[rows], Dt.D[rows] + Dt.n], 1)
    M = csr_matrix((np.repeat(s, 10), (np.repeat(gi, 10), cols.ravel())), shape=(len(gs), 2 * Dt.n))
    hb = np.column_stack([np.bincount(gi, s, len(gs)), np.bincount(gi, s * Dt.H[rows], len(gs))])
    return M, hb


class Prep:
    """Per block: everything needed to score any g cheaply."""

    def __init__(self, Dt, Dk, f, season, b0, pub_shift=None):
        B = nc.Block(Dt, f, season, b0); self.B = B
        R = np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz'); n = Dt.n
        self.thv, self.bv, self.th, self.b = R['thv'], R['bv'], R['th'], R['b']
        self.mv_v, self.mv_t = R['mv_v'].astype(float), R['mv_t'].astype(float)
        self.lm_v = np.log1p(Dt.box_features(B.vcut)[1] / 1000); self.lm_t = np.log1p(Dt.box_features(B.cut)[1] / 1000)
        vr = B.vr
        ov, dv = se.darko_vec(Dk, Dt.pids, B.vcut_s); ot, dt = se.darko_vec(Dk, Dt.pids, b0)
        if pub_shift is not None:
            ot, dt = pub_shift(ot, dt)
        cd = se.lin_fit([ov[Dt.O[vr]].sum(1), dv[Dt.D[vr]].sum(1), Dt.H[vr]], Dt.Y[vr], Dt.W[vr])
        co = se.lin_fit([Dt.pred_rows(self.thv, self.bv, vr), Dt.H[vr]], Dt.Y[vr], Dt.W[vr])
        self.map = (cd[1] / co[1], cd[2] / co[1])
        w = Dt.W[vr]
        def mapped(o, d, th):
            to, td = self.map[0] * o, self.map[1] * d
            so = np.average(th[Dt.O[vr]].sum(1) - to[Dt.O[vr]].sum(1), weights=w) / 5
            sd = np.average(th[n + Dt.D[vr]].sum(1) - td[Dt.D[vr]].sum(1), weights=w) / 5
            return np.r_[to + so, td + sd]
        self.dkv, self.dkt = mapped(ov, dv, self.thv), mapped(ot, dt, self.th)
        self.Mv, self.hv = game_matrix(Dt, vr, B.val); self.Mt, self.ht = game_matrix(Dt, B.tr, B.test)

    def blend(self, g, at):
        th, dk, mv, lm = (self.thv, self.dkv, self.mv_v, self.lm_v) if at == 'v' else (self.th, self.dkt, self.mv_t, self.lm_t)
        w = sig(g[0] + g[1] * mv + g[2] * lm); w2 = np.r_[w, w]
        return w2 * th + (1 - w2) * dk

    def probs(self, g):
        xv = self.Mv @ self.blend(g, 'v') + self.hv @ self.bv; xt = self.Mt @ self.blend(g, 't') + self.ht @ self.b
        cal = LogisticRegression(C=1e4).fit(xv[:, None], self.B.yv)
        return cal.predict_proba(xt[:, None])[:, 1], xv, xt


def pooled_ll(preps, g):
    return float(np.mean(np.concatenate([nc.ll(P.probs(g)[0], P.B.yt) for P in preps])))


def tune():
    assert not FROZEN.exists(), 'already frozen'
    Dt = nc.NData(); Dk = se.load_darko_od()
    preps = [Prep(Dt, Dk, *blk) for blk in nc.blocks('tune')]
    ref = float(np.mean(np.concatenate([nc.ll(np.load(nc.NEXT / 'duncan2' / f'{P.B.b0}.npz')['p'], P.B.yt) for P in preps])))
    print('duncan2 tuning ll', round(ref, 5), 'maps', [np.round(P.map, 3).tolist() for P in preps], flush=True)
    grid = {}
    for g in product(range(-3, 4), repeat=3):
        grid[g] = pooled_ll(preps, np.array(g, float))
    best = min(grid, key=grid.get)
    print('grid best', best, round(grid[best], 5), flush=True)
    opt = minimize(lambda g: pooled_ll(preps, g), np.array(best, float), method='Nelder-Mead',
                   options=dict(xatol=1e-3, fatol=1e-6, maxiter=400))
    g = opt.x if opt.fun < grid[best] else np.array(best, float)
    top = sorted(grid.items(), key=lambda t: t[1])[:10]
    nc.jdump(dict(protocol='DUNCAN_NEXT.md M3 (2e5eb53)', criterion='pooled calibrated game log loss, tuning blocks 2020-21 + 2021-22',
                  g=[float(x) for x in g], tuning_log_loss=float(min(opt.fun, grid[best])), duncan2_tuning_log_loss=ref,
                  grid_best=list(best), grid_best_log_loss=grid[best], grid_top10=[[list(k), v] for k, v in top],
                  nelder_mead=dict(success=bool(opt.success), nit=int(opt.nit))), FROZEN)
    print('frozen g', g, flush=True)


def pub_shifter(Dt, b0):
    import ms_bench as mb
    PUB = json.load(open(nc.ROOT / 'results/benchmarks/darko_published.json'))
    lo = (date.fromisoformat(b0) - timedelta(days=10)).strftime('%Y%m%d'); hi = b0.replace('-', '')
    pub = {}
    for k, r in sorted(PUB.items()):            # as darko_pub_rescore.py: later snapshot overwrites
        if r['status'] != 'ok' or not (lo <= r['ts'][:8] <= hi):
            continue
        past = [x for x in r['rows'] if x[0] < b0]
        if past:
            pub[int(r['pid'])] = (past[-1][0], past[-1][1])

    def shift(o, d):
        o, d = o.copy(), d.copy()
        for p, (_, v) in pub.items():
            if p in Dt.pix:
                i = Dt.pix[p]; gap = v - (o[i] + d[i]); o[i] += gap / 2; d[i] += gap / 2
        return o, d
    _, _, secs = mb.load()
    def qualifying(test):
        q = []
        for g in test:
            c = tt = 0.0
            for side in secs[g]:
                for p, t in side.items():
                    c += t * (p in pub); tt += t
            q.append(tt > 0 and c / tt >= 0.90)
        return np.array(q)
    return shift, qualifying


def test():
    Fz = json.load(open(FROZEN)); g = np.array(Fz['g'])
    Dt = nc.NData(); Dk = se.load_darko_od()
    for f, season, b0 in nc.blocks('all'):
        P = Prep(Dt, Dk, f, season, b0)
        B = P.B
        ref = np.load(nc.NEXT / 'duncan2' / f'{b0}.npz')
        nc.save_block('m3_blend5050', B, dict(p=(ref['p'] + B.P['darko_cal']) / 2))
        if season in nc.TUNE_SEASONS:
            continue
        p, xv, xt = P.probs(g)
        thv, th = P.blend(g, 'v'), P.blend(g, 't')
        r = B.score(Dt, Dt.pred_rows(thv, P.bv, B.vr), Dt.pred_rows(th, P.b, B.tr))
        assert np.allclose(r['p'], p)
        wt = sig(g[0] + g[1] * P.mv_t + g[2] * P.lm_t)
        nc.save_block('m3', B, r, map=np.array(P.map), w_mean_minutes=np.average(wt, weights=np.expm1(P.lm_t) + 1e-9))
        if b0 == '2026-03-20':
            shift, qual = pub_shifter(Dt, b0)
            Pp = Prep(Dt, Dk, f, season, b0, pub_shift=shift)
            pp, _, _ = Pp.probs(g)
            np.savez(nc.NEXT / 'm3_pub_guard.npz', gid=np.array(B.test), win=B.yt, q=qual(B.test), m3_pub=pp, m3=p,
                     duncan2=ref['p'], darko_cal=B.P['darko_cal'])
        print(season, b0, f"m3 {nc.ll(p, B.yt).mean():.4f} duncan2 {nc.ll(ref['p'], B.yt).mean():.4f}", flush=True)


def summary():
    Fz = json.load(open(FROZEN)); res = dict(frozen_g=Fz['g'])
    res['M3'] = nc.compare('m3', which='test')
    res['blend5050'] = nc.compare('m3_blend5050', which='test')
    res['M3_minus_blend5050'] = nc.compare('m3', ref='m3_blend5050', which='test', darko=False)['arm_minus_ref']
    A = nc.load_arm('m3', 'test')
    res['mean_minutes_weighted_w'] = float(np.mean([a['w_mean_minutes'] for a in A]))
    z = dict(np.load(nc.NEXT / 'm3_pub_guard.npz')); q = z['q']; y = z['win'][q]
    L = {k: nc.ll(z[k][q], y) for k in ('m3_pub', 'm3', 'duncan2', 'darko_cal')}
    rng = np.random.default_rng(0); bs = rng.integers(0, len(y), (2000, len(y)))
    res['pub_guard'] = dict(games=int(q.sum()), log_loss={k: float(v.mean()) for k, v in L.items()},
                            **{f'{a}_minus_{b}': dict(d=float((L[a] - L[b]).mean()),
                                                     ci=np.percentile((L[a] - L[b])[bs].mean(1), [2.5, 97.5]).tolist())
                               for a, b in (('m3_pub', 'duncan2'), ('m3', 'duncan2'), ('m3_pub', 'm3'))})
    nc.jdump(res, nc.NEXT / 'm3_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    dict(tune=tune, test=test, summary=summary)[sys.argv[1]]()
