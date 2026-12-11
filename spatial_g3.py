"""SPATIAL.md G3 (diagnostic): OFF1 + OFF2 in duncan-2's prior on the tracked 2026 test blocks (next5 harness).
Each cut uses only skill values from games before it. Offense prior gets a ridge adjustment of (plain RAPM - box
prior) on the two skills (z), as ms_trk2.  python spatial_g3.py  (PC; results/spatial/games_OFF{1,2}_2026.parquet)
-> results/spatial/g3.json
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV

import ms_spm as sp
import ms_stint_eval as se
import next_common as nc
import next4 as n4
import next5 as n5
from ms_fit import Pregame

OUT = nc.ROOT / 'results/spatial'; BLOCKS = ('2026-02-18', '2026-03-20', '2026-04-19'); MINS = {'OFF1': 2000, 'OFF2': 150}


def traits(day_s, date):
    T = {}
    for nm, mn in MINS.items():
        g = pd.read_parquet(OUT / f'games_{nm}_2026.parquet'); g = g[g.gid.map(date) < day_s]
        t = g.groupby('player')[['sum', 'size']].sum(); t = t[t['size'] >= mn]; T[nm] = t['sum'] / t['size']
    return pd.concat(T, axis=1).dropna()


def fits(Dt, cut, rows, day_s, date):
    y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y); n = Dt.n
    th0, b0, _ = n4.gridge(Dt, cut, y, m); ref = (n4.pull(Dt, cut, rows, th0, m), b0, None)
    th_raw, _ = Dt.ridge(np.flatnonzero(Dt.DAY < cut), y, np.zeros(2 * n), sp.LAM_TARGET, cut)
    T = traits(day_s, date); ps = [p for p in T.index if p in Dt.pix]; idx = np.array([Dt.pix[p] for p in ps], dtype=int)
    if len(ps) < 50:   # no tracked games before this cut yet (first block's validation cut): prior unchanged
        return ref, ref, dict(players=len(ps), note='no tracking before cut')
    F = T.loc[ps].values; F = (F - F.mean(0)) / F.std(0)
    bx = Dt.box_features(cut)[1]; w = np.minimum(bx[idx], 1500)
    reg = RidgeCV(alphas=np.logspace(0, 4, 9)).fit(F, th_raw[idx] - m[idx], sample_weight=w)
    m2 = m.copy(); m2[idx] += reg.predict(F)
    th1, b1, _ = n4.gridge(Dt, cut, y, m2); arm = (n4.pull(Dt, cut, rows, th1, m2), b1, None)
    return ref, arm, dict(players=len(ps), coef=reg.coef_.round(3).tolist(), r2=round(float(reg.score(F, th_raw[idx] - m[idx], sample_weight=w)), 3))


def main():
    Dt = n5.D5(); PG = Pregame(Dt); gl = pd.read_parquet(nc.LAT / 'gamelogs.parquet')
    date = dict(zip(gl.game_id.astype(str).str.zfill(10), gl.game_date.astype(str).str[:10])); rows = []
    for f, season, b0 in nc.blocks('test'):
        if b0 not in BLOCKS:
            continue
        B = nc.Block(Dt, f, season, b0)
        rv, av, iv_ = fits(Dt, B.vcut, B.vr, B.vcut_s, date); rt, at, it_ = fits(Dt, B.cut, B.tr, b0, date)
        out = dict(b0=b0, info_val=iv_, info_test=it_, sst=float(B.sst.sum()), n=len(B.test))
        iv = np.array([PG.teams(g) is not None for g in B.val]); it = np.array([PG.teams(g) is not None for g in B.test])
        for k, (fv, ft) in (('ref', (rv, rt)), ('spatial', (av, at))):
            pv, pt = n4.stint_pred(Dt, fv, B.vr), n4.stint_pred(Dt, ft, B.tr)
            lc = se.lin_fit([pv, Dt.H[B.vr]], Dt.Y[B.vr], Dt.W[B.vr]); ps_ = se.lin_pred(lc, [pt, Dt.H[B.tr]])
            out[f'{k}_sse'] = float((Dt.W[B.tr] * (Dt.Y[B.tr] - ps_) ** 2).sum())
            xv, xt = n4.pre_margins(Dt, PG, fv, B.val), n4.pre_margins(Dt, PG, ft, B.test)
            p = LogisticRegression(C=1e4).fit(xv[iv][:, None], B.yv[iv]).predict_proba(xt[it][:, None])[:, 1]
            out[f'{k}_ll'] = float(nc.ll(p, B.yt[it]).sum()); out['n_pre'] = int(it.sum())
        rows.append(out); print(b0, {k: v for k, v in out.items() if k.endswith(('sse', 'll'))}, it_, flush=True)
    P = pd.DataFrame(rows)
    res = dict(blocks=rows, d_stint_r2_e3=float((P.ref_sse.sum() - P.spatial_sse.sum()) / P.sst.sum() * 1e3),
               d_pre_ll=float((P.spatial_ll.sum() - P.ref_ll.sum()) / P.n_pre.sum()),
               per_block_d_r2_e3=((P.ref_sse - P.spatial_sse) / P.sst * 1e3).round(4).tolist())
    nc.jdump(res, OUT / 'g3.json'); print(json.dumps({k: v for k, v in res.items() if k != 'blocks'}, indent=1))


if __name__ == '__main__':
    main()
