"""DUNCAN_USAGE.md: duncan-2 + one learned usage-overlap column, H1 data (2013-14 on), next5 harness.
  python next_usage.py run       (PC) -> results/usage/{b0}.npz
  python next_usage.py summary   -> results/usage/summary.json
"""
import json, sys, time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

import ms_stint_eval as se
import next_common as nc
import next4 as n4
import next5 as n5
import next5_h1 as h1
from floor_ceiling import block_skills, SK
from ms_fit import Pregame

OUT = nc.ROOT / 'results/usage'
UI = SK.index('usage')


def usage_z(Dt, gl, day):
    return block_skills(gl, day, Dt.pix, Dt.n)[:, UI]


def overlap(Dt, u):
    U = u[Dt.O]; return (U.sum(1) ** 2 - (U ** 2).sum(1)) / 2


def fit_pair(Dt, cut, rows, C):
    y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y)
    th, b, _ = n4.gridge(Dt, cut, y, m); ref = (n4.pull(Dt, cut, rows, th, m), b, None)
    th, b, e = n4.gridge(Dt, cut, y, m, extra=csr_matrix(C[:, None]), pen_extra=1.0)
    return ref, (n4.pull(Dt, cut, rows, th, m), b, None), float(e[0])


def pre(Dt, PG, f, e, u, gs):
    base = n4.pre_margins(Dt, PG, f, gs)
    if e is None:
        return base
    out = []
    for g, x in zip(gs, base):
        T = PG.teams(g)
        if T is None or np.isnan(x):
            out.append(np.nan); continue
        ec = []
        for side in T:
            su = sum(s * u[Dt.pix[p]] for p, s in side if p in Dt.pix); s2 = sum(s * s * u[Dt.pix[p]] ** 2 for p, s in side if p in Dt.pix)
            ec.append((su ** 2 - s2) / 2)
        out.append(x + e * (ec[0] - ec[1]))
    return np.array(out, float)


def run():
    Dt = h1.HData(); PG = Pregame(Dt); OUT.mkdir(parents=True, exist_ok=True)
    gl = pd.read_parquet(h1.LAT / 'gamelogs_1326.parquet'); gl['game_date'] = gl.game_date.astype(str).str[:10]
    if 'playoff' not in gl:
        gl['playoff'] = gl.game_id.astype(str).str.zfill(10).str[:3].eq('004').astype(int)
    for which in ('tune', 'test'):
        for f, season, b0 in nc.blocks(which):
            t0 = time.time(); B = nc.Block(Dt, f, season, b0); save = dict(gid=np.array(B.test), win=B.yt, season=season, sst=B.sst)
            uv, ut = usage_z(Dt, gl, B.vcut_s), usage_z(Dt, gl, b0)
            rv, ev, e_v = fit_pair(Dt, B.vcut, B.vr, overlap(Dt, uv)); rt, et, e_t = fit_pair(Dt, B.cut, B.tr, overlap(Dt, ut))
            save['e'] = e_t; Ct = overlap(Dt, ut)
            hi = (ut[Dt.O[B.tr]] > 1).sum(1) >= 2; save['sst_hiu'] = float(np.sum((Dt.W[B.tr] * (Dt.Y[B.tr] - B.ybar) ** 2)[hi]))
            iv = np.array([PG.teams(g) is not None for g in B.val]); it = np.array([PG.teams(g) is not None for g in B.test]); save['pre_ok'] = it
            for k, fv, ft, ee_v, ee_t in (('ref', rv, rt, None, None), ('U1', ev, et, e_v, e_t)):
                pv = n4.stint_pred(Dt, fv, B.vr) + (ee_v * overlap(Dt, uv)[B.vr] if ee_v is not None else 0)
                pt = n4.stint_pred(Dt, ft, B.tr) + (ee_t * Ct[B.tr] if ee_t is not None else 0)
                lc = se.lin_fit([pv, Dt.H[B.vr]], Dt.Y[B.vr], Dt.W[B.vr]); ps_ = se.lin_pred(lc, [pt, Dt.H[B.tr]])
                r2 = Dt.W[B.tr] * (Dt.Y[B.tr] - ps_) ** 2
                save[f'{k}_sse'] = np.bincount(B.tgi, r2, len(B.test)); save[f'{k}_sse_hiu'] = float(r2[hi].sum())
                xv, xt = pre(Dt, PG, fv, ee_v, uv, B.val), pre(Dt, PG, ft, ee_t, ut, B.test)
                p = np.full(len(B.test), np.nan)
                p[it] = LogisticRegression(C=1e4).fit(xv[iv][:, None], B.yv[iv]).predict_proba(xt[it][:, None])[:, 1]
                save[f'{k}_pre'] = p
            np.savez(OUT / f'{b0}.npz', **save)
            print(which, b0, f"e {e_t:+.3f} U1 {(save['ref_sse'].sum() - save['U1_sse'].sum()) / B.sst.sum() * 1e3:+.3f}", f'{time.time() - t0:.0f}s', flush=True)


def load(which):
    return [dict(np.load(OUT / f'{b0}.npz', allow_pickle=True)) for f, s, b0 in nc.blocks(which)]


def summary():
    res = {}
    for which in ('tune', 'test'):
        Z = load(which); r = n5.stats(Z, 'U1', ref='ref')
        for z in Z:
            z['sst_hiu_'] = z['sst_hiu']
        sa = np.array([float(z['U1_sse_hiu']) for z in Z]); sr = np.array([float(z['ref_sse_hiu']) for z in Z]); st = np.array([float(z['sst_hiu']) for z in Z])
        bb = np.random.default_rng(0).integers(0, len(Z), (2000, len(Z)))
        r['stratum_high_usage'] = dict(d_stint_r2_e3=float((sr - sa).sum() / st.sum() * 1e3),
                                       ci_e3=(np.percentile((sr[bb] - sa[bb]).sum(1) / st[bb].sum(1), [2.5, 97.5]) * 1e3).round(4).tolist())
        es = np.array([float(z['e']) for z in Z]); r['e'] = dict(median=float(np.median(es)), share_negative=float((es < 0).mean()), min=float(es.min()), max=float(es.max()))
        if which == 'tune':
            r['pass'] = bool(r['p_block'] < 0.05 and r['d_stint_r2_e3'] > 0 and r['d_pre_ll'] <= 0)
        res[which] = r
    nc.jdump(res, OUT / 'summary.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'run': run, 'summary': summary}[sys.argv[1]]()
