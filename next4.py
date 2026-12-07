"""DUNCAN_NEXT4.md R1-R5. Protocol: DUNCAN_NEXT4.md (committed before any result).

  python next4.py check     d2 path of gridge reproduces the saved duncan2 ratings (2 blocks)
  python next4.py run       all 44 blocks, every arm and grid value -> results/next4/{b0}.npz
  python next4.py freeze    choose each arm's value on tuning blocks -> results/next4/frozen.json (commit before summary)
  python next4.py summary   tuning screen + test diagnostics -> results/next4/summary.json
"""
import json, sys, time
from datetime import date
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

import ms_spm as sp
import ms_stint_eval as se
import next_common as nc
from ms_fit import Pregame

OUT = nc.ROOT / 'results/next4'
GRID = {'R1': [0.5, 2.0, 4.0], 'R2': [0.5, 1.0], 'R3': [1], 'R4': [0.75, 1.0], 'R5': [3000.0, 30000.0]}
BANDS = [(0, 21.5), (21.5, 22.5), (22.5, 23.5), (23.5, 24.5), (24.5, 25.5), (25.5, 27.5), (27.5, 29.5), (29.5, 31.5),
         (31.5, 33.5), (33.5, 99)]


class D4(nc.NData):
    def __init__(self):
        super().__init__()
        teams = sorted({int(t) for t in np.r_[self.off_team, self.def_team] if t})
        self.tix = {t: i for i, t in enumerate(teams)}
        home = np.where(self.H == 1, self.off_team, self.def_team)
        self.home_t = np.array([self.tix.get(int(t), -1) for t in home])
        m = len(self.Y); ok = self.home_t >= 0
        self.HT = csr_matrix((self.H[ok], (np.flatnonzero(ok), self.home_t[ok])), shape=(m, len(teams)))
        b = pd.read_parquet(sp.OUT / 'bio.parquet'); b = b[b.player_id.isin(self.pix) & b.age.notna()]
        self._bio2 = {pid: g.sort_values('season') for pid, g in b.groupby('player_id')}
        self.gtm = {}   # game id -> (home team id, away team id)
        TM = nc.games_table()
        for g in self.gids:
            if g in TM:
                self.gtm[g] = (int(TM[g][0]), int(TM[g][1]))

    def ages(self, cut):
        d = date.fromordinal(int(cut)); se = d.year + (d.month >= 8)
        a = np.full(self.n, np.nan)
        for pid, g in self._bio2.items():
            r = g[g.season <= se]; r = r.iloc[-1] if len(r) else g.iloc[0]
            a[self.pix[pid]] = r.age + (se - r.season)
        return a


def gridge(Dt, cut, y, m, lam=nc.LAM, scale=None, wmult=None, extra=None, pen_extra=None):
    """Final ridge as nc.ridge_scaled (rows before cut, decay, intercept columns), plus optional per-column scale,
    row weight multiplier and extra penalised columns. Returns theta, b, extra coefficients."""
    rows = np.flatnonzero(Dt.DAY < cut)
    w = Dt.W[rows] * 0.5 ** ((cut - Dt.DAY[rows]) / sp.HL)
    if wmult is not None:
        wm = wmult[rows]; w = w * wm / np.average(wm, weights=w)
    sw = np.sqrt(w)
    scale = np.ones(2 * Dt.n) if scale is None else scale
    A = csr_matrix(Dt.X[rows].multiply(sw[:, None]).multiply(scale[None, :]))
    C = csr_matrix(np.column_stack([np.ones(len(rows)), Dt.H[rows]]) * sp.SC * sw[:, None])
    blocks = [A, C]
    if extra is not None:
        es = np.sqrt(lam / pen_extra)
        blocks.append(csr_matrix(extra[rows].multiply(sw[:, None]) * es))
    sol = lsqr(hstack(blocks).tocsr(), sw * (y[rows] - Dt.X[rows] @ m), damp=np.sqrt(lam), atol=1e-7, btol=1e-7,
               iter_lim=2000)[0]
    n2 = 2 * Dt.n
    e = sol[n2 + 2:] * np.sqrt(lam / pen_extra) if extra is not None else None
    return m + scale * sol[:n2], sol[n2:n2 + 2] * sp.SC, e


def pull(Dt, cut, win_rows, th, m):
    mv = nc.movers(Dt, cut, win_rows); k = np.where(np.r_[mv, mv], nc.K_MV, 1.0)
    return m + k * (th - m)


def age_delta(Dt, cut, y):
    m1 = Dt.spm_prior(cut, y); y0 = Dt.luck_target(cut - 365, 0.5); m0 = Dt._spm_prior(cut - 365, y0)
    _, mn1 = Dt.box_features(cut); _, mn0 = Dt.box_features(cut - 365)
    a = Dt.ages(cut); n = Dt.n; out = np.zeros(2 * n)
    ok = (mn1 >= 500) & (mn0 >= 500) & ~np.isnan(a); w = np.minimum(mn1, mn0)
    for blk in (0, 1):
        d = (m1 - m0)[blk * n:(blk + 1) * n]
        d = d - np.average(d[ok], weights=w[ok])
        for lo, hi in BANDS:
            band = ok & (a > lo) & (a <= hi); est = np.sum(w[band] * d[band]) / (w[band].sum() + 2000.0)
            sel = ~np.isnan(a) & (a > lo) & (a <= hi)
            out[blk * n:(blk + 1) * n][sel] = est
    return out


def var_weights(Dt, cut, y, th, b):
    F, _ = Dt.box_features(cut); e3 = F[:, sp.BOX.index('fg3a')][Dt.O].sum(1)
    rows = np.flatnonzero((Dt.DAY < cut) & (Dt.DAY >= cut - 365))
    r = y[rows] - Dt.pred_rows(th, b, rows); z = r ** 2 * Dt.W[rows]
    wt = 0.5 ** ((cut - Dt.DAY[rows]) / sp.HL)
    Xd = np.column_stack([np.ones(len(rows)), e3[rows]])
    coef = np.linalg.lstsq(Xd * np.sqrt(wt)[:, None], z * np.sqrt(wt), rcond=None)[0]
    v = coef[0] + coef[1] * e3; v = v / np.average(v[rows], weights=Dt.W[rows] * wt)
    return 1.0 / np.clip(v, 0.5, 2.0), coef


def fits(Dt, cut, win_rows):
    """{arm key: (theta, b, home-team terms or None)} at one cutoff."""
    y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y); n = Dt.n
    th0, b0, _ = gridge(Dt, cut, y, m)
    out = {'d2': (pull(Dt, cut, win_rows, th0, m), b0, None)}
    for r in GRID['R1']:
        sc = np.r_[np.ones(n), np.full(n, r ** -0.5)]
        th, b, _ = gridge(Dt, cut, y, m, scale=sc); out[f'R1_{r}'] = (pull(Dt, cut, win_rows, th, m), b, None)
    dA = age_delta(Dt, cut, y)
    for k in GRID['R2']:
        mk = m + k * dA; th, b, _ = gridge(Dt, cut, y, mk); out[f'R2_{k}'] = (pull(Dt, cut, win_rows, th, mk), b, None)
    wm, _ = var_weights(Dt, cut, y, th0, b0)
    th, b, _ = gridge(Dt, cut, y, m, wmult=wm); out['R3_1'] = (pull(Dt, cut, win_rows, th, m), b, None)
    for a in GRID['R4']:
        thd, _, _ = gridge(Dt, cut, Dt.luck_target(cut, a), m)
        th = np.r_[th0[:n], thd[n:]]; out[f'R4_{a}'] = (pull(Dt, cut, win_rows, th, m), b0, None)
    for P in GRID['R5']:
        th, b, h = gridge(Dt, cut, y, m, extra=Dt.HT, pen_extra=P); out[f'R5_{P}'] = (pull(Dt, cut, win_rows, th, m), b, h)
    return out


def stint_pred(Dt, f, rows):
    th, b, h = f
    p = Dt.pred_rows(th, b, rows)
    if h is not None:
        ht = Dt.home_t[rows]; p = p + np.where(ht >= 0, h[np.maximum(ht, 0)], 0.0) * Dt.H[rows]
    return p


def pre_margins(Dt, PG, f, gs):
    th, b, h = f; x = []
    for g in gs:
        bb = b
        if h is not None and g in Dt.gtm:
            t = Dt.tix.get(Dt.gtm[g][0], -1); bb = np.array([b[0], b[1] + (h[t] if t >= 0 else 0.0)])
        v = PG.ours(th, bb, g); x.append(np.nan if v is None else v)
    return np.array(x, float)


def run(check=False):
    Dt = D4(); PG = Pregame(Dt); OUT.mkdir(parents=True, exist_ok=True)
    from sklearn.linear_model import LogisticRegression
    bl = [(w, *x) for w in ('tune', 'test') for x in nc.blocks(w)]
    for which, f, season, b0 in (bl[:2] if check else bl):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        Fv, Ft = fits(Dt, B.vcut, B.vr), fits(Dt, B.cut, B.tr)
        if check:
            Rt = np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz')
            print(b0, 'max|theta - saved d2|', np.abs(Ft['d2'][0] - Rt['th']).max(), np.abs(Ft['d2'][1] - Rt['b']).max())
            continue
        iv = np.array([PG.teams(g) is not None for g in B.val]); it = np.array([PG.teams(g) is not None for g in B.test])
        save = dict(gid=np.array(B.test), win=B.yt, season=season, sst=B.sst, pre_ok=it)
        for k in Fv:
            pv, pt = stint_pred(Dt, Fv[k], B.vr), stint_pred(Dt, Ft[k], B.tr)
            lc = se.lin_fit([pv, Dt.H[B.vr]], Dt.Y[B.vr], Dt.W[B.vr]); ps_ = se.lin_pred(lc, [pt, Dt.H[B.tr]])
            save[f'{k}_sse'] = np.bincount(B.tgi, Dt.W[B.tr] * (Dt.Y[B.tr] - ps_) ** 2, len(B.test))   # as Block.score
            xv, xt = pre_margins(Dt, PG, Fv[k], B.val), pre_margins(Dt, PG, Ft[k], B.test)
            p = np.full(len(B.test), np.nan)
            p[it] = LogisticRegression(C=1e4).fit(xv[iv][:, None], B.yv[iv]).predict_proba(xt[it][:, None])[:, 1]
            save[f'{k}_pre'] = p
            if Ft[k][2] is not None:
                save[f'{k}_home'] = Ft[k][2]
        np.savez(OUT / f'{b0}.npz', **save)
        ref = save['d2_sse'].sum()
        print(which, b0, ' '.join(f'{k} {(ref - save[k + "_sse"].sum()) / B.sst.sum() * 1e3:+.3f}' for k in Fv if k != 'd2'),
              f'{time.time() - t0:.0f}s', flush=True)


def load(which):
    return [dict(np.load(OUT / f'{b0}.npz', allow_pickle=True)) for f, s, b0 in nc.blocks(which)]


def stats(Z, arm, ref='d2', draws=2000):
    nb = len(Z); bb = np.random.default_rng(0).integers(0, nb, (draws, nb))
    sa = np.array([z[f'{arm}_sse'].sum() for z in Z]); sr = np.array([z[f'{ref}_sse'].sum() for z in Z])
    st = np.array([z['sst'].sum() for z in Z])
    d = (sr - sa).sum() / st.sum(); bd = (sr[bb] - sa[bb]).sum(1) / st[bb].sum(1)
    p = min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))
    ll = lambda k: np.concatenate([nc.ll(z[f'{k}_pre'][z['pre_ok']], z['win'][z['pre_ok']]) for z in Z])
    dl = ll(arm) - ll(ref)
    idx = np.cumsum([0] + [int(z['pre_ok'].sum()) for z in Z]); s = np.array([dl[idx[i]:idx[i + 1]].sum() for i in range(nb)])
    n = np.diff(idx); bl = s[bb].sum(1) / n[bb].sum(1)
    return dict(d_stint_r2_e3=d * 1e3, ci_e3=(np.percentile(bd, [2.5, 97.5]) * 1e3).round(4).tolist(), p_block=p,
                d_pre_ll=float(dl.mean()), pre_ll_ci=np.percentile(bl, [2.5, 97.5]).round(5).tolist())


def freeze():
    Z = load('tune'); fr = {}
    for arm, vals in GRID.items():
        sc = {v: stats(Z, f'{arm}_{v}')['d_stint_r2_e3'] for v in vals}
        fr[arm] = dict(chosen=max(sc, key=sc.get), tuning_d_stint_r2_e3=sc)
    nc.jdump(fr, OUT / 'frozen.json'); print(json.dumps(fr, indent=1))


def summary():
    fr = json.load(open(OUT / 'frozen.json')); res = {}
    for which in ('tune', 'test'):
        Z = load(which); rows = {a: stats(Z, f'{a}_{fr[a]["chosen"]}') for a in fr}
        ks = sorted(rows, key=lambda a: rows[a]['p_block']); run_ = 0.0
        for i, a in enumerate(ks):
            run_ = max(run_, min(1.0, (len(ks) - i) * rows[a]['p_block'])); rows[a]['p_holm'] = run_
            rows[a]['value'] = fr[a]['chosen']
            if which == 'tune':
                rows[a]['pass'] = bool(rows[a]['p_holm'] < 0.05 and rows[a]['d_stint_r2_e3'] > 0 and rows[a]['d_pre_ll'] <= 0)
        res[which] = rows
    nc.jdump(res, OUT / 'summary.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'check': lambda: run(True), 'run': run, 'freeze': freeze, 'summary': summary}[sys.argv[1]]()
