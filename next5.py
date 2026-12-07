"""DUNCAN_NEXT5.md: Part A diagnostics (slopes, who is right) and Part B candidates M1, S1, S2, B1 (H1: next5_h1.py).

  python next5.py run       (PC) all 44 blocks -> results/next5/{b0}.npz
  python next5.py freeze    choose each arm's value on tuning blocks -> results/next5/frozen.json (commit before summary)
  python next5.py summary   -> results/next5/summary.json
"""
import json, sys, time
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression

import ms_spm as sp
import ms_stint_eval as se
import next_common as nc
import next4 as n4
from ms_fit import Pregame

OUT = nc.ROOT / 'results/next5'
GRID = {'M1': [3000.0, 10000.0], 'S1': [1000.0, 3000.0], 'S2': [6000.0, 10000.0], 'B1': [1]}
SHORT_MIN = 1500.0


class D5(n4.D4):
    def __init__(self):
        super().__init__()
        n = self.n; m = len(self.Y)
        pairs = {}
        po = [[pairs.setdefault((p, int(t)), len(pairs)) for p in o] for o, t in zip(self.O, self.off_team)]
        pd_ = [[pairs.setdefault((p, int(t)), len(pairs)) for p in d] for d, t in zip(self.D, self.def_team)]
        self.pairs, npr = pairs, len(pairs)
        r = np.repeat(np.arange(m), 5)
        self.E = hstack([csr_matrix((np.ones(5 * m), (r, np.ravel(po))), shape=(m, npr)),
                         csr_matrix((np.ones(5 * m), (r, np.ravel(pd_))), shape=(m, npr))]).tocsr()

    def career_minutes(self, cut):
        """Undecayed box minutes before cut (2019-26 logs)."""
        k = self.gl_day < cut
        return np.bincount(self.gl_p[k], self.gl_min[k], self.n)


def contributions(Dt, o, d, rows):
    """Per row: offense players' o and defense players' d contributions (rows x 5 each), so pred = b + sum."""
    return o[Dt.O[rows]], d[Dt.D[rows]]


def group_sums(Dt, co, cd, rows, g, ng):
    """rows x ng: sum of contributions of players in each group (g: group id per player)."""
    go, gd = g[Dt.O[rows]], g[Dt.D[rows]]
    out = np.zeros((len(rows), ng))
    for k in range(ng):
        out[:, k] = (co * (go == k)).sum(1) + (cd * (gd == k)).sum(1)
    return out


def suff(y, w, X):
    A = np.column_stack([np.ones(len(y)), X]); Aw = A * w[:, None]
    return A.T @ Aw, Aw.T @ y


def diag(Dt, B, th, Dk):
    """Part A sufficient statistics for one block (test rows)."""
    n, tr = Dt.n, B.tr
    o2, d2 = se.darko_vec(Dk, Dt.pids, B.b0)
    MD = (th[:n], th[n:]); MK = (o2, -d2)            # both: pred = b + sum(offense o) + sum(defense d)
    F, mins = Dt.box_features(B.cut); rot = mins >= 500
    use = F[:, sp.BOX.index('fga')] + 0.44 * F[:, sp.BOX.index('fta')] + F[:, sp.BOX.index('tov')]
    hi = rot & (use >= np.percentile(use[rot], 80))
    mv = nc.movers(Dt, B.cut, tr)
    netD, netK = th[:n] - th[n:], o2 + d2
    sdD, sdK = netD[rot].std(), netK[rot].std()
    gap = (netD - netD[rot].mean()) / sdD - (netK - netK[rot].mean()) / sdK
    parts = {'all': np.zeros(n, int), 'mover': mv.astype(int), 'usage': hi.astype(int),
             'gap': np.where(gap > 0.5, 0, np.where(gap < -0.5, 1, 2))}
    ng = {'all': 1, 'mover': 2, 'usage': 2, 'gap': 3}
    y, w, H = Dt.Y[tr], Dt.W[tr], Dt.H[tr]
    out = {}
    for name, g in parts.items():
        sD = group_sums(Dt, *contributions(Dt, *MD, tr), tr, g, ng[name])
        sK = group_sums(Dt, *contributions(Dt, *MK, tr), tr, g, ng[name])
        for lab, X in (('D', sD), ('K', sK), ('DK', np.column_stack([sD / sdD, sK / sdK]))):
            a, b = suff(y, w, np.column_stack([H, X])); out[f'A_{name}_{lab}_xx'], out[f'A_{name}_{lab}_xy'] = a, b
    out['A_n_movers'] = int(mv.sum()); out['A_gap_counts'] = np.bincount(parts['gap'][rot], minlength=3)
    return out


def m1_pred_rows(Dt, f, rows):
    th, b, e = f
    return Dt.pred_rows(th, b, rows) + Dt.E[rows] @ e


def m1_pre(Dt, PG, f, gs):
    th, b, e = f; n, pix, npr = Dt.n, Dt.pix, len(Dt.pairs)
    x = []
    for g in gs:
        T = PG.teams(g)
        if T is None or g not in Dt.gtm:
            x.append(np.nan); continue
        ht, at = Dt.gtm[g]

        def val(side, k, t):
            s = 0.0
            for p, sh in side:
                if p in pix:
                    i = pix[p]; j = Dt.pairs.get((i, t))
                    s += sh * (th[k * n + i] + (e[k * npr + j] if j is not None else 0.0))
            return s
        h, a = T
        x.append((b[1] + val(h, 0, ht) + val(a, 1, at)) - (val(a, 0, at) + val(h, 1, ht)))
    return np.array(x, float)


def fits(Dt, cut, win_rows):
    y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y); n = Dt.n
    th0, b0, _ = n4.gridge(Dt, cut, y, m)
    out = {'d2': (n4.pull(Dt, cut, win_rows, th0, m), b0, None)}
    for P in GRID['M1']:
        th, b, e = n4.gridge(Dt, cut, y, m, extra=Dt.E, pen_extra=P); out[f'M1_{P}'] = (n4.pull(Dt, cut, win_rows, th, m), b, e)
    _, mins = Dt.box_features(cut)
    for M in GRID['S1']:
        s = np.sqrt(1 + mins / M); th, b, _ = n4.gridge(Dt, cut, y, m, scale=np.r_[s, s])
        out[f'S1_{M}'] = (n4.pull(Dt, cut, win_rows, th, m), b, None)
    for lam in GRID['S2']:
        th, b, _ = n4.gridge(Dt, cut, y, m, lam=lam); out[f'S2_{lam}'] = (n4.pull(Dt, cut, win_rows, th, m), b, None)
    mb = Dt.spm_prior(cut, y, bio=True); th, b, _ = n4.gridge(Dt, cut, y, mb); out['B1_1'] = (n4.pull(Dt, cut, win_rows, th, mb), b, None)
    return out


def predict(Dt, k, f, rows):
    return m1_pred_rows(Dt, f, rows) if k.startswith('M1') else n4.stint_pred(Dt, f, rows)


def run():
    Dt = D5(); PG = Pregame(Dt); Dk = se.load_darko_od(); OUT.mkdir(parents=True, exist_ok=True)
    for which in ('tune', 'test'):
        for f, season, b0 in nc.blocks(which):
            t0 = time.time(); B = nc.Block(Dt, f, season, b0)
            Rt = np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz'); assert (Rt['pids'] == np.array(Dt.pids)).all()
            save = dict(gid=np.array(B.test), win=B.yt, season=season, sst=B.sst)
            save.update(diag(Dt, B, Rt['th'], Dk))
            Fv, Ft = fits(Dt, B.vcut, B.vr), fits(Dt, B.cut, B.tr)
            iv = np.array([PG.teams(g) is not None for g in B.val]); it = np.array([PG.teams(g) is not None for g in B.test])
            save['pre_ok'] = it
            # strata: rows with a mover (hindsight, evaluation only) / a short-history player
            mv = nc.movers(Dt, B.cut, B.tr); cm = Dt.career_minutes(B.cut); sh = cm < SHORT_MIN
            onc = lambda flag: flag[Dt.O[B.tr]].any(1) | flag[Dt.D[B.tr]].any(1)
            strata = {'mover': onc(mv), 'short': onc(sh)}
            ybar = B.ybar
            for s_, mask in strata.items():
                save[f'sst_{s_}'] = float(np.sum((Dt.W[B.tr] * (Dt.Y[B.tr] - ybar) ** 2)[mask]))
            for k in Fv:
                pv, pt = predict(Dt, k, Fv[k], B.vr), predict(Dt, k, Ft[k], B.tr)
                lc = se.lin_fit([pv, Dt.H[B.vr]], Dt.Y[B.vr], Dt.W[B.vr]); ps_ = se.lin_pred(lc, [pt, Dt.H[B.tr]])
                r2 = Dt.W[B.tr] * (Dt.Y[B.tr] - ps_) ** 2
                save[f'{k}_sse'] = np.bincount(B.tgi, r2, len(B.test))
                for s_, mask in strata.items():
                    save[f'{k}_sse_{s_}'] = float(r2[mask].sum())
                a, b = suff(Dt.Y[B.tr], Dt.W[B.tr], np.column_stack([Dt.H[B.tr], pt - Ft[k][1][0] - Ft[k][1][1] * Dt.H[B.tr]]))
                save[f'{k}_slope_xx'], save[f'{k}_slope_xy'] = a, b
                if k.startswith('M1'):
                    xv, xt = m1_pre(Dt, PG, Fv[k], B.val), m1_pre(Dt, PG, Ft[k], B.test)
                else:
                    xv, xt = n4.pre_margins(Dt, PG, Fv[k], B.val), n4.pre_margins(Dt, PG, Ft[k], B.test)
                p = np.full(len(B.test), np.nan)
                p[it] = LogisticRegression(C=1e4).fit(xv[iv][:, None], B.yv[iv]).predict_proba(xt[it][:, None])[:, 1]
                save[f'{k}_pre'] = p
            dv = np.array([PG.darko(Dk, B.vcut_s, g) if ok else np.nan for g, ok in zip(B.val, iv)], float)
            dt = np.array([PG.darko(Dk, b0, g) if ok else np.nan for g, ok in zip(B.test, it)], float)
            p = np.full(len(B.test), np.nan)
            p[it] = LogisticRegression(C=1e4).fit(dv[iv][:, None], B.yv[iv]).predict_proba(dt[it][:, None])[:, 1]
            save['darko_pre'] = p
            np.savez(OUT / f'{b0}.npz', **save)
            ref = save['d2_sse'].sum()
            print(which, b0, ' '.join(f'{k} {(ref - save[k + "_sse"].sum()) / B.sst.sum() * 1e3:+.3f}' for k in Fv if k != 'd2'),
                  f'{time.time() - t0:.0f}s', flush=True)


def load(which):
    return [dict(np.load(OUT / f'{b0}.npz', allow_pickle=True)) for f, s, b0 in nc.blocks(which)]


def stats(Z, arm, ref='d2', draws=2000, stratum=None):
    nb = len(Z); bb = np.random.default_rng(0).integers(0, nb, (draws, nb))
    if stratum:
        sa = np.array([float(z[f'{arm}_sse_{stratum}']) for z in Z]); sr = np.array([float(z[f'{ref}_sse_{stratum}']) for z in Z])
        st = np.array([float(z[f'sst_{stratum}']) for z in Z])
    else:
        sa = np.array([z[f'{arm}_sse'].sum() for z in Z]); sr = np.array([z[f'{ref}_sse'].sum() for z in Z])
        st = np.array([z['sst'].sum() for z in Z])
    d = (sr - sa).sum() / st.sum(); bd = (sr[bb] - sa[bb]).sum(1) / st[bb].sum(1)
    p = min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))
    out = dict(d_stint_r2_e3=d * 1e3, ci_e3=(np.percentile(bd, [2.5, 97.5]) * 1e3).round(4).tolist(), p_block=p)
    if stratum is None:
        ll = lambda k: [nc.ll(z[f'{k}_pre'][z['pre_ok']], z['win'][z['pre_ok']]) for z in Z]
        la, lr = ll(arm), ll(ref); s = np.array([(a - r).sum() for a, r in zip(la, lr)]); n = np.array([len(a) for a in la])
        bl = s[bb].sum(1) / n[bb].sum(1)
        out.update(d_pre_ll=float(s.sum() / n.sum()), pre_ll_ci=np.percentile(bl, [2.5, 97.5]).round(5).tolist())
    return out


def wls_boot(Z, key, draws=2000):
    """Coefficients from summed sufficient statistics, with block bootstrap draws."""
    XX = np.array([z[key + '_xx'] for z in Z]); XY = np.array([z[key + '_xy'] for z in Z]); nb = len(Z)
    est = np.linalg.solve(XX.sum(0), XY.sum(0))
    bb = np.random.default_rng(0).integers(0, nb, (draws, nb))
    B = np.array([np.linalg.solve(XX[i].sum(0), XY[i].sum(0)) for i in bb])
    return est, B


def diagnostics(Z):
    res = {}
    ci = lambda v: np.percentile(v, [2.5, 97.5]).round(3).tolist()
    for part, labels in (('all', ['all']), ('mover', ['others', 'movers']), ('usage', ['rest', 'high_usage']),
                         ('gap', ['duncan_higher', 'darko_higher', 'close'])):
        r = {}
        for lab in ('D', 'K'):
            est, B = wls_boot(Z, f'A_{part}_{lab}')
            r[{'D': 'duncan_slope', 'K': 'darko_slope'}[lab]] = {g: dict(est=round(float(est[2 + i]), 3), ci=ci(B[:, 2 + i]))
                                                               for i, g in enumerate(labels)}
        est, B = wls_boot(Z, f'A_{part}_DK'); k = len(labels)
        sh = lambda v: v[2:2 + k] / (v[2:2 + k] + v[2 + k:2 + 2 * k])
        r['duncan_weight_share'] = {g: dict(est=round(float(sh(est)[i]), 3), ci=ci(np.array([sh(b)[i] for b in B])))
                                    for i, g in enumerate(labels)}
        res[part] = r
    res['movers_per_block_mean'] = float(np.mean([int(z['A_n_movers']) for z in Z]))
    return res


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
            run_ = max(run_, min(1.0, (len(ks) + 1 - i) * rows[a]['p_block'])); rows[a]['p_holm_5'] = run_   # +1: H1
            rows[a]['value'] = fr[a]['chosen']
            for s_ in ('mover', 'short'):
                rows[a][f'stratum_{s_}'] = stats(Z, f'{a}_{fr[a]["chosen"]}', stratum=s_)
            est, B = wls_boot(Z, f'{a}_{fr[a]["chosen"]}_slope'); rows[a]['slope'] = round(float(est[2]), 3)
            if which == 'tune':
                rows[a]['pass'] = bool(rows[a]['p_holm_5'] < 0.05 and rows[a]['d_stint_r2_e3'] > 0 and rows[a]['d_pre_ll'] <= 0)
        est, _ = wls_boot(Z, 'd2_slope'); rows['d2_slope'] = round(float(est[2]), 3)
        res[which] = dict(arms=rows, diagnostics=diagnostics(Z))
    res['all_blocks_diagnostics'] = diagnostics(load('tune') + load('test'))
    nc.jdump(res, OUT / 'summary.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'run': run, 'freeze': freeze, 'summary': summary}[sys.argv[1]]()
