"""FLOOR_CEILING.md: player slopes on teammate quality (A), league-wide convexity (B), skills (C).
  python floor_ceiling.py     (PC) -> results/floor_ceiling/summary.json
"""
import json, pickle
from collections import defaultdict
import numpy as np
import pandas as pd

import next_common as nc

OUT = nc.ROOT / 'results/floor_ceiling'
FILES = ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl')
LAMS = (300, 1000, 3000, 10000, 30000)


def rows():
    Dt = nc.NData(); TM = nc.games_table(); n = Dt.n
    by_game = defaultdict(list)
    for f in FILES:
        for s in pickle.load(open(nc.LAT / f, 'rb'))['stints']:
            by_game[s['game_id']].append(s)
    R = []  # y, w, pred, home, block, game, tune, off5 idx, def5 idx, zQ inputs (filled later)
    BL = [x for w in ('tune', 'test') for x in nc.blocks(w)]
    for bi, (f, season, b0) in enumerate(BL):
        B = nc.Block(Dt, f, season, b0)
        Rt = np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz'); th = Rt['th']; o, d = th[:n], th[n:]; net = o - d
        for g in B.test:
            if g not in TM:
                continue
            for s in by_game.get(g, []):
                lu = [[Dt.pix[p] for p in side] for side in s['lineup']]
                for kk in (0, 1):
                    po = s['poss_team'][kk]
                    if po <= 0:
                        continue
                    O, D_ = lu[kk], lu[1 - kk]
                    R.append(dict(y=100 * s['pts'][kk] / po, w=po, pred=o[O].sum() + d[D_].sum(), home=float(kk == 0), block=bi,
                                  game=g, tune=season in nc.TUNE_SEASONS, O=O, D=D_,
                                  qO=[net[O].sum() - net[p] for p in O], qD=[net[D_].sum() - net[p] for p in D_],
                                  QO=net[O].sum(), QD=net[D_].sum()))
        print(season, b0, len(R), flush=True)
    return Dt, R


def wls(X, y, w):
    W = np.sqrt(w); return np.linalg.lstsq(X * W[:, None], y * W, rcond=None)[0]


def main():
    Dt, R = rows(); n = Dt.n
    y = np.array([r['y'] for r in R]); w = np.array([r['w'] for r in R]); pred = np.array([r['pred'] for r in R]); home = np.array([r['home'] for r in R])
    blk = np.array([r['block'] for r in R]); gm = np.array([r['game'] for r in R]); tune = np.array([r['tune'] for r in R])
    q_all = np.concatenate([np.r_[r['qO'], r['qD']] for r in R]); mu, sd = q_all.mean(), q_all.std()
    base = np.column_stack([np.ones(len(y)), pred, home]); res = y - base @ wls(base, y, w)
    # sparse slope design (2n columns): offense p -> col p, defense p -> col n + p, value z(Q_mates)
    ri, ci, vv = [], [], []
    for i, r in enumerate(R):
        for p, q in zip(r['O'], r['qO']):
            ri.append(i); ci.append(p); vv.append((q - mu) / sd)
        for p, q in zip(r['D'], r['qD']):
            ri.append(i); ci.append(n + p); vv.append((q - mu) / sd)
    from scipy import sparse
    S = sparse.csr_matrix((vv, (ri, ci)), shape=(len(R), 2 * n))
    gnum = np.array([int(str(g)[-5:]) for g in gm]); half = gnum % 2
    ug = np.unique(gm); fo = dict(zip(ug, np.random.default_rng(0).integers(0, 5, len(ug)))); fold = np.array([fo[g] for g in gm])

    def ridge(mask, lam):
        Sw = S[mask].multiply(np.sqrt(w[mask])[:, None]).tocsr(); rw = res[mask] * np.sqrt(w[mask])
        A = (Sw.T @ Sw).toarray() + lam * np.eye(2 * n); return np.linalg.solve(A, Sw.T @ rw)
    # lambda on tuning blocks, 5-fold game CV
    cv = {}
    for lam in LAMS:
        e = 0.0
        for q in range(5):
            tr, te = tune & (fold != q), tune & (fold == q)
            b = ridge(tr, lam); e += np.sum(w[te] * (res[te] - S[te] @ b) ** 2)
        cv[lam] = e
    lam = min(cv, key=cv.get); print('lambda', lam, cv, flush=True)
    # held-out check on all rows
    dg = []
    for q in range(5):
        tr, te = fold != q, fold == q
        b = ridge(tr, lam); d_ = w[te] * ((res[te] - S[te] @ b) ** 2 - res[te] ** 2)
        dg.append(pd.Series(d_).groupby(gm[te]).sum())
    pg = pd.concat(dg).values; rng = np.random.default_rng(0)
    bs = [pg[rng.integers(0, len(pg), len(pg))].sum() / w.sum() for _ in range(2000)]
    heldout = dict(diff_wmse=float(pg.sum() / w.sum()), ci=np.percentile(bs, [2.5, 97.5]).tolist(), base_wmse=float(np.sum(w * res ** 2) / w.sum()))
    # split-half reliability
    poss = np.zeros((2, n))
    for i, r in enumerate(R):
        for p in r['O'] + r['D']:
            poss[half[i], p] += w[i]
    bh = [ridge(half == h, lam) for h in (0, 1)]
    net_s = [b[:n] - b[n:] for b in bh]
    keep = (poss[0] >= 3000) & (poss[1] >= 3000)
    rel = float(np.corrcoef(net_s[0][keep], net_s[1][keep])[0, 1])
    idx = np.flatnonzero(keep); rb = [np.corrcoef(net_s[0][k], net_s[1][k])[0, 1] for k in (rng.choice(idx, len(idx)) for _ in range(2000))]
    relO = float(np.corrcoef(bh[0][:n][keep], bh[1][:n][keep])[0, 1]); relD = float(np.corrcoef(bh[0][n:][keep], bh[1][n:][keep])[0, 1])
    gateA = rel >= 0.3 and np.percentile(rb, 2.5) > 0
    ball = ridge(np.ones(len(y), bool), lam); s_net = ball[:n] - ball[n:]
    out = dict(rows=int(len(y)), lam=lam, heldout=heldout, A=dict(players=int(keep.sum()), split_half_net=round(rel, 3),
               ci=np.percentile(rb, [2.5, 97.5]).round(3).tolist(), split_half_off=round(relO, 3), split_half_def=round(relD, 3), gate_pass=bool(gateA)))
    # Part B: convexity
    QO = np.array([r['QO'] for r in R]); QD = np.array([r['QD'] for r in R])
    zO, zD = (QO - QO.mean()) / QO.std(), (QD - QD.mean()) / QD.std()
    designs = {'protocol': np.column_stack([np.ones(len(y)), pred, home, zO ** 2, zD ** 2]),
               'with_linear': np.column_stack([np.ones(len(y)), pred, home, zO, zD, zO ** 2, zD ** 2]),
               'opponent_interaction': np.column_stack([np.ones(len(y)), pred, home, zO ** 2, zD ** 2, zO * zD])}
    ub = np.unique(blk); B_ = {}
    for name, X in designs.items():
        b = wls(X, y, w); draws = []
        for _ in range(2000):
            pick = rng.choice(ub, len(ub)); m = np.concatenate([np.flatnonzero(blk == u) for u in pick])
            draws.append(wls(X[m], y[m], w[m]))
        draws = np.array(draws); k = X.shape[1]
        terms = {'protocol': ['gamma_O', 'gamma_D'], 'with_linear': ['lin_O', 'lin_D', 'gamma_O', 'gamma_D'],
                 'opponent_interaction': ['gamma_O', 'gamma_D', 'O_x_D']}[name]
        B_[name] = {t: dict(est=round(float(b[k - len(terms) + j]), 3), ci=np.percentile(draws[:, k - len(terms) + j], [2.5, 97.5]).round(3).tolist())
                    for j, t in enumerate(terms)}
    out['B'] = B_
    # players (descriptive) and Part C
    pid = np.array(Dt.pids); tot = poss.sum(0); big = tot >= 3000
    names = {}
    try:
        for v in pickle.load(open(nc.ROOT / 'results/embed/player_games.pkl', 'rb')).values():
            names.update(v['players'])
    except Exception:
        pass
    T = pd.DataFrame({'pid': pid[big], 's_net': s_net[big], 's_off': ball[:n][big], 's_def': -ball[n:][big], 'poss': tot[big]})
    T['name'] = [names.get(int(p), str(p)) for p in T.pid]
    T = T.sort_values('s_net')
    out['floor_raisers'] = T.head(15).round(3).to_dict('records'); out['ceiling_raisers'] = T.tail(15).iloc[::-1].round(3).to_dict('records')
    out['slope_sd'] = round(float(T.s_net.std()), 3)
    if gateA:
        gl = pd.read_parquet(nc.LAT / 'gamelogs.parquet'); gl = gl[(gl.game_date >= '2019-10-01') & (gl.game_date < '2026-06-30')]
        b = gl.groupby('player_id')[['min', 'fga', 'fta', 'tov', 'ast', 'fg3a', 'fg3m', 'oreb', 'dreb', 'blk', 'stl']].sum(); m = b['min'].clip(lower=1)
        lg3 = b.fg3m.sum() / b.fg3a.sum()
        F = pd.DataFrame({'usage': 36 * (b.fga + 0.44 * b.fta + b.tov) / m, 'ast': 36 * b.ast / m, 'tov': 36 * b.tov / m, 'fg3a': 36 * b.fg3a / m,
                          'fg3p': (b.fg3m + 150 * lg3) / (b.fg3a + 150), 'fta': 36 * b.fta / m, 'oreb': 36 * b.oreb / m, 'dreb': 36 * b.dreb / m,
                          'blk': 36 * b.blk / m, 'stl': 36 * b.stl / m})
        Rt = np.load(nc.NEXT / 'duncan2_ratings' / '2026-04-19.npz'); th = Rt['th']; nn = len(Rt['pids'])
        netr = dict(zip(Rt['pids'].astype(int), th[:nn] - th[nn:]))
        C = T.set_index('pid').join(F, how='inner'); C['net'] = [netr.get(int(p), np.nan) for p in C.index]; C = C.dropna()
        cols = list(F.columns) + ['net']; Z = (C[cols] - C[cols].mean()) / C[cols].std()
        X = np.column_stack([np.ones(len(C)), Z.values]); bb = np.linalg.lstsq(X, C.s_net.values, rcond=None)[0]
        e = C.s_net.values - X @ bb; r2 = 1 - e.var() / C.s_net.var()
        draws = [np.linalg.lstsq(X[k], C.s_net.values[k], rcond=None)[0] for k in (rng.integers(0, len(C), len(C)) for _ in range(2000))]
        out['C'] = dict(players=int(len(C)), r2=round(float(r2), 3),
                        coef={c: dict(est=round(float(bb[j + 1]), 3), ci=np.percentile(np.array(draws)[:, j + 1], [2.5, 97.5]).round(3).tolist()) for j, c in enumerate(cols)})
    OUT.mkdir(parents=True, exist_ok=True); nc.jdump(out, OUT / 'summary.json')
    print(json.dumps({k: v for k, v in out.items() if k not in ('floor_raisers', 'ceiling_raisers')}, indent=1))


SK = ['usage', 'ast', 'tov', 'fg3a', 'fg3p', 'fta', 'oreb', 'dreb', 'blk', 'stl']


def block_skills(gl, b0, pix, n):
    lo = str(int(b0[:4]) - 3) + b0[4:]
    g = gl[(gl.game_date >= lo) & (gl.game_date < b0) & (gl.playoff == 0)]
    b = g.groupby('player_id')[['min', 'fga', 'fta', 'tov', 'ast', 'fg3a', 'fg3m', 'oreb', 'dreb', 'blk', 'stl']].sum()
    lg3 = b.fg3m.sum() / b.fg3a.sum(); b = b[b['min'] >= 500]; m = b['min']
    F = pd.DataFrame({'usage': 36 * (b.fga + 0.44 * b.fta + b.tov) / m, 'ast': 36 * b.ast / m, 'tov': 36 * b.tov / m, 'fg3a': 36 * b.fg3a / m,
                      'fg3p': (b.fg3m + 150 * lg3) / (b.fg3a + 150), 'fta': 36 * b.fta / m, 'oreb': 36 * b.oreb / m, 'dreb': 36 * b.dreb / m,
                      'blk': 36 * b.blk / m, 'stl': 36 * b.stl / m})
    F = (F - F.mean()) / F.std(); Z = np.zeros((n, len(SK)))
    for p, row in F.iterrows():
        i = pix.get(p, pix.get(int(p)))
        if i is not None:
            Z[i] = row[SK].values
    return Z


def partD():
    Dt, R = rows(); n = Dt.n
    BL = [x for w_ in ('tune', 'test') for x in nc.blocks(w_)]
    gl = pd.read_parquet(nc.LAT / 'gamelogs.parquet'); gl['game_date'] = gl.game_date.astype(str).str[:10]
    Zb = [block_skills(gl, b0, Dt.pix, n) for _, _, b0 in BL]
    y = np.array([r['y'] for r in R]); w = np.array([r['w'] for r in R]); pred = np.array([r['pred'] for r in R]); home = np.array([r['home'] for r in R])
    blk = np.array([r['block'] for r in R]); gm = np.array([r['game'] for r in R]); tune = np.array([r['tune'] for r in R])
    QO = np.array([r['QO'] for r in R]); QD = np.array([r['QD'] for r in R]); zO, zD = (QO - QO.mean()) / QO.std(), (QD - QD.mean()) / QD.std()
    base = np.column_stack([np.ones(len(y)), pred, home, zO, zD, zO ** 2, zD ** 2, zO * zD]); res = y - base @ wls(base, y, w)
    q_all = np.concatenate([np.r_[r['qO'], r['qD']] for r in R]); mu, sd = q_all.mean(), q_all.std()
    X = np.zeros((len(R), 2 * len(SK)))
    for i, r in enumerate(R):
        Z = Zb[r['block']]
        for p, q in zip(r['O'], r['qO']):
            X[i, :len(SK)] += Z[p] * (q - mu) / sd
        for p, q in zip(r['D'], r['qD']):
            X[i, len(SK):] += Z[p] * (q - mu) / sd
    ug = np.unique(gm); fo = dict(zip(ug, np.random.default_rng(0).integers(0, 5, len(ug)))); fold = np.array([fo[g] for g in gm])
    dg = []
    for q in range(5):
        tr, te = fold != q, fold == q
        b = wls(X[tr], res[tr], w[tr]); d_ = w[te] * ((res[te] - X[te] @ b) ** 2 - res[te] ** 2)
        dg.append(pd.Series(d_).groupby(gm[te]).sum())
    pg = pd.concat(dg).values; rng = np.random.default_rng(0)
    bs = [pg[rng.integers(0, len(pg), len(pg))].sum() / w.sum() for _ in range(2000)]
    prim = dict(diff_wmse=float(pg.sum() / w.sum()), ci=np.percentile(bs, [2.5, 97.5]).tolist(), base_wmse=float(np.sum(w * res ** 2) / w.sum()))
    prim['pass'] = bool(prim['ci'][1] < 0)
    g = wls(X, res, w); ub = np.unique(blk); draws = []
    for _ in range(2000):
        pick = rng.choice(ub, len(ub)); m = np.concatenate([np.flatnonzero(blk == u) for u in pick]); draws.append(wls(X[m], res[m], w[m]))
    draws = np.array(draws); k = len(SK)
    net_d = draws[:, :k] - draws[:, k:]
    gam = {s: dict(off=round(float(g[j]), 3), off_ci=np.percentile(draws[:, j], [2.5, 97.5]).round(3).tolist(),
                   deff=round(float(g[k + j]), 3), def_ci=np.percentile(draws[:, k + j], [2.5, 97.5]).round(3).tolist(),
                   net=round(float(g[j] - g[k + j]), 3), net_ci=np.percentile(net_d[:, j], [2.5, 97.5]).round(3).tolist()) for j, s in enumerate(SK)}
    gt, gs = wls(X[tune], res[tune], w[tune]), wls(X[~tune], res[~tune], w[~tune])
    out = dict(rows=int(len(y)), primary=prim, gamma=gam, stability_tune_vs_test=round(float(np.corrcoef(gt, gs)[0, 1]), 3),
               stability_net=round(float(np.corrcoef(gt[:k] - gt[k:], gs[:k] - gs[k:])[0, 1]), 3))
    if prim['pass']:
        Z = Zb[-1]; sl = Z @ (g[:k] - g[k:]); has = np.abs(Z).sum(1) > 0
        names = {}
        try:
            for v in pickle.load(open(nc.ROOT / 'results/embed/player_games.pkl', 'rb')).values():
                names.update(v['players'])
        except Exception:
            pass
        pid = np.array(Dt.pids); T = pd.DataFrame({'pid': pid[has], 'slope': sl[has]}); T['name'] = [names.get(int(p), str(p)) for p in T.pid]
        T = T.sort_values('slope'); out['floor_raisers'] = T.head(15).round(3).to_dict('records'); out['ceiling_raisers'] = T.tail(15).iloc[::-1].round(3).to_dict('records')
        out['slope_sd'] = round(float(T.slope.std()), 3)
    nc.jdump(out, OUT / 'partD.json'); print(json.dumps(out, indent=1))


TRK = ['gravity', 'shot_dq', 'cut_dq', 'pass_dq', 'respect']


def partE():
    Dt, R = rows(); n = Dt.n
    BL = [x for w_ in ('tune', 'test') for x in nc.blocks(w_)]
    gl = pd.read_parquet(nc.LAT / 'gamelogs.parquet'); gl['game_date'] = gl.game_date.astype(str).str[:10]
    Zb = [block_skills(gl, b0, Dt.pix, n) for _, _, b0 in BL]
    tr = pd.read_parquet(OUT / 'tracking_traits.parquet'); tr = (tr - tr.mean()) / tr.std()
    ZT = np.zeros((n, len(TRK)))
    for p, row in tr.iterrows():
        i = Dt.pix.get(p, Dt.pix.get(int(p)))
        if i is not None:
            ZT[i] = np.nan_to_num(row[TRK].values.astype(float))
    y = np.array([r['y'] for r in R]); w = np.array([r['w'] for r in R]); pred = np.array([r['pred'] for r in R]); home = np.array([r['home'] for r in R])
    gm = np.array([r['game'] for r in R]); season = np.array([BL[r['block']][1] for r in R])
    QO = np.array([r['QO'] for r in R]); QD = np.array([r['QD'] for r in R]); zO, zD = (QO - QO.mean()) / QO.std(), (QD - QD.mean()) / QD.std()
    base = np.column_stack([np.ones(len(y)), pred, home, zO, zD, zO ** 2, zD ** 2, zO * zD]); res = y - base @ wls(base, y, w)
    q_all = np.concatenate([np.r_[r['qO'], r['qD']] for r in R]); mu, sd = q_all.mean(), q_all.std()
    sel = np.flatnonzero(season == 2026); k, kt = len(SK), len(TRK)
    X = np.zeros((len(sel), 2 * k)); XT = np.zeros((len(sel), 2 * kt))
    for a, i in enumerate(sel):
        r = R[i]; Z = Zb[r['block']]
        for p, q in zip(r['O'], r['qO']):
            X[a, :k] += Z[p] * (q - mu) / sd; XT[a, :kt] += ZT[p] * (q - mu) / sd
        for p, q in zip(r['D'], r['qD']):
            X[a, k:] += Z[p] * (q - mu) / sd; XT[a, kt:] += ZT[p] * (q - mu) / sd
    rr, ww, gg = res[sel], w[sel], gm[sel]; XA = np.column_stack([X, XT])
    ug = np.unique(gg); fo = dict(zip(ug, np.random.default_rng(0).integers(0, 5, len(ug)))); fold = np.array([fo[g] for g in gg])
    dg = []
    for q in range(5):
        t_, e_ = fold != q, fold == q
        e1 = (rr[e_] - XA[e_] @ wls(XA[t_], rr[t_], ww[t_])) ** 2; e0 = (rr[e_] - X[e_] @ wls(X[t_], rr[t_], ww[t_])) ** 2
        dg.append(pd.Series(ww[e_] * (e1 - e0)).groupby(gg[e_]).sum())
    pg = pd.concat(dg).values; rng = np.random.default_rng(0)
    bs = [pg[rng.integers(0, len(pg), len(pg))].sum() / ww.sum() for _ in range(2000)]
    prim = dict(diff_wmse=float(pg.sum() / ww.sum()), ci=np.percentile(bs, [2.5, 97.5]).tolist(), base_wmse=float(np.sum(ww * rr ** 2) / ww.sum()))
    prim['pass'] = bool(prim['ci'][1] < 0)
    b = wls(XA, rr, ww); gi = pd.factorize(gg)[0]; G = gi.max() + 1; rows_of = [np.flatnonzero(gi == j) for j in range(G)]; draws = []
    for _ in range(1000):
        m = np.concatenate([rows_of[j] for j in rng.integers(0, G, G)]); draws.append(wls(XA[m], rr[m], ww[m]))
    draws = np.array(draws); o0 = 2 * k
    gam = {}
    for j, t in enumerate(TRK):
        nd = draws[:, o0 + j] - draws[:, o0 + kt + j]
        gam[t] = dict(off=round(float(b[o0 + j]), 3), deff=round(float(b[o0 + kt + j]), 3), net=round(float(b[o0 + j] - b[o0 + kt + j]), 3),
                      net_ci=np.percentile(nd, [2.5, 97.5]).round(3).tolist())
    box_net = {s_: dict(net=round(float(b[j] - b[k + j]), 3), net_ci=np.percentile(draws[:, j] - draws[:, k + j], [2.5, 97.5]).round(3).tolist()) for j, s_ in enumerate(SK)}
    cover = {t: int((ZT[:, j] != 0).sum()) for j, t in enumerate(TRK)}
    out = dict(rows_2526=int(len(sel)), players_with_trait=cover, primary=prim, tracking_gamma=gam, box_gamma_same_rows=box_net)
    nc.jdump(out, OUT / 'partE.json'); print(json.dumps(out, indent=1))


def partB2():
    """Correction: the O x D term cancels in the margin; margin-relevant combination is gamma_O - gamma_D."""
    Dt, R = rows()
    y = np.array([r['y'] for r in R]); w = np.array([r['w'] for r in R]); pred = np.array([r['pred'] for r in R]); home = np.array([r['home'] for r in R])
    blk = np.array([r['block'] for r in R])
    QO = np.array([r['QO'] for r in R]); QD = np.array([r['QD'] for r in R]); zO, zD = (QO - QO.mean()) / QO.std(), (QD - QD.mean()) / QD.std()
    X = {'protocol': np.column_stack([np.ones(len(y)), pred, home, zO ** 2, zD ** 2]),
         'opponent_interaction': np.column_stack([np.ones(len(y)), pred, home, zO ** 2, zD ** 2, zO * zD])}
    rng = np.random.default_rng(0); ub = np.unique(blk); out = {'z_sd': float(QO.std()), 'z_mean': float(QO.mean())}
    for name, M in X.items():
        b = wls(M, y, w); d = []
        for _ in range(2000):
            pick = rng.choice(ub, len(ub)); m = np.concatenate([np.flatnonzero(blk == u) for u in pick]); bb = wls(M[m], y[m], w[m]); d.append(bb[3] - bb[4])
        out[name] = dict(gO_minus_gD=round(float(b[3] - b[4]), 3), ci=np.percentile(d, [2.5, 97.5]).round(3).tolist(),
                         gO=round(float(b[3]), 3), gD=round(float(b[4]), 3), OxD=round(float(b[5]), 3) if len(b) > 5 else None)
    nc.jdump(out, OUT / 'partB2.json'); print(json.dumps(out, indent=1))


def partE2():
    """TRACK2627 P3: Part E's model on 2025-26 + 2026-27 rows, traits measured within each season. 2026-27 rows use the
    last DUNCAN-2 fit before the season (2026-04-19 snapshot) for every game (pregame); games before HOLDOUT only."""
    Dt, R = rows(); n = Dt.n
    BL = [x for w_ in ('tune', 'test') for x in nc.blocks(w_)]
    TM = nc.games_table(); b27 = len(BL)
    Rt = np.load(nc.NEXT / 'duncan2_ratings' / '2026-04-19.npz'); th = Rt['th']; o, d = th[:n], th[n:]; net = o - d
    skipped = 0
    for s_ in pickle.load(open(nc.LAT / 'ms2_stints_2627.pkl', 'rb'))['stints']:
        g = s_['game_id']
        if g not in TM:
            continue
        if any(p not in Dt.pix for side in s_['lineup'] for p in side):
            skipped += 1; continue
        lu = [[Dt.pix[p] for p in side] for side in s_['lineup']]
        for kk in (0, 1):
            po = s_['poss_team'][kk]
            if po <= 0:
                continue
            O, D_ = lu[kk], lu[1 - kk]
            R.append(dict(y=100 * s_['pts'][kk] / po, w=po, pred=o[O].sum() + d[D_].sum(), home=float(kk == 0), block=b27,
                          game=g, tune=False, O=O, D=D_, qO=[net[O].sum() - net[p] for p in O], qD=[net[D_].sum() - net[p] for p in D_],
                          QO=net[O].sum(), QD=net[D_].sum()))
    print('2026-27 rows', sum(r['block'] == b27 for r in R), 'stints skipped (player not indexed)', skipped, flush=True)
    gl = pd.read_parquet(nc.LAT / 'gamelogs.parquet'); gl['game_date'] = gl.game_date.astype(str).str[:10]
    Zb = [block_skills(gl, b0, Dt.pix, n) for _, _, b0 in BL] + [block_skills(gl, '2026-10-20', Dt.pix, n)]
    ZT = {}
    for season, f in ((2026, 'tracking_traits.parquet'), (2027, 'tracking_traits_2627.parquet')):
        tr = pd.read_parquet(OUT / f); tr = (tr - tr.mean()) / tr.std(); Z = np.zeros((n, len(TRK)))
        for p, row in tr.iterrows():
            i = Dt.pix.get(p, Dt.pix.get(int(p)))
            if i is not None:
                Z[i] = np.nan_to_num(row[TRK].values.astype(float))
        ZT[season] = Z
    y = np.array([r['y'] for r in R]); w = np.array([r['w'] for r in R]); pred = np.array([r['pred'] for r in R]); home = np.array([r['home'] for r in R])
    gm = np.array([r['game'] for r in R]); season = np.array([2027 if r['block'] == b27 else BL[r['block']][1] for r in R])
    QO = np.array([r['QO'] for r in R]); QD = np.array([r['QD'] for r in R]); zO, zD = (QO - QO.mean()) / QO.std(), (QD - QD.mean()) / QD.std()
    base = np.column_stack([np.ones(len(y)), pred, home, zO, zD, zO ** 2, zD ** 2, zO * zD]); res = y - base @ wls(base, y, w)
    q_all = np.concatenate([np.r_[r['qO'], r['qD']] for r in R]); mu, sd = q_all.mean(), q_all.std()
    sel = np.flatnonzero(np.isin(season, (2026, 2027))); k, kt = len(SK), len(TRK)
    X = np.zeros((len(sel), 2 * k)); XT = np.zeros((len(sel), 2 * kt))
    for a, i in enumerate(sel):
        r = R[i]; Z = Zb[r['block']]; Zt = ZT[season[i]]
        for p, q in zip(r['O'], r['qO']):
            X[a, :k] += Z[p] * (q - mu) / sd; XT[a, :kt] += Zt[p] * (q - mu) / sd
        for p, q in zip(r['D'], r['qD']):
            X[a, k:] += Z[p] * (q - mu) / sd; XT[a, kt:] += Zt[p] * (q - mu) / sd
    rr, ww, gg = res[sel], w[sel], gm[sel]; XA = np.column_stack([X, XT])
    ug = np.unique(gg); fo = dict(zip(ug, np.random.default_rng(0).integers(0, 5, len(ug)))); fold = np.array([fo[g] for g in gg])
    dg = []
    for q in range(5):
        t_, e_ = fold != q, fold == q
        e1 = (rr[e_] - XA[e_] @ wls(XA[t_], rr[t_], ww[t_])) ** 2; e0 = (rr[e_] - X[e_] @ wls(X[t_], rr[t_], ww[t_])) ** 2
        dg.append(pd.Series(ww[e_] * (e1 - e0)).groupby(gg[e_]).sum())
    pg = pd.concat(dg).values; rng = np.random.default_rng(0)
    bs = [pg[rng.integers(0, len(pg), len(pg))].sum() / ww.sum() for _ in range(2000)]
    prim = dict(diff_wmse=float(pg.sum() / ww.sum()), ci=np.percentile(bs, [2.5, 97.5]).tolist(), base_wmse=float(np.sum(ww * rr ** 2) / ww.sum()))
    prim['pass'] = bool(prim['ci'][1] < 0)
    b = wls(XA, rr, ww); gi = pd.factorize(gg)[0]; G = gi.max() + 1; rows_of = [np.flatnonzero(gi == j) for j in range(G)]; draws = []
    for _ in range(1000):
        m = np.concatenate([rows_of[j] for j in rng.integers(0, G, G)]); draws.append(wls(XA[m], rr[m], ww[m]))
    draws = np.array(draws); o0 = 2 * k
    gam = {t: dict(net=round(float(b[o0 + j] - b[o0 + kt + j]), 3), net_ci=np.percentile(draws[:, o0 + j] - draws[:, o0 + kt + j], [2.5, 97.5]).round(3).tolist())
           for j, t in enumerate(TRK)}
    out = dict(rows=int(len(sel)), rows_2627=int((season[sel] == 2027).sum()), games=int(len(ug)), primary=prim, tracking_gamma=gam)
    nc.jdump(out, OUT / 'partE2.json'); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    import sys
    {'D': partD, 'E': partE, 'E2': partE2, 'B2': partB2}.get((sys.argv[1:] or ['main'])[0], main)()
