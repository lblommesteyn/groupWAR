"""PUZZLE_TRK.md P1-P5.  python puzzle_trk.py -> results/puzzle/summary.json
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from masked_paths import ROOT
import scheme_fp as sf

R27 = Path.home() / 'code/court-model-2627'; OUT = ROOT / 'results/puzzle'; OUT.mkdir(parents=True, exist_ok=True)
ROOTS = {2025: ROOT, 2026: R27}
TOK = sf.TOK; COV = ['depth_c', 'gap_c', 'attach_c']; DEM = ['BS', 'DRIVE', 'POST', 'ISO', 'DHO', 'CUT']
rng = np.random.default_rng(0)


def gamelogs():
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl['gid'] = gl.game_id.astype(str).str.zfill(10)
    gl['game_date'] = gl.game_date.astype(str).str[:10]; return gl


def possession_table(s, root, gl):
    """(gid, k) -> offense team, EPV, ten players, DUNCAN expectation."""
    c = np.load(root / 'results/epv/out3/epv3_cf.npz', allow_pickle=True); v3 = np.load(root / 'results/epv/v3.npz', allow_pickle=True)
    games = [str(x) for x in v3['games']]; ok = c['kind'] != 2; epv = c['epv'].astype(float)
    ref = np.load(ROOT / 'results/epv/out3/epv3_cf.npz', allow_pickle=True); okr = ref['kind'] != 2
    a_, b_ = np.polyfit(ref['epv'][okr].astype(float), ref['y'][okr].astype(float), 1); meta = c['meta']; last = {}
    for i in np.flatnonzero(ok):
        if int(meta[i, 2]) in meta[i, 3:8]:
            last[(games[c['gi'][i]], int(meta[i, 0]))] = (a_ * epv[i] + b_, tuple(int(x) for x in meta[i, 3:8]), tuple(int(x) for x in meta[i, 8:13]))
    if s == 2025:
        R = np.load(ROOT / 'results/next/duncan2_ratings/2026-04-19.npz'); th, pids = R['th'], R['pids'].astype(int)
    else:
        R = np.load(Path.home() / 'code/court-live/data/ratings/2026-11-25.npz', allow_pickle=True); th, pids = R['theta'], R['pids'].astype(int)
    n = len(pids); o, d = dict(zip(pids, th[:n])), dict(zip(pids, th[n:]))
    pt = dict(zip(zip(gl.gid, gl.player_id.astype(int)), gl.team_id.astype(int)))
    rows = [dict(gid=g, k=k, epv=v, exp=(sum(o.get(p, 0) for p in off) + sum(d.get(p, 0) for p in de)) / 100, off=off, de=de,
                 team=pt.get((g, off[0])), opp=pt.get((g, de[0]))) for (g, k), (v, off, de) in last.items()]
    P = pd.DataFrame(rows).dropna(subset=['team', 'opp']); P['team'] = P.team.astype(int); P['opp'] = P.opp.astype(int)
    P['res'] = P.epv - P.exp; P['res'] -= P.res.mean(); return P


def coverage(root, gl):
    sc = pd.read_parquet(root / 'results/pnr_cov/v3_screens.parquet'); pt = dict(zip(zip(gl.gid, gl.player_id.astype(int)), gl.team_id.astype(int)))
    sc['dteam'] = [pt.get((g, int(p))) for g, p in zip(sc.gid, sc.ds)]; sc = sc.dropna(subset=['dteam'] + COV); sc['dteam'] = sc.dteam.astype(int)
    tot = sc.groupby('dteam')[COV].sum(); n = sc.groupby('dteam').size(); gsum = sc.groupby(['dteam', 'gid'])[COV].sum(); gn = sc.groupby(['dteam', 'gid']).size()
    lg = (tot.sum() / n.sum()).values
    def loo(team, gid):
        if team not in tot.index:
            return lg
        s_, m = tot.loc[team].copy(), n.loc[team]
        if (team, gid) in gn.index:
            s_ -= gsum.loc[(team, gid)]; m -= gn.loc[(team, gid)]
        return (s_ / m).values
    return loo


def main():
    gl = gamelogs(); res = {}; data = {}
    for s, root in ROOTS.items():
        A, P_, U = sf.load(s); Pos = possession_table(s, root, gl); loo = coverage(root, gl)
        cnt = A.groupby(['gid', 'oteam', 'token']).size().unstack(fill_value=0).reindex(columns=TOK, fill_value=0)
        npos = P_.groupby(['gid', 'team']).size(); cnt.index.names = ['gid', 'team']
        TG = cnt.div(npos.reindex(cnt.index), axis=0).mul(100).dropna(); TG = TG.reset_index(); TG['team'] = TG.team.astype(int)
        opp = Pos.groupby(['gid', 'team']).opp.first(); TG['opp'] = [opp.get((g, t)) for g, t in zip(TG.gid, TG.team)]; TG = TG.dropna(subset=['opp'])
        TG['opp'] = TG.opp.astype(int); X = np.array([loo(o, g) for o, g in zip(TG.opp, TG.gid)]); X = (X - X.mean(0)) / X.std(0)
        Y = TG[TOK] - TG.groupby('team')[TOK].transform('mean'); Y = (Y / Y.std()).values
        data[s] = (A, P_, U, Pos, TG, X, Y)
        # P1
        def stat(Xm):
            M = np.column_stack([np.ones(len(Xm)), Xm]); B = np.linalg.lstsq(M, Y, rcond=None)[0]; r = Y - M @ B
            se = np.sqrt(np.outer(np.diag(np.linalg.inv(M.T @ M)), (r ** 2).sum(0) / (len(Y) - 4)))
            return float(((B / se)[1:] ** 2).sum()), B[1:]
        obs, B = stat(X); null = [stat(X[rng.permutation(len(X))])[0] for _ in range(2000)]
        top = sorted(((abs(B[i, j]), COV[i], TOK[j], float(B[i, j])) for i in range(3) for j in range(len(TOK))), reverse=True)[:8]
        res[f'P1_{s}'] = dict(team_games=int(len(Y)), stat=obs, null_median=float(np.median(null)), p=float((np.array(null) >= obs).mean()),
                              top_slopes=[dict(coverage=c, token=t, slope_sd=round(b, 3)) for _, c, t, b in top])
        print('P1', s, res[f'P1_{s}']['p'], flush=True)
    # P2 (2025-26)
    A, P_, U, Pos, TG, X, Y = data[2025]; M = np.column_stack([np.ones(len(X)), X]); BL = np.linalg.lstsq(M, Y, rcond=None)[0][1:]
    def adapt(idx):
        out = {}
        for t in np.unique(TG.team.values[idx]):
            j = idx[TG.team.values[idx] == t]; Xt = X[j]; lam = len(j)
            bt = np.linalg.solve(Xt.T @ Xt + lam * np.eye(3), Xt.T @ Y[j] + lam * BL); out[t] = float(np.linalg.norm(bt - BL))
        return pd.Series(out)
    allg = np.arange(len(TG)); half = TG.gid.str[-5:].astype(int).values % 2
    a_all, a0, a1 = adapt(allg), adapt(allg[half == 0]), adapt(allg[half == 1])
    tres = Pos.groupby('team').res.mean(); j = pd.concat([a_all, tres], axis=1, keys=['a', 'r']).dropna()
    res['P2'] = dict(split_half_r=float(a0.corr(a1)), teams=int(len(a_all)), payoff_r=float(j.a.corr(j.r)), note='payoff exploratory, 30 teams')
    # P3 (2025-26): early vs late
    d8 = dict(zip(gl.gid, gl.game_date)); Pos['date'] = Pos.gid.map(d8); Ar = A.copy(); Ar['date'] = Ar.gid.map(d8)
    reg = Pos[Pos.gid.str.startswith('002')]; early = reg[reg.date < '2026-02-28']; late = reg[(reg.date >= '2026-03-01')]
    has = Ar[Ar.gid.str.startswith('002')].groupby(['gid', 'k']).token.agg(set)
    rows = []
    for t, E in early.groupby('team'):
        Lt = late[late.team == t]
        if len(Lt) < 300:
            continue
        eh = has.reindex(list(zip(E.gid, E.k))); lh = has.reindex(list(zip(Lt.gid, Lt.k)))
        for tok in TOK:
            em = np.array([isinstance(x, set) and tok in x for x in eh]); lm = np.array([isinstance(x, set) and tok in x for x in lh])
            if em.sum() < 30:
                continue
            rows.append(dict(team=t, token=tok, value=float(E.res.values[em].mean() - E.res.mean()), change=float(100 * (lm.mean() - em.mean()))))
    D3 = pd.DataFrame(rows); D3['vz'] = D3.groupby('token').value.transform(lambda x: (x - x.mean()) / x.std()); D3['cz'] = D3.groupby('token').change.transform(lambda x: (x - x.mean()) / x.std())
    cl = D3.groupby('team').indices; ks = list(cl)
    bs = [D3.iloc[np.concatenate([cl[ks[i]] for i in rng.integers(0, len(ks), len(ks))])][['vz', 'cz']].corr().iloc[0, 1] for _ in range(2000)]
    res['P3'] = dict(rows=int(len(D3)), r=float(D3.vz.corr(D3.cz)), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist())
    po = Ar[Ar.gid.str.startswith('004')]; rg = Ar[Ar.gid.str.startswith('002')]
    npo = P_[P_.gid.str.startswith('004')].shape[0]; nrg = P_[P_.gid.str.startswith('002')].shape[0]
    res['P3_playoff_mix'] = {t: dict(reg=round(100 * (rg.token == t).sum() / nrg, 2), playoffs=round(100 * (po.token == t).sum() / max(npo, 1), 2)) for t in TOK}
    # P4 (2025-26): demand vs supply mismatch
    Pos = Pos.copy(); tokcnt = A[A.token.isin(DEM)].groupby(['oteam', 'gid', 'token']).size()
    team_tot = A[A.token.isin(DEM)].groupby(['oteam', 'token']).size(); team_pos = P_.groupby('team').size(); team_gpos = P_.groupby(['team', 'gid']).size()
    pl = A[A.token.isin(DEM)].groupby(['actor', 'gid', 'token']).size(); pl_tot = A[A.token.isin(DEM)].groupby(['actor', 'token']).size()
    onc = Pos.explode('off').groupby(['off', 'gid']).size(); onc_tot = Pos.explode('off').groupby('off').size()
    ttd, tgd, tpd, tgpd = team_tot.to_dict(), tokcnt.to_dict(), team_pos.to_dict(), team_gpos.to_dict()
    pld, pltd, ond, ontd = pl.to_dict(), pl_tot.to_dict(), onc.to_dict(), onc_tot.to_dict()
    G = pd.read_parquet(ROOT / 'results/spatial/games_OFF1_2026.parquet'); gsum = {(p, g): (a, b) for p, g, a, b in zip(G.player, G.gid, G['sum'], G['size'])}
    gt = G.groupby('player')[['sum', 'size']].sum(); gtd = {p: (a, b) for p, a, b in zip(gt.index, gt['sum'], gt['size'])}
    def off1(p, g):
        if p not in gtd:
            return 0.0
        s_, n_ = gtd[p]
        if (p, g) in gsum:
            a, b = gsum[(p, g)]; s_, n_ = s_ - a, n_ - b
        return s_ / n_ if n_ >= 1000 else 0.0
    dem, sup, fs = [], [], []
    for g, t, off in zip(Pos.gid, Pos.team, Pos.off):
        tp = tpd.get(t, 0) - tgpd.get((t, g), 0)
        dem.append([100 * (ttd.get((t, k), 0) - tgd.get((t, g, k), 0)) / max(tp, 1) for k in DEM])
        sv = np.zeros(len(DEM))
        for p in off:
            op = ontd.get(p, 0) - ond.get((p, g), 0)
            if op >= 200:
                sv += [100 * (pltd.get((p, k), 0) - pld.get((p, g, k), 0)) / op for k in DEM]
        sup.append(sv); fs.append(sum(off1(p, g) for p in off))
    Dm, Sp = np.array(dem), np.array(sup); Dz = (Dm - Dm.mean(0)) / Dm.std(0); Sz = (Sp - Sp.mean(0)) / Sp.std(0)
    Pos['mismatch'] = np.linalg.norm(Dz - Sz, axis=1); Pos['fs'] = fs
    Z = Pos[['mismatch', 'fs']].apply(lambda x: (x - x.mean()) / x.std()); M = np.column_stack([np.ones(len(Pos)), Z.values]); est = np.linalg.lstsq(M, Pos.res.values, rcond=None)[0]
    cl = Pos.groupby('gid').indices; ks = list(cl)
    bs = [np.linalg.lstsq(M[i], Pos.res.values[i], rcond=None)[0][1] for i in (np.concatenate([cl[ks[j]] for j in rng.integers(0, len(ks), len(ks))]) for _ in range(500))]
    res['P4'] = dict(possessions=int(len(Pos)), mismatch_coef_per_sd=float(est[1]), ci=np.percentile(bs, [2.5, 97.5]).round(5).tolist(), fs_coef=float(est[2]))
    res['P4']['pass'] = bool(res['P4']['ci'][1] < 0)
    # P5: Mosley case
    full = {}
    for s in ROOTS:
        A_, P__, _ = sf.load(s); L = sf.league_T(A_)
        for t in sorted(P__.team.unique().astype(int)):
            full[(s, t)] = sf.fingerprint(A_, P__[P__.team == t], P__[P__.team == t].gid.unique(), L)
    keys = sorted(full); Xf = sf.vecs([full[k] for k in keys]); ix = {k: i for i, k in enumerate(keys)}
    abbr = gl.drop_duplicates('team_id').set_index('team_id').team_abbreviation.to_dict(); inv = {v: k for k, v in abbr.items()}
    nop, orl = inv['NOP'], inv['ORL']; d = lambda a, b: float(np.linalg.norm(Xf[ix[a]] - Xf[ix[b]]))
    others = [d((2026, nop), (2025, t)) for s, t in keys if s == 2025 and t not in (nop, orl)]
    res['P5'] = dict(nop27_to_orl26=d((2026, nop), (2025, orl)), nop27_to_nop26=d((2026, nop), (2025, nop)), nop27_to_others_median=float(np.median(others)),
                     rank_of_orl26=int(1 + sum(x < d((2026, nop), (2025, orl)) for x in others + [d((2026, nop), (2025, nop))])))
    json.dump(res, open(OUT / 'summary.json', 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
