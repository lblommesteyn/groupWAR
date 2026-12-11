"""TRACK_CLIMB.md analyses.  python track_climb.py A|B|C|D|E  -> results/track_climb/{X}.json
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from masked_paths import ROOT

R27 = Path.home() / 'code/court-model-2627'
OUT = ROOT / 'results/track_climb'; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def gamelogs():
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl['game_date'] = gl.game_date.astype(str).str[:10]
    gl['gid'] = gl.game_id.astype(str).str.zfill(10); gl['player_id'] = gl.player_id.astype(int); gl['team_id'] = gl.team_id.astype(int)
    return gl


def main_team(gl, lo, hi):
    g = gl[(gl.game_date >= lo) & (gl.game_date <= hi)]
    m = g.groupby(['player_id', 'team_id'])['min'].sum().reset_index().sort_values('min', ascending=False).drop_duplicates('player_id')
    return dict(zip(m.player_id, m.team_id))


def boot_r(x, y, n=2000):
    r = np.corrcoef(x, y)[0, 1]; bs = [np.corrcoef(x[i], y[i])[0, 1] for i in (rng.integers(0, len(x), len(x)) for _ in range(n))]
    return float(r), np.percentile(bs, [2.5, 97.5]).round(3).tolist(), np.array(bs)


def D():
    gl = gamelogs(); pt = dict(zip(zip(gl.gid, gl.player_id), gl.team_id))
    T = {2026: main_team(gl, '2026-01-01', '2026-06-30'), 2027: main_team(gl, '2026-10-20', '2026-11-26')}
    res = {}
    for name, f, who in (('pass_dq', 'dq_passes.parquet', 'passer'), ('shot_dq', 'dq_shots.parquet', 'shooter')):
        V = {}
        for s, root in ((2026, ROOT), (2027, R27)):
            d = pd.read_parquet(root / 'results/decisions' / f).dropna(); d[who] = d[who].astype(int)
            d['team'] = [pt.get((g, p)) for g, p in zip(d.gid, d[who])]; d = d.dropna(subset=['team'])
            d['dm'] = d.dq - d.groupby('team').dq.transform('mean')
            n = d.groupby(who).size(); V[s] = d.groupby(who).dm.mean()[n >= 100]
        j = pd.concat([V[2026], V[2027]], axis=1, keys=['a', 'b']).dropna()
        j['t1'] = [T[2026].get(p) for p in j.index]; j['t2'] = [T[2027].get(p) for p in j.index]; j = j.dropna(); mv = (j.t1 != j.t2).values
        r_m, ci_m, bs_m = boot_r(j.a.values[mv], j.b.values[mv]); r_s, ci_s, _ = boot_r(j.a.values[~mv], j.b.values[~mv])
        res[name] = dict(movers=int(mv.sum()), stayers=int((~mv).sum()), r_movers=r_m, ci_movers=ci_m, r_stayers=r_s, ci_stayers=ci_s,
                         p_le0=float((bs_m <= 0).mean()))
    ps = sorted(res, key=lambda k: res[k]['p_le0']); run = 0.0
    for i, k in enumerate(ps):
        run = max(run, min(1.0, (len(ps) - i) * res[k]['p_le0'])); res[k]['holm_p'] = run; res[k]['pass'] = bool(res[k]['ci_movers'][0] > 0 and run < 0.05)
    json.dump(res, open(OUT / 'D.json', 'w'), indent=1); print(json.dumps(res, indent=1))


def style(root):
    U = pd.read_parquet(root / 'results/scheme/runs.parquet'); A = pd.read_parquet(root / 'results/scheme/actions.parquet')
    u = U.groupby('player')[['drive', 'post', 'iso', 'bs']].mean(); n = U.groupby('player').size()
    pa = A[A.token.str.startswith('PASS') | (A.token == 'DHO')]; u['dho'] = pa.assign(d=pa.token == 'DHO').groupby('actor').d.mean()
    u = u[n >= 300].fillna(0); u.index = u.index.astype(int)
    return (u - u.mean()) / u.std()


def B():
    D_ = pd.read_parquet(ROOT / 'results/star_absence/deltas.parquet').dropna(subset=['team']); S = pd.read_parquet(ROOT / 'results/star_absence/stars.parquet')
    E = D_[(D_.season == 2026) & (D_.w_out >= 200)].copy(); E['w'] = 2 / (1 / E.w_out + 1 / E.w_in)
    sty = style(ROOT); SK = ['usage', 'ast', 'tov', 'fg3a', 'fg3p', 'fta', 'oreb', 'dreb', 'blk', 'stl']; sv = S.set_index(['season', 'team'])
    cs = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) if np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0 else np.nan
    E['star'] = [int(sv.loc[(s, t)].star) if (s, t) in sv.index else -1 for s, t in zip(E.season, E.team)]
    E['sim_trk'] = [cs(sty.loc[p].values, sty.loc[st].values) if p in sty.index and st in sty.index else np.nan for p, st in zip(E.pid, E.star)]
    E['sim_box'] = [cs(r[SK].values.astype(float), sv.loc[(s, t)][SK].values.astype(float)) for (_, r), s, t in zip(E.iterrows(), E.season, E.team)]
    F = E.dropna(subset=['sim_trk', 'sim_box']).reset_index(drop=True)
    def fit(df, cols):
        X = np.column_stack([np.ones(len(df))] + [df[c].values for c in cols]); W = np.sqrt(df.w.values)
        return np.linalg.lstsq(X * W[:, None], df.d.values * W, rcond=None)[0][1:]
    cl = F.groupby('team').indices; ks = list(cl); res = {'rows': int(len(F)), 'teams': len(ks)}
    for name, cols in (('trk', ['sim_trk']), ('box', ['sim_box']), ('both', ['sim_trk', 'sim_box'])):
        est = fit(F, cols); bs = np.array([fit(F.iloc[np.concatenate([cl[ks[i]] for i in rng.integers(0, len(ks), len(ks))])], cols) for _ in range(2000)])
        res[name] = {c: dict(coef=float(e), ci=np.percentile(bs[:, i], [2.5, 97.5]).round(3).tolist()) for i, (c, e) in enumerate(zip(cols, est))}
    res['pass'] = bool(res['trk']['sim_trk']['ci'][0] > 0); res['corr_trk_box'] = float(F.sim_trk.corr(F.sim_box))
    json.dump(res, open(OUT / 'B.json', 'w'), indent=1); print(json.dumps(res, indent=1))


def phys_both():
    out = []
    for s, root in ((2026, ROOT), (2027, R27)):
        p = pd.read_parquet(root / 'results/scheme/phys.parquet'); p['season'] = s; out.append(p)
    P = pd.concat(out); P['player'] = P.player.astype(int); return P[P.frames >= 300]


def A():
    gl = gamelogs(); P = phys_both()
    date = dict(zip(gl.gid, gl.game_date)); P['date'] = P.gid.map(date); P = P.dropna(subset=['date']); P = P[P.gid.str.startswith('002')]
    bio = pd.read_parquet(ROOT / 'results/latent/bio.parquet'); age_of = bio.dropna(subset=['age']).sort_values('season').groupby('player_id').last()
    reg = gl[gl.gid.str.startswith('002')]
    rows = []
    for s, (lo, hi) in ((2026, ('2025-10-01', '2026-06-30')), (2027, ('2026-10-20', '2026-11-26'))):
        g = reg[(reg.game_date >= lo) & (reg.game_date <= hi)]
        tg = {t: sorted(set(zip(x.game_date, x.gid))) for t, x in g.groupby('team_id')}
        played = set(zip(g.gid, g.player_id)); team_of = dict(zip(zip(g.gid, g.player_id), g.team_id)); mins = dict(zip(zip(g.gid, g.player_id), g['min']))
        Ps = P[P.season == s].sort_values('date')
        for p, Q in Ps.groupby('player'):
            sp_ = Q.p95_speed.values; ac = Q.p95_acc.values; gids = Q.gid.values
            for i in range(7, len(Q)):
                g0 = gids[i]; t = team_of.get((g0, p))
                if t is None:
                    continue
                seq = [x for _, x in tg[t]]; ix = seq.index(g0) if g0 in seq else None
                if ix is None or ix + 5 >= len(seq):
                    continue
                nxt = seq[ix + 1: ix + 6]
                if any((x, p) in played and team_of[(x, p)] != t for x in nxt):
                    continue
                miss = int(any((x, p) not in played for x in nxt))
                prior_miss = sum((x, p) not in played for x in seq[:ix])
                rows.append(dict(player=p, season=s, gid=g0, miss=miss, dec_speed=float(np.mean(sp_[:i - 2]) - np.mean(sp_[i - 2:i + 1])),
                                 dec_acc=float(np.nanmean(ac[:i - 2]) - np.nanmean(ac[i - 2:i + 1])),
                                 mins3=float(np.mean([mins.get((x, p), 0) for x in gids[i - 2:i + 1]])), prior_miss=prior_miss,
                                 age=float(age_of.age.get(p, np.nan))))
    X = pd.DataFrame(rows).dropna(); X['age'] = X.age.fillna(X.age.mean())
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    base = ['age', 'mins3', 'prior_miss']; Z = (X[base + ['dec_speed', 'dec_acc']] - X[base + ['dec_speed', 'dec_acc']].mean()) / X[base + ['dec_speed', 'dec_acc']].std()
    def coef(idx, cols):
        m = LogisticRegression(C=1e4, max_iter=2000).fit(Z.iloc[idx][cols].values, X.miss.values[idx]); return m.coef_[0]
    ids = X.player.values; up = np.unique(ids); byp = {p: np.flatnonzero(ids == p) for p in up}
    res = {'rows': int(len(X)), 'players': int(len(up)), 'miss_rate': float(X.miss.mean())}
    for name, col in (('speed', 'dec_speed'), ('acc', 'dec_acc')):
        cols = base + [col]; est = coef(np.arange(len(X)), cols)[-1]
        bs = [coef(np.concatenate([byp[p] for p in rng.choice(up, len(up))]), cols)[-1] for _ in range(500)]
        sd = float(X[col].std())
        res[name] = dict(coef_per_sd=float(est), ci_per_sd=np.percentile(bs, [2.5, 97.5]).round(3).tolist(), sd_ft_s=sd)
    fold = {p: i % 5 for i, p in enumerate(rng.permutation(up))}; f = np.array([fold[p] for p in ids]); pr0 = np.zeros(len(X)); pr1 = np.zeros(len(X))
    for q in range(5):
        tr, te = f != q, f == q
        pr0[te] = LogisticRegression(C=1e4, max_iter=2000).fit(Z[tr][base].values, X.miss[tr]).predict_proba(Z[te][base].values)[:, 1]
        pr1[te] = LogisticRegression(C=1e4, max_iter=2000).fit(Z[tr][base + ['dec_speed', 'dec_acc']].values, X.miss[tr]).predict_proba(Z[te][base + ['dec_speed', 'dec_acc']].values)[:, 1]
    res['auc_base'] = float(roc_auc_score(X.miss, pr0)); res['auc_with_decline'] = float(roc_auc_score(X.miss, pr1))
    res['pass'] = bool(res['speed']['ci_per_sd'][0] > 0)
    json.dump(res, open(OUT / 'A.json', 'w'), indent=1); print(json.dumps(res, indent=1))


def C():
    P = phys_both(); P = P[P.season == 2026]; gl = gamelogs(); date = dict(zip(gl.gid, gl.game_date)); P['date'] = P.gid.map(date)
    P = P.dropna(subset=['date']).sort_values('date')
    agg = P.groupby('player').agg(games=('gid', 'size'), speed=('p95_speed', 'mean'))
    agg['trend'] = P.groupby('player').apply(lambda q: np.polyfit(np.arange(len(q)), q.p95_speed.values, 1)[0] if len(q) >= 15 else np.nan, include_groups=False)
    agg = agg[agg.games >= 15].dropna()
    a = np.load(ROOT / 'results/next/duncan2_ratings/2026-04-19.npz'); n1 = len(a['pids']); net1 = dict(zip(a['pids'].astype(int), a['th'][:n1] - a['th'][n1:]))
    b = np.load(Path.home() / 'code/court-live/data/ratings/2026-11-25.npz', allow_pickle=True); n2 = len(b['pids']); net2 = dict(zip(b['pids'].astype(int), b['theta'][:n2] - b['theta'][n2:]))
    bio = pd.read_parquet(ROOT / 'results/latent/bio.parquet'); age = bio.dropna(subset=['age']).sort_values('season').groupby('player_id').age.last()
    X = agg[[p in net1 and p in net2 for p in agg.index]].copy(); X['d'] = [net2[p] - net1[p] for p in X.index]; X['age'] = [age.get(p, np.nan) for p in X.index]
    X = X.dropna(); X['age2'] = (X.age - X.age.mean()) ** 2
    for c in ('speed', 'trend'):
        X[c] = (X[c] - X[c].mean()) / X[c].std()
    cols = ['age', 'age2', 'speed', 'trend']; M = np.column_stack([np.ones(len(X))] + [X[c].values for c in cols])
    est = np.linalg.lstsq(M, X.d.values, rcond=None)[0]; bs = np.array([np.linalg.lstsq(M[i], X.d.values[i], rcond=None)[0] for i in (rng.integers(0, len(X), len(X)) for _ in range(2000))])
    res = {'players': int(len(X)), **{c: dict(coef=float(est[j + 1]), ci=np.percentile(bs[:, j + 1], [2.5, 97.5]).round(3).tolist()) for j, c in enumerate(cols)}}
    res['pass'] = bool(res['trend']['ci'][0] > 0)
    json.dump(res, open(OUT / 'C.json', 'w'), indent=1); print(json.dumps(res, indent=1))


def E():
    from sklearn.ensemble import HistGradientBoostingRegressor
    gl = gamelogs(); res = {}; traits = {}
    feats = ['d_rim', 'd_ball', 'a_rim', 'a_ball', 'on_holder', 'sc']
    for s, root in ((2026, ROOT), (2027, R27)):
        C_ = pd.read_parquet(root / 'results/scheme/cover.parquet'); C_['player'] = C_.player.astype(int)
        ug = C_.gid.unique(); fo = dict(zip(ug, rng.integers(0, 5, len(ug)))); f = C_.gid.map(fo).values; base = np.zeros(len(C_))
        for q in range(5):
            tr = np.flatnonzero(f != q); tr = rng.choice(tr, min(len(tr), 1_500_000), replace=False)
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=500).fit(C_[feats].values[tr], C_.cover.values[tr])
            base[f == q] = m.predict(C_[feats].values[f == q])
        C_['adj'] = C_.cover - base
        res[f'baseline_r2_{s}'] = float(1 - np.var(C_.adj) / np.var(C_.cover))
        g = C_.groupby(['player', 'gid']).agg(adj=('adj', 'sum'), n=('adj', 'size')).reset_index()
        g['half'] = g.gid.str[-5:].astype(int) % 2
        h = g.groupby(['player', 'half'])[['adj', 'n']].sum(); h['m'] = h.adj / h.n; tot = g.groupby('player')[['adj', 'n']].sum(); tot = tot[tot.n >= 2000]
        hh = h.m.unstack().loc[tot.index].dropna(); res[f'E1_splithalf_{s}'] = float(hh[0].corr(hh[1]))
        traits[s] = (tot.adj / tot.n); traits[(s, 'games')] = g; traits[(s, 'frames')] = C_
    j = pd.concat([traits[2026], traits[2027]], axis=1, keys=['a', 'b']).dropna()
    T1, T2 = main_team(gl, '2026-01-01', '2026-06-30'), main_team(gl, '2026-10-20', '2026-11-26')
    j['mv'] = [T1.get(p) != T2.get(p) for p in j.index]
    r, ci, _ = boot_r(j.a.values, j.b.values); res['E1_cross_season'] = dict(r=r, ci=ci, players=int(len(j)))
    rs, cis, _ = boot_r(j.a.values[~j.mv.values], j.b.values[~j.mv.values]); rm, cim, _ = boot_r(j.a.values[j.mv.values], j.b.values[j.mv.values])
    res['E2'] = dict(r_stayers=rs, ci_stayers=cis, r_movers=rm, ci_movers=cim, movers=int(j.mv.sum()))
    # E3: possession validation in 2025-26 with leave-one-game-out traits
    g = traits[(2026, 'games')]; tot = g.groupby('player')[['adj', 'n']].sum()
    c = np.load(ROOT / 'results/epv/out3/epv3_cf.npz', allow_pickle=True); v3 = np.load(ROOT / 'results/epv/v3.npz', allow_pickle=True)
    games = [str(x) for x in v3['games']]; ok = c['kind'] != 2; epv = c['epv'].astype(float); yv = c['y'].astype(float)
    a_, b_ = np.polyfit(epv[ok], yv[ok], 1); meta = c['meta']; last = {}
    for i in np.flatnonzero(ok):
        if int(meta[i, 2]) in meta[i, 3:8]:
            last[(games[c['gi'][i]], int(meta[i, 0]))] = (a_ * epv[i] + b_, tuple(int(x) for x in meta[i, 3:8]), tuple(int(x) for x in meta[i, 8:13]))
    gp = g.set_index(['player', 'gid'])[['adj', 'n']]
    bx = gl[(gl.game_date >= '2025-10-01') & (gl.game_date <= '2026-04-30')].groupby('player_id')[['min', 'dreb', 'blk', 'stl']].sum(); bx = bx[bx['min'] >= 300]
    bx36 = (bx[['dreb', 'blk', 'stl']].div(bx['min'], axis=0) * 36); bmean = bx36.mean()
    a2 = np.load(ROOT / 'results/next/duncan2_ratings/2026-04-19.npz'); n_ = len(a2['pids']); offr = dict(zip(a2['pids'].astype(int), a2['th'][:n_]))
    totd = {p: (a, b) for p, a, b in zip(tot.index, tot['adj'], tot['n'])}; gpd = {k: (a, b) for k, a, b in zip(gp.index, gp['adj'], gp['n'])}
    bxd = {p: v for p, v in zip(bx36.index, bx36.values)}   # speed: dicts instead of pandas .loc (same values)
    rows = []
    for (gg, k), (v, off, de) in last.items():
        tv = []
        for p in de:
            if p not in totd:
                tv.append(0.0); continue
            sa, sn = totd[p]
            if (p, gg) in gpd:
                ga, gn = gpd[(p, gg)]; sa, sn = sa - ga, sn - gn
            tv.append(sa / sn if sn >= 1000 else 0.0)
        b3 = [bxd.get(p, bmean.values) for p in de]
        rows.append(dict(gid=gg, y=v, cover=float(np.sum(tv)), dreb=sum(x[0] for x in b3), blk=sum(x[1] for x in b3), stl=sum(x[2] for x in b3),
                         off=float(sum(offr.get(p, 0.0) for p in off))))
    Pz = pd.DataFrame(rows); cols = ['cover', 'dreb', 'blk', 'stl', 'off']; Zs = (Pz[cols] - Pz[cols].mean()) / Pz[cols].std()
    M = np.column_stack([np.ones(len(Pz)), Zs.values]); est = np.linalg.lstsq(M, Pz.y.values, rcond=None)[0]
    cl = Pz.groupby('gid').indices; ks = list(cl)
    bs = [np.linalg.lstsq(M[idx], Pz.y.values[idx], rcond=None)[0][1] for idx in (np.concatenate([cl[ks[i]] for i in rng.integers(0, len(ks), len(ks))]) for _ in range(500))]
    res['E3'] = dict(possessions=int(len(Pz)), cover_coef_pts_per_poss_per_sd=float(est[1]), ci=np.percentile(bs, [2.5, 97.5]).round(4).tolist(),
                     box_coefs={c: float(e) for c, e in zip(cols[1:], est[2:])})
    res['pass'] = bool(res['E3']['ci'][1] < 0)
    json.dump(res, open(OUT / 'E.json', 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    {'A': A, 'B': B, 'C': C, 'D': D, 'E': E}[sys.argv[1]]()
