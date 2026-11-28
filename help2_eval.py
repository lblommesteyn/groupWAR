"""Frozen evaluation for cost-aware help (HELP2.md, committed 5fbd48f before any outcome was read).
  python help2_eval.py dev    2025-26: parameters, repeatability, transfer, redundancy, teammate responses; fit outcome models on P3
  python help2_eval.py test   2026-27 pre-holdout: prediction, negative controls, cross-season repeatability (run once)
"""
import json, pickle, sys
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from masked_paths import ROOT
from screen_nav_eval import darko_at, boot_r

OUT = ROOT / 'results/help2'; SEED = 0
P2, P3, END26 = '2026-03-01', '2026-03-23', '2026-04-13'
OPP = ['drv_rim', 'drv_y', 'drv_vr', 'drv_speed', 'd0_gap', 'd0_depth', 'n_paint', 'shot_clock', 'sec_in_poss', 'period']
GEO = ['j_drv', 'j_rim', 'j_path', 'j_y', 'j_strong', 'man_rim', 'man_corner', 'man_three', 'man_dj', 'man_dother']


def window(r):
    if r['season'] == 2027:
        return 'T'
    d = r['date']
    return 'P1' if d < P2 else 'P2' if d < P3 else 'P3' if d < END26 else None


def ok_h(h):
    return h['pe0'] <= .5 and h['vmax'] <= 35 and not h['double']


def load():
    R = pickle.load(open(OUT / 'rows.pkl', 'rb')); out = []
    for r in R:
        r['win'] = window(r)
        if r['win'] is None or not r['team_ok'] or r['drv_vmax'] > 35 or not r['d0_observed']:
            continue
        r['H'] = [h for h in r['helpers'] if ok_h(h)]
        if len(r['H']) >= 3:
            out.append(r)
    return out


def folds(rows, k=5):
    g = sorted({r['gid'] for r in rows}); perm = np.random.default_rng(SEED).permutation(len(g))
    f = {g[i]: j % k for j, i in enumerate(perm)}
    return np.array([f[r['gid']] for r in rows])


def hgbc():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=SEED)


def hgbr():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=SEED)


GL = None


def box(cutoff):
    global GL
    if GL is None:
        g = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); GL = g[(g.season == 2026) & (~g.playoff)]
    g = GL[GL.game_date < cutoff]
    s = g.groupby('player_id')[['min', 'pts', 'fta', 'ast', 'stl', 'blk', 'dreb', 'pf', 'fgm', 'fga', 'fg3m', 'fg3a']].sum(); n = g.groupby('player_id').size()
    lg = s.sum(); lfg, l3, l2 = lg.fgm / lg.fga, lg.fg3m / lg.fg3a, (lg.fgm - lg.fg3m) / (lg.fga - lg.fg3a)
    out = {}
    for p, r in s.iterrows():
        m = max(r['min'], 1)
        out[int(p)] = dict({k: 36 * r[k] / m for k in ('pts', 'fta', 'ast', 'stl', 'blk', 'dreb', 'pf', 'fg3a')}, mpg=r['min'] / n[p],
                           fg=(r.fgm + 200 * lfg) / (r.fga + 200), p3=(r.fg3m + 100 * l3) / (r.fg3a + 100),
                           p2=(r.fgm - r.fg3m + 100 * l2) / (r.fga - r.fg3a + 100))
    out['_lg'] = dict(fg=lfg, p3=l3, p2=l2)
    return out


EVC = None


def trk_rates(wins):
    """Cleaned tracking_metrics counts (tm_holder_audit.py) summed over 2025-26 games in the windows."""
    global EVC
    if EVC is None:
        EVC = pickle.load(open(ROOT / 'results/holder_audit/event_counts_clean.pkl', 'rb'))
    pg = pickle.load(open(ROOT / 'results/embed/player_games.pkl', 'rb'))
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); mins = defaultdict(float)
    S = defaultdict(lambda: defaultdict(float))
    for gid, c in EVC.items():
        d = pg.get(gid, {}).get('date')
        if d is None or window(dict(season=2026, date=d)) not in wins:
            continue
        for p, v in c.items():
            for k, x in v.items():
                S[p][k] += x
    g = gl[gl.game_id.isin([x for x in EVC if pg.get(x, {}).get('date') and window(dict(season=2026, date=pg[x]['date'])) in wins])]
    for p, m in g.groupby('player_id')['min'].sum().items():
        mins[int(p)] = m
    rr = lambda a, b: a / b if b > 0 else np.nan
    return {p: dict(help_move=rr(s['help_move'], s['help_n']), beaten36=rr(36 * s['beaten'], mins.get(p, 0)), co_res=rr(s['co_res'], s['co_n']),
                    passes36=rr(36 * s['passes'], mins.get(p, 0)), pot_ast_x=rr(s['pot_ast_x'], s['passes'])) for p, s in S.items()}


class Ctx:
    """Everything fit on a window W: ED and EC models, help context model, player parameters."""

    def __init__(self, rows_all, wins, cutoff):
        self.rows = [r for r in rows_all if r['win'] in wins]; self.cut = cutoff; self.bx = box(cutoff)
        self.trk = trk_rates(wins); f = folds(self.rows)
        # ED
        Xo = np.array([self.opp_x(r) for r in self.rows]); yo = np.array([r['pen'] for r in self.rows], float)
        ped = np.empty(len(self.rows))
        for j in range(5):
            ped[f == j] = hgbc().fit(Xo[f != j], yo[f != j]).predict_proba(Xo[f == j])[:, 1]
        self.ed_model = hgbc().fit(Xo, yo)
        for r, p in zip(self.rows, ped):
            r['_ED'] = p * 2 * self.fg(r['driver'])
        # EC: trained on rows where the defender left his man
        H = [(r, h, fi) for r, fi in zip(self.rows, f) for h in r['H']]
        Xc = np.array([self.ec_x(r, h) for r, h, _ in H]); yc = np.array([h['man_open_catch'] for _, h, _ in H], float)
        left = np.array([h['left'] >= 4 for _, h, _ in H]); hf = np.array([fi for _, _, fi in H])
        pec = np.empty(len(H))
        for j in range(5):
            pec[hf == j] = hgbc().fit(Xc[(hf != j) & left], yc[(hf != j) & left]).predict_proba(Xc[hf == j])[:, 1]
        self.ec_model = hgbc().fit(Xc[left], yc[left])
        for (r, h, _), p in zip(H, pec):
            h['_EC'] = p * self.shotval(h)
        bal = np.array([r['_ED'] - h['_EC'] for r, h, _ in H]); self.bsd = float(bal.std())
        # help context model (cross-fit) -> residuals
        Xh = np.array([self.help_x(r, h) for r, h, _ in H]); yh = np.array([h['help'] for _, h, _ in H])
        res = np.empty(len(H))
        for j in range(5):
            res[hf == j] = yh[hf == j] - hgbr().fit(Xh[hf != j], yh[hf != j]).predict(Xh[hf == j])
        for (r, h, _), e in zip(H, res):
            h['_res'] = e; h['_Bz'] = (r['_ED'] - h['_EC']) / self.bsd
        self.H = H
        self.role_q = np.nanpercentile([v['dreb'] for k, v in self.bx.items() if k != '_lg' and v['mpg'] >= 10], [33.3, 66.7])
        self.par = em([(h['helper'], h['_res'], h['_Bz']) for _, h, _ in H], self.role)

    def fg(self, p):
        return self.bx.get(p, {}).get('fg', self.bx['_lg']['fg'])

    def shotval(self, h):
        b = self.bx.get(h['man'], self.bx['_lg'])
        return 3 * b['p3'] if h['man_three'] else 2 * b['p2']

    def role(self, p):
        d = self.bx.get(p, {}).get('dreb', np.nan)
        return 1 if not np.isfinite(d) else int(np.searchsorted(self.role_q, d))

    def opp_x(self, r):
        H = r['H']
        return [r[k] for k in OPP] + [min(h['j_path'] for h in H), np.mean([h['j_drv'] for h in H]), sum(h['j_rim'] < 12 for h in H)]

    def ec_x(self, r, h):
        return [h[k] for k in ('man_rim', 'man_corner', 'man_three', 'man_dother')] + [r[k] for k in ('drv_rim', 'drv_y', 'drv_vr', 'n_paint', 'shot_clock')] + \
               [self.bx.get(h['man'], {}).get('fg3a', np.nan)]

    def help_x(self, r, h):
        return [h[k] for k in GEO] + [r[k] for k in OPP] + [r['_ED'], h['_EC']]

    def apply(self, rows):
        """ED / EC / Bz for rows outside the window, using models fit on the whole window."""
        Xo = np.array([self.opp_x(r) for r in rows]); ped = self.ed_model.predict_proba(Xo)[:, 1]
        for r, p in zip(rows, ped):
            r['_ED'] = p * 2 * self.fg(r['driver'])
        H = [(r, h) for r in rows for h in r['H']]
        pec = self.ec_model.predict_proba(np.array([self.ec_x(r, h) for r, h in H]))[:, 1]
        for (r, h), p in zip(H, pec):
            h['_EC'] = p * self.shotval(h); h['_Bz'] = (r['_ED'] - h['_EC']) / self.bsd

    def theta(self, p):
        return self.par['post'].get(p, self.par['mu'][self.role(p)])


def em(obs, role_of, iters=40):
    """r = tau_p + gamma_p * x + e; (tau, gamma)_p ~ N(mu_role, Sigma). Returns posterior means per player."""
    by = defaultdict(list)
    for p, r, x in obs:
        by[p].append((r, x))
    P = {p: (np.array([[1.0, x] for _, x in v]), np.array([r for r, _ in v])) for p, v in by.items()}
    roles = {p: role_of(p) for p in P}
    mu = {k: np.zeros(2) for k in (0, 1, 2)}; S = np.diag([0.5, 0.1]); s2 = float(np.var(np.concatenate([y for _, y in P.values()])))
    N = sum(len(y) for _, y in P.values())
    for _ in range(iters):
        Si = np.linalg.inv(S); post = {}; cov = {}
        for p, (X, y) in P.items():
            A = X.T @ X / s2 + Si; C = np.linalg.inv(A); m = C @ (X.T @ y / s2 + Si @ mu[roles[p]])
            post[p] = m; cov[p] = C
        for k in mu:
            ms = [post[p] for p in P if roles[p] == k]
            if ms:
                mu[k] = np.mean(ms, axis=0)
        S = np.mean([cov[p] + np.outer(post[p] - mu[roles[p]], post[p] - mu[roles[p]]) for p in P], axis=0)
        s2 = sum(((y - X @ post[p]) ** 2).sum() + np.trace(X.T @ X @ cov[p]) for p, (X, y) in P.items()) / N
    return dict(post=post, mu=mu, Sigma=S.tolist(), s2=s2, n={p: len(y) for p, (_, y) in P.items()})


# ---------- outcome features ----------
def feats(ctx, r, with_b, theta=None):
    H = r['H']; bx = ctx.bx; tr = ctx.trk
    hv = lambda p, k: bx.get(p, {}).get(k, np.nan)
    tv = lambda p, k: tr.get(p, {}).get(k, np.nan)
    ec = [h['_EC'] for h in H]
    x = [r[k] for k in OPP] + [r['_ED'], np.mean(ec), max(ec)] + [np.mean([h[k] for h in H]) for k in ('j_drv', 'j_rim', 'j_path')]
    x += [np.nanmean([darko_at(h['helper'], ctx.cut)[0] for h in H])]
    x += [np.nanmean([hv(h['helper'], k) for h in H]) for k in ('stl', 'blk', 'dreb', 'pf', 'mpg')]
    x += [np.nanmean([tv(h['helper'], k) for h in H]) for k in ('help_move', 'beaten36', 'co_res')]
    d = r['driver']
    x += [darko_at(d, ctx.cut)[1], hv(d, 'pts'), hv(d, 'fta'), hv(d, 'ast'), tv(d, 'passes36'), tv(d, 'pot_ast_x'), darko_at(r['onball'], ctx.cut)[0]]
    if with_b:
        th = [theta[i] if theta is not None else ctx.theta(h['helper']) for i, h in enumerate(H)]
        pred = [t[0] + t[1] * h['_Bz'] for t, h in zip(th, H)]
        x += [np.mean([t[0] for t in th]), sum(pred), sum(p * h['_EC'] for p, h in zip(pred, H))]
    return x


def matrix(ctx, rows, with_b, fill=None, thetas=None):
    X = np.array([feats(ctx, r, with_b, thetas[i] if thetas is not None else None) for i, r in enumerate(rows)], float)
    fill = np.nanmean(X, 0) if fill is None else fill
    fill = np.where(np.isnan(fill), 0.0, fill)
    return np.where(np.isnan(X), fill, X), fill


TARGETS = ('breakdown', 'pen', 'open_catch', 'pts')


def fit_outcome(ctx, rows, with_b, key):
    rows = [r for r in rows if np.isfinite(float(r[key]))]
    X, fill = matrix(ctx, rows, with_b); y = np.array([float(r[key]) for r in rows]); sc = StandardScaler().fit(X); Xs = sc.transform(X)
    f = folds(rows); best = None
    grid = (0.01, 0.1, 1, 10) if key != 'pts' else (1, 10, 100, 1000)
    for a in grid:
        err = 0.0
        for j in range(5):
            if key == 'pts':
                p = Ridge(alpha=a).fit(Xs[f != j], y[f != j]).predict(Xs[f == j]); err += ((y[f == j] - p) ** 2).sum()
            else:
                p = np.clip(LogisticRegression(C=a, max_iter=3000).fit(Xs[f != j], y[f != j]).predict_proba(Xs[f == j])[:, 1], 1e-6, 1 - 1e-6)
                err += -(y[f == j] * np.log(p) + (1 - y[f == j]) * np.log(1 - p)).sum()
        best = (a, err) if best is None or err < best[1] else best
    m = Ridge(alpha=best[0]).fit(Xs, y) if key == 'pts' else LogisticRegression(C=best[0], max_iter=3000).fit(Xs, y)
    return dict(m=m, sc=sc, fill=fill, pen=best[0], n=len(rows))


def loss(M, ctx, rows, with_b, key, thetas=None):
    X, _ = matrix(ctx, rows, with_b, M['fill'], thetas); y = np.array([float(r[key]) for r in rows]); Xs = M['sc'].transform(X)
    if key == 'pts':
        return (y - M['m'].predict(Xs)) ** 2
    p = np.clip(M['m'].predict_proba(Xs)[:, 1], 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ---------- repeatability helpers ----------
def halves(H, actor_of):
    order = defaultdict(list)
    for r, h, _ in sorted(H, key=lambda z: (z[0]['date'], z[0]['gid'])):
        a = actor_of(r, h)
        if r['gid'] not in order[a]:
            order[a].append(r['gid'])
    return [order[actor_of(r, h)].index(r['gid']) % 2 for r, h, _ in H]


def par_split(ctx, H, assign, actor_of, min_n):
    out = []
    for part in (0, 1):
        obs = [(actor_of(r, h), h['_res'], h['_Bz']) for (r, h, _), a in zip(H, assign) if a == part]
        out.append(em(obs, ctx.role))
    res = {}
    for k, name in ((0, 'tau'), (1, 'gamma')):
        ps = [p for p in out[0]['post'] if p in out[1]['post'] and out[0]['n'][p] >= min_n and out[1]['n'][p] >= min_n]
        res[name] = boot_r([out[0]['post'][p][k] for p in ps], [out[1]['post'][p][k] for p in ps])
    return res, out


def dev():
    rows = load(); R = dict(protocol_commit='5fbd48f', eligible={w: sum(r['win'] == w for r in rows) for w in ('P1', 'P2', 'P3', 'T')})
    ctx = Ctx(rows, ('P1', 'P2', 'P3'), END26); H = ctx.H
    R['em_all_2025_26'] = dict(mu={k: v.tolist() for k, v in ctx.par['mu'].items()}, Sigma=ctx.par['Sigma'], s2=ctx.par['s2'], players=len(ctx.par['post']))
    actor = lambda r, h: h['helper']
    sh, _ = par_split(ctx, H, halves(H, actor), actor, 100); R['split_half'] = sh
    rng = np.random.default_rng(SEED); pl = defaultdict(list)
    for _ in range(20):
        lab = {}
        for r in ctx.rows:
            ids = [h['helper'] for h in r['H']]; perm = rng.permutation(len(ids))
            for h, q in zip(r['H'], perm):
                lab[id(h)] = ids[q]
        fake = lambda r, h: lab[id(h)]
        x, _ = par_split(ctx, H, halves(H, fake), fake, 100)
        for k, v in x.items():
            if v:
                pl[k].append(v['r'])
    R['placebo_mean_r'] = {k: float(np.mean(v)) for k, v in pl.items()}; R['placebo_range'] = {k: [float(min(v)), float(max(v))] for k, v in pl.items()}
    # team-centred tau
    team = defaultdict(Counter)
    for r, h, _ in H:
        team[h['helper']][r['def_team']] += 1
    tm = {p: c.most_common(1)[0][0] for p, c in team.items()}
    _, parts = par_split(ctx, H, halves(H, actor), actor, 100)
    def centre(po):
        acc = defaultdict(list)
        for p, v in po['post'].items():
            acc[tm[p]].append((v[0], po['n'][p]))
        mean = {t: np.average([a for a, _ in l], weights=[w for _, w in l]) for t, l in acc.items()}
        return {p: v[0] - mean[tm[p]] for p, v in po['post'].items()}
    c0, c1 = centre(parts[0]), centre(parts[1])
    ps = [p for p in c0 if p in c1 and parts[0]['n'][p] >= 100 and parts[1]['n'][p] >= 100]
    R['team_centred_tau'] = boot_r([c0[p] for p in ps], [c1[p] for p in ps])
    # chronological P1+P2 vs P3 (same residuals)
    chrono = [0 if r['win'] in ('P1', 'P2') else 1 for r, _, _ in H]
    R['chronological_P1P2_vs_P3'], _ = par_split(ctx, H, chrono, actor, 60)
    # transfer: opponent groups, driver types, across teams within 2025-26
    teams = sorted({r['off_team'] for r in ctx.rows}); perm = np.random.default_rng(SEED).permutation(len(teams))
    grp = {teams[i]: int(j < len(teams) // 2) for j, i in enumerate(perm)}
    R['transfer_opponents'], _ = par_split(ctx, H, [grp[r['off_team']] for r, _, _ in H], actor, 50)
    med = np.nanmedian([ctx.bx.get(r['driver'], {}).get('ast', np.nan) for r, _, _ in H])
    R['transfer_driver_types'], _ = par_split(ctx, H, [int(ctx.bx.get(r['driver'], {}).get('ast', 0) > med) for r, _, _ in H], actor, 50)
    two = {p: c.most_common(2) for p, c in team.items() if sum(v >= 100 for v in c.values()) >= 2}
    if len(two) >= 10:
        asg = [None if h['helper'] not in two else 0 if r['def_team'] == two[h['helper']][0][0] else 1 if r['def_team'] == two[h['helper']][1][0] else None for r, h, _ in H]
        R['transfer_teams_within_2025_26'], _ = par_split(ctx, H, asg, actor, 100)
    else:
        R['transfer_teams_within_2025_26'] = dict(n=len(two), result='insufficient (fewer than 10 players with >= 100 rows on two teams)')
    # redundancy
    cnt = Counter(h['helper'] for _, h, _ in H); ps = [p for p in ctx.par['post'] if cnt[p] >= 200]
    X = np.array([[darko_at(p, END26)[0]] + [ctx.bx.get(p, {}).get(k, np.nan) for k in ('stl', 'blk', 'dreb', 'pf', 'mpg')] +
                  [ctx.trk.get(p, {}).get(k, np.nan) for k in ('help_move', 'beaten36', 'co_res')] for p in ps], float)
    X = np.where(np.isnan(X), np.nanmean(X, 0), X); R['redundancy_cv_r2'] = {}
    for k, name in ((0, 'tau'), (1, 'gamma')):
        y = np.array([ctx.par['post'][p][k] for p in ps]); pr = np.empty(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
            sc = StandardScaler().fit(X[tr]); pr[te] = Ridge(alpha=10).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
        R['redundancy_cv_r2'][name] = dict(r2=float(1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()), n=len(ps))
    # teammate responses (descriptive)
    hq = np.percentile([h['help'] for _, h, _ in H], [33.3, 66.7]); eq = np.percentile([h['_EC'] for _, h, _ in H], [33.3, 66.7])
    tab = defaultdict(lambda: [0, 0, 0])
    for _, h, _ in H:
        key = f"help_t{int(np.searchsorted(hq, h['help'])) + 1}_EC_t{int(np.searchsorted(eq, h['_EC'])) + 1}"
        tab[key][0] += 1; tab[key][1] += h['rotated']; tab[key][2] += h['man_open_catch']
    R['teammate_responses'] = {k: dict(n=v[0], rotated=v[1] / v[0], man_open_catch=v[2] / v[0]) for k, v in sorted(tab.items())}
    # outcome models: training rows P3, W = P1+P2
    c12 = Ctx(rows, ('P1', 'P2'), P3); p3 = [r for r in rows if r['win'] == 'P3']; c12.apply(p3)
    fits = {key: {m: fit_outcome(c12, p3, m == 'B', key) for m in ('A', 'B')} for key in TARGETS}
    R['outcome_fit_P3'] = {k: {m: dict(pen=v[m]['pen'], n=v[m]['n']) for m in v} for k, v in fits.items()}
    pickle.dump(fits, open(OUT / 'outcome_models.pkl', 'wb'))
    pickle.dump({p: v.tolist() for p, v in ctx.par['post'].items()}, open(OUT / 'params_2025_26.pkl', 'wb'))
    json.dump(R, open(OUT / 'eval_dev.json', 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


def test():
    rows = load(); fits = pickle.load(open(OUT / 'outcome_models.pkl', 'rb'))
    ctx = Ctx(rows, ('P1', 'P2', 'P3'), END26); T = [r for r in rows if r['win'] == 'T']; ctx.apply(T)
    R = dict(protocol_commit='5fbd48f', test_opportunities=len(T), test_games=len({r['gid'] for r in T}))
    g = np.array([r['gid'] for r in T]); ug = np.unique(g); gi = {x: np.flatnonzero(g == x) for x in ug}
    rng = np.random.default_rng(SEED); draws = [np.concatenate([gi[x] for x in rng.choice(ug, len(ug))]) for _ in range(2000)]
    for key in TARGETS:
        la = loss(fits[key]['A'], ctx, T, False, key); lb = loss(fits[key]['B'], ctx, T, True, key)
        d = float(lb.mean() - la.mean()); bs = [lb[ix].mean() - la[ix].mean() for ix in draws]; lo, hi = np.percentile(bs, [2.5, 97.5])
        y = np.array([float(r[key]) for r in T]); base = float(y.mean())
        const = float(((y - base) ** 2).mean()) if key == 'pts' else float(-(y * np.log(base) + (1 - y) * np.log(1 - base)).mean())
        R[key] = dict(loss_A=float(la.mean()), loss_B=float(lb.mean()), delta=d, delta_pct=100 * d / float(la.mean()), ci=[float(lo), float(hi)],
                      constant=const, base_rate=base)
    key = 'breakdown'; la = loss(fits[key]['A'], ctx, T, False, key); d = R[key]['delta']
    R[key]['meets_minimum'] = bool(d <= -0.001 * la.mean() and R[key]['ci'][1] < 0)
    th = lambda p: ctx.theta(p)
    c1, c2 = [], []; crng = np.random.default_rng(SEED)
    pool = defaultdict(list)
    for r in T:
        for h in r['H']:
            pool[(r['def_team'], ctx.role(h['helper']))].append(h['helper'])
    pool = {k: sorted(set(v)) for k, v in pool.items()}
    for _ in range(20):
        t1 = []
        for r in T:
            ths = [th(h['helper']) for h in r['H']]; perm = crng.permutation(len(ths)); t1.append([ths[q] for q in perm])
        c1.append(float(loss(fits[key]['B'], ctx, T, True, key, t1).mean() - la.mean()))
        t2 = [[th(crng.choice(pool[(r['def_team'], ctx.role(h['helper']))])) for h in r['H']] for r in T]
        c2.append(float(loss(fits[key]['B'], ctx, T, True, key, t2).mean() - la.mean()))
    R[key].update(control_shuffle_within_opportunity=dict(mean=float(np.mean(c1)), range=[float(min(c1)), float(max(c1))]),
                  control_same_team_role=dict(mean=float(np.mean(c2)), range=[float(min(c2)), float(max(c2))]),
                  beats_both_controls=bool(d < np.mean(c1) and d < np.mean(c2)))
    # cross-season repeatability and movers: parameters estimated on 2026-27 rows (ED/EC from 2025-26; context model cross-fit on T)
    f = folds(T); HT = [(r, h, fi) for r, fi in zip(T, f) for h in r['H']]
    Xh = np.array([ctx.help_x(r, h) for r, h, _ in HT]); yh = np.array([h['help'] for _, h, _ in HT]); hf = np.array([fi for _, _, fi in HT])
    res = np.empty(len(HT))
    for j in range(5):
        res[hf == j] = yh[hf == j] - hgbr().fit(Xh[hf != j], yh[hf != j]).predict(Xh[hf == j])
    parT = em([(h['helper'], e, h['_Bz']) for (_, h, _), e in zip(HT, res)], ctx.role)
    n26 = ctx.par['n']; nT = parT['n']
    ps = [p for p in parT['post'] if p in ctx.par['post'] and n26[p] >= 100 and nT[p] >= 100]
    R['cross_season'] = {name: boot_r([ctx.par['post'][p][k] for p in ps], [parT['post'][p][k] for p in ps]) for k, name in ((0, 'tau'), (1, 'gamma'))}
    t26 = defaultdict(Counter); t27 = defaultdict(Counter)
    for r, h, _ in ctx.H:
        t26[h['helper']][r['def_team']] += 1
    for r, h, _ in HT:
        t27[h['helper']][r['def_team']] += 1
    movers = [p for p in ps if t26[p].most_common(1)[0][0] != t27[p].most_common(1)[0][0]]
    R['movers_across_seasons'] = ({name: boot_r([ctx.par['post'][p][k] for p in movers], [parT['post'][p][k] for p in movers]) for k, name in ((0, 'tau'), (1, 'gamma'))}
                                  if len(movers) >= 10 else dict(n=len(movers), result='insufficient'))
    R['movers_n'] = len(movers)
    json.dump(R, open(OUT / 'eval_test.json', 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


if __name__ == '__main__':
    {'dev': dev, 'test': test}[sys.argv[1]]()
