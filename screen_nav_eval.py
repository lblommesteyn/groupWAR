"""Frozen comparison for screen navigation (SCREEN_NAV.md section 3, committed in db66072 before any P3 result).
  python screen_nav_eval.py dev    claims 2-3 on P1+P2, outcome models fit on P2 (no P3 rows read)
  python screen_nav_eval.py test   primary P3 comparison + chronological repeatability (run once)
Outputs results/screen_nav/eval_dev.json, eval_test.json.
"""
import json, pickle, sys
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from masked_paths import ROOT

OUT = ROOT / 'results/screen_nav'
P1, P2, P3, END = '2026-01-19', '2026-03-01', '2026-03-23', '2026-04-13'
GEO = ['gap0', 'depth0', 'dh_speed0', 'h_speed', 'h_rim', 'h_side', 's_h', 's_dh', 'ds_depth0', 'ds_h0']
CTX = ['shot_clock', 'period', 'sec_in_poss']
SEED = 0


def period(d):
    return 'P1' if d < P2 else 'P2' if d < P3 else 'P3' if d < END else None


def load():
    E = pickle.load(open(OUT / 'events.pkl', 'rb'))
    pn = {(e['gid'], e['k'], e['t']): e for e in pickle.load(open(ROOT / 'results/pnr/events.pkl', 'rb'))}
    reg = [e for e in E if e['gid'].startswith('00225')]
    pg = pickle.load(open(ROOT / 'results/embed/player_games.pkl', 'rb'))
    side = {}
    for gid in {e['gid'] for e in reg}:
        v = pg[gid]
        for st in v['stints']:
            for j, tm in ((0, v['home']), (1, v['away'])):
                for p in st['lineup'][j]:
                    side[(gid, p)] = tm
    for e in reg:
        e['def_team'] = side.get((e['gid'], e['dh'])); e['off_team'] = side.get((e['gid'], e['handler']))
        p = pn[(e['gid'], e['k'], e['t'])]
        e['pts'] = p['pts']; e['depth_post'] = p['depth']
        e['d_epv'] = p['epv2'] - p['epv0'] if np.isfinite(p['epv0']) and np.isfinite(p['epv2']) else np.nan
        e['per'] = period(e['date'])
    allw = [e for e in reg if e['per']]
    el = [e for e in allw if not e['ds_takes'] and e['held08'] and np.isfinite(e['gap08'])]
    return allw, el


def in_win(rows, pers):
    return [e for e in rows if e['per'] in pers]


# ---------- scheme (team, leave-player-out) ----------
def scheme_tables(all_rows):
    """team -> totals; (team, player) -> that player's contributions (as DH or DS) for leave-out."""
    T = defaultdict(lambda: np.zeros(4)); TP = defaultdict(lambda: np.zeros(4))
    for e in all_rows:
        v = np.array([1.0, float(e['ds_takes']), float(e['depth_post']) if np.isfinite(e['depth_post']) else 0.0,
                      1.0 if np.isfinite(e['depth_post']) else 0.0])
        T[e['def_team']] += v
        for p in {e['dh'], e['ds']}:
            TP[(e['def_team'], p)] += v
    return T, TP


def scheme(e, T, TP, lg):
    v = T.get(e['def_team'], np.zeros(4)) - TP.get((e['def_team'], e['dh']), np.zeros(4))
    sw = v[1] / v[0] if v[0] >= 20 else lg[0]
    dp = v[2] / v[3] if v[3] >= 20 else lg[1]
    return sw, dp


def league_scheme(all_rows):
    return (float(np.mean([e['ds_takes'] for e in all_rows])),
            float(np.nanmean([e['depth_post'] for e in all_rows])))


# ---------- expected response and identity ridge ----------
def x_expect(rows, T, TP, lg):
    X = np.array([[e[c] for c in GEO] + [e['shot_clock'] if e['shot_clock'] >= 0 else np.nan, e['period'], e['sec_in_poss']]
                  + list(scheme(e, T, TP, lg)) for e in rows], float)
    return X


def game_folds(rows, k=5, seed=SEED):
    g = sorted({e['gid'] for e in rows}); rng = np.random.default_rng(seed); perm = rng.permutation(len(g))
    f = {g[i]: j % k for j, i in enumerate(perm)}
    return np.array([f[e['gid']] for e in rows])


def hgb():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=SEED)


def residuals(rows, all_rows, key='gap08'):
    """Cross-fit (5 game folds) expected response inside this window; returns residuals."""
    T, TP = scheme_tables(all_rows); lg = league_scheme(all_rows)
    X = x_expect(rows, T, TP, lg); y = np.array([e[key] for e in rows]); f = game_folds(rows)
    r = np.empty(len(rows))
    for j in range(5):
        m = hgb().fit(X[f != j], y[f != j]); r[f == j] = y[f == j] - m.predict(X[f == j])
    return r


def design_ids(rows, roles=('handler', 'screener', 'ds', 'dh')):
    cols, idx = [], {}
    for role in roles:
        for e in rows:
            idx.setdefault((role, e[role]), len(idx))
    I, J = [], []
    for i, e in enumerate(rows):
        for role in roles:
            I.append(i); J.append(idx[(role, e[role])])
    X = sparse.csr_matrix((np.ones(len(I)), (I, J)), shape=(len(rows), len(idx)))
    return X, idx


def pick_alpha(rows, r, grid=(3, 10, 30, 100, 300)):
    X, _ = design_ids(rows); f = game_folds(rows); best = None
    for a in grid:
        err = 0.0
        for j in range(5):
            m = Ridge(alpha=a).fit(X[f != j], r[f != j]); err += ((r[f == j] - m.predict(X[f == j])) ** 2).sum()
        if best is None or err < best[1]:
            best = (a, err)
    return best[0]


def nav(rows, r, alpha):
    X, idx = design_ids(rows); m = Ridge(alpha=alpha).fit(X, r)
    return {p: -float(m.coef_[j]) for (role, p), j in idx.items() if role == 'dh'}


def nav_window(el, allw, pers, alpha=None):
    rows = in_win(el, pers); r = residuals(rows, in_win(allw, pers))
    a = alpha or pick_alpha(rows, r)
    return nav(rows, r, a), a, rows, r


# ---------- baseline features ----------
GL = None; DK = None


def gamelogs():
    global GL
    if GL is None:
        g = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet')
        GL = g[(g.season == 2026) & (~g.playoff)].copy()
    return GL


def darko():
    global DK
    if DK is None:
        DK = json.load(open(ROOT / 'results/benchmarks/darko_history.json'))
    return DK


def darko_at(p, cutoff):
    v = darko().get(str(p))
    if not v:
        return np.nan, np.nan
    j = int(np.searchsorted(v['date'], cutoff)) - 1          # last value dated strictly before the cutoff
    if j < 0:
        return np.nan, np.nan
    return v['d_dpm'][j], v['o_dpm'][j]


def box_at(cutoff):
    g = gamelogs(); g = g[g.game_date < cutoff]
    s = g.groupby('player_id')[['min', 'stl', 'blk', 'pf', 'dreb', 'pts', 'ast', 'fg3a']].sum()
    n = g.groupby('player_id').size()
    per36 = s[['stl', 'blk', 'pf', 'dreb', 'pts', 'ast', 'fg3a']].div(s['min'].clip(lower=1), axis=0) * 36
    per36['mpg'] = s['min'] / n
    return per36.to_dict('index')


def player_feats(el, allw, pers, cutoff, nav_map):
    rows = in_win(el, pers)
    dh_n = Counter(e['dh'] for e in rows); ds_n = Counter(e['ds'] for e in rows); h_n = Counter(e['handler'] for e in rows)
    games = defaultdict(set)
    for e in rows:
        games[e['dh']].add(e['gid'])
    T, TP = scheme_tables(in_win(allw, pers)); lg = league_scheme(in_win(allw, pers))
    return dict(dh_n=dh_n, ds_n=ds_n, h_n=h_n, games=games, T=T, TP=TP, lg=lg, box=box_at(cutoff), cutoff=cutoff, nav=nav_map)


def row_x(e, F, with_nav):
    p, h = e['dh'], e['handler']
    sc = e['shot_clock']
    scb = [sc < 0, 0 <= sc < 4, 4 <= sc < 8, 8 <= sc < 14, sc >= 14]
    sw, dp = scheme(e, F['T'], F['TP'], F['lg'])
    n = F['dh_n'].get(p, 0)
    bx = F['box'].get(p, {}); bh = F['box'].get(h, {})
    d_d, d_o = darko_at(p, F['cutoff']); _, h_o = darko_at(h, F['cutoff'])
    role = F['ds_n'].get(p, 0) / max(1, F['ds_n'].get(p, 0) + n)
    x = [e[c] for c in GEO] + [float(b) for b in scb] + [e['period'], e['sec_in_poss'], sw, dp,
         np.log1p(n), n / max(1, len(F['games'].get(p, ()))),
         d_d, d_o] + [bx.get(c, np.nan) for c in ('stl', 'blk', 'pf', 'dreb', 'mpg')] + [role,
         h_o] + [bh.get(c, np.nan) for c in ('pts', 'ast', 'fg3a')] + [np.log1p(F['h_n'].get(h, 0))]
    if with_nav:
        x.append(F['nav'].get(p, 0.0))
    return x


def matrix(rows, F, with_nav, fill=None):
    X = np.array([row_x(e, F, with_nav) for e in rows], float)
    if fill is None:
        fill = np.nanmean(X, axis=0)
    X = np.where(np.isnan(X), fill, X)
    return X, fill


def fit_outcome(rows, F, with_nav, key):
    rows = [e for e in rows if np.isfinite(e[key])]
    X, fill = matrix(rows, F, with_nav); y = np.array([e[key] for e in rows])
    sc = StandardScaler().fit(X); Xs = sc.transform(X); f = game_folds(rows); best = None
    for a in (1, 10, 100, 1000):
        err = sum(((y[f == j] - Ridge(alpha=a).fit(Xs[f != j], y[f != j]).predict(Xs[f == j])) ** 2).sum() for j in range(5))
        if best is None or err < best[1]:
            best = (a, err)
    m = Ridge(alpha=best[0]).fit(Xs, y)
    return dict(model=m, scaler=sc, fill=fill, alpha=best[0], n=len(rows))


def predict(M, rows, F, with_nav):
    X, _ = matrix(rows, F, with_nav, M['fill'])
    return M['model'].predict(M['scaler'].transform(X))


# ---------- repeatability helpers ----------
def boot_r(a, b, reps=2000, seed=SEED):
    a, b = np.asarray(a), np.asarray(b); rng = np.random.default_rng(seed); n = len(a)
    if n < 5:
        return None
    r = float(np.corrcoef(a, b)[0, 1]); bs = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        if np.std(a[i]) > 0 and np.std(b[i]) > 0:
            bs.append(np.corrcoef(a[i], b[i])[0, 1])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(r=r, ci=[float(lo), float(hi)], n=n, spearman_brown=float(2 * r / (1 + r)) if r > -1 else None)


def r_between(m1, m2, n1, n2, min_n):
    ps = [p for p in m1 if p in m2 and n1[p] >= min_n and n2[p] >= min_n]
    return boot_r([m1[p] for p in ps], [m2[p] for p in ps])


def split_nav(rows, r, alpha, assign):
    """assign: event index -> 0/1/None. Identity ridge per part; returns navs and DH counts."""
    out = []
    for part in (0, 1):
        ix = [i for i in range(len(rows)) if assign[i] == part]
        sub = [rows[i] for i in ix]
        out.append((nav(sub, r[ix], alpha), Counter(e['dh'] for e in sub)))
    return out


def dev():
    allw, el = load()
    R = dict(protocol_commit='db66072', counts={p: sum(e['per'] == p for e in el) for p in ('P1', 'P2', 'P3')})
    # ---- claim 2: repeatability in P1+P2 ----
    nav12, a12, rows, r = nav_window(el, allw, ('P1', 'P2'))
    R['alpha_identity_P1P2'] = a12
    order = defaultdict(list)
    for e in sorted(rows, key=lambda e: (e['date'], e['gid'])):
        if e['gid'] not in order[e['dh']]:
            order[e['dh']].append(e['gid'])
    half = [order[e['dh']].index(e['gid']) % 2 for e in rows]
    (n0, c0), (n1, c1) = split_nav(rows, r, a12, half)
    raw = [defaultdict(list), defaultdict(list)]
    for e, h in zip(rows, half):
        raw[h][e['dh']].append(e['gap08'])
    rm = [{p: -np.mean(v) for p, v in d.items()} for d in raw]
    rc = [{p: len(v) for p, v in d.items()} for d in raw]
    R['claim2_split_half'] = dict(nav=r_between(n0, n1, c0, c1, 20), raw_mean_gap=r_between(rm[0], rm[1], rc[0], rc[1], 20))
    # placebo: DH replaced by a random one of the five on-court defenders at t0
    five = {}
    for gid in sorted({e['gid'] for e in rows}):
        meta = np.load(ROOT / f'results/holes/{gid}.npz')['meta']
        tix = {int(t): i for i, t in enumerate(meta[:, 1])}
        for e in rows:
            if e['gid'] == gid:
                five[(gid, e['t'])] = [int(x) for x in meta[tix[e['t']], 10:15]]
    rng = np.random.default_rng(SEED); pr = []
    for _ in range(20):
        fake = [{**e, 'dh': int(rng.choice(five[(e['gid'], e['t'])]))} for e in rows]
        order_f = defaultdict(list)
        for e in sorted(fake, key=lambda e: (e['date'], e['gid'])):
            if e['gid'] not in order_f[e['dh']]:
                order_f[e['dh']].append(e['gid'])
        hf = [order_f[e['dh']].index(e['gid']) % 2 for e in fake]
        (f0, d0), (f1, d1) = split_nav(fake, r, a12, hf)
        x = r_between(f0, f1, d0, d1, 20)
        if x:
            pr.append(x['r'])
    R['claim2_placebo_mean_r'] = float(np.mean(pr)); R['claim2_placebo_r_range'] = [float(min(pr)), float(max(pr))]
    # team-centred
    team = {}
    for e in rows:
        team.setdefault(e['dh'], Counter())[e['def_team']] += 1
    tm = {p: c.most_common(1)[0][0] for p, c in team.items()}
    def centre(nv, cnt):
        acc = defaultdict(list)
        for p, v in nv.items():
            acc[tm[p]].append((v, cnt[p]))
        mean = {t: np.average([v for v, _ in l], weights=[w for _, w in l]) for t, l in acc.items()}
        return {p: v - mean[tm[p]] for p, v in nv.items()}
    R['claim2_team_centred'] = r_between(centre(n0, c0), centre(n1, c1), c0, c1, 20)
    # ---- claim 3: transfer ----
    teams = sorted({e['off_team'] for e in rows if e['off_team']}); perm = np.random.default_rng(SEED).permutation(len(teams))
    grp = {teams[i]: int(j < len(teams) // 2) for j, i in enumerate(perm)}
    (o0, oc0), (o1, oc1) = split_nav(rows, r, a12, [grp.get(e['off_team']) for e in rows])
    R['claim3_opponent_groups'] = r_between(o0, o1, oc0, oc1, 15)
    fav = {p: Counter(e['ds'] for e in rows if e['dh'] == p).most_common(1)[0][0] for p in {e['dh'] for e in rows}}
    (q0, qc0), (q1, qc1) = split_nav(rows, r, a12, [int(e['ds'] == fav[e['dh']]) for e in rows])
    R['claim3_partner_main_vs_other'] = r_between(q0, q1, qc0, qc1, 15)
    moved = {p: c for p, c in team.items() if sum(v >= 20 for v in c.values()) >= 2}
    if len(moved) >= 10:
        tA = {p: c.most_common(2)[0][0] for p, c in moved.items()}
        (m0, mc0), (m1, mc1) = split_nav(rows, r, a12, [None if e['dh'] not in moved else int(e['def_team'] == tA[e['dh']]) if e['def_team'] in dict(moved[e['dh']].most_common(2)) else None for e in rows])
        R['claim3_across_teams'] = r_between(m0, m1, mc0, mc1, 20)
    else:
        R['claim3_across_teams'] = dict(n=len(moved), result='insufficient (fewer than 10 players with >= 20 screens on each of two teams)')
    # ---- outcome models fit on P2 (features from P1) ----
    nav1, a1, _, _ = nav_window(el, allw, ('P1',))
    F1 = player_feats(el, allw, ('P1',), P2, nav1)
    p2 = in_win(el, ('P2',))
    fits = {}
    for key in ('pts', 'd_epv', 'gap08'):
        fits[key] = {m: fit_outcome(p2, F1, m == 'B', key) for m in ('A', 'B')}
    R['outcome_fit_P2'] = {k: {m: dict(alpha=v[m]['alpha'], n=v[m]['n']) for m in v} for k, v in fits.items()}
    R['nav_P1_players'] = len(nav1); R['alpha_identity_P1'] = a1
    pickle.dump(dict(fits=fits), open(OUT / 'outcome_models.pkl', 'wb'))
    json.dump(R, open(OUT / 'eval_dev.json', 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


def test():
    allw, el = load()
    fits = pickle.load(open(OUT / 'outcome_models.pkl', 'rb'))['fits']
    nav12, a12, _, _ = nav_window(el, allw, ('P1', 'P2'))
    F12 = player_feats(el, allw, ('P1', 'P2'), P3, nav12)
    p3 = in_win(el, ('P3',))
    R = dict(protocol_commit='db66072')
    rng = np.random.default_rng(SEED)
    for key in ('pts', 'd_epv', 'gap08'):
        rows = [e for e in p3 if np.isfinite(e[key])]
        y = np.array([e[key] for e in rows])
        pa = predict(fits[key]['A'], rows, F12, False); pb = predict(fits[key]['B'], rows, F12, True)
        ea, eb = (y - pa) ** 2, (y - pb) ** 2
        g = np.array([e['gid'] for e in rows]); ug = np.unique(g); gi = {x: np.flatnonzero(g == x) for x in ug}
        bs = []
        for _ in range(2000):
            ix = np.concatenate([gi[x] for x in rng.choice(ug, len(ug))])
            bs.append(eb[ix].mean() - ea[ix].mean())
        d = float(eb.mean() - ea.mean()); lo, hi = np.percentile(bs, [2.5, 97.5])
        R[key] = dict(n=len(rows), games=len(ug), mse_A=float(ea.mean()), mse_B=float(eb.mean()), delta=d,
                      delta_pct=100 * d / float(ea.mean()), ci=[float(lo), float(hi)],
                      meets_minimum=bool(d <= -0.001 * ea.mean() and hi < 0) if key == 'pts' else None,
                      mse_constant=float(((y - y.mean()) ** 2).mean()))
    nav3, a3, rows3, _ = nav_window(el, allw, ('P3',))
    c12 = Counter(e['dh'] for e in in_win(el, ('P1', 'P2'))); c3 = Counter(e['dh'] for e in rows3)
    R['claim2_chronological_P1P2_vs_P3'] = r_between(nav12, nav3, c12, c3, 20)
    json.dump(R, open(OUT / 'eval_test.json', 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float))


if __name__ == '__main__':
    {'dev': dev, 'test': test}[sys.argv[1]]()
