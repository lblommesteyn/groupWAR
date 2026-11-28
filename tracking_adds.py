"""What existing tracking adds beyond stats and context (OFFBALL_NEXT.md section 1, frozen in 944ba5f).
  python tracking_adds.py   -> results/tracking_adds/eval.json
"""
import json, pickle
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from masked_paths import ROOT
from screen_nav_eval import darko_at

OUT = ROOT / 'results/tracking_adds'
P2, P3, END = '2026-03-01', '2026-03-23', '2026-04-13'
SEED, M0 = 0, 300.0
BOX = ['pts', 'ast', 'oreb', 'dreb', 'stl', 'blk', 'tov', 'fg3a', 'fta', 'pf']


def per(d):
    return 'P1' if d < P2 else 'P2' if d < P3 else 'P3' if d < END else None


def load_pg():
    pg = pickle.load(open(ROOT / 'results/embed/player_games.pkl', 'rb'))
    return {g: v for g, v in pg.items() if g.startswith('00225') and per(v['date'])}


def window_features(pg, pers, cutoff):
    """player -> dict of A and tracking features (shrunk rates), from games in the window."""
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl = gl[(gl.season == 2026) & (~gl.playoff) & (gl.game_date < cutoff)]
    s = gl.groupby('player_id')[['min'] + BOX].sum(); ng = gl.groupby('player_id').size()
    ev = pickle.load(open(ROOT / 'results/metrics/event_counts.pkl', 'rb'))
    ho = pickle.load(open(ROOT / 'results/holes/player_game.pkl', 'rb'))
    gr = pickle.load(open(ROOT / 'results/epv/gravity_pg.pkl', 'rb'))
    ob = pickle.load(open(ROOT / 'results/epv/offball_pg.pkl', 'rb'))
    cr = pickle.load(open(ROOT / 'results/epv/credit_pg.pkl', 'rb'))
    S = defaultdict(lambda: defaultdict(float))
    games = [g for g, v in pg.items() if per(v['date']) in pers]
    for g in games:
        for src in (ev.get(g, {}), ho.get(g, {}), gr.get(g, {}), ob.get(g, {})):
            for p, c in src.items():
                for k, v in c.items():
                    S[p][k] += float(v)
    gs = set(games)
    for (g, p), c in cr.items():
        if str(g) in gs:
            for k, v in c.items():
                S[int(p)][k] += float(v)
    mins = s['min'].to_dict()
    R = lambda a, b: (a, b)                  # numerator, denominator; shrunk later
    raw = {}
    for p in set(mins) | set(S):
        x = S.get(p, {}); m = mins.get(p, 0.0); b = s.loc[p] if p in s.index else None
        f = {}
        for k in BOX:
            f['box_' + k] = R(36 * (b[k] if b is not None else 0.0), m)
        f['mpg'] = (m, float(ng.get(p, 0)))
        for k in ('touches', 'passes', 'drives', 'screens', 'cuts', 'help_n'):
            f['ev_' + k + '36'] = R(36 * x.get(k, 0.0), m)
        f['ev_beaten36'] = R(36 * x.get('beaten', 0.0), m)
        for a_, b_ in (('pot_ast_x', 'passes'), ('lost_pass', 'passes'), ('hold_s', 'touches'), ('cut_fed', 'cuts'),
                       ('help_move', 'help_n'), ('co_res', 'co_n'), ('crash', 'crash_opp'), ('collapse', 'drives_full'), ('drive_kick', 'drives')):
            f[f'ev_{a_}_per_{b_}'] = R(x.get(a_, 0.0), x.get(b_, 0.0))
        for a_, b_ in (('h_open', 'h_off_n'), ('h_reach', 'h_off_n'), ('h_hat', 'h_off_n'), ('h_cover', 'h_def_n'),
                       ('h_onball_A', 'h_onball_n'), ('h_hold_A', 'h_hold_n')):
            f['holes_' + a_] = R(x.get(a_, 0.0), x.get(b_, 0.0))
        f['grav_offball'] = R(x.get('grav', 0.0), x.get('grav_n', 0.0))
        f['offball_off'] = R(x.get('ob_off', 0.0), x.get('ob_off_n', 0.0)); f['offball_def'] = R(x.get('ob_def', 0.0), x.get('ob_def_n', 0.0))
        f['onball_move'] = R(x.get('move', 0.0), x.get('off_poss', 0.0)); f['onball_finish'] = R(x.get('finish', 0.0), x.get('off_poss', 0.0))
        raw[p] = (f, m)
    keys = list(next(iter(raw.values()))[0])
    # league means (minutes-weighted, over players with a denominator) and shrinkage toward them
    lg = {}
    for k in keys:
        num = sum(f[k][0] for f, m in raw.values() if f[k][1] > 0); den = sum(f[k][1] for f, m in raw.values() if f[k][1] > 0)
        lg[k] = num / den if den > 0 else 0.0
    out = {}
    for p, (f, m) in raw.items():
        w = m / (m + M0); d = {}
        for k in keys:
            n_, d_ = f[k]
            d[k] = w * (n_ / d_) + (1 - w) * lg[k] if d_ > 0 else lg[k]
        d['darko_o'], d['darko_d'] = darko_at(p, cutoff)[1], darko_at(p, cutoff)[0]
        out[p] = d
    dk = [v['darko_o'] for v in out.values() if np.isfinite(v['darko_o'])]; dd = [v['darko_d'] for v in out.values() if np.isfinite(v['darko_d'])]
    lgp = dict(lg, darko_o=float(np.mean(dk)), darko_d=float(np.mean(dd)))
    for v in out.values():
        for k in ('darko_o', 'darko_d'):
            if not np.isfinite(v[k]):
                v[k] = lgp[k]
    return out, lgp, keys + ['darko_o', 'darko_d']


GROUPS = {'event': 'ev_', 'holes': 'holes_', 'gravity': 'grav_', 'offball_credit': 'offball_', 'onball_credit': 'onball_'}


def cols_for(keys, groups):
    base = [k for k in keys if k.startswith('box_') or k in ('mpg', 'darko_o', 'darko_d')]
    return base + [k for k in keys if any(k.startswith(GROUPS[g]) for g in groups)]


def stints(pg, pers):
    rows = []
    for g, v in pg.items():
        if per(v['date']) not in pers:
            continue
        for st in v['stints']:
            if st['poss'] > 0:
                rows.append(dict(gid=g, home=st['lineup'][0], away=st['lineup'][1], poss=st['poss'],
                                 y=100 * (st['pts'][0] - st['pts'][1]) / st['poss'], margin=st['pts'][0] - st['pts'][1]))
    return rows


def X_of(rows, F, lg, cols):
    get = lambda p, k: F[p][k] if p in F else lg[k]
    return np.array([[sum(get(p, k) for p in r['home']) - sum(get(p, k) for p in r['away']) for k in cols] for r in rows], float)


def folds(rows, k=5):
    g = sorted({r['gid'] for r in rows}); perm = np.random.default_rng(SEED).permutation(len(g))
    f = {g[i]: j % k for j, i in enumerate(perm)}
    return np.array([f[r['gid']] for r in rows])


def fit(X, y, w, f):
    sc = StandardScaler().fit(X); Xs = sc.transform(X); best = None
    for a in (1, 10, 100, 1000, 10000):
        err = 0.0
        for j in range(5):
            m = Ridge(alpha=a).fit(Xs[f != j], y[f != j], sample_weight=w[f != j]); err += (w[f == j] * (y[f == j] - m.predict(Xs[f == j])) ** 2).sum()
        best = (a, err) if best is None or err < best[1] else best
    return sc, Ridge(alpha=best[0]).fit(Xs, y, sample_weight=w), best[0]


def main():
    pg = load_pg()
    F1, lg1, keys = window_features(pg, ('P1',), P2); F12, lg12, _ = window_features(pg, ('P1', 'P2'), P3)
    tr, te = stints(pg, ('P2',)), stints(pg, ('P3',))
    ytr, wtr = np.array([r['y'] for r in tr]), np.array([r['poss'] for r in tr]); f = folds(tr)
    yte, wte = np.array([r['y'] for r in te]), np.array([r['poss'] for r in te])
    g = np.array([r['gid'] for r in te]); ug = np.unique(g); gi = {x: np.flatnonzero(g == x) for x in ug}
    rng = np.random.default_rng(SEED); draws = [np.concatenate([gi[x] for x in rng.choice(ug, len(ug))]) for _ in range(2000)]
    wmse = lambda e, ix=None: float((wte * e).sum() / wte.sum()) if ix is None else float((wte[ix] * e[ix]).sum() / wte[ix].sum())
    def game_level(pred):
        a = defaultdict(float); b = defaultdict(float)
        for r, p in zip(te, pred):
            a[r['gid']] += p * r['poss'] / 100; b[r['gid']] += r['margin']
        return float(np.mean([(a[k] - b[k]) ** 2 for k in a]))
    specs = {'A': []} | {f'A+{k}': [k] for k in GROUPS} | {'B (A+all tracking)': list(GROUPS)}
    res, preds = {}, {}
    for name, grp in specs.items():
        cols = cols_for(keys, grp)
        sc, m, a = fit(X_of(tr, F1, lg1, cols), ytr, wtr, f)
        p = m.predict(sc.transform(X_of(te, F12, lg12, cols))); preds[name] = p
        res[name] = dict(features=len(cols), alpha=a, mse=wmse((yte - p) ** 2), game_mse=game_level(p), model=(sc, m, cols))
    eA = (yte - preds['A']) ** 2
    out = dict(protocol_commit='944ba5f', stints_train=len(tr), stints_test=len(te), test_games=len(ug),
               mse_constant=wmse((yte - np.average(ytr, weights=wtr)) ** 2), mse_zero_model=wmse(yte ** 2), comparisons={})
    for name in specs:
        e = (yte - preds[name]) ** 2; d = wmse(e) - wmse(eA)
        bs = [wmse(e, ix) - wmse(eA, ix) for ix in draws]; lo, hi = np.percentile(bs, [2.5, 97.5])
        out['comparisons'][name] = dict(features=res[name]['features'], alpha=res[name]['alpha'], mse=res[name]['mse'], delta_vs_A=d,
                                        delta_pct=100 * d / wmse(eA), ci=[float(lo), float(hi)], game_mse=res[name]['game_mse'])
    # negative control: tracking vectors swapped within team x minutes-per-game tercile (W = P1+P2)
    B = 'B (A+all tracking)'; sc, m, cols = res[B]['model']
    trk = [c for c in cols if not (c.startswith('box_') or c in ('mpg', 'darko_o', 'darko_d'))]
    team = {}
    for gid, v in pg.items():
        if per(v['date']) in ('P1', 'P2'):
            for st in v['stints']:
                for side, tm in ((0, v['home']), (1, v['away'])):
                    for p in st['lineup'][side]:
                        team[p] = tm
    mp = {p: F12[p]['mpg'] for p in F12}; q = np.percentile(list(mp.values()), [33.3, 66.7])
    grp = defaultdict(list)
    for p in F12:
        grp[(team.get(p), int(np.searchsorted(q, mp[p])))].append(p)
    ctrl = []; crng = np.random.default_rng(SEED)
    for _ in range(20):
        Fc = {p: dict(v) for p, v in F12.items()}
        for ps in grp.values():
            perm = crng.permutation(len(ps))
            for a_, b_ in zip(ps, perm):
                for c in trk:
                    Fc[a_][c] = F12[ps[b_]][c]
        pc = m.predict(sc.transform(X_of(te, Fc, lg12, cols))); ctrl.append(wmse((yte - pc) ** 2) - wmse(eA))
    cmp_ = out['comparisons'][B]
    cmp_['control_delta_mean'] = float(np.mean(ctrl)); cmp_['control_delta_range'] = [float(min(ctrl)), float(max(ctrl))]
    cmp_['beats_control'] = bool(cmp_['delta_vs_A'] < np.mean(ctrl))
    cmp_['meets_minimum'] = bool(cmp_['delta_vs_A'] <= -0.001 * wmse(eA) and cmp_['ci'][1] < 0)
    OUT.mkdir(parents=True, exist_ok=True); json.dump(out, open(OUT / 'eval.json', 'w'), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
