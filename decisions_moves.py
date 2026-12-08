"""DECISIONS.md Parts 2-4: pass target, cut vs stay, screener roll/pop/stay. Half-court 5 Hz frames.
  python decisions_moves.py build   -> results/decisions/{passes,cuts,screens}.parquet
  python decisions_moves.py eval    -> results/decisions/moves_summary.json
"""
import json, pickle, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from masked_paths import ROOT
from shot_align import OUT as SHOTS

H = ROOT / 'results/holes'; MT = ROOT / 'results/matchups'; OUT = ROOT / 'results/decisions'
HOOP = np.array([41.75, 0.0]); RIMPT = np.array([41.75 - 4, 0.0])


def fit_g():
    f = pd.DataFrame([json.loads(l) for l in open(SHOTS / 'features.jsonl')])
    cs = f[(f.trk_ok == True) & (f.touch_s <= 1.2) & f.d1_prev.notna()]
    X = np.column_stack([np.hypot(cs.pbp_x, cs.pbp_y), cs.three.astype(float), cs.d1_prev])
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=100, early_stopping=True,
                                          validation_fraction=0.15, n_iter_no_change=40, random_state=0).fit(X, cs.made.astype(float).values)


def is3(p):
    d = np.linalg.norm(p - HOOP, axis=-1)
    return (d >= 23.75) | ((np.abs(p[..., 1]) >= 22) & (p[..., 0] >= HOOP[0] - 14))


def seg_min(D, a, b):
    """Distance from defenders to the interior of the lane a -> b (excluding 4 ft at the passer, 3 ft at the receiver)."""
    L = float(np.linalg.norm(b - a))
    if L <= 7.5:
        return float(np.inf)
    u = (b - a) / L; a2, b2 = a + 4 * u, b - 3 * u; ab = b2 - a2
    t = np.clip(((D - a2) @ ab) / (ab @ ab), 0, 1)
    d = np.linalg.norm(D - (a2 + t[:, None] * ab), axis=1)
    return float(d.min())


def game(task):
    gid, scr = task
    try:
        d = np.load(H / f'{gid}.npz'); a = np.load(MT / f'{gid}.npz')
    except FileNotFoundError:
        return [], [], []
    pos = d['pos'].astype(np.float32); meta = d['meta']; asg = a['assign']
    k, t, holder = meta[:, 0], meta[:, 1], meta[:, 2]; off = meta[:, 5:10]; T = len(meta)
    same = np.r_[False, (k[1:] == k[:-1]) & (np.abs(t[1:] - t[:-1] - 200) < 60)]; run = np.cumsum(~same)
    rim = np.linalg.norm(pos - HOOP, axis=-1)
    hs = np.full(T, -1)
    for j in range(5):
        hs[off[:, j] == holder] = j
    P, C, S = [], [], []

    def opt(i, j):  # dist, three, d1 for offensive slot j at frame i
        D = pos[i, 5:]
        return float(rim[i, j]), bool(is3(pos[i, j])), float(np.linalg.norm(D - pos[i, j], axis=1).min())
    # passes
    last = None
    for i in range(T):
        if hs[i] < 0:
            continue
        if last is not None and hs[i] != hs[last] and k[i] == k[last] and t[i] - t[last] <= 2000 and (off[i] == off[last]).all():
            A, B = hs[last], hs[i]; D = pos[last, 5:]
            row = dict(gid=gid, passer=int(off[last, A]), receiver=int(off[last, B]))
            ops = []
            for j in range(5):
                if j == A:
                    continue
                dist, th, d1 = opt(last, j); lane = seg_min(D, pos[last, A], pos[last, j])
                ops.append((j, dist, th, d1, lane))
            row['ops'] = ops; row['B'] = int(B); P.append(row)
        last = i
    # cuts
    for i in range(0, T, 5):
        h = hs[i]
        if h < 0 or rim[i, h] < 17:
            continue
        fut = [q for q in range(i + 1, min(i + 7, T)) if run[q] == run[i]]
        for j in range(5):
            if j == h or rim[i, j] < 15 or (pos[i, j, 0] >= HOOP[0] - 19 and abs(pos[i, j, 1]) < 8):
                continue
            cut = False
            if len(fut) >= 4:
                e = fut[-1]; path = np.linalg.norm(np.diff(pos[[i] + fut, j], axis=0), axis=1).sum()
                cut = rim[e, j] <= rim[i, j] - 8 and path / ((t[e] - t[i]) / 1000) >= 10
            dist, th, d1 = opt(i, j)
            hdef = np.flatnonzero(asg[i] == h); keep = [q for q in range(5) if q not in hdef]
            dhelp = float(np.linalg.norm(pos[i, 5 + np.array(keep)] - RIMPT, axis=1).min()) if keep else np.nan
            C.append(dict(gid=gid, player=int(off[i, j]), cut=bool(cut), dist=dist, three=th, d1=d1, dhelp=dhelp))
    # screens
    idx = {(int(a_), int(b_)): q for q, (a_, b_) in enumerate(meta[:, :2])}
    for e in scr:
        i0 = idx.get((e['k'], e['t']))
        if i0 is None:
            continue
        ids = list(off[i0]); dids = list(meta[i0, 10:15])
        if e['screener'] not in ids or e['dh'] not in dids:
            continue
        s, dh = ids.index(e['screener']), dids.index(e['dh'])
        i1 = i0 + 2
        if i1 >= T or run[i1] != run[i0]:
            continue
        fut = [q for q in range(i0, min(i0 + 9, T)) if run[q] == run[i0]]
        dr = rim[fut[-1], s] - rim[i0, s]
        act = 'roll' if dr <= -8 and rim[fut[-1], s] < 15 else 'pop' if rim[fut[-1], s] >= 20 else 'stay'
        D = pos[i1, 5:]; Sx = pos[i1, s]
        u = (Sx - HOOP) / (np.linalg.norm(Sx - HOOP) + 1e-9); pop = HOOP + 24 * u
        keep = [q for q in range(5) if q != dh]
        S.append(dict(gid=gid, screener=int(e['screener']), act=act,
                      roll_d1=float(np.linalg.norm(D[keep] - RIMPT, axis=1).min()), pop_d1=float(np.linalg.norm(D - pop, axis=1).min()),
                      stay_dist=float(rim[i1, s]), stay_three=bool(is3(Sx)), stay_d1=float(np.linalg.norm(D - Sx, axis=1).min())))
    return P, C, S


def build():
    scr = pd.read_parquet(ROOT / 'results/pnr_cov/v3_screens.parquet')[['gid', 'k', 't', 'screener', 'dh']]
    by = defaultdict(list)
    for r in scr.to_dict('records'):
        by[r['gid']].append(r)
    gids = sorted(f.stem for f in H.glob('00*.npz'))
    P, C, S = [], [], []
    with ProcessPoolExecutor(8) as ex:
        for n, (p, c, s) in enumerate(ex.map(game, [(g, by.get(g, [])) for g in gids], chunksize=4)):
            P += p; C += c; S += s
            if n % 100 == 0:
                print(n, len(gids), len(P), len(C), len(S), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    g = fit_g()
    V = lambda dist, th, d1: np.where(th, 3, 2) * g.predict_proba(np.column_stack([dist, np.asarray(th, float), d1]))[:, 1]
    # passes: flatten options
    flat = [(n_, j, dist, th, d1, lane) for n_, r in enumerate(P) for (j, dist, th, d1, lane) in r['ops']]
    F = pd.DataFrame(flat, columns=['n', 'j', 'dist', 'three', 'd1', 'lane']); F['v'] = V(F.dist, F.three, F.d1)
    pp = pd.DataFrame([{k_: r[k_] for k_ in ('gid', 'passer', 'receiver', 'B')} for r in P])
    chosen = F.merge(pp[['B']].reset_index().rename(columns={'index': 'n'}), on='n'); chosen = chosen[chosen.j == chosen.B].set_index('n').v
    best = F[F.lane > 3].groupby('n').v.max()
    pp['v_chosen'] = chosen.reindex(pp.index).values; pp['v_best'] = best.reindex(pp.index).fillna(0).values
    pp['dq'] = pp.v_chosen - np.maximum(pp.v_chosen, pp.v_best); pp.to_parquet(OUT / 'passes.parquet')
    c = pd.DataFrame(C); c['v_stay'] = V(c.dist, c.three, c.d1); c['v_cut'] = V(np.full(len(c), 4.0), np.zeros(len(c), bool), c.dhelp.fillna(c.dhelp.median()))
    c['dq'] = np.where(c.cut, c.v_cut, c.v_stay) - np.maximum(c.v_cut, c.v_stay); c.to_parquet(OUT / 'cuts.parquet')
    s = pd.DataFrame(S); n_ = len(s)
    s['v_roll'] = V(np.full(n_, 4.0), np.zeros(n_, bool), s.roll_d1); s['v_pop'] = V(np.full(n_, 24.0), np.ones(n_, bool), s.pop_d1)
    s['v_stay'] = V(s.stay_dist, s.stay_three, s.stay_d1)
    s['dq'] = np.choose(s.act.map({'roll': 0, 'pop': 1, 'stay': 2}).values, [s.v_roll, s.v_pop, s.v_stay]) - s[['v_roll', 'v_pop', 'v_stay']].max(1)
    s.to_parquet(OUT / 'screens.parquet')
    print('passes', len(pp), 'cuts points', len(c), 'cut rate', round(float(c.cut.mean()), 4), 'screens', len(s), s.act.value_counts().to_dict())


def gates(df, who, name):
    df = df.copy(); df['half'] = df.gid.str[-5:].astype(int) % 2
    n = df.groupby(who).size(); P = n[n >= 100].index
    h = df[df[who].isin(P)].groupby([who, 'half']).dq.mean().unstack().dropna()
    rel = float(h[0].corr(h[1]))
    lg = df.dq.mean(); g = df.groupby(who).dq; sh = (g.sum() + 50 * lg) / (g.size() + 50)
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet')
    gl = gl[(gl.game_date >= '2025-10-01') & (gl.game_date < '2026-04-19') & (gl.playoff == 0)]
    bx = gl.groupby('player_id')[['min', 'fga', 'fgm', 'fg3m', 'ast', 'tov']].sum(); bx = bx[bx['min'] >= 500]
    Rt = np.load(ROOT / 'results/next/duncan2_ratings/2026-04-19.npz'); nn = len(Rt['pids']); offr = dict(zip(Rt['pids'].astype(int), Rt['th'][:nn]))
    D = pd.DataFrame({'dq': sh}).loc[[p for p in P if p in bx.index and int(p) in offr]]
    b = bx.loc[D.index]; m = b['min']
    D['fga36'] = 36 * b.fga / m; D['ast36'] = 36 * b.ast / m; D['tov36'] = 36 * b.tov / m; D['efg'] = (b.fgm + 0.5 * b.fg3m) / b.fga
    D['off'] = [offr[int(p)] for p in D.index]
    Cm = lambda d: np.column_stack([np.ones(len(d)), d[['fga36', 'ast36', 'tov36', 'efg']].values])
    res_ = lambda d, c: d[c].values - Cm(d) @ np.linalg.lstsq(Cm(d), d[c].values, rcond=None)[0]
    pc = lambda d: np.corrcoef(res_(d, 'dq'), res_(d, 'off'))[0, 1]
    rng = np.random.default_rng(0); bs = [pc(D.iloc[rng.integers(0, len(D), len(D))]) for _ in range(2000)]
    D['role_rel'] = res_(D, 'dq')
    names = {}
    for v in pickle.load(open(ROOT / 'results/embed/player_games.pkl', 'rb')).values():
        names.update(v['players'])
    D['name'] = [names.get(int(p), str(p)) for p in D.index]; D['n'] = n.reindex(D.index).values
    T_ = D.sort_values('role_rel')
    return dict(decisions=int(len(df)), mean_dq=round(float(df.dq.mean()), 4), share_suboptimal=round(float((df.dq < 0).mean()), 4),
                players=int(len(h)), G2_reliability=round(rel, 3), G2_pass=rel >= 0.5,
                G3_players=int(len(D)), G3_partial_r=round(float(pc(D)), 3), G3_ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(),
                G3_pass=bool(np.percentile(bs, 2.5) > 0), raw_r_off=round(float(D.dq.corr(D.off)), 3),
                role_links={c: round(float(D.dq.corr(D[c])), 3) for c in ('fga36', 'ast36', 'tov36', 'efg')},
                best_role_relative=T_.tail(8)[['name', 'n', 'role_rel']].round(4).iloc[::-1].to_dict('records'),
                worst_role_relative=T_.head(8)[['name', 'n', 'role_rel']].round(4).to_dict('records'))


def evaluate():
    res = {}
    for name, f, who in (('passes', 'passes.parquet', 'passer'), ('cuts', 'cuts.parquet', 'player'), ('screens', 'screens.parquet', 'screener')):
        df = pd.read_parquet(OUT / f); df = df[df.dq.notna()]
        res[name] = gates(df, who, name)
        print(name, {k: v for k, v in res[name].items() if 'role_relative' not in k})
    sd = pd.read_parquet(OUT / 'screens.parquet'); res['screens']['act_share'] = sd.act.value_counts(normalize=True).round(3).to_dict()
    res['screens']['best_option_share'] = sd[['v_roll', 'v_pop', 'v_stay']].idxmax(1).value_counts(normalize=True).round(3).to_dict()
    res['cuts']['cut_rate'] = round(float(pd.read_parquet(OUT / 'cuts.parquet').cut.mean()), 4)
    json.dump(res, open(OUT / 'moves_summary.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    {'build': build, 'eval': evaluate}[sys.argv[1]]()
