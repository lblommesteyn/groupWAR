"""DECISIONS.md Part 1: shot selection. At each tracked shot's release, value shooting against passing to each open
teammate; decision quality = chosen - best. Gates G1-G3.
  python decisions_shot.py options   (Mac, raw archive) -> results/decisions/shot_options.parquet
  python decisions_shot.py eval      -> results/decisions/shot_summary.json
"""
import json, sys, zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from masked_paths import ROOT, ARCHIVE
from shot_align import OUT as SHOTS, HOOP_X, load_frames, track

OUT = ROOT / 'results/decisions'
PASS_K = 0.93
LANE = 3.0


def seg_dist(D, a, b):
    """Distance from defenders to the interior of the lane a -> b (excluding 4 ft at the passer, 3 ft at the receiver)."""
    L = float(np.linalg.norm(b - a))
    if L <= 7.5:
        return np.full(len(D), np.inf)
    u = (b - a) / L; a2, b2 = a + 4 * u, b - 3 * u; ab = b2 - a2
    t = np.clip(((D - a2) @ ab) / (ab @ ab), 0, 1)
    d = np.linalg.norm(D - (a2 + t[:, None] * ab), axis=1)
    return d


def game(task):
    name, shots = task
    with zipfile.ZipFile(ARCHIVE) as z:
        T, P, B, players, on = load_frames(z, name.rsplit('tracking.jsonl.gz', 1)[0])
    out = []
    for s in shots:
        r, pid = s['release_idx'], s['shooter']
        home, away = on[r]
        mates, defs = ([p for p in home if p != pid], list(away)) if pid in home else ([p for p in away if p != pid], list(home))
        hoop = np.array([s['hoop_sign'] * HOOP_X, 0.0]); sxy = np.array(players[r][pid])
        D = [track(players, T, d, r)[0] for d in defs]; M = [track(players, T, m, r)[0] for m in mates]
        if any(d is None for d in D) or len(D) != 5:
            continue
        D = np.array(D)
        for m, mxy in zip(mates, M):
            if mxy is None:
                continue
            mxy = np.array(mxy); dist = float(np.linalg.norm(mxy - hoop))
            dd = np.sort(np.linalg.norm(D - mxy, axis=1))
            three = dist >= 23.75 or (abs(mxy[1]) >= 22 and abs(mxy[0] - hoop[0]) <= 14)
            out.append(dict(game_id=s['game_id'], event_id=s['event_id'], mate=int(m), dist=dist, three=bool(three),
                            d1=float(dd[0]), d2=float(dd[1]), lane=float(seg_dist(D, sxy, mxy).min()),
                            front=bool(np.sign(mxy[0]) == np.sign(hoop[0]))))
    return out


def options():
    feats = [json.loads(l) for l in open(SHOTS / 'features.jsonl')]
    feats = [r for r in feats if r.get('trk_ok')]
    with zipfile.ZipFile(ARCHIVE) as z:
        names = {n.split('/')[-2]: n for n in z.namelist() if n.endswith('tracking.jsonl.gz')}
    by = defaultdict(list)
    for r in feats:
        by[r['game_id']].append(r)
    rows = []
    with ProcessPoolExecutor(8) as ex:
        for k, o in enumerate(ex.map(game, [(names[g], v) for g, v in by.items()], chunksize=2)):
            rows += o
            if k % 100 == 0:
                print(k, len(by), len(rows), flush=True)
    OUT.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_parquet(OUT / 'shot_options.parquet'); print('options', len(rows))


def hgb(seed=0):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=100,
                                          early_stopping=True, validation_fraction=0.15, n_iter_no_change=40, random_state=seed)


def evaluate():
    feats = pd.DataFrame([json.loads(l) for l in open(SHOTS / 'features.jsonl')])
    feats = feats[feats.trk_ok == True].copy()
    allr = [json.loads(l) for l in open(SHOTS / 'alignment.jsonl')]; xfg = [json.loads(l) for l in open(ROOT / 'results/embed/shots_xfg.jsonl')]
    xb = {(r['game_id'], r['event_id']): x['xb'] for r, x in zip(allr, xfg) if x.get('xb') is not None}
    feats['xb'] = [xb.get((g, e)) for g, e in zip(feats.game_id, feats.event_id)]
    feats = feats[feats.xb.notna()].copy()
    feats['dist'] = np.hypot(feats.pbp_x, feats.pbp_y)
    feats['v'] = np.where(feats.three, 3, 2); feats['shoot'] = feats.xb * feats.v
    # g: catch-and-shoot model, features at ~0.4 s before release (d1_prev; d2 before release is not stored)
    cs = feats[(feats.touch_s <= 1.2) & feats.d1_prev.notna()].reset_index(drop=True)
    X = np.column_stack([cs.dist, cs.three.astype(float), cs.d1_prev]); y = cs.made.astype(float).values
    ug = cs.game_id.unique(); fo = dict(zip(ug, np.random.default_rng(0).integers(0, 5, len(ug)))); f = cs.game_id.map(fo).values
    p = np.zeros(len(cs))
    for q in range(5):
        p[f == q] = hgb().fit(X[f != q], y[f != q]).predict_proba(X[f == q])[:, 1]
    dec = pd.qcut(p, 10, labels=False, duplicates='drop')
    cal = pd.DataFrame({'p': p, 'y': y, 'd': dec}).groupby('d').mean()
    slope = float(np.polyfit(cal.p, cal.y, 1)[0])
    g = hgb().fit(X, y)
    O = pd.read_parquet(OUT / 'shot_options.parquet')
    O = O[O.front & (O.lane > LANE)].copy()
    O['val'] = PASS_K * np.where(O.three, 3, 2) * g.predict_proba(np.column_stack([O.dist, O.three.astype(float), O.d1]))[:, 1]
    best = O.groupby(['game_id', 'event_id']).val.max()
    feats['best_pass'] = [best.get((a, b), 0.0) for a, b in zip(feats.game_id, feats.event_id)]
    feats['dq'] = feats.shoot - np.maximum(feats.shoot, feats.best_pass)
    feats['passed_up'] = (feats.best_pass - feats.shoot) >= 0.2
    feats['making'] = feats.made.astype(float) * feats.v - feats.shoot
    feats['half'] = feats.game_id.str[-5:].astype(int) % 2
    # G2 reliability
    n = feats.groupby('shooter').size(); P = n[n >= 100].index
    def split(col):
        h = feats[feats.shooter.isin(P)].groupby(['shooter', 'half'])[col].mean().unstack().dropna()
        return round(float(h[0].corr(h[1])), 3), int(len(h))
    rel = {c: split(c) for c in ('dq', 'passed_up', 'making', 'shoot')}
    # G3: partial correlation with DUNCAN-2 offense, controlling box role
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet')
    gl = gl[(gl.game_date >= '2025-10-01') & (gl.game_date < '2026-04-19') & (gl.playoff == 0)]
    bx = gl.groupby('player_id')[['min', 'fga', 'fgm', 'fg3m', 'ast', 'tov']].sum()
    bx = bx[bx['min'] >= 500]
    Rt = np.load(ROOT / 'results/next/duncan2_ratings/2026-04-19.npz'); nn = len(Rt['pids'])
    off = dict(zip(Rt['pids'].astype(int), Rt['th'][:nn]))
    sh = feats.groupby('shooter').agg(dq=('dq', 'sum'), n=('dq', 'size'))
    lg = feats.dq.mean(); sh['dq_s'] = (sh.dq + 50 * lg) / (sh.n + 50)
    D_ = pd.DataFrame({'dq': sh.dq_s}).loc[[p for p in P if p in bx.index and int(p) in off]]
    b = bx.loc[D_.index]; m = b['min']
    D_['fga36'] = 36 * b.fga / m; D_['ast36'] = 36 * b.ast / m; D_['tov36'] = 36 * b.tov / m
    D_['efg'] = (b.fgm + 0.5 * b.fg3m) / b.fga; D_['off'] = [off[int(p)] for p in D_.index]

    def pcorr(d):
        C = np.column_stack([np.ones(len(d)), d[['fga36', 'ast36', 'tov36', 'efg']].values])
        ra = d.dq.values - C @ np.linalg.lstsq(C, d.dq.values, rcond=None)[0]
        rb = d.off.values - C @ np.linalg.lstsq(C, d.off.values, rcond=None)[0]
        return np.corrcoef(ra, rb)[0, 1]
    rng = np.random.default_rng(0)
    bs = [pcorr(D_.iloc[rng.integers(0, len(D_), len(D_))]) for _ in range(2000)]
    res = dict(shots=int(len(feats)), cs_shots=int(len(cs)),
               G1=dict(slope=round(slope, 3), pass_=0.8 <= slope <= 1.2, deciles=cal.round(3).to_dict('list')),
               options_with_open_lane=int(len(O)), share_with_better_pass_0_2=round(float(feats.passed_up.mean()), 4),
               mean_dq=round(float(feats.dq.mean()), 4), G2=dict(reliability=rel, pass_=rel['dq'][0] >= 0.5),
               G3=dict(players=int(len(D_)), partial_r=round(float(pcorr(D_)), 3), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(),
                       raw_r=round(float(D_.dq.corr(D_.off)), 3)))
    # role link and the extremes (descriptive)
    names = {}
    import pickle
    for v in pickle.load(open(ROOT / 'results/embed/player_games.pkl', 'rb')).values():
        names.update(v['players'])
    tab = sh.loc[P].assign(name=lambda d: [names.get(int(p), str(p)) for p in d.index]).sort_values('dq_s')
    res['worst_selection'] = tab.head(10)[['name', 'n', 'dq_s']].round(3).to_dict('records')
    res['best_selection'] = tab.tail(10)[['name', 'n', 'dq_s']].round(3).iloc[::-1].to_dict('records')
    res['dq_vs_fga36_r'] = round(float(D_.dq.corr(D_.fga36)), 3); res['dq_vs_ast36_r'] = round(float(D_.dq.corr(D_.ast36)), 3)
    json.dump(res, open(OUT / 'shot_summary.json', 'w'), indent=1, default=str); print(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    {'options': options, 'eval': evaluate}[sys.argv[1]]()
