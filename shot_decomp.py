"""SHOT_DECOMP.md: split shot_model.py's tracking gain into shooter-level and shot-level information.
  python shot_decomp.py   -> results/shots/shot_decomp.json
"""
import json
from collections import defaultdict
import numpy as np
import shot_model as sm
from shot_align import OUT

K = 30


def main():
    allrows = [json.loads(l) for l in open(OUT / 'alignment.jsonl')]
    pri = sm.shooter_priors(allrows)
    rows = [r for r in (json.loads(l) for l in open(OUT / 'features.jsonl')) if r['trk_ok']]
    tr = np.array([r['date'] < sm.SPLIT for r in rows]); y = np.array([r['made'] for r in rows], float)
    games = np.array([r['game_id'] for r in rows]); shooter = np.array([r['shooter'] for r in rows])
    XA = np.array([sm.base_x(r, pri) for r in rows], float)
    cols = sum(sm.TRK.values(), [])
    XT = np.array([[r.get(c, np.nan) for c in cols] for r in rows], float)
    # shooter averages from training shots (nan-aware), leave-own-game-out for training rows, shrunk to league mean
    Xf = np.where(np.isnan(XT), 0.0, XT); has = (~np.isnan(XT)).astype(float)
    lg = np.nansum(XT[tr], 0) / has[tr].sum(0)
    S, N = defaultdict(lambda: np.zeros(len(cols))), defaultdict(lambda: np.zeros(len(cols)))
    SG, NG = defaultdict(lambda: np.zeros(len(cols))), defaultdict(lambda: np.zeros(len(cols)))
    for i in np.flatnonzero(tr):
        S[shooter[i]] += Xf[i]; N[shooter[i]] += has[i]; SG[(shooter[i], games[i])] += Xf[i]; NG[(shooter[i], games[i])] += has[i]
    XP = np.zeros_like(XT)
    for i in range(len(rows)):
        s, n = S[shooter[i]].copy(), N[shooter[i]].copy()
        if tr[i]:
            s -= SG[(shooter[i], games[i])]; n -= NG[(shooter[i], games[i])]
        XP[i] = (s + K * lg) / (n + K)
    run = lambda X: np.mean([sm.fit_eval(X[tr], y[tr], X[~tr], s) for s in range(3)], axis=0)
    yt, gt = y[~tr], games[~tr]
    P = {'A': run(XA), 'A+P': run(np.hstack([XA, XP])), 'A+P+M': run(np.hstack([XA, XP, XT])), 'B': run(np.hstack([XA, XT]))}
    res = {'n_test': int((~tr).sum()), 'log_loss': {k: sm.metrics(yt, p)['log_loss'] for k, p in P.items()}}
    for a, b in (('A', 'B'), ('A', 'A+P'), ('A+P', 'A+P+M'), ('B', 'A+P+M')):
        d, ci = sm.boot_diff(yt, P[a], P[b], gt); res[f'{b} - {a}'] = dict(diff=d, ci=ci)
    full = res['B - A']['diff']
    res['player_share'] = res['A+P - A']['diff'] / full
    res['moment_retained'] = res['A+P+M - A+P']['diff'] / full
    json.dump(res, open(OUT / 'shot_decomp.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
