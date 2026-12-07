"""Sanity checks on a stint file (DUNCAN_NEXT5.md, data checks). Run after every stint build; exits non-zero on failure.

Checks (each would have caught the 2013-16 "0 - 0" score bug, FRESH1516.md Amendment 1):
  points per 100 possessions (pooled)      between 95 and 125
  stints with negative points              under 0.5% of stints
  stint minutes vs box-score minutes       correlation >= 0.99 (when a game-log file is given)
  games that failed reconstruction         under 10% of the play-by-play games (when the count is given)
  python stint_checks.py STINTS.pkl [GAMELOGS.parquet]
"""
import pickle, sys
from collections import defaultdict
import numpy as np
import pandas as pd

from masked_paths import ROOT

LAT = ROOT / 'results/latent'


def check(stints_file, gamelogs=None, n_pbp_games=None):
    d = pickle.load(open(LAT / stints_file, 'rb')); S, G = d['stints'], d['games']
    W = np.array([x for s in S for x in s['poss_team']]); P = np.array([x for s in S for x in s['pts']])
    res = {'ppp': 100 * P.sum() / W.sum(), 'neg_share': float(np.mean([min(s['pts']) < 0 for s in S]))}
    ok = {'ppp': 95 <= res['ppp'] <= 125, 'neg_share': res['neg_share'] < 0.005}
    if gamelogs:
        g = pd.read_parquet(LAT / gamelogs); g = g[g.game_id.isin(set(G))]
        sec = defaultdict(float)
        for s in S:
            for side in s['lineup']:
                for p in side:
                    sec[(s['game_id'], p)] += s['t1'] - s['t0']
        m = g.set_index(['game_id', 'player_id'])['min'].astype(float) * 60
        keys = list(set(sec) | set(m.index))
        res['minutes_corr'] = float(np.corrcoef([sec.get(k, 0) for k in keys], [m.get(k, 0) for k in keys])[0, 1])
        ok['minutes_corr'] = res['minutes_corr'] >= 0.99
    if n_pbp_games:
        res['failed_share'] = 1 - len(G) / n_pbp_games; ok['failed_share'] = res['failed_share'] < 0.10
    return res, ok


if __name__ == '__main__':
    res, ok = check(*sys.argv[1:3])
    for k, v in res.items():
        print(f'{k:14s} {v:.4f}  {"ok" if ok[k] else "FAIL"}')
    sys.exit(0 if all(ok.values()) else 1)
