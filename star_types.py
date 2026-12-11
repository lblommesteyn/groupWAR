"""STAR_ABSENCE.md Part 2: who steps up when the star sits (types, within-type persistence, similarity to the star).
  python star_types.py   -> results/star_absence/types.json, figs/star_types.png
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from masked_paths import ROOT

R = ROOT / 'results/star_absence'
TAG = os.environ.get('TAG', '')   # Part 3 variants: _notank, _opp, _notank_opp
SK = ['usage', 'ast', 'tov', 'fg3a', 'fg3p', 'fta', 'oreb', 'dreb', 'blk', 'stl']


def name_cluster(c):
    """Name from the two largest positive centroid features (done after fitting, before looking at delta)."""
    lab = {'usage': 'usage', 'ast': 'playmaking', 'tov': 'turnovers', 'fg3a': '3PA volume', 'fg3p': '3P%', 'fta': 'FT trips',
           'oreb': 'off. boards', 'dreb': 'def. boards', 'blk': 'rim protection', 'stl': 'steals'}
    top = c.sort_values(ascending=False).index[:2]
    return ' + '.join(lab[t] for t in top) if c.max() > 0.25 else 'low-usage role'


def wmean(d, col='d'):
    return float(np.average(d[col], weights=d.w))


def main():
    D = pd.read_parquet(R / f'deltas{TAG}.parquet').dropna(subset=['team']); S = pd.read_parquet(R / 'stars.parquet')
    km = KMeans(6, n_init=20, random_state=0).fit(D[SK].values); D['type'] = km.labels_
    cent = pd.DataFrame(km.cluster_centers_, columns=SK); names = {}
    for i in range(6):
        nm = name_cluster(cent.loc[i])
        if nm in names.values():   # duplicate name: describe by the least-negative two features instead
            nm = 'low usage: ' + ' + '.join(cent.loc[i].sort_values(ascending=False).index[:2])
        names[i] = nm
    E = D[D.w_out >= 200].copy(); E['w'] = 2 / (1 / E.w_out + 1 / E.w_in)
    sv = S.set_index(['season', 'team'])[SK]
    sim = []
    for s_, t, *x in E[['season', 'team'] + SK].itertuples(index=False):
        v = np.array(x); st = sv.loc[(s_, t)].values if (s_, t) in sv.index else None
        sim.append(np.nan if st is None or np.linalg.norm(v) < 1e-9 else float(v @ st / (np.linalg.norm(v) * np.linalg.norm(st))))  # zero vector: undefined
    E['sim'] = sim; rng = np.random.default_rng(0); res = {'types': {}, 'names': names, 'centroids': cent.round(2).to_dict('index')}
    cl = E.groupby(['season', 'team']).indices; keys = list(cl)
    boot = [E.iloc[np.concatenate([cl[keys[i]] for i in rng.integers(0, len(keys), len(keys))])] for _ in range(1000)]
    for k in range(6):
        g = E[E.type == k]; bs = [wmean(b[b.type == k]) for b in boot if (b.type == k).any()]
        res['types'][names[k]] = dict(n=int(len(g)), mean_delta=wmean(g), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist())
    # joint test: weighted variance of type means vs permutation within team-season
    def between(df):
        m = df.groupby('type').apply(lambda g: np.average(g.d, weights=g.w), include_groups=False); n = df.groupby('type').w.sum()
        return float(np.average((m - np.average(df.d, weights=df.w)) ** 2, weights=n))
    obs = between(E); perm = []
    for _ in range(2000):
        P = E.copy(); P['type'] = E.groupby(['season', 'team']).type.transform(lambda x: rng.permutation(x.values)); perm.append(between(P))
    res['joint'] = dict(between_var=obs, p_perm=float((np.array(perm) >= obs).mean()))
    # P2b within-type persistence
    Pv = E.pivot_table(index='pid', columns='season', values='d'); Ty = E.set_index(['pid', 'season']).type
    res['persistence'] = {}
    for k in range(6):
        pr = []
        for s_ in sorted(Pv.columns)[:-1]:
            if s_ + 1 in Pv.columns:
                j = Pv[[s_, s_ + 1]].dropna()
                j = j[[Ty.get((p, s_)) == k for p in j.index]]; pr += list(zip(j[s_], j[s_ + 1]))
        if len(pr) >= 15:
            a = np.array(pr); bs = [np.corrcoef(a[i].T)[0, 1] for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))]
            res['persistence'][names[k]] = dict(pairs=len(a), r=float(np.corrcoef(a.T)[0, 1]), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist())
    # P2c similarity to the star
    F = E.dropna(subset=['sim'])
    def coef(df):
        X = np.column_stack([np.ones(len(df)), df.sim]); W = np.sqrt(df.w.values)
        return np.linalg.lstsq(X * W[:, None], df.d.values * W, rcond=None)[0][1]
    clF = F.groupby(['season', 'team']).indices; kF = list(clF)
    bs = [coef(F.iloc[np.concatenate([clF[kF[i]] for i in rng.integers(0, len(kF), len(kF))])]) for _ in range(2000)]
    res['similarity'] = dict(coef=float(coef(F)), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(), n=int(len(F)),
                             note='coef = change in delta (pts/100) per unit cosine similarity (range -1..1)')
    json.dump(res, open(R / f'types{TAG}.json', 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
