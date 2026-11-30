"""Post-hoc diagnostic (NOT pre-specified): is Z's gain the L1 loss? P2 refit with absolute-error loss; per-season split."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, r'C:\Users\LukeB\dev\court-model')
import iggy_v1 as v
from sklearn.ensemble import HistGradientBoostingRegressor
D = pd.read_parquet(v.OUT / 'rows.parquet').reset_index(drop=True)
for c in v.FEATS['P2']: D[c] = D[c].astype(float)
Pp = pd.read_parquet(v.OUT / 'preds.parquet').reset_index(drop=True)
assert (Pp.pid.values == D.pid.values).all() and (Pp.gid.values == D.gid.values).all()
tr = (D.season <= 2024) & ~D.absent
m = HistGradientBoostingRegressor(loss='absolute_error', **v.HGB).fit(D.loc[tr, v.FEATS['P2']].values, D.loc[tr, 'y'].values)
Pp['pred_P2L1'] = v.project_all(D, m.predict(D[v.FEATS['P2']].values))
te = (Pp.season >= 2026) & ~Pp.absent
tg = Pp.groupby(['gid', 'team']); has_new = tg.kind.transform(lambda k: (k != 'cand').any()) | tg.fresh.transform('any')
S = {'a_one': te & (Pp['mode'] == 'regular') & (Pp.n_abs == 1), 'b_multi': te & (Pp['mode'] == 'regular') & (Pp.n_abs >= 2),
     'c_arr_games': te & (Pp['mode'] == 'regular') & has_new, 'd_arr_rows': te & (Pp['mode'] == 'regular') & ((Pp.kind != 'cand') | Pp.fresh),
     'e_opener': te & (Pp['mode'] == 'opener')}
rng = np.random.default_rng(0); out = {}
for s, mk in S.items():
    r = {}
    for se in (2026, 2027, 'all'):
        mm = mk & ((Pp.season == se) if se != 'all' else True)
        r[str(se)] = {a: round(float((Pp.loc[mm, f'pred_{a}'] - Pp.loc[mm, 'y']).abs().mean()), 3) for a in ('V0', 'P2', 'P2L1', 'Z')}
    key = (Pp.loc[mk, 'gid'] + '_' + Pp.loc[mk, 'team'].astype(str)).values; ug, gi = np.unique(key, return_inverse=True)
    da = np.bincount(gi, (Pp.loc[mk, 'pred_Z'] - Pp.loc[mk, 'y']).abs() - (Pp.loc[mk, 'pred_P2L1'] - Pp.loc[mk, 'y']).abs(), len(ug)); cn = np.bincount(gi, minlength=len(ug))
    bs = [da[i].sum() / cn[i].sum() for i in (rng.integers(0, len(ug), len(ug)) for _ in range(2000))]
    r['Z_minus_P2L1'] = dict(mean=round(float(da.sum() / cn.sum()), 4), ci=np.percentile(bs, [2.5, 97.5]).round(4).tolist())
    # zero-minute rows share and error on them
    z = mk & (Pp.y == 0)
    r['zero_rows_share'] = round(float(z.sum() / mk.sum()), 3)
    r['mae_on_zero_rows'] = {a: round(float(Pp.loc[z, f'pred_{a}'].abs().mean()), 2) for a in ('P2', 'P2L1', 'Z')}
    r['mae_on_played_rows'] = {a: round(float((Pp.loc[mk & (Pp.y > 0), f'pred_{a}'] - Pp.loc[mk & (Pp.y > 0), 'y']).abs().mean()), 2) for a in ('P2', 'P2L1', 'Z')}
    out[s] = r
json.dump(out, open(v.OUT / 'diag_posthoc.json', 'w'), indent=1); print(json.dumps(out, indent=1))
