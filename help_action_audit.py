"""What the original HELP action measured (HELP2.md "Action definition audit"). 2025-26 development rows only
(results/help2/rows_pos_2025_26.pkl, same rows and eligibility as help2_eval). No 2026-27 data, no outcomes, no new
model selection. Descriptive.
  python help_action_audit.py -> results/help2/action_audit.json
"""
import json, pickle
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from masked_paths import ROOT
from help_action import decompose
from help2_eval import ok_h, window, folds, OPP, GEO, em
from screen_nav_eval import boot_r

OUT = ROOT / 'results/help2'


def main():
    R = pickle.load(open(OUT / 'rows_pos_2025_26.pkl', 'rb')); rows = []
    for r in R:
        r['win'] = window(r)
        if r['win'] is None or not r['team_ok'] or r['drv_vmax'] > 35 or not r['d0_observed']:
            continue
        r['H'] = [h for h in r['helpers'] if ok_h(h)]
        if len(r['H']) >= 3:
            rows.append(r)
    H = []
    for r in rows:
        for h in r['H']:
            P0, D0, M0, P1, D1, M1 = h['pos']
            h.update({'_' + k: v for k, v in decompose(P0, P1, D0, D1, M0, M1).items()})
            H.append((r, h))
    A = lambda k: np.array([h[k] for _, h in H])
    out = dict(rows=len(H), opportunities=len(rows))
    out['reproduces_stored_help_max_abs_err_ft'] = float(np.max(np.abs(A('_help') - A('help'))))
    out['reproduces_stored_left_max_abs_err_ft'] = float(np.max(np.abs(A('_left') - A('left'))))
    hp, own, drv = A('help'), A('_own'), A('_drv')
    out['row_level'] = dict(
        help_mean=float(hp.mean()), own_mean=float(own.mean()), drv_mean=float(drv.mean()),
        var_help=float(hp.var()), var_own=float(own.var()), var_drv=float(drv.var()), cov_own_drv=float(np.cov(own, drv)[0, 1]),
        r_help_own=float(np.corrcoef(hp, own)[0, 1]), r_help_drv=float(np.corrcoef(hp, drv)[0, 1]),
        share_help_ge3_with_disp_lt1_5=float(np.mean((hp >= 3) & (A('_disp') < 1.5))),
        share_of_help_ge3_rows_where_defender_barely_moved=float(np.mean(A('_disp')[hp >= 3] < 1.5)),
        share_help_pos_own_le0=float(np.mean((hp > 0) & (own <= 0))),
        left_mean=float(A('left').mean()), leave_own_mean=float(A('_leave_own').mean()), leave_man_mean=float(A('_leave_man').mean()),
        r_left_leave_own=float(np.corrcoef(A('left'), A('_leave_own'))[0, 1]),
        share_disp_following_man=float(np.mean(np.clip(A('_follow_man'), 0, None) / np.maximum(A('_disp'), 1e-6) > 0.7)),
        r_drv_with_start_dist_to_driver=float(np.corrcoef(drv, A('j_drv'))[0, 1]),
        r_drv_with_start_dist_to_path=float(np.corrcoef(drv, A('j_path'))[0, 1]))
    # context-residualized components (same pre-decision features for each; cross-fit by game), player means
    X = np.array([[h[k] for k in GEO] + [r[k] for k in OPP] for r, h in H], float)
    f = folds([r for r, _ in H])
    res = {}
    for k in ('help', '_own', '_drv', '_leave_own', '_follow_man'):
        y = A(k); e = np.empty(len(y))
        for j in range(5):
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=0)
            e[f == j] = y[f == j] - m.fit(X[f != j], y[f != j]).predict(X[f == j])
        res[k] = e
    out['context_r2'] = {k: float(1 - res[k].var() / A(k).var()) for k in res}
    order = defaultdict(list)
    for r, h in sorted(H, key=lambda z: (z[0]['date'], z[0]['gid'])):
        if r['gid'] not in order[h['helper']]:
            order[h['helper']].append(r['gid'])
    half = np.array([order[h['helper']].index(r['gid']) % 2 for r, h in H]); pid = np.array([h['helper'] for _, h in H])
    cnt = Counter(pid)
    def pmean(e, mask):
        s = defaultdict(list)
        for p, v in zip(pid[mask], e[mask]):
            s[p].append(v)
        return {p: np.mean(v) for p, v in s.items()}
    tau = {p: v[0] for p, v in pickle.load(open(OUT / 'params_2025_26.pkl', 'rb')).items()}
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl = gl[(gl.season == 2026) & (~gl.playoff)]
    s_ = gl.groupby('player_id')[['min', 'dreb']].sum(); dreb = (36 * s_.dreb / s_['min'].clip(lower=1)).to_dict()
    big = [p for p in cnt if cnt[p] >= 200]
    out['player_level'] = {}
    for k, e in res.items():
        allm = pmean(e, np.ones(len(e), bool)); h0, h1 = pmean(e, half == 0), pmean(e, half == 1)
        c0 = Counter(pid[half == 0]); c1 = Counter(pid[half == 1])
        ps = [p for p in h0 if p in h1 and c0[p] >= 100 and c1[p] >= 100]
        sh = boot_r([h0[p] for p in ps], [h1[p] for p in ps])
        out['player_level'][k.strip('_')] = dict(
            split_half_r=sh['r'], split_half_ci=sh['ci'], n=sh['n'],
            r_with_tau=float(np.corrcoef([allm[p] for p in big], [tau.get(p, np.nan) for p in big])[0, 1]),
            r_with_dreb36=float(np.corrcoef([allm[p] for p in big], [dreb.get(p, np.nan) for p in big])[0, 1]),
            sd_player_means=float(np.std([allm[p] for p in big])), players=len(big))
    # tau-like parameter from own movement only (single prior; same EM, no balance term) for comparison
    par = em([(p, e, 0.0) for p, e in zip(pid, res['_own'])], lambda p: 0)
    out['tau_own_vs_tau_r'] = float(np.corrcoef([par['post'][p][0] for p in big], [tau[p] for p in big])[0, 1])
    json.dump(out, open(OUT / 'action_audit.json', 'w'), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
