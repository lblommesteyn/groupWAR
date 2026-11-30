"""IGGY pick (IGGY_PICK.md): which teammate becomes the main backup when one rotation player is out?
  python iggy_pick.py run     -> results/iggy_pick/{probs.parquet, eval.json}
  python iggy_pick.py smoke   (subset, few epochs; shapes only)
PC, CPU. Inputs: results/iggy_v1/rows.parquet, pairs.pkl; results/iggy_v2/preds_q1.parquet.
"""
import json, sys, time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import iggy_v1 as v1
import iggy_v2 as v2
from masked_paths import ROOT
from provenance import provenance

OUT = ROOT / 'results/iggy_pick'; SEED = 0; SMOKE = False
NODE = v2.NODE; PF = ['p_sub', 'p_has', 'p_sim', 'p_resp', 'p_hasr']; FEAT = NODE + PF


def games(D, P):
    """one-absence team-games (v2 concentration definition); one row per available candidate."""
    rows = []; S = v2.strata(D)['a_one_absence']
    keys = set(map(tuple, D.loc[S, ['gid', 'team']].drop_duplicates().values))
    for (gid, team), g in D.groupby(['gid', 'team'], sort=False):
        if (gid, team) not in keys:
            continue
        ab = g.absent.values; av = ~ab
        gain = (g.y - g.base).values; freed = np.clip(gain[av], 0, None).sum()
        if freed < 5 or av.sum() < 5 or ab.sum() == 0:
            continue
        j = np.where(ab)[0][np.argmax(g.base.values[ab])]; p = P[(gid, team)]; ia = np.where(av)[0]
        top = ia[np.argmax(gain[ia])]
        for i in ia:
            rows.append(dict(ix=g.index[i], gid=gid, team=team, season=g.season.iloc[0], top=int(i == top),
                             p_sub=p['sub'][i, j], p_has=p['has'][i, j], p_sim=p['sim'][i, j],
                             p_resp=p['resp'][i, j] / 10, p_hasr=p['hasr'][i, j]))
    R = pd.DataFrame(rows)
    cols = list(dict.fromkeys(NODE + ['base', 'y', 'pred_Z2', 'mode', 'kind', 'fresh', 'absent', 'n_abs', 'd', 'pid', 'mpg_any10']))
    R = R.join(D[cols], on='ix')
    R['g'] = R.groupby(['gid', 'team'], sort=False).ngroup()
    return R


def norm(R, s):
    m = pd.Series(s).groupby(R.g.values).transform('max').values; e = np.exp(s - m)
    return e / pd.Series(e).groupby(R.g.values).transform('sum').values


# ---------------------------------------------------------------- heuristics
def heuristics(R):
    bench = R.startr < 0.5
    fb = R.base.where(bench, R.base - 100)                           # fallback: highest-base non-starter
    s_sub = np.where(R.p_has > 0, R.p_sub * 1000, -1e6) + fb.values * 1e-3
    s_resp = np.where(R.p_hasr > 0, R.p_resp * 1e6, -1e9) + s_sub * 1e-3
    return s_sub, s_resp


# ---------------------------------------------------------------- conditional logit
def fit_cl(R, tr, va):
    import torch
    torch.manual_seed(SEED)
    mu = R.loc[tr, FEAT].values.mean(0); sd = R.loc[tr, FEAT].values.std(0) + 1e-6
    X = torch.tensor(((R[FEAT].values - mu) / sd), dtype=torch.float32); gi = torch.tensor(R.g.values)
    ng = int(R.g.max()) + 1; top = torch.tensor(R.top.values, dtype=torch.bool)
    w = torch.zeros(len(FEAT), requires_grad=True); opt = torch.optim.Adam([w], 1e-2)
    trm = torch.tensor(tr.values); vam = torch.tensor(va.values)

    def ll(mask):
        s = X @ w; mx = torch.full((ng,), -1e9).scatter_reduce(0, gi, s, 'amax')
        z = torch.zeros(ng).index_add(0, gi, torch.exp(s - mx[gi]))
        lp = s - mx[gi] - torch.log(z[gi]); sel = mask & top
        return -lp[sel].mean()
    best, best_w, bad = 1e9, None, 0
    for ep in range(50 if SMOKE else 3000):
        loss = ll(trm) + 1e-4 * (w ** 2).sum(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            v = float(ll(vam))
        if v < best - 1e-5:
            best, best_w, bad = v, w.detach().clone(), 0
        else:
            bad += 1
            if bad >= 50:
                break
    s = (X @ best_w).numpy()
    return norm(R, s), dict(val_logloss=best, coef=dict(zip(FEAT, best_w.numpy().round(3).tolist())))


# ---------------------------------------------------------------- gradient boosting
def fit_g(R, tr):
    m = HistGradientBoostingClassifier(**v1.HGB).fit(R.loc[tr, FEAT].values, R.loc[tr, 'top'].values)
    p = m.predict_proba(R[FEAT].values)[:, 1]
    return p / pd.Series(p).groupby(R.g.values).transform('sum').values


# ---------------------------------------------------------------- pairwise set net, softmax head
def fit_t(D, P, R, tr_keys, va_keys, epochs_max=40):
    import torch, torch.nn as nn
    torch.manual_seed(SEED)
    keys = set(map(tuple, R[['gid', 'team']].drop_duplicates().values))
    Dg = D[[k in keys for k in zip(D.gid, D.team)]]
    trrows = Dg[[k in tr_keys for k in zip(Dg.gid, Dg.team)]]
    mu = trrows[NODE].values.mean(0); sd = trrows[NODE].values.std(0) + 1e-6
    S = v2.sets(Dg, P, NODE, mu, sd); gk = list(Dg.groupby(['gid', 'team'], sort=False).groups)
    topix = set(R.loc[R.top == 1, 'ix'])
    lab = [int(np.where([i in topix for i in s[0]])[0][0]) for s in S]
    F, Fp, H = len(NODE), S[0][2].shape[-1], 64

    class T(nn.Module):
        def __init__(self):
            super().__init__()
            self.node = nn.Sequential(nn.Linear(F, H), nn.GELU(), nn.Linear(H, H))
            self.pair = nn.Sequential(nn.Linear(2 * H + Fp, H), nn.GELU(), nn.Linear(H, H))
            self.out = nn.Sequential(nn.Linear(3 * H, H), nn.GELU(), nn.Linear(H, 1))

        def forward(self, x, e, m, av):
            h = self.node(x); n = x.shape[1]
            hp = torch.cat([h[:, :, None].expand(-1, -1, n, -1), h[:, None].expand(-1, n, -1, -1), e], -1)
            msg = self.pair(hp); mm = (m[:, None, :] & ~torch.eye(n, dtype=torch.bool)[None])[..., None]
            s = (msg * mm).sum(2); mx = msg.masked_fill(~mm, -1e4).max(2).values
            return self.out(torch.cat([h, s, mx], -1))[..., 0].masked_fill(~av, -1e4)

    def batch(ix):
        n = max(len(S[i][1]) for i in ix); B = len(ix)
        x = np.zeros((B, n, F), np.float32); e = np.zeros((B, n, n, Fp), np.float32); m = np.zeros((B, n), bool); av = np.zeros((B, n), bool)
        for b, i in enumerate(ix):
            _, xs, es, a, _, _ = S[i]; k = len(xs); x[b, :k] = xs; e[b, :k, :k] = es; m[b, :k] = True; av[b, :k] = a
        return torch.tensor(x), torch.tensor(e), torch.tensor(m), torch.tensor(av), torch.tensor([lab[i] for i in ix])
    tri = [i for i, k in enumerate(gk) if k in tr_keys]; vai = [i for i, k in enumerate(gk) if k in va_keys]
    net = T(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); rng = np.random.default_rng(SEED)
    ce = nn.CrossEntropyLoss(reduction='sum'); best, best_ep, state, log = 1e9, -1, None, []
    for ep in range(2 if SMOKE else epochs_max):
        net.train()
        perm = rng.permutation(len(tri))
        for s0 in range(0, len(tri), 64):
            x, e, m, av, y = batch([tri[i] for i in perm[s0:s0 + 64]])
            loss = ce(net(x, e, m, av), y) / len(y); opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); tot = 0.0
        with torch.no_grad():
            for s0 in range(0, len(vai), 256):
                x, e, m, av, y = batch(vai[s0:s0 + 256]); tot += float(ce(net(x, e, m, av), y))
        v = tot / max(len(vai), 1); log.append(dict(epoch=ep, val_logloss=v)); print('  T epoch', ep, round(v, 4), flush=True)
        if v < best - 1e-4:
            best, best_ep, state = v, ep, {k: t.detach().clone() for k, t in net.state_dict().items()}
        elif ep - best_ep >= 5:
            break
    net.load_state_dict(state); net.eval(); prob = {}
    with torch.no_grad():
        for s0 in range(0, len(S), 256):
            ix = list(range(s0, min(s0 + 256, len(S)))); x, e, m, av, _ = batch(ix)
            pr = torch.softmax(net(x, e, m, av), -1).numpy()
            for b, i in enumerate(ix):
                for r, k in zip(S[i][0], pr[b, :len(S[i][0])]):
                    prob[r] = k
    return R.ix.map(prob).values, dict(val_logloss=best, best_epoch=best_ep, log=log)


# ---------------------------------------------------------------- evaluation
def per_game(R, score):
    """top-1 / top-3 hit per game for a score vector (higher = more likely)."""
    rk = pd.Series(score).groupby(R.g.values).rank(ascending=False, method='first').values
    t = R.top.values == 1
    return pd.Series(rk[t], index=R.g.values[t]).sort_index()


def boot(x, rng, lo=2.5, hi=97.5):
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return dict(mean=round(float(x.mean()), 4), ci=np.percentile(bs, [lo, hi]).round(4).tolist())


def cmd_run():
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    D, P = v2.load()
    Q = pd.read_parquet(ROOT / 'results/iggy_v2' / ('preds_q1_smoke.parquet' if SMOKE else 'preds_q1.parquet')).reset_index(drop=True)
    assert len(Q) == len(D) and (Q.gid.values == D.gid.values).all() and (Q.pid.values == D.pid.values).all()
    D['pred_Z2'] = Q.pred_Z2.values
    R = games(D, P); print('games', R.g.nunique(), 'rows', len(R), f'{time.time() - t0:.0f}s', flush=True)
    tr = R.season <= 2024; va = R.season == 2025; te = R.season >= 2026
    key = lambda m: set(map(tuple, R.loc[m, ['gid', 'team']].drop_duplicates().values))
    s_sub, s_resp = heuristics(R)
    R['s_Hsub'] = s_sub; R['s_Hresp'] = s_resp; R['s_Z2'] = (R.pred_Z2 - R.base).values
    R['p_U'] = 1 / R.groupby('g').g.transform('size').values
    R['p_CL'], info_cl = fit_cl(R, tr, va); print('CL', info_cl['val_logloss'], f'{time.time() - t0:.0f}s', flush=True)
    R['p_G'] = fit_g(R, tr); print('G done', f'{time.time() - t0:.0f}s', flush=True)
    R['p_T'], info_t = fit_t(D, P, R, key(tr), key(va)); print('T', info_t['val_logloss'], f'{time.time() - t0:.0f}s', flush=True)
    for a in ('U', 'CL', 'G', 'T'):
        R[f's_{a}'] = R[f'p_{a}']
    R.drop(columns=NODE).to_parquet(OUT / ('probs_smoke.parquet' if SMOKE else 'probs.parquet'))

    rng = np.random.default_rng(SEED); res = dict(n_games={k: int(R.loc[m, 'g'].nunique()) for k, m in [('train', tr), ('validate', va), ('test', te)]})
    arms = ['U', 'Hsub', 'Hresp', 'Z2', 'CL', 'G', 'T']; E = R[te].reset_index(drop=True)
    rk = {a: per_game(E, E[f's_{a}'].values) for a in arms}
    res['top1'] = {a: round(float((rk[a] == 1).mean()), 4) for a in arms}
    res['top3'] = {a: round(float((rk[a] <= 3).mean()), 4) for a in arms}
    tt = E[E.top == 1]
    res['logloss'] = {a: round(float(-np.log(np.clip(tt[f'p_{a}'], 1e-9, 1)).mean()), 4) for a in ('U', 'CL', 'G', 'T')}
    res['mean_p_on_top'] = {a: round(float(tt[f'p_{a}'].mean()), 4) for a in ('U', 'CL', 'G', 'T')}
    res['validation_logloss'] = dict(CL=info_cl['val_logloss'], T=info_t['val_logloss'],
                                     G=float(-np.log(np.clip(R.loc[va & (R.top == 1), 'p_G'], 1e-9, 1)).mean()))
    res['primary'] = {f'{a}_minus_Z2': boot(((rk[a] == 1).astype(float) - (rk['Z2'] == 1).astype(float)).values, rng, 100 / 120, 100 - 100 / 120)
                      for a in ('CL', 'G', 'T')}
    res['decision_backup_predictable'] = any(v['ci'][0] > 0 for v in res['primary'].values())
    res['secondary_top1_vs_Hsub'] = {a: boot(((rk[a] == 1).astype(float) - (rk['Hsub'] == 1).astype(float)).values, rng) for a in ('Z2', 'CL', 'G', 'T')}
    res['top_gainer_is_starter'] = round(float((tt.startr >= 0.5).mean()), 3)
    res['coverage'] = dict(sub=round(float(E.p_has.mean()), 3), resp=round(float(E.p_hasr.mean()), 3))
    res['cl_coef'] = info_cl['coef']; res['t_best_epoch'] = info_t['best_epoch']

    # hybrid minutes: reallocate Z2's predicted total gain by the best-validation learned arm
    best = min(res['validation_logloss'], key=res['validation_logloss'].get); res['hybrid_arm'] = best
    keys = key(te); Dt = D[[k in keys for k in zip(D.gid, D.team)]].copy()
    Ghat = np.clip(E.pred_Z2 - E.base, 0, None).groupby(E.g).transform('sum').values
    raw = Dt.pred_Z2.copy(); raw.loc[E.ix.values] = E.base.values + Ghat * E[f'p_{best}'].values
    Dt = Dt.reset_index(drop=True); Dt['pred_H'] = v1.project_all(Dt, raw.values)
    m = ~Dt.absent
    C = v2.concentration(Dt, m, ['Z2', 'H'])
    res['hybrid'] = dict(concentration=dict(actual=round(float(C.actual.mean()), 3), Z2=round(float(C.Z2.mean()), 3), H=round(float(C.H.mean()), 3),
                                            H_minus_Z2=v2.boot_mean_diff((C.H - C.Z2).values, rng)),
                         mae=dict(Z2=round(float(np.abs(Dt.loc[m, 'pred_Z2'] - Dt.loc[m, 'y']).mean()), 3),
                                  H=round(float(np.abs(Dt.loc[m, 'pred_H'] - Dt.loc[m, 'y']).mean()), 3),
                                  H_minus_Z2=v2.boot_rows(Dt, m, 'H', 'Z2', rng)),
                         top_vs_rest_mae={a: dict(top=round(float(C[f'{a}_top_mae'].mean()), 3), rest=round(float(C[f'{a}_rest_mae'].mean()), 3)) for a in ('Z2', 'H')})
    if not SMOKE:
        res['provenance'] = provenance(__file__, ['results/iggy_v2/preds_q1.parquet', 'results/iggy_v1/rows.parquet'])
    json.dump(res, open(OUT / ('eval_smoke.json' if SMOKE else 'eval.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ('provenance', 'cl_coef')}, indent=1, default=float))


if __name__ == '__main__':
    if sys.argv[1] == 'smoke':
        SMOKE = True; v2.SMOKE = True
    cmd_run()
