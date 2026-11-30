"""IGGY v2 (IGGY_V2.md): backup concentration (Z1/Z2/Z3) and archetypes for arrivals/openers (A0/A1/A1s).
  python iggy_v2.py fit1    -> results/iggy_v2/preds_q1.parquet   (Z1, Z2, Z3 on v1 rows; train <=2024, val 2025)
  python iggy_v2.py fit2    -> results/iggy_v2/preds_q2.parquet   (A0, A1, A1s; tracking era)
  python iggy_v2.py eval    -> results/iggy_v2/eval.json
  python iggy_v2.py smoke   (tiny subset, 2 epochs; checks shapes only)
PC, CPU. Inputs: results/iggy_v1/rows.parquet, pairs.pkl, preds.parquet; results/archetypes/mix.json.
"""
import json, pickle, sys, time
from collections import defaultdict
import numpy as np
import pandas as pd

import iggy_v1 as v1
from masked_paths import ROOT
from provenance import provenance

IN = ROOT / 'results/iggy_v1'; OUT = ROOT / 'results/iggy_v2'; SEED = 0
SMOKE = False
NODE = v1.FEATS['P1']; PAIR = v1.PAIR
ARCH_NODE = [f'off{k}' for k in range(6)] + [f'def{k}' for k in range(5)] + ['has_mix']


def load():
    D = pd.read_parquet(IN / 'rows.parquet').reset_index(drop=True); P = pickle.load(open(IN / 'pairs.pkl', 'rb'))
    for c in NODE + v1.FEATS['P2']:
        D[c] = D[c].astype(float)
    assert 'n_abs' in D.columns
    if SMOKE:
        keep = D[['gid', 'team']].drop_duplicates().sample(3000, random_state=0)
        D = D.merge(keep, on=['gid', 'team']).reset_index(drop=True)
    return D, P


# ---------------------------------------------------------------- archetype mixes (point in time)
def add_mixes(D, shuffle=False):
    mix = json.load(open(ROOT / 'results/archetypes/mix.json'))['players']
    pids = sorted(set(map(int, mix['off'])) & set(map(int, mix['def'])))
    src = {p: p for p in pids}
    if shuffle:
        perm = np.random.default_rng(SEED).permutation(len(pids)); src = {p: pids[perm[i]] for i, p in enumerate(pids)}
    cache = {}

    def get(p, d, opener):
        key = (p, d.strftime('%Y-%m'), opener)
        if key in cache:
            return cache[key]
        out = None
        if p in src:
            q = str(src[p]); vs = []
            for side in ('off', 'def'):
                r = mix[side][q]
                if opener:
                    v = r['by_season'].get(str(d.year + (d.month >= 8) - 1))
                else:
                    ms = [np.array(x) for m, x in r['by_month'].items() if m < key[1]]
                    v = np.mean(ms, 0) if ms else None
                vs.append(None if v is None else np.asarray(v, float))
            if vs[0] is not None and vs[1] is not None:
                out = np.r_[vs[0] / vs[0].sum(), vs[1] / vs[1].sum(), 1.0]
        cache[key] = out
        return out
    A = np.zeros((len(D), len(ARCH_NODE)))
    for i, (p, d, mo) in enumerate(zip(D.pid.values, D.d, D['mode'].values)):
        v = get(int(p), d, mo == 'opener')
        if v is not None:
            A[i] = v
    E = D.copy()
    for k, c in enumerate(ARCH_NODE):
        E[c] = A[:, k]
    return E


# ---------------------------------------------------------------- sets and model
def sets(D, P, node, mu, sd, arch=False):
    S = []
    for (gid, team), g in D.groupby(['gid', 'team'], sort=False):
        p = P[(gid, team)]; assert list(p['pids']) == list(g.pid.values.astype(int))
        x = ((g[node].values - mu) / sd).astype(np.float32); n = len(g)
        absj = np.tile(g.absent.values.astype(np.float32), (n, 1)); arrj = np.tile((g.kind.values != 'cand').astype(np.float32), (n, 1))
        bj = np.tile((g.base.values / 30).astype(np.float32), (n, 1)); mj = np.tile((g.mpg_any10.values / 30).astype(np.float32), (n, 1))
        ch = [p['sub'], p['has'], p['sim'], p['resp'] / 10, p['hasr'], absj, arrj, bj, mj]
        if arch:
            o = g[ARCH_NODE[:6]].values; d_ = g[ARCH_NODE[6:11]].values
            ch += [(o @ o.T).astype(np.float32), (d_ @ d_.T).astype(np.float32)]
        e = np.stack(ch, -1).astype(np.float32)
        F = float((g.base.values * g.absent.values).sum())
        S.append((g.index.values, x, e, ~g.absent.values, g.y.values.astype(np.float32), F))
    return S


def fit_z(D, P, tr, va, node, see_absent, share, arch=False, epochs_max=40):
    import torch, torch.nn as nn
    torch.manual_seed(SEED); dev = 'cpu'
    mu = D.loc[tr, node].values.mean(0); sd = D.loc[tr, node].values.std(0) + 1e-6
    keys = list(D.groupby(['gid', 'team'], sort=False).groups)
    allS = sets(D, P, node, mu, sd, arch)
    trk = set(map(tuple, D.loc[tr, ['gid', 'team']].drop_duplicates().values)); vak = set(map(tuple, D.loc[va, ['gid', 'team']].drop_duplicates().values))
    trS = [s for k, s in zip(keys, allS) if k in trk]; vaS = [s for k, s in zip(keys, allS) if k in vak]
    F, Fp, H = len(node), allS[0][2].shape[-1], 64

    class Z(nn.Module):
        def __init__(self):
            super().__init__()
            self.node = nn.Sequential(nn.Linear(F, H), nn.GELU(), nn.Linear(H, H))
            self.pair = nn.Sequential(nn.Linear(2 * H + Fp, H), nn.GELU(), nn.Linear(H, H))
            self.out = nn.Sequential(nn.Linear(3 * H, H), nn.GELU(), nn.Linear(H, 2 if share else 1))

        def forward(self, x, e, msg_mask, av, Ff):
            h = self.node(x); n = x.shape[1]
            hp = torch.cat([h[:, :, None].expand(-1, -1, n, -1), h[:, None].expand(-1, n, -1, -1), e], -1)
            msg = self.pair(hp); mm = (msg_mask[:, None, :] & ~torch.eye(n, dtype=torch.bool, device=x.device)[None])[..., None]
            s = (msg * mm).sum(2); mx = msg.masked_fill(~mm, -1e4).max(2).values
            o = self.out(torch.cat([h, s, mx], -1))
            b = o[..., 0] * 10 + 15
            if not share:
                return b
            lg = o[..., 1].masked_fill(~av, -1e4); w = torch.softmax(lg, -1)
            return b + w * Ff[:, None]

    def batch(S):
        n = max(len(s[1]) for s in S); B = len(S)
        x = np.zeros((B, n, F), np.float32); e = np.zeros((B, n, n, Fp), np.float32); m = np.zeros((B, n), bool)
        y = np.zeros((B, n), np.float32); av = np.zeros((B, n), bool); Ff = np.zeros(B, np.float32)
        for b, (_, xs, es, a, ys, f) in enumerate(S):
            k = len(xs); x[b, :k] = xs; e[b, :k, :k] = es; m[b, :k] = True; y[b, :k] = ys; av[b, :k] = a; Ff[b] = f
        T = lambda z: torch.as_tensor(z, device=dev)
        return T(x), T(e), T(m), T(y), T(av), T(Ff)

    def run(net, x, e, m, av, Ff):
        return net(x, e, m if see_absent else (m & av), m & av, Ff)

    net = Z().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); rng = np.random.default_rng(SEED)
    best, best_ep, best_state, log = 1e9, -1, None, []
    for ep in range(2 if SMOKE else epochs_max):
        net.train(); order = rng.permutation(len(trS))
        for s in range(0, len(order), 64):
            x, e, m, y, av, Ff = batch([trS[i] for i in order[s:s + 64]]); k = m & av
            loss = ((run(net, x, e, m, av, Ff) - y).abs() * k).sum() / k.sum()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); err = cnt = 0.0
        with torch.no_grad():
            for s in range(0, len(vaS), 256):
                x, e, m, y, av, Ff = batch(vaS[s:s + 256]); k = m & av
                err += float(((run(net, x, e, m, av, Ff) - y).abs() * k).sum()); cnt += float(k.sum())
        log.append(dict(epoch=ep, val_raw_mae=err / cnt)); print('  epoch', ep, round(err / cnt, 4), flush=True)
        if err / cnt < best - 1e-4:
            best, best_ep, best_state = err / cnt, ep, {k_: v.detach().clone() for k_, v in net.state_dict().items()}
        elif ep - best_ep >= 5:
            break
    net.load_state_dict(best_state); net.eval(); raw = np.zeros(len(D))
    with torch.no_grad():
        for s in range(0, len(allS), 256):
            chunk = allS[s:s + 256]; x, e, m, y, av, Ff = batch(chunk); pred = run(net, x, e, m, av, Ff).numpy()
            for b, (ix, *_) in enumerate(chunk):
                raw[ix] = pred[b, :len(ix)]
    return raw, log


COLS = ['gid', 'd', 'team', 'pid', 'season', 'mode', 'kind', 'since', 'fresh', 'absent', 'played', 'base', 'mpg_any10', 'y', 'n_abs']


def cmd_fit1():
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    D, P = load(); tr = D.season <= 2024; va = D.season == 2025; logs = {}
    for name, sa, sh in [('Z1', False, False), ('Z2', True, False), ('Z3', True, True)]:
        print(name, flush=True); raw, logs[name] = fit_z(D, P, tr, va, NODE, sa, sh)
        D[f'pred_{name}'] = v1.project_all(D, raw); print(name, 'done', f'{time.time() - t0:.0f}s', flush=True)
    if not SMOKE:
        V = pd.read_parquet(IN / 'preds.parquet').reset_index(drop=True)
        assert (V.gid.values == D.gid.values).all() and (V.pid.values == D.pid.values).all()
        D['pred_P2'] = V.pred_P2.values; D['pred_Zv1'] = V.pred_Z.values
    D[COLS + [c for c in D.columns if c.startswith('pred_')]].to_parquet(OUT / ('preds_q1_smoke.parquet' if SMOKE else 'preds_q1.parquet'))
    json.dump(logs, open(OUT / 'log_q1.json', 'w'), indent=1)


def cmd_fit2():
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    D0, P = load()
    era = (D0.d >= '2026-01-01') & (D0.season >= 2026)
    D0 = D0[era].reset_index(drop=True)
    tr = (D0.season == 2026) & (D0.d < '2026-04-01'); va = (D0.season == 2026) & (D0.d >= '2026-04-01')
    out = D0[COLS].copy(); logs = {}
    for name, shuffle, arch in [('A0', False, False), ('A1', False, True), ('A1s', True, True)]:
        D = add_mixes(D0, shuffle) if arch else D0
        node = NODE + (ARCH_NODE if arch else [])
        print(name, 'mix coverage', round(float(D['has_mix'].mean()), 3) if arch else '-', flush=True)
        raw, logs[name] = fit_z(D, P, tr, va, node, True, False, arch)
        out[f'pred_{name}'] = v1.project_all(D, raw); print(name, 'done', f'{time.time() - t0:.0f}s', flush=True)
        if arch and not shuffle:
            out['has_mix'] = D['has_mix'].values
    out.to_parquet(OUT / ('preds_q2_smoke.parquet' if SMOKE else 'preds_q2.parquet'))
    json.dump(logs, open(OUT / 'log_q2.json', 'w'), indent=1)


# ---------------------------------------------------------------- evaluation
def strata(D):
    te = ~D.absent
    tg = D.groupby(['gid', 'team'])
    has_new = tg.kind.transform(lambda k: (k != 'cand').any()) | tg.fresh.transform('any')
    new_row = (D.kind != 'cand') | D.fresh
    return {'a_one_absence': te & (D['mode'] == 'regular') & (D.n_abs == 1),
            'b_multi_absence': te & (D['mode'] == 'regular') & (D.n_abs >= 2),
            'c_games_with_arrival_or_returner': te & (D['mode'] == 'regular') & has_new,
            'd_arrival_returner_rows': te & (D['mode'] == 'regular') & new_row,
            'e_season_opener': te & (D['mode'] == 'opener'),
            'de_arrivals_and_openers': te & (((D['mode'] == 'regular') & new_row) | (D['mode'] == 'opener')),
            'all': te}


def boot_rows(D, m, a, b, rng):
    key = (D.loc[m, 'gid'] + '_' + D.loc[m, 'team'].astype(str)).values; ug, gi = np.unique(key, return_inverse=True)
    da = np.bincount(gi, np.abs(D.loc[m, f'pred_{a}'] - D.loc[m, 'y']) - np.abs(D.loc[m, f'pred_{b}'] - D.loc[m, 'y']), len(ug)); cn = np.bincount(gi, minlength=len(ug))
    bs = [da[i].sum() / cn[i].sum() for i in (rng.integers(0, len(ug), len(ug)) for _ in range(2000))]
    return dict(mean=round(float(da.sum() / cn.sum()), 4), ci=np.percentile(bs, [2.5, 97.5]).round(4).tolist())


def concentration(D, m, arms):
    """per one-absence team-game: share of the arm's predicted positive gain given to the actual top gainer;
    MAE on the top gainer and on everyone else."""
    rows = []
    for _, g in D[m].groupby(['gid', 'team']):
        gain = (g.y - g.base).values; freed = np.clip(gain, 0, None).sum()
        if freed < 5 or len(g) < 5:
            continue
        top = gain.argmax(); r = dict(actual=gain[top] / freed)
        for a in arms:
            pg = np.clip(g[f'pred_{a}'].values - g.base.values, 0, None); tot = pg.sum()
            err = np.abs(g[f'pred_{a}'].values - g.y.values)
            r[a] = pg[top] / tot if tot >= 1 else 0.0; r[f'{a}_top_mae'] = err[top]; r[f'{a}_rest_mae'] = np.delete(err, top).mean()
            r[f'{a}_rho'] = pd.Series(g[f'pred_{a}'].values - g.base.values).corr(pd.Series(gain), method='spearman')
        rows.append(r)
    return pd.DataFrame(rows)


def boot_mean_diff(x, rng):
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return dict(mean=round(float(x.mean()), 4), ci=np.percentile(bs, [2.5, 97.5]).round(4).tolist())


def cmd_eval():
    rng = np.random.default_rng(SEED); res = {}
    sfx = '_smoke' if SMOKE else ''
    # ---- question 1
    D = pd.read_parquet(OUT / f'preds_q1{sfx}.parquet'); D = D[D.season >= 2026].reset_index(drop=True)
    arms = [a for a in ['Z1', 'Z2', 'Z3', 'P2', 'Zv1'] if f'pred_{a}' in D]
    S = strata(D); q1 = {}
    for s in ['a_one_absence', 'b_multi_absence', 'c_games_with_arrival_or_returner', 'd_arrival_returner_rows', 'e_season_opener']:
        m = S[s]; r = dict(rows=int(m.sum()))
        for a in arms:
            r[f'mae_{a}'] = round(float(np.abs(D.loc[m, f'pred_{a}'] - D.loc[m, 'y']).mean()), 3)
        r['Z2_minus_Z1'] = boot_rows(D, m, 'Z2', 'Z1', rng); r['Z3_minus_Z1'] = boot_rows(D, m, 'Z3', 'Z1', rng); r['Z3_minus_Z2'] = boot_rows(D, m, 'Z3', 'Z2', rng)
        q1[s] = r
    C = concentration(D, S['a_one_absence'], arms)
    q1['concentration'] = dict(n_games=len(C), actual=round(float(C.actual.mean()), 3), **{a: round(float(C[a].mean()), 3) for a in arms},
                               Z2_minus_Z1=boot_mean_diff((C.Z2 - C.Z1).values, rng), Z3_minus_Z1=boot_mean_diff((C.Z3 - C.Z1).values, rng),
                               Z3_minus_Z2=boot_mean_diff((C.Z3 - C.Z2).values, rng))
    q1['target_vs_nontarget_mae'] = {a: dict(top_gainer=round(float(C[f'{a}_top_mae'].mean()), 3), everyone_else=round(float(C[f'{a}_rest_mae'].mean()), 3)) for a in arms}
    q1['gain_rank_corr'] = {a: round(float(C[f'{a}_rho'].mean()), 3) for a in arms}
    dec = {}
    for a in ('Z2', 'Z3'):
        conc_ok = q1['concentration'][f'{a}_minus_Z1']['ci'][0] > 0
        guard = all(q1[s][f'{a}_minus_Z1']['ci'][1] < 0.05 for s in ('a_one_absence', 'b_multi_absence'))
        dec[a] = dict(concentration_fixed=conc_ok, no_harm=guard, adopted=conc_ok and guard)
    dec['prefer_Z3_over_Z2'] = dec['Z3']['adopted'] and dec['Z2']['adopted'] and q1['concentration']['Z3_minus_Z2']['ci'][0] > 0
    q1['decisions'] = dec; res['q1'] = q1
    # ---- question 2
    try:
        E = pd.read_parquet(OUT / f'preds_q2{sfx}.parquet'); E = E[E.season == 2027].reset_index(drop=True)
        S = strata(E); q2 = dict(mix_coverage_test=round(float(E.has_mix.mean()), 3))
        for s in ['de_arrivals_and_openers', 'd_arrival_returner_rows', 'e_season_opener', 'a_one_absence', 'c_games_with_arrival_or_returner', 'all']:
            m = S[s]; r = dict(rows=int(m.sum()))
            if m.sum() == 0:
                q2[s] = r; continue
            for a in ['A0', 'A1', 'A1s']:
                r[f'mae_{a}'] = round(float(np.abs(E.loc[m, f'pred_{a}'] - E.loc[m, 'y']).mean()), 3)
            r['A1_minus_A0'] = boot_rows(E, m, 'A1', 'A0', rng); r['A1_minus_A1s'] = boot_rows(E, m, 'A1', 'A1s', rng)
            q2[s] = r
        p = q2['de_arrivals_and_openers']
        q2['decision_archetypes_help'] = bool(p['A1_minus_A0']['ci'][1] < 0 and p['A1_minus_A1s']['ci'][1] < 0)
        C = concentration(E, S['a_one_absence'], ['A0', 'A1', 'A1s'])
        q2['concentration'] = {a: round(float(C[a].mean()), 3) for a in ['A0', 'A1', 'A1s']} | dict(n_games=len(C), actual=round(float(C.actual.mean()), 3))
        res['q2'] = q2
    except FileNotFoundError:
        pass
    if not SMOKE:
        res['provenance'] = provenance(__file__, ['results/iggy_v2/preds_q1.parquet', 'results/iggy_v2/preds_q2.parquet'])
    json.dump(res, open(OUT / f'eval{sfx}.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != 'provenance'}, indent=1, default=float))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'smoke':
        SMOKE = True; cmd_fit1(); cmd_fit2(); cmd_eval()
    else:
        {'fit1': cmd_fit1, 'fit2': cmd_fit2, 'eval': cmd_eval}[cmd]()
