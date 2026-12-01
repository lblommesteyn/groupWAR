"""How additive is basketball? Part 3: what fits with what (Dec 2026).

Part 2 (possession_additivity.py) found small, real, out-of-sample interaction gains for rim attempts, 3PA, turnovers
and free-throw trips, but only from low-rank skill embeddings, which do not say WHICH skills combine. Here the
interaction is written out explicitly so each term can be read:
  teammate pair (i, j) on offense:  z_i' B_off z_j      on defense:  z_i' B_def z_j      matchup:  z_o' C z_d
summed over the 10 offensive pairs, 10 defensive pairs and 25 offense x defense pairs of a stint. z are standardised
player skills before the block. B_kk < 0 is diminishing returns (two high-usage players), B_kl > 0 complementarity.
Skills: pop_synergy's 8 (usage, 3PA rate, rim rate, ast, oreb, dreb, blk, stl) and, for 'pair10', shrunk 3P% and FT%
from the stints (shooting, which Part 2 lacked: 3PA volume is not shooting quality).
Fitted by weighted ridge on the additive model's residuals (last 3 seasons before the block), penalty chosen on the
tuning seasons. Arms: pair8, pair10, and pair10 restricted to offense pairs / defense pairs / matchups.
Questions answered:
  1. Is the explicit pairwise form as good as Part 2's embeddings, and does shooting skill add to it?
  2. Which skill combinations carry the gain, per mechanism, and are they stable from season to season?
  3. Diminishing returns (diagonal) vs complementarity (off-diagonal) vs matchups.
  4. Which real 2025-26 teammate pairs the model rates as the best and worst fits.
Output: results/pop/additivity_deep.json       python additivity_deep.py [every] [mechs]   (PC, CPU)
"""
import json, pickle, sys, time
from collections import defaultdict
import numpy as np

import ms_spm as sp
import pop_synergy as ps
import possession_additivity as pa
from masked_paths import ROOT

DST = ROOT / 'results/pop'
SKILLS8 = list(ps.ROLES)
SKILLS10 = SKILLS8 + ['fg3_pct', 'ft_pct']
LAMS = [0.03, 0.3, 3.0, 30.0]            # x mean diagonal of F'WF / n_features
ARMS = ['pair8', 'pair10', 'off10', 'def10', 'cross10']
K3, KFT = 150.0, 60.0                    # shrinkage (attempts) toward league rate


def shooting_events(pix):
    ev = defaultdict(lambda: np.zeros(4))     # (player, day) -> 3PA, 3PM, FTA, FTM
    for f in pa.FILES:
        d = pickle.load(open(pa.OUT / f, 'rb'))
        for s in d['stints']:
            g = d['games'].get(s['game_id'])
            if g is None:
                continue
            dy = sp.dnum(g['date'])
            for p, v in s.get('shoot', {}).items():
                if p in pix:
                    ev[(pix[p], dy)] += v
    keys = np.array(list(ev.keys())); vals = np.array(list(ev.values()))
    return keys[:, 0], keys[:, 1], vals


def skills10(Dt, SE, cut):
    Z8 = Dt.roles(cut)
    p, day, V = SE
    m = day < cut; w = 0.5 ** ((cut - day[m]) / sp.HL)
    c = [np.bincount(p[m], w * V[m, j], Dt.n) for j in range(4)]
    l3, lft = c[1].sum() / c[0].sum(), c[3].sum() / c[2].sum()
    s3 = (c[1] + K3 * l3) / (c[0] + K3); sft = (c[3] + KFT * lft) / (c[2] + KFT)
    X = np.column_stack([s3, sft])
    act = c[0] + c[2] > 50; wt = np.minimum(c[0][act] + c[2][act], 2000)
    mu = np.average(X[act], 0, wt); sd = np.sqrt(np.average((X[act] - mu) ** 2, 0, wt)) + 1e-9
    return np.concatenate([Z8, (X - mu) / sd], 1)


def pair_feats(Z, U):
    """sum over the 10 pairs of a unit: F_kl = S_k S_l - sum_i z_ik z_il, k <= l."""
    K = Z.shape[1]; iu = np.triu_indices(K)
    Zu = Z[U]; S = Zu.sum(1); Q = np.einsum('rik,ril->rkl', Zu, Zu)
    return (S[:, :, None] * S[:, None, :] - Q)[:, iu[0], iu[1]]


def cross_feats(Z, O, D):
    So, Sd = Z[O].sum(1), Z[D].sum(1)
    return (So[:, :, None] * Sd[:, None, :]).reshape(len(O), -1)


def feats(Z, O, D, which):
    F = []
    if 'off' in which:
        F.append(pair_feats(Z, O))
    if 'def' in which:
        F.append(pair_feats(Z, D))
    if 'cross' in which:
        F.append(cross_feats(Z, O, D))
    return np.concatenate(F, 1)


def wridge(F, r, w, lams):
    sw = np.sqrt(w); A = F * sw[:, None]
    G = A.T @ A; g = A.T @ (sw * r); s = np.trace(G) / G.shape[0]
    return {l: np.linalg.solve(G + l * s * np.eye(len(G)), g) for l in lams}


def to_B(c, K):
    """pair coefficients (upper triangle) -> symmetric B with pair effect z_i' B z_j."""
    iu = np.triu_indices(K); B = np.zeros((K, K))
    B[iu] = c; B = B + B.T                # diagonal doubled: F_kk counts each pair twice
    return B


def main():
    every = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    mechs = sys.argv[2].split(',') if len(sys.argv) > 2 else pa.MECH
    Dt = ps.PData(); n = Dt.n
    R = pa.build(Dt.pix); SE = shooting_events(Dt.pix); print('rows', len(R['H']), flush=True)
    blocks = sorted({f.stem.split('_')[2]: int(f.stem.split('_')[1]) for f in pa.OUT.glob('msb_*.npz')}.items())[::every]
    arms = [f'{a}_{l:g}' for a in ARMS for l in LAMS]
    per = {m: [] for m in mechs}; coefs = {m: [] for m in mechs}
    which = dict(pair8=('off', 'def', 'cross'), pair10=('off', 'def', 'cross'), off10=('off',), def10=('def',),
                 cross10=('cross',))
    last_Z = None
    for b0, season in blocks:
        t0 = time.time(); cut = sp.dnum(b0)
        Z10 = skills10(Dt, SE, cut); Z8 = Z10[:, :8]; last_Z = (b0, Z10)
        for mech in mechs:
            den, num = R['den_' + mech], R['num_' + mech]
            ok = den > 0
            y = np.where(ok, num / np.where(ok, den, 1), 0)
            tr = np.flatnonzero(ok & (R['DAY'] < cut)); te = np.flatnonzero(ok & (R['DAY'] >= cut) & (R['DAY'] < cut + 30))
            if len(te) < 500:
                continue
            dec = lambda r, c: den[r] * 0.5 ** ((c - R['DAY'][r]) / sp.HL)
            vc = cut - sp.VAL_DAYS
            vtr = tr[R['DAY'][tr] < vc]; va = tr[R['DAY'][tr] >= vc]
            sse = {}
            for lam in pa.RIDGE_LAMS:
                f = pa.ridge(R, vtr, y[vtr], dec(vtr, vc), lam, n)
                sse[lam] = float(np.sum(den[va] * (y[va] - f(va)) ** 2))
            lam = min(sse, key=sse.get)
            base = pa.ridge(R, tr, y[tr], dec(tr, cut), lam, n)
            pred = {'base': base(te)}
            rr = tr[R['DAY'][tr] >= cut - pa.TRAIN_DAYS]
            res, wr = y[rr] - base(rr), dec(rr, cut)
            cb = {}
            for a in ARMS:
                Z = Z8 if a == 'pair8' else Z10
                Ftr = feats(Z, R['O'][rr], R['D'][rr], which[a]); Fte = feats(Z, R['O'][te], R['D'][te], which[a])
                sol = wridge(Ftr, res, wr, LAMS)
                for l, c in sol.items():
                    pred[f'{a}_{l:g}'] = pred['base'] + Fte @ c
                if a == 'pair10':
                    cb = {f'{l:g}': c.tolist() for l, c in sol.items()}
            yt, wt = y[te], den[te]
            E = np.column_stack([(yt - pred[a]) ** 2 for a in ['base'] + arms])
            per[mech].append(dict(b0=b0, season=season, gi=R['GI'][te], w=wt, E=E, y=yt))
            coefs[mech].append(dict(b0=b0, season=season, coef=cb, rate=float(np.average(y[tr], weights=den[tr]))))
        print(b0, season, f'{time.time() - t0:.0f}s', flush=True)

    all_arms = ['base'] + arms

    def pooled(mech, seasons):
        P = [p for p in per[mech] if p['season'] in seasons]
        gi = np.concatenate([p['gi'] for p in P]); w = np.concatenate([p['w'] for p in P])
        E = np.concatenate([p['E'] for p in P]); yy = np.concatenate([p['y'] for p in P])
        ug, inv = np.unique(gi, return_inverse=True)
        G = np.stack([np.bincount(inv, w * E[:, j], len(ug)) for j in range(E.shape[1])], 1)
        tot = G.sum(0); rng = np.random.default_rng(0)
        bs = np.array([G[rng.integers(0, len(ug), len(ug))].sum(0) for _ in range(2000)])
        sst = np.sum(w * (yy - np.average(yy, weights=w)) ** 2)
        out = dict(rows=int(len(w)), base_r2=round(float(1 - tot[0] / sst), 5))
        for j, a in enumerate(all_arms[1:], 1):
            rel = (bs[:, 0] - bs[:, j]) / bs[:, 0]
            out[a] = dict(sse_gain_pct=round(100 * float((tot[0] - tot[j]) / tot[0]), 4),
                          ci_pct=np.round(100 * np.percentile(rel, [2.5, 97.5]), 4).tolist())
        return out

    K = len(SKILLS10); nO = K * (K + 1) // 2
    names = None
    try:
        from nba_api.stats.static import players
        names = {int(q['id']): q['full_name'] for q in players.get_players()}
    except Exception as e:
        print('names unavailable', e)
    inv_pix = {i: p for p, i in Dt.pix.items()}
    res = {}
    for mech in mechs:
        if not per[mech]:
            continue
        seasons = sorted({p['season'] for p in per[mech]})
        tune = pooled(mech, ps.TUNE_SEASONS)
        chosen = {a: max((x for x in arms if x.startswith(a + '_')), key=lambda x: tune[x]['sse_gain_pct']) for a in ARMS}
        test_s = set(seasons) - ps.TUNE_SEASONS
        out = dict(tune=tune, chosen=chosen, test_all=pooled(mech, test_s))
        # interpretable coefficients of the chosen pair10 penalty on test blocks: mean and block-to-block spread
        lk = chosen['pair10'].split('_')[1]
        C = np.array([c['coef'][lk] for c in coefs[mech] if c['season'] in test_s])
        Bo = np.array([to_B(c[:nO], K) for c in C]); Bd = np.array([to_B(c[nO:2 * nO], K) for c in C])
        Cx = C[:, 2 * nO:].reshape(len(C), K, K)
        terms = []
        for kind, M in (('off', Bo), ('def', Bd), ('cross', Cx)):
            mu, se = M.mean(0), M.std(0, ddof=1) / np.sqrt(len(M))
            for i in range(K):
                for j in range(K):
                    if kind != 'cross' and j < i:
                        continue
                    terms.append(dict(kind=kind, a=SKILLS10[i], b=SKILLS10[j], effect=float(mu[i, j]),
                                      se=float(se[i, j]), t=float(mu[i, j] / (se[i, j] + 1e-12)),
                                      same_sign_blocks=float(np.mean(np.sign(M[:, i, j]) == np.sign(mu[i, j])))))
        terms.sort(key=lambda d: -abs(d['t']))
        out['terms'] = terms
        out['league_rate'] = float(np.mean([c['rate'] for c in coefs[mech] if c['season'] in test_s]))
        # season-to-season stability of the whole coefficient vector
        bys = {s: np.mean([c['coef'][lk] for c in coefs[mech] if c['season'] == s], 0) for s in sorted(test_s)}
        ss = sorted(bys)
        out['stability_corr'] = {f'{a}-{b}': float(np.corrcoef(bys[a], bys[b])[0, 1]) for i, a in enumerate(ss) for b in ss[i + 1:]}
        # real offensive teammate pairs in the last block's season: best and worst fits under the latest coefficients
        b0, Z = last_Z
        Bl = to_B(np.array(coefs[mech][-1]['coef'][lk])[:nO], K)
        lastday = sp.dnum(b0) - 1; rows = np.flatnonzero((R['DAY'] < sp.dnum(b0)) & (R['DAY'] >= lastday - 365))
        cnt = defaultdict(float)
        for r in rows:
            u = sorted(R['O'][r])
            for i in range(5):
                for j in range(i + 1, 5):
                    cnt[(u[i], u[j])] += R['den_' + mech][r]
        common = [k for k, v in cnt.items() if v >= 300]
        val = sorted(((float(Z[i] @ Bl @ Z[j]), i, j, cnt[(i, j)]) for i, j in common))
        nm = lambda i: (names or {}).get(int(inv_pix[i]), str(inv_pix[i]))
        out['pairs_worst'] = [dict(p1=nm(i), p2=nm(j), effect=v, trials=c) for v, i, j, c in val[:15]]
        out['pairs_best'] = [dict(p1=nm(i), p2=nm(j), effect=v, trials=c) for v, i, j, c in val[::-1][:15]]
        res[mech] = out
        t = out['test_all']
        print(mech, 'base', t['base_r2'], {a: t[x] for a, x in chosen.items()}, flush=True)
        print('  top terms', [(d['kind'], d['a'], d['b'], round(d['effect'], 4), round(d['t'], 1)) for d in terms[:6]], flush=True)
    DST.mkdir(parents=True, exist_ok=True)
    json.dump(dict(blocks=[b for b, _ in blocks], skills=SKILLS10, lams=LAMS, mech=res),
              open(DST / f"additivity_deep_{'_'.join(mechs)}_e{every}.json", 'w'), indent=1)


if __name__ == '__main__':
    main()
