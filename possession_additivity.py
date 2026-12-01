"""How additive is basketball? Part 2: possession mechanisms (Dec 2026).

Points per 100 mixes many mechanisms, each with its own luck. Here each mechanism is modelled on its own, per stint
side (the lineup is fixed within a stint, so its counts carry all the lineup information about that rate):
  tov    turnovers / possessions
  ft     free-throw trips (0.44 x FTA) / possessions
  rim    rim attempts (<= 4 ft, 2-pointers) / FGA
  three  3PA / FGA
  oreb   offensive rebounds / missed field goals
  efg    (FGM + 0.5 x 3PM) / FGA
For a rate with n trials, sampling noise is known: p(1-p)/n (league p in the block; for efg the measured per-shot
variance of the shot value 0 / 1 / 1.5). So the explainable-variance ceiling is exact rather than fitted:
    ceiling R^2 = 1 - rows x sigma_unit^2 / SST        (weights = n)
Per mechanism and test block (pop_synergy's blocks, every 3rd; tune 2020-21 / 2021-22, score 2022-23 onward):
  additive  weighted ridge with offense and defense player effects (+ intercept, home), lambda chosen on the 30 days
            before the block, refit at the block start; recency-decayed weights (half-life sp.HL)
  + interactions: additivity.train_fm on the additive model's residuals (last 3 seasons), embeddings id / skill /
            both, offense-only and defense-only arms.
Reported: additive R^2 and interaction gains as shares of the ceiling, overall and on test rows whose teammate pairs
are new. Output: results/pop/possession_additivity.json      python possession_additivity.py [every]   (PC, CPU)
"""
import json, pickle, sys, time
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

import ms_spm as sp
import pop_synergy as ps
from additivity import train_fm, pair_keys
from masked_paths import ROOT

OUT = ROOT / 'results/latent'
DST = ROOT / 'results/pop'
MECH = ['tov', 'ft', 'rim', 'three', 'oreb', 'efg']
RIDGE_LAMS = [300.0, 1000.0, 3000.0, 10000.0]
FM_LAMS = [3e-3, 1e-2, 3e-2]
KINDS = ['id', 'skill', 'both']
SIDES = ['off', 'def']
TRAIN_DAYS = 3 * 365
FILES = ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl', 'ms2_stints_2627.pkl')


def build(pix):
    """Stint-side rows: offense / defense lineups (player index), home flag, day, game, numerators, denominators."""
    O, D, H, DAY, GI, num, den, FGM, F3M = [], [], [], [], [], defaultdict(list), defaultdict(list), [], []
    gix = {}
    for f in FILES:
        d = pickle.load(open(OUT / f, 'rb'))
        for s in d['stints']:
            g = d['games'].get(s['game_id'])
            if g is None:
                continue
            dy = sp.dnum(g['date'])
            for k in (0, 1):
                off, de = s['lineup'][k], s['lineup'][1 - k]
                if len(off) != 5 or len(de) != 5 or any(p not in pix for p in off + de):
                    continue
                poss = s['poss_team'][k]; fga = s['fga'][k]
                if poss <= 0:
                    continue
                shots = s.get('shots', ([], []))[k]
                fgm = sum(sh[3] for sh in shots); rim = sum(1 for sh in shots if sh[1] <= 4 and not sh[2])
                fg3m = s['fg3m'][k]
                vals = dict(tov=(s['tov'][k], poss), ft=(0.44 * s['fta'][k], poss), rim=(rim, fga),
                            three=(s['fg3a'][k], fga), oreb=(s['oreb'][k], fga - fgm), efg=(fgm + 0.5 * fg3m, fga))
                O.append([pix[p] for p in off]); D.append([pix[p] for p in de]); H.append(1 - k); DAY.append(dy)
                GI.append(gix.setdefault(s['game_id'], len(gix))); FGM.append(fgm); F3M.append(fg3m)
                for m, (a, b) in vals.items():
                    num[m].append(a); den[m].append(b)
    R = dict(O=np.array(O, np.int32), D=np.array(D, np.int32), H=np.array(H, float), DAY=np.array(DAY),
             GI=np.array(GI), fgm=np.array(FGM, float), fg3m=np.array(F3M, float))
    for m in MECH:
        R['num_' + m] = np.array(num[m], float); R['den_' + m] = np.array(den[m], float)
    return R


def ridge(R, rows, y, w, lam, n):
    m = len(rows)
    cols = np.concatenate([R['O'][rows], R['D'][rows] + n], 1)
    X = csr_matrix((np.ones(m * 10), (np.repeat(np.arange(m), 10), cols.ravel())), shape=(m, 2 * n))
    sw = np.sqrt(w)
    C = np.column_stack([np.ones(m), R['H'][rows]]) * sp.SC * sw[:, None]
    A = hstack([csr_matrix(X.multiply(sw[:, None])), csr_matrix(C)]).tocsr()
    sol = lsqr(A, sw * y, damp=np.sqrt(lam), atol=1e-7, btol=1e-7, iter_lim=2000)[0]
    th, b = sol[:2 * n], sol[2 * n:] * sp.SC
    return lambda r: b[0] + b[1] * R['H'][r] + th[R['O'][r]].sum(1) + th[n + R['D'][r]].sum(1)


def main():
    every = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    global MECH
    if len(sys.argv) > 2:                       # optional subset, e.g. tov,rim
        MECH = sys.argv[2].split(',')
    Dt = ps.PData(); n = Dt.n
    R = build(Dt.pix); print('rows', len(R['H']), flush=True)
    blocks = sorted({f.stem.split('_')[2]: int(f.stem.split('_')[1]) for f in OUT.glob('msb_*.npz')}.items())[::every]
    arms = [f'{k}_{l:g}' for k in KINDS for l in FM_LAMS] + [f'{s}_{l:g}' for s in SIDES for l in FM_LAMS]
    per = {m: [] for m in MECH}
    DST.mkdir(parents=True, exist_ok=True)
    for b0, season in blocks:
        t0 = time.time(); cut = sp.dnum(b0)
        Z = Dt.roles(cut)
        for mech in MECH:
            den, num = R['den_' + mech], R['num_' + mech]
            ok = den > 0
            y = np.where(ok, num / np.where(ok, den, 1), 0)
            tr = np.flatnonzero(ok & (R['DAY'] < cut)); te = np.flatnonzero(ok & (R['DAY'] >= cut) & (R['DAY'] < cut + 30))
            if len(te) < 500:
                continue
            dec = lambda r, c: den[r] * 0.5 ** ((c - R['DAY'][r]) / sp.HL)
            # lambda on the 30 days before the block
            vc = cut - sp.VAL_DAYS
            vtr = tr[R['DAY'][tr] < vc]; va = tr[R['DAY'][tr] >= vc]
            sse = {}
            for lam in RIDGE_LAMS:
                f = ridge(R, vtr, y[vtr], dec(vtr, vc), lam, n)
                sse[lam] = float(np.sum(den[va] * (y[va] - f(va)) ** 2))
            lam = min(sse, key=sse.get)
            base = ridge(R, tr, y[tr], dec(tr, cut), lam, n)
            pred = {'base': base(te)}
            rr = tr[R['DAY'][tr] >= cut - TRAIN_DAYS]
            res, wr = y[rr] - base(rr), dec(rr, cut)
            for kind in KINDS:
                for fl in FM_LAMS:
                    f = train_fm(kind, ('off', 'def', 'cross'), R['O'][rr], R['D'][rr], Z, res, wr, fl, n)
                    pred[f'{kind}_{fl:g}'] = pred['base'] + f(R['O'][te], R['D'][te])
            for side in SIDES:
                for fl in FM_LAMS:
                    f = train_fm('both', (side,), R['O'][rr], R['D'][rr], Z, res, wr, fl, n)
                    pred[f'{side}_{fl:g}'] = pred['base'] + f(R['O'][te], R['D'][te])
            seen_p = set(pair_keys(R['O'][tr], n).ravel().tolist()) | set(pair_keys(R['D'][tr], n).ravel().tolist())
            new_pair = np.array([any(int(x) not in seen_p for x in row) for row in
                                 np.concatenate([pair_keys(R['O'][te], n), pair_keys(R['D'][te], n)], 1)])
            yt, wt = y[te], den[te]
            # per-trial noise variance: binomial at the training-period league rate; efg uses the shot-value variance
            pl = np.average(y[tr], weights=den[tr])
            if mech == 'efg':   # shot value v in {0, 1, 1.5}: E[v^2] = (FGM + 1.25 x 3PM) / FGA
                ev2 = (R['fgm'][tr].sum() + 1.25 * R['fg3m'][tr].sum()) / den[tr].sum()
                sig2 = ev2 - pl ** 2
            else:
                sig2 = pl * (1 - pl)
            E = np.column_stack([(yt - pred[a]) ** 2 for a in ['base'] + arms])
            per[mech].append(dict(b0=b0, season=season, gi=R['GI'][te], w=wt, E=E, y=yt, new_pair=new_pair,
                                  sig2=sig2, lam=lam))
        print(b0, season, f'{time.time() - t0:.0f}s', flush=True)

    all_arms = ['base'] + arms

    def pooled(mech, seasons, mask=None):
        P = [p for p in per[mech] if p['season'] in seasons]
        if not P:
            return None
        gi = np.concatenate([p['gi'] for p in P]); w = np.concatenate([p['w'] for p in P])
        E = np.concatenate([p['E'] for p in P]); yy = np.concatenate([p['y'] for p in P])
        s2 = np.concatenate([np.full(len(p['w']), p['sig2']) for p in P])
        mk = np.concatenate([p[mask] for p in P]) if mask else np.ones(len(w), bool)
        gi, w, E, yy, s2 = gi[mk], w[mk], E[mk], yy[mk], s2[mk]
        ug, inv = np.unique(gi, return_inverse=True)
        G = np.stack([np.bincount(inv, w * E[:, j], len(ug)) for j in range(E.shape[1])], 1)
        tot = G.sum(0); rng = np.random.default_rng(0)
        bs = np.array([G[rng.integers(0, len(ug), len(ug))].sum(0) for _ in range(2000)])
        sst = np.sum(w * (yy - np.average(yy, weights=w)) ** 2)
        noise = float(s2.sum())          # sum over rows of w x sigma^2 / w
        out = dict(rows=int(len(w)), games=int(len(ug)), base_r2=round(float(1 - tot[0] / sst), 5),
                   ceiling_r2=None if noise is None else round(1 - noise / sst, 5),
                   lam=sorted({p['lam'] for p in P}))
        if out['ceiling_r2']:
            out['base_share_of_ceiling'] = round(out['base_r2'] / out['ceiling_r2'], 4)
        for j, a in enumerate(all_arms[1:], 1):
            rel = (bs[:, 0] - bs[:, j]) / bs[:, 0]
            out[a] = dict(sse_gain_pct=round(100 * float((tot[0] - tot[j]) / tot[0]), 4),
                          ci_pct=np.round(100 * np.percentile(rel, [2.5, 97.5]), 4).tolist())
        return out

    res = {}
    for mech in MECH:
        seasons = sorted({p['season'] for p in per[mech]})
        if not seasons:
            continue
        tune = pooled(mech, ps.TUNE_SEASONS)
        chosen = {g: max((a for a in arms if a.startswith(g + '_')), key=lambda a: tune[a]['sse_gain_pct'])
                  for g in KINDS + SIDES}
        test_s = set(seasons) - ps.TUNE_SEASONS
        res[mech] = dict(tune=tune, chosen=chosen, test_all=pooled(mech, test_s),
                         test_new_pair=pooled(mech, test_s, 'new_pair'))
        t = res[mech]['test_all']
        print(mech, {k: t[k] for k in ('rows', 'base_r2', 'ceiling_r2') if k in t},
              {g: t[a] for g, a in chosen.items()}, flush=True)
    json.dump(dict(blocks=[b for b, _ in blocks], mechs=MECH, ridge_lams=RIDGE_LAMS, fm_lams=FM_LAMS, train_days=TRAIN_DAYS,
                   mech=res), open(DST / ('possession_additivity.json' if len(sys.argv) < 3 else f"possession_additivity_{'_'.join(MECH)}_e{every}.json"), 'w'), indent=1)


if __name__ == '__main__':
    main()
