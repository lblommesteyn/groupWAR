"""Familiarity (FAMILIARITY.md): does time played together predict lineup success beyond DUNCAN-2's player ratings?

Same data, ridge, blocks, tuning and scoring as pop_synergy.py; adds two columns (offense / defense familiarity:
mean over the 10 pairs in the five of log(1 + shared possessions in the previous 365 days / 100)).
Training rows use familiarity as of the start of their own 30-day bucket (point in time); test rows use the table
frozen at the block cutoff.
  python pop_familiar.py [every=3] [excl=none|g20|h15]  ->  results/pop/familiar.json (or familiar_<excl>.json)  (PC)
  excl drops garbage-time rows from fit and scoring: g20 = 4th quarter/OT start with |margin| >= 20; h15 = 2nd half, >= 15.
"""
import json, sys, time
from collections import defaultdict
from itertools import combinations
import numpy as np

import ms_spm as sp
from ms_fix import FData
from pop_synergy import fit, LAM_S, TUNE_SEASONS, OUT, DST

CB = list(combinations(range(5), 2)); CA = [c[0] for c in CB]; CBb = [c[1] for c in CB]


def pair_keys(L, n):
    a, b = L[:, CA].astype(np.int64), L[:, CBb].astype(np.int64)
    return np.minimum(a, b) * (n + 1) + np.maximum(a, b)


class Fam:
    def __init__(self, Dt):
        self.Dt = Dt; n = Dt.n
        self.KO, self.KD = pair_keys(Dt.O, n), pair_keys(Dt.D, n)

    def table(self, cut):
        Dt = self.Dt; h = np.flatnonzero((Dt.DAY >= cut - 365) & (Dt.DAY < cut))
        K = np.concatenate([self.KO[h].ravel(), self.KD[h].ravel()]); W = np.tile(np.repeat(Dt.W[h], 10), 2)
        u, inv = np.unique(K, return_inverse=True)
        return u, np.bincount(inv, W)

    @staticmethod
    def look(tab, K):
        u, s = tab
        if len(u) == 0:
            return np.zeros(len(K))
        i = np.clip(np.searchsorted(u, K), 0, len(u) - 1)
        return np.log1p(np.where(u[i] == K, s[i], 0.0) / 100).mean(1)

    def rows_at(self, rows, tab):
        return np.column_stack([self.look(tab, self.KO[rows]), self.look(tab, self.KD[rows])])

    def point_in_time(self):
        """every row: familiarity as of the start of its 30-day bucket."""
        Dt = self.Dt; F = np.zeros((len(Dt.DAY), 2)); b = (Dt.DAY // 30).astype(int)
        for k in np.unique(b):
            r = np.flatnonzero(b == k); F[r] = self.rows_at(r, self.table(k * 30))
        return F


def garbage_flags(excl):
    """per FData row (same order as ms_spm.Data with live=True): is the stint garbage time?"""
    import pickle
    t_min, m_min = {'g20': (2160, 20), 'h15': (1440, 15)}[excl]; out = []
    for f in ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl', 'ms2_stints_2627.pkl'):
        for st in pickle.load(open(OUT / f, 'rb'))['stints']:
            g = st['t0'] >= t_min and abs(st['score0'][0] - st['score0'][1]) >= m_min
            out += [g for k in (0, 1) if st['poss_team'][k] > 0]
    return np.array(out, bool)


def main():
    every = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    excl = sys.argv[2] if len(sys.argv) > 2 else 'none'
    t00 = time.time(); Dt = FData(); n = Dt.n; FM = Fam(Dt)
    Fpit = FM.point_in_time(); print('point-in-time familiarity', f'{time.time() - t00:.0f}s', flush=True)
    keep = np.ones(len(Dt.Y), bool); desc = None
    if excl != 'none':
        gf = garbage_flags(excl); assert len(gf) == len(Dt.Y), (len(gf), len(Dt.Y)); keep = ~gf
        q = np.quantile(Fpit[:, 0], [.25, .5, .75]); qi = np.searchsorted(q, Fpit[:, 0])
        desc = dict(garbage_share_of_poss=round(float(Dt.W[gf].sum() / Dt.W.sum()), 4),
                    garbage_share_by_off_familiarity_quartile=[round(float(Dt.W[gf & (qi == k)].sum() / Dt.W[qi == k].sum()), 4) for k in range(4)])
        print(excl, desc, flush=True)
    blocks = sorted({f.stem.split('_')[2]: int(f.stem.split('_')[1]) for f in OUT.glob('msb_*.npz')}.items())[::every]
    arms = ['base'] + [f'fam_{l:g}' for l in LAM_S]
    per, coefs = [], {}
    DST.mkdir(parents=True, exist_ok=True)
    for b0, season in blocks:
        t0 = time.time(); cut = sp.dnum(b0)
        tr = np.flatnonzero((Dt.DAY < cut) & keep); te = np.flatnonzero((Dt.DAY >= cut) & (Dt.DAY < cut + 30) & keep)
        if len(te) < 1000:
            continue
        y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y)
        rec = np.flatnonzero((Dt.DAY < cut) & (Dt.DAY >= cut - 120)); cnt = defaultdict(float)
        for i in rec:
            for p in Dt.O[i]:
                cnt[(p, Dt.off_team[i])] += Dt.W[i]
        last = {}
        for (p, t), w_ in cnt.items():
            if w_ > last.get(p, (0, 0))[1]:
                last[p] = (t, w_)
        mv = np.array([any(p in last and last[p][0] != Dt.off_team[i] for p in Dt.O[i]) or
                       any(p in last and last[p][0] != Dt.def_team[i] for p in Dt.D[i]) for i in te])
        yt, wt, H = Dt.Y[te], Dt.W[te], Dt.H[te]
        pred = {}
        th, _, b = fit(Dt, tr, y, m, cut)
        pred['base'] = b[0] + b[1] * H + th[Dt.O[te]].sum(1) + th[n + Dt.D[te]].sum(1)
        Ftr = Fpit[tr]; Fte = FM.rows_at(te, FM.table(cut))
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
        Ftr = ((Ftr - mu) / sd).astype(np.float32); Fte = (Fte - mu) / sd
        for l in LAM_S:
            th, g, b = fit(Dt, tr, y, m, cut, Ftr, l); k = f'fam_{l:g}'
            pred[k] = b[0] + b[1] * H + th[Dt.O[te]].sum(1) + th[n + Dt.D[te]].sum(1) + Fte @ g
            coefs[f'{b0}_{k}'] = (g / sd).tolist()
        E = np.column_stack([(yt - pred[a]) ** 2 for a in arms])
        per.append(dict(b0=b0, season=season, gi=Dt.GI[te], mv=mv, w=wt, E=E))
        d = {a: float(np.sum(wt * (E[:, 0] - E[:, j]))) / 1e6 for j, a in enumerate(arms)}
        print(b0, season, f'{len(te)} rows, {mv.mean():.2f} movers;', 'SSE gain vs base (x1e6):',
              {a: round(v, 3) for a, v in d.items() if a != 'base'}, 'coef', coefs[f'{b0}_fam_{LAM_S[0]:g}'],
              f'{time.time() - t0:.0f}s', flush=True)

    def pooled(sel, mask_fn=None):
        P = [p for p in per if p['season'] in sel]
        if not P:
            return None
        gi = np.concatenate([p['gi'] for p in P]); w = np.concatenate([p['w'] for p in P])
        E = np.concatenate([p['E'] for p in P]); mk = np.concatenate([mask_fn(p) for p in P]) if mask_fn else np.ones(len(w), bool)
        gi, w, E = gi[mk], w[mk], E[mk]
        ug, inv = np.unique(gi, return_inverse=True)
        G = np.stack([np.bincount(inv, w * E[:, j], len(ug)) for j in range(E.shape[1])], 1)
        tot = G.sum(0); rng = np.random.default_rng(0)
        bs = np.array([G[rng.integers(0, len(ug), len(ug))].sum(0) for _ in range(2000)])
        out = {}
        for j, a in enumerate(arms):
            if a == 'base':
                continue
            rel = (bs[:, 0] - bs[:, j]) / bs[:, 0]
            out[a] = dict(sse_gain_pct=round(100 * float((tot[0] - tot[j]) / tot[0]), 4),
                          ci_pct=np.round(100 * np.percentile(rel, [2.5, 97.5]), 4).tolist())
        out['games'] = int(len(ug))
        return out

    seasons = sorted({p['season'] for p in per})
    tune = pooled(TUNE_SEASONS)
    chosen = max((a for a in arms if a != 'base'), key=lambda a: tune[a]['sse_gain_pct'])
    test_s = set(seasons) - TUNE_SEASONS
    ta = pooled(test_s)
    res = dict(exclusion=excl, garbage=desc, blocks=[p['b0'] for p in per], lam_s=LAM_S, tune=tune, chosen=chosen, test_all=ta,
               test_movers=pooled(test_s, lambda p: p['mv']),
               test_by_season={int(s): pooled({s}) for s in sorted(test_s)},
               decision_familiarity_helps=bool(ta[chosen]['ci_pct'][0] > 0),
               coef_chosen_per_block={k[:-len(chosen) - 1]: v for k, v in coefs.items() if k.endswith('_' + chosen)},
               coef_note='per unit of raw familiarity (mean pair log(1 + shared poss / 100)): [offense (points scored), defense (points allowed)], points per 100')
    json.dump(res, open(DST / ('familiar.json' if excl == 'none' else f'familiar_{excl}.json'), 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('tune', 'chosen', 'test_all', 'test_movers', 'decision_familiarity_helps')}, indent=1))


if __name__ == '__main__':
    main()
