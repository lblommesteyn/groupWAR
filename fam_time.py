"""FAMILIARITY_TIME.md: familiarity effect by season on all blocks (item 5) and new-arrival lineups (item 6).
  python fam_time.py  ->  results/pop/fam_time.json      (PC)
Garbage time (g20) excluded from fits and scoring; lam_s fixed at 3e4; no row dated >= 2026-11-27 is scored.
"""
import json, time
import numpy as np

import ms_spm as sp
from ms_fix import FData
from pop_familiar import Fam, garbage_flags
from pop_synergy import fit, OUT, DST, TUNE_SEASONS

LAM = 3e4; HOLD = sp.dnum('2026-11-27'); SEED = 0
BINS = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 10 ** 9)]; BIN_NAMES = ['1-5', '6-10', '11-20', '21-40', '41+']


def newest_games(Dt):
    """per row and side: min over the five of (prior games for this team) + 1."""
    _, tid = np.unique(np.r_[Dt.off_team.astype(str), Dt.def_team.astype(str)], return_inverse=True)
    to, td = tid[:len(Dt.Y)], tid[len(Dt.Y):]
    T = int(tid.max()) + 1; Gn = int(Dt.GI.max()) + 2
    P = np.r_[Dt.O.ravel(), Dt.D.ravel()].astype(np.int64)
    Tm = np.r_[np.repeat(to, 5), np.repeat(td, 5)].astype(np.int64); Gi = np.r_[np.repeat(Dt.GI, 5), np.repeat(Dt.GI, 5)].astype(np.int64)
    U = np.unique((P * T + Tm) * Gn + Gi)
    def k(L, t):
        key = (L.astype(np.int64) * T + t[:, None]) * Gn
        prior = np.searchsorted(U, key + Dt.GI[:, None]) - np.searchsorted(U, key)
        return prior.min(1) + 1
    return k(Dt.O, to), k(Dt.D, td)


def game_boot(gi, w, vals, masks, rng, ref=None):
    """possession-weighted mean of vals per mask (and minus the ref mask), game bootstrap."""
    ug, inv = np.unique(gi, return_inverse=True)
    S = [(np.bincount(inv[m], w[m] * vals[m], len(ug)), np.bincount(inv[m], w[m], len(ug))) for m in masks]
    draws = [rng.integers(0, len(ug), len(ug)) for _ in range(2000)]
    out = []
    for j, (num, den) in enumerate(S):
        est = num.sum() / den.sum(); bs = np.array([num[s].sum() / den[s].sum() for s in draws])
        r = dict(mean=round(float(est), 3), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(), poss=float(den.sum()))
        if ref is not None:
            rn, rd = S[ref]; d = est - rn.sum() / rd.sum(); bd = bs - np.array([rn[s].sum() / rd[s].sum() for s in draws])
            r['minus_ref'] = dict(mean=round(float(d), 3), ci=np.percentile(bd, [2.5, 97.5]).round(3).tolist())
        out.append(r)
    return out


def main():
    t00 = time.time(); Dt = FData(); n = Dt.n; FM = Fam(Dt); keep = ~garbage_flags('g20')
    Fpit = FM.point_in_time(); NO, ND = newest_games(Dt)
    print('setup', f'{time.time() - t00:.0f}s', 'newest-games bins (offense, share of rows):',
          [round(float(((NO >= a) & (NO <= b)).mean()), 3) for a, b in BINS], flush=True)
    blocks = sorted({f.stem.split('_')[2]: int(f.stem.split('_')[1]) for f in OUT.glob('msb_*.npz')}.items()) + [('2026-10-28', 2027)]
    per = []; coefs = {}
    for b0, season in blocks:
        t0 = time.time(); cut = sp.dnum(b0)
        tr = np.flatnonzero((Dt.DAY < cut) & keep)
        te = np.flatnonzero((Dt.DAY >= cut) & (Dt.DAY < min(cut + 30, HOLD)) & keep)
        if len(te) < 1000:
            print(b0, 'skipped', len(te)); continue
        y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y); H = Dt.H[te]; yt = Dt.Y[te]
        th, _, b = fit(Dt, tr, y, m, cut)
        pb = b[0] + b[1] * H + th[Dt.O[te]].sum(1) + th[n + Dt.D[te]].sum(1)
        Ftr = Fpit[tr]; Fte = FM.rows_at(te, FM.table(cut)); mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
        th, g, b = fit(Dt, tr, y, m, cut, ((Ftr - mu) / sd).astype(np.float32), LAM)
        pf = b[0] + b[1] * H + th[Dt.O[te]].sum(1) + th[n + Dt.D[te]].sum(1) + ((Fte - mu) / sd) @ g
        coefs[b0] = (g / sd).round(3).tolist()
        per.append(dict(b0=b0, season=season, te=te, gi=Dt.GI[te], w=Dt.W[te], eb=(yt - pb) ** 2, ef=(yt - pf) ** 2, resid=yt - pb))
        print(b0, season, len(te), 'gain x1e6', round(float(np.sum(Dt.W[te] * ((yt - pb) ** 2 - (yt - pf) ** 2))) / 1e6, 3),
              'coef', coefs[b0], f'{time.time() - t0:.0f}s', flush=True)
    rng = np.random.default_rng(SEED); res = dict(lam_s=LAM, blocks=[p['b0'] for p in per], coef_per_block=coefs)

    # ---- 5a: SSE gain by season (game bootstrap)
    def gain(P):
        gi = np.concatenate([p['gi'] for p in P]); w = np.concatenate([p['w'] for p in P])
        eb = np.concatenate([p['eb'] for p in P]); ef = np.concatenate([p['ef'] for p in P])
        ug, inv = np.unique(gi, return_inverse=True); B = np.bincount(inv, w * eb, len(ug)); F = np.bincount(inv, w * ef, len(ug))
        bs = []
        for _ in range(2000):
            s = rng.integers(0, len(ug), len(ug)); bs.append((B[s].sum() - F[s].sum()) / B[s].sum())
        return dict(sse_gain_pct=round(100 * float((B.sum() - F.sum()) / B.sum()), 4), ci_pct=np.round(100 * np.percentile(bs, [2.5, 97.5]), 4).tolist(),
                    games=int(len(ug)), blocks=len(P))
    seasons = sorted({p['season'] for p in per})
    res['by_season'] = {int(s): gain([p for p in per if p['season'] == s]) for s in seasons}
    res['pooled_2023_2025'] = gain([p for p in per if p['season'] in (2023, 2024, 2025)])
    res['pooled_test_2023_2027'] = gain([p for p in per if p['season'] >= 2023])
    res['coef_mean_by_season'] = {int(s): np.mean([coefs[p['b0']] for p in per if p['season'] == s], 0).round(3).tolist() for s in seasons}

    # ---- 5b: familiarity distribution and season-only coefficients
    gseason = np.array([Dt.G[g]['season'] for g in Dt.gids]); seas_row = gseason[Dt.GI]
    res['familiarity_by_season'] = {}; res['season_only_coef'] = {}
    for s in sorted(set(seas_row.tolist())):
        r = np.flatnonzero((seas_row == s) & keep & (Dt.DAY < HOLD))
        if len(r) < 1000:
            continue
        F = Fpit[r, 0]; w = Dt.W[r]; o = np.argsort(F); c = np.cumsum(w[o]) / w.sum()
        res['familiarity_by_season'][str(s)] = dict(mean=round(float(np.average(F, weights=w)), 3),
            quartiles=[round(float(F[o][np.searchsorted(c, q)]), 3) for q in (.25, .5, .75)],
            share_poss_below_1=round(float(w[F < 1.0].sum() / w.sum()), 4))
        cut = int(Dt.DAY[r].max()) + 1; y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y)
        Fr = Fpit[r]; mu, sd = Fr.mean(0), Fr.std(0) + 1e-9
        _, g, _ = fit(Dt, r, y, m, cut, ((Fr - mu) / sd).astype(np.float32), LAM)
        res['season_only_coef'][str(s)] = (g / sd).round(3).tolist()
        print('season', s, res['familiarity_by_season'][str(s)], 'coef', res['season_only_coef'][str(s)], flush=True)

    # ---- 6: new arrivals
    T = [p for p in per if p['season'] not in TUNE_SEASONS and p['season'] >= 2023]
    te = np.concatenate([p['te'] for p in T]); gi = np.concatenate([p['gi'] for p in T]); w = np.concatenate([p['w'] for p in T])
    rs = np.concatenate([p['resid'] for p in T])
    for side, NG in (('offense', NO), ('defense', ND)):
        ng = NG[te]; masks = [(ng >= a) & (ng <= b) for a, b in BINS]
        out = game_boot(gi, w, rs, masks, rng, ref=4)
        res[f'arrivals_{side}'] = {nm: r for nm, r in zip(BIN_NAMES, out)}
        print(side, [(nm, r['mean'], r.get('minus_ref')) for nm, r in zip(BIN_NAMES, out)], flush=True)
    res['arrivals_poss_share'] = {nm: round(float(w[(NO[te] >= a) & (NO[te] <= b)].sum() / w.sum()), 4) for nm, (a, b) in zip(BIN_NAMES, BINS)}
    p0 = res['arrivals_offense']['1-5']['minus_ref']
    res['decision_arrival_lineups_underperform'] = bool(p0['ci'][1] < 0)
    if res['decision_arrival_lineups_underperform']:
        a = [res['arrivals_offense'][k]['minus_ref']['mean'] for k in ('1-5', '6-10', '11-20')]
        res['shrinks_with_games'] = bool(a[0] <= a[1] <= 0 and a[0] <= a[2] <= 0)
    json.dump(res, open(DST / 'fam_time.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ('coef_per_block', 'blocks')}, indent=1, default=float))


if __name__ == '__main__':
    main()
