"""FAMILIARITY_GAMES.md: step ("new lineup") vs smooth familiarity (possession level, garbage time excluded) and
game-level forecasts with a pregame expected familiarity term.
  python fam_newunit.py  ->  results/pop/fam_newunit.json      (PC)
"""
import json, time
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression

import ms_spm as sp
from ms_fix import FData
from pop_familiar import Fam, garbage_flags
from pop_synergy import fit, LAM_S, TUNE_SEASONS, OUT, DST

Q_STEP = 0.20


def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])


def boot_sse(per, arms, a, b, sel, rng):
    P = [p for p in per if p['season'] in sel]
    gi = np.concatenate([p['gi'] for p in P]); w = np.concatenate([p['w'] for p in P]); E = np.concatenate([p['E'] for p in P])
    ug, inv = np.unique(gi, return_inverse=True)
    ia, ib = arms.index(a), arms.index(b)
    Ga, Gb = np.bincount(inv, w * E[:, ia], len(ug)), np.bincount(inv, w * E[:, ib], len(ug))
    base = np.bincount(inv, w * E[:, 0], len(ug))
    bs = []
    for _ in range(2000):
        s = rng.integers(0, len(ug), len(ug)); bs.append((Gb[s].sum() - Ga[s].sum()) / base[s].sum())
    return dict(sse_gain_pct=round(100 * float((Gb.sum() - Ga.sum()) / base.sum()), 4),
                ci_pct=np.round(100 * np.percentile(bs, [2.5, 97.5]), 4).tolist(), games=int(len(ug)))


def main():
    t00 = time.time(); Dt = FData(); n = Dt.n; FM = Fam(Dt); G = Dt.G
    Fpit = FM.point_in_time(); keep = ~garbage_flags('g20')
    blocks = sorted({f.stem.split('_')[2]: int(f.stem.split('_')[1]) for f in OUT.glob('msb_*.npz')}.items())[::3]
    arms = ['base'] + [f'smooth_{l:g}' for l in LAM_S] + [f'step_{l:g}' for l in LAM_S]
    per, coefs, cache = [], defaultdict(dict), {}
    # ---------------- pass 1: possession level, garbage excluded
    for b0, season in blocks:
        t0 = time.time(); cut = sp.dnum(b0)
        tr = np.flatnonzero((Dt.DAY < cut) & keep); te = np.flatnonzero((Dt.DAY >= cut) & (Dt.DAY < cut + 30) & keep)
        if len(te) < 1000:
            continue
        y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y); tab = FM.table(cut)
        Ftr_raw = Fpit[tr]; Fte_raw = FM.rows_at(te, tab)
        c = np.array([wq(Ftr_raw[:, j], Dt.W[tr], Q_STEP) for j in (0, 1)])
        cache[b0] = dict(tab=tab, c=c, season=season)
        forms = {'smooth': (Ftr_raw, Fte_raw), 'step': ((Ftr_raw < c).astype(float), (Fte_raw < c).astype(float))}
        H = Dt.H[te]; pred = {}
        th, _, b = fit(Dt, tr, y, m, cut)
        pred['base'] = b[0] + b[1] * H + th[Dt.O[te]].sum(1) + th[n + Dt.D[te]].sum(1)
        for form, (A, B) in forms.items():
            mu, sd = A.mean(0), A.std(0) + 1e-9
            As = ((A - mu) / sd).astype(np.float32); Bs = (B - mu) / sd
            for l in LAM_S:
                th, g, b = fit(Dt, tr, y, m, cut, As, l); k = f'{form}_{l:g}'
                pred[k] = b[0] + b[1] * H + th[Dt.O[te]].sum(1) + th[n + Dt.D[te]].sum(1) + Bs @ g
                coefs[k][b0] = (g / sd).tolist()
        yt = Dt.Y[te]; E = np.column_stack([(yt - pred[a]) ** 2 for a in arms])
        per.append(dict(b0=b0, season=season, gi=Dt.GI[te], w=Dt.W[te], E=E))
        print('p1', b0, season, 'cut', c.round(2), 'step coef', coefs[f'step_{LAM_S[0]:g}'][b0], f'{time.time() - t0:.0f}s', flush=True)
    rng = np.random.default_rng(0); res = dict(step_quantile=Q_STEP)
    tune = {a: boot_sse(per, arms, a, 'base', TUNE_SEASONS, rng) for a in arms if a != 'base'}
    chosen = {f: max((a for a in arms if a.startswith(f)), key=lambda a: tune[a]['sse_gain_pct']) for f in ('smooth', 'step')}
    test_s = {p['season'] for p in per} - TUNE_SEASONS
    res['possession'] = dict(tune=tune, chosen=chosen,
                             smooth_vs_base=boot_sse(per, arms, chosen['smooth'], 'base', test_s, rng),
                             step_vs_base=boot_sse(per, arms, chosen['step'], 'base', test_s, rng),
                             step_minus_smooth=boot_sse(per, arms, chosen['step'], chosen['smooth'], test_s, rng),
                             by_season={int(s): dict(step=boot_sse(per, arms, chosen['step'], 'base', {s}, rng),
                                                     smooth=boot_sse(per, arms, chosen['smooth'], 'base', {s}, rng)) for s in sorted(test_s)},
                             coefs={f: coefs[chosen[f]] for f in chosen}, step_cutoffs={b: cache[b]['c'].tolist() for b in cache})
    d = res['possession']['step_minus_smooth']['ci_pct']
    res['possession']['decision_form'] = 'step better' if d[0] > 0 else 'smooth better' if d[1] < 0 else 'equivalent'
    res['possession']['decision_step_works'] = bool(res['possession']['step_vs_base']['ci_pct'][0] > 0)
    print(json.dumps({k: v for k, v in res['possession'].items() if k in ('chosen', 'smooth_vs_base', 'step_vs_base', 'step_minus_smooth', 'decision_form')}), flush=True)

    # ---------------- pass 2: game level, all rows
    lam = {f: float(chosen[f].split('_')[1]) for f in chosen}
    team_games = defaultdict(list)                        # team -> [(day, gi)]
    for gi in range(len(Dt.gids)):
        r = Dt.rows_of[gi]
        if r:
            for t in {Dt.off_team[r[0]], Dt.def_team[r[0]]}:
                team_games[t].append((Dt.DAY[r[0]], gi))
    for t in team_games:
        team_games[t].sort()
    games = []
    for b0, season in blocks:
        if b0 not in cache:
            continue
        t0 = time.time(); cut = sp.dnum(b0); tab, c = cache[b0]['tab'], cache[b0]['c']
        tr = np.flatnonzero(Dt.DAY < cut)
        y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y)
        gis = sorted({int(Dt.GI[i]) for i in np.flatnonzero((Dt.DAY >= cut) & (Dt.DAY < cut + 30))})
        th0, _, b_0 = fit(Dt, tr, y, m, cut)
        fits = {}
        for form in ('smooth', 'step'):
            A = Fpit[tr] if form == 'smooth' else (Fpit[tr] < c).astype(float)
            mu, sd = A.mean(0), A.std(0) + 1e-9
            th, g, b = fit(Dt, tr, y, m, cut, ((A - mu) / sd).astype(np.float32), lam[form])
            fits[form] = (th, g / sd, b, mu)          # coefficient per raw unit; centre handled by intercept refit
        exp_cache = {}

        def expected(t, day, side):
            key = (t, day, side)
            if key not in exp_cache:
                prev = [gi for d_, gi in team_games[t] if d_ < day][-10:]
                rows = [i for gi in prev for i in Dt.rows_of[gi] if (Dt.off_team[i] if side == 0 else Dt.def_team[i]) == t]
                if rows:
                    rows = np.array(rows); v = FM.rows_at(rows, tab)[:, side]; w = Dt.W[rows]
                    exp_cache[key] = (float((w * v).sum() / w.sum()), float((w * (v < c[side])).sum() / w.sum()))
                else:
                    exp_cache[key] = (np.nan, np.nan)
            return exp_cache[key]
        for gi in gis:
            r = np.array(Dt.rows_of[gi]); sgn = np.where(Dt.H[r] == 1, 1, -1); w = Dt.W[r]; day = Dt.DAY[r[0]]
            base_r = b_0[0] + b_0[1] * Dt.H[r] + th0[Dt.O[r]].sum(1) + th0[n + Dt.D[r]].sum(1)
            rec = dict(gi=gi, season=season, base=float(np.sum(sgn * w * base_r / 100)))
            Freal = FM.rows_at(r, tab)
            for form, (th, g, b, mu) in fits.items():
                core = b[0] + b[1] * Dt.H[r] + th[Dt.O[r]].sum(1) + th[n + Dt.D[r]].sum(1) - mu @ g
                Fr = Freal if form == 'smooth' else (Freal < c).astype(float)
                rec[f'{form}_R'] = float(np.sum(sgn * w * (core + Fr @ g) / 100))
                Fp = np.array([[expected(Dt.off_team[i], day, 0)[form == 'step'], expected(Dt.def_team[i], day, 1)[form == 'step']] for i in r])
                rec[f'{form}_P'] = float(np.sum(sgn * w * (core + np.nan_to_num(Fp, nan=0.0) @ g) / 100)) if not np.isnan(Fp).all() else np.nan
                rec['p_missing'] = bool(np.isnan(Fp).any())
            fin = G[Dt.gids[gi]]['final']; rec['margin'] = fin[0] - fin[1]; rec['win'] = int(fin[0] > fin[1])
            games.append(rec)
        print('p2', b0, season, len(gis), 'games', f'{time.time() - t0:.0f}s', flush=True)
    import pandas as pd
    Gm = pd.DataFrame(games); Gm = Gm[~Gm.p_missing & Gm.notna().all(1)].reset_index(drop=True)
    tu = Gm.season.isin(TUNE_SEASONS); te = ~tu
    garms = ['base', 'smooth_R', 'smooth_P', 'step_R', 'step_P']; LL = {}
    for a in garms:
        cal = LogisticRegression(C=1e4).fit(Gm.loc[tu, [a]].values, Gm.loc[tu, 'win'].values)
        p = cal.predict_proba(Gm.loc[te, [a]].values)[:, 1]; yv = Gm.loc[te, 'win'].values
        LL[a] = -(yv * np.log(np.clip(p, 1e-9, 1)) + (1 - yv) * np.log(np.clip(1 - p, 1e-9, 1)))
    AE = {a: np.abs(Gm.loc[te, a].values - Gm.loc[te, 'margin'].values) for a in garms}

    def bd(x):
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        return dict(mean=round(float(x.mean()), 5), ci=np.percentile(bs, [2.5, 97.5]).round(5).tolist())
    res['games'] = dict(n_tune=int(tu.sum()), n_test=int(te.sum()), dropped_missing=int(len(games) - len(Gm)),
                        corr_pred_actual_base=round(float(np.corrcoef(Gm.base, Gm.margin)[0, 1]), 3),
                        log_loss={a: round(float(LL[a].mean()), 5) for a in garms}, margin_mae={a: round(float(AE[a].mean()), 4) for a in garms},
                        log_loss_minus_base={a: bd(LL[a] - LL['base']) for a in garms if a != 'base'},
                        margin_mae_minus_base={a: bd(AE[a] - AE['base']) for a in garms if a != 'base'})
    res['games']['decision_familiarity_improves_games'] = bool(res['games']['log_loss_minus_base']['smooth_P']['ci'][1] < 0)
    json.dump(res, open(DST / 'fam_newunit.json', 'w'), indent=1, default=float)
    print(json.dumps(res['games'], indent=1, default=float))


if __name__ == '__main__':
    main()
