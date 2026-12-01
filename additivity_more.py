"""How additive is basketball? Part 4: the follow-up questions (Dec 2026).

Builds on additivity_deep.py (explicit skill x skill pair terms, 10 skills, on additive-ridge residuals). Stages:
  points     Q1/Q12/Q13  compose the six mechanism predictions into points per possession (mapping fitted on training
                         rows); score vs additive composition and a direct additive points ridge, per stint and per
                         game margin (actual lineups). Test subsets: playoffs, clutch, rows with a recent mover.
  context    Q4/Q6       additive base with game-context covariates (score margin, garbage time, clutch, period, stint
                         length, lineup time on court, back-to-backs, playoffs); do the pair terms survive?
  shape      Q7/Q9       threshold counts (players above / below 1 SD per skill) vs and on top of pair terms; pair
                         terms without 3P% / without 3PA volume.
  eras       Q11         single-season fits 2020-2026: key pair terms by season, game-bootstrap SE.
  transition Q10         ms3 stints: shots split by seconds since the team gained the ball (<= 8 s = early).
  lineups    Q2/Q3/Q14   coefficients at the current cut; every 5-man combo of each team's top 10: fit spread in
                         points per 100; do coaches play good-fit units more than exposure predicts; player x team fit.
  replace    Q15         when a regular starter sits: is his replacement chosen by fit, similarity or quality?
  boris      Q8          skills vs BORIS role mixes as the interaction basis: train 2025-26, test 2026-27 to date.
  tracking   Q5/Q9/Q16   tracked half-court possessions: do the pair terms predict measured paint crowding, spacing,
                         defensive paint packing and defender distance; gravity of 3P% vs 3PA.
Output: results/pop/more_{stage}.json        python additivity_more.py STAGE [every]   (PC, CPU)
"""
import json, pickle, sys, time
from collections import defaultdict, Counter
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

import ms_spm as sp
import pop_synergy as ps
import possession_additivity as pa
import additivity_deep as ad
from masked_paths import ROOT

DST = ROOT / 'results/pop'
MECH = ['tov', 'ft', 'rim', 'three', 'oreb', 'efg']
LAM = dict(tov=3.0, ft=3.0, rim=3.0, three=3.0, oreb=0.3, efg=3.0)     # chosen on the tuning seasons in Part 3
RIDGE_LAM = 1000.0
GAMES_FILES = [r'C:\Users\LukeB\dev\groupWAR\v3\data\nba\games.parquet'] + \
              [str(ROOT / f'results/latent/games_{t}.parquet') for t in ('2325', '2526', '2627')]
K = len(ad.SKILLS10); NO = K * (K + 1) // 2


# ----------------------------------------------------------------------------------------------------------- data
def teams_by_game():
    T = {}
    for f in GAMES_FILES:
        g = pd.read_parquet(f).drop_duplicates('game_id')
        for r in g.itertuples():
            T[str(r.game_id).zfill(10)] = (int(r.team_id_home), int(r.team_id_away), str(r.game_date)[:10])
    return T


def build(pix, files=pa.FILES, early_cut=None):
    """pa.build plus context, teams, points; with early_cut, shot mechanisms split into early / half-court."""
    TG = teams_by_game()
    team_dates = defaultdict(set)
    for gid, (h, a, d) in TG.items():
        team_dates[h].add(sp.dnum(d)); team_dates[a].add(sp.dnum(d))
    rows = defaultdict(list)
    gix = {}
    for f in files:
        d = pickle.load(open(pa.OUT / f, 'rb'))
        by_game = defaultdict(list)
        for s in d['stints']:
            by_game[s['game_id']].append(s)
        for gid, sts in by_game.items():
            g = d['games'].get(gid)
            if g is None or str(gid).zfill(10) not in TG:
                continue
            dy = sp.dnum(g['date']); th, ta, _ = TG[str(gid).zfill(10)]
            run = {}; prev_on = set(); prev_t1 = None
            for s in sorted(sts, key=lambda x: x['t0']):
                on = set(s['lineup'][0]) | set(s['lineup'][1])
                for p in on:
                    if not (p in prev_on and prev_t1 == s['t0']):
                        run[p] = s['t0']
                prev_on, prev_t1 = on, s['t1']
                for k in (0, 1):
                    off, de = s['lineup'][k], s['lineup'][1 - k]
                    if len(off) != 5 or len(de) != 5 or any(p not in pix for p in off + de):
                        continue
                    poss = s['poss_team'][k]; fga = s['fga'][k]
                    if poss <= 0:
                        continue
                    shots = s.get('shots', ([], []))[k]
                    fgm = sum(sh[3] for sh in shots)
                    rim = sum(1 for sh in shots if sh[1] <= 4 and not sh[2])
                    vals = dict(tov=(s['tov'][k], poss), ft=(0.44 * s['fta'][k], poss), rim=(rim, fga),
                                three=(s['fg3a'][k], fga), oreb=(s['oreb'][k], fga - fgm),
                                efg=(fgm + 0.5 * s['fg3m'][k], fga))
                    if early_cut is not None:
                        for tag, sel in (('tr', lambda sh: sh[5] <= early_cut), ('hc', lambda sh: sh[5] > early_cut)):
                            ss = [sh for sh in shots if len(sh) > 5 and sel(sh)]
                            n_ = len(ss)
                            vals[f'rim_{tag}'] = (sum(1 for sh in ss if sh[1] <= 4 and not sh[2]), n_)
                            vals[f'three_{tag}'] = (sum(sh[2] for sh in ss), n_)
                            vals[f'efg_{tag}'] = (sum(sh[3] * (1 + 0.5 * sh[2]) for sh in ss), n_)
                    sc_off = s['score0'][1] if k == 0 else s['score0'][0]   # score0 is (visitor, home)
                    sc_def = s['score0'][0] if k == 0 else s['score0'][1]
                    tm_o, tm_d = (th, ta) if k == 0 else (ta, th)
                    rows['O'].append([pix[p] for p in off]); rows['D'].append([pix[p] for p in de])
                    rows['H'].append(1 - k); rows['DAY'].append(dy); rows['GI'].append(gix.setdefault(gid, len(gix)))
                    rows['fgm'].append(fgm); rows['fg3m'].append(s['fg3m'][k])
                    rows['pts'].append(s['pts'][k]); rows['poss'].append(poss)
                    rows['margin'].append(sc_off - sc_def); rows['t0'].append(s['t0']); rows['dur'].append(s['t1'] - s['t0'])
                    rows['ontime'].append(np.mean([s['t0'] - run[p] for p in off + de]))
                    rows['b2b_o'].append(int(dy - 1 in team_dates[tm_o])); rows['b2b_d'].append(int(dy - 1 in team_dates[tm_d]))
                    rows['playoff'].append(int(g['playoff'])); rows['season'].append(int(g['season']))
                    rows['team_o'].append(tm_o); rows['team_d'].append(tm_d)
                    for m, (a, b) in vals.items():
                        rows['num_' + m].append(a); rows['den_' + m].append(b)
    R = {k: np.array(v, np.int32 if k in ('O', 'D') else float) for k, v in rows.items()}
    R['GI'] = R['GI'].astype(int); R['DAY'] = R['DAY'].astype(int)
    R['gids'] = {i: g for g, i in gix.items()}
    return R


def context(R, r):
    m = R['margin'][r]; per4 = R['t0'][r] >= 2160; ot = R['t0'][r] >= 2880
    left = np.where(ot, 2880 + 300 * np.ceil((R['t0'][r] - 2879) / 300) - R['t0'][r], 2880 - R['t0'][r])
    garbage = per4 & (np.abs(m) >= 20)
    clutch = per4 & (left <= 300) & (np.abs(m) <= 5)
    return np.column_stack([np.clip(m, -30, 30) / 10, garbage, clutch, per4, ot, np.log1p(R['dur'][r]) - 4,
                            R['ontime'][r] / 300, R['b2b_o'][r], R['b2b_d'][r], R['playoff'][r]])


CTX_NAMES = ['margin_per10', 'garbage', 'clutch', 'q4', 'ot', 'log_dur', 'ontime_5min', 'b2b_off', 'b2b_def', 'playoff']


def ridgeC(R, rows, y, w, lam, n, C=None):
    """pa.ridge with optional dense covariates (lightly penalised via the SC scaling)."""
    m = len(rows)
    cols = np.concatenate([R['O'][rows], R['D'][rows] + n], 1)
    X = csr_matrix((np.ones(m * 10), (np.repeat(np.arange(m), 10), cols.ravel())), shape=(m, 2 * n))
    sw = np.sqrt(w)
    base = [np.ones(m), R['H'][rows]] + ([] if C is None else list(C.T))
    Cm = np.column_stack(base) * sp.SC * sw[:, None]
    A = hstack([csr_matrix(X.multiply(sw[:, None])), csr_matrix(Cm)]).tocsr()
    sol = lsqr(A, sw * y, damp=np.sqrt(lam), atol=1e-7, btol=1e-7, iter_lim=2000)[0]
    th, b = sol[:2 * n], sol[2 * n:] * sp.SC

    def f(r, Cr=None):
        out = b[0] + b[1] * R['H'][r] + th[R['O'][r]].sum(1) + th[n + R['D'][r]].sum(1)
        if Cr is not None:
            out = out + Cr @ b[2:]
        return out
    f.theta, f.b = th, b
    return f


def rate(R, mech):
    den, num = R['den_' + mech], R['num_' + mech]
    ok = den > 0
    return np.where(ok, num / np.where(ok, den, 1), 0), den, ok


def dec(R, w, r, cut):
    return w[r] * 0.5 ** ((cut - R['DAY'][r]) / sp.HL)


def blocks(every):
    return sorted({f.stem.split('_')[2]: int(f.stem.split('_')[1]) for f in pa.OUT.glob('msb_*.npz')}.items())[::every]


def boot(gi, w, E, nb=2000):
    """E: rows x arms squared errors (arm 0 = reference). Returns gain % and CI per arm vs arm 0."""
    ug, inv = np.unique(gi, return_inverse=True)
    G = np.stack([np.bincount(inv, w * E[:, j], len(ug)) for j in range(E.shape[1])], 1)
    tot = G.sum(0); rng = np.random.default_rng(0)
    bs = np.array([G[rng.integers(0, len(ug), len(ug))].sum(0) for _ in range(nb)])
    out = []
    for j in range(1, E.shape[1]):
        rel = (bs[:, 0] - bs[:, j]) / bs[:, 0]
        out.append(dict(gain_pct=round(100 * float((tot[0] - tot[j]) / tot[0]), 4),
                        ci=np.round(100 * np.percentile(rel, [2.5, 97.5]), 4).tolist()))
    return out


def fit_block(R, Z, cut, mechs=MECH, C_all=None, extra=None):
    """Per mechanism: additive ridge (optionally with context) on rows before cut and pair10 coefficients on its
    residuals (last 3 seasons). Returns dict mech -> (base predictor, pair coef)."""
    out = {}
    for mech in mechs:
        y, den, ok = rate(R, mech)
        tr = np.flatnonzero(ok & (R['DAY'] < cut))
        w = dec(R, den, tr, cut)
        Ct = None if C_all is None else C_all[tr]
        base = ridgeC(R, tr, y[tr], w, RIDGE_LAM, len(Z), Ct)
        rr = np.flatnonzero(ok & (R['DAY'] < cut) & (R['DAY'] >= cut - pa.TRAIN_DAYS))
        res = y[rr] - base(rr, None if C_all is None else C_all[rr])
        F = ad.feats(Z, R['O'][rr], R['D'][rr], ('off', 'def', 'cross'))
        if extra is not None:
            F = np.concatenate([F, extra(rr)], 1)
        c = ad.wridge(F, res, dec(R, den, rr, cut), [LAM[mech.split('_')[0]]])[LAM[mech.split('_')[0]]]
        out[mech] = (base, c)
    return out


def pair_pred(Z, O, D, c):
    return ad.feats(Z, O, D, ('off', 'def', 'cross')) @ c[:2 * NO + K * K]


# --------------------------------------------------------------------------------------------------------- stages
def stage_points(Dt, R, every):
    """Q1 (+Q12 playoffs, clutch; Q13 movers)."""
    SE = ad.shooting_events(Dt.pix); n = Dt.n
    yP = R['pts'] / R['poss']; wP = R['poss']
    per = []
    for b0, season in blocks(every):
        t0 = time.time(); cut = sp.dnum(b0)
        te = np.flatnonzero((R['DAY'] >= cut) & (R['DAY'] < cut + 30))
        if len(te) < 500:
            continue
        Z = ad.skills10(Dt, SE, cut)
        fits = fit_block(R, Z, cut)
        rr = np.flatnonzero((R['DAY'] < cut) & (R['DAY'] >= cut - pa.TRAIN_DAYS))
        def mech_preds(r, with_fit):
            cols = []
            for m in MECH:
                base, c = fits[m]
                p = base(r)
                if with_fit:
                    p = p + pair_pred(Z, R['O'][r], R['D'][r], c)
                cols.append(p)
            return np.column_stack([np.ones(len(r))] + cols)
        out = {}
        for tag, wf in (('add', False), ('fit', True)):
            Xtr = mech_preds(rr, wf); ww = dec(R, wP, rr, cut)
            beta = np.linalg.lstsq(Xtr * np.sqrt(ww)[:, None], yP[rr] * np.sqrt(ww), rcond=None)[0]
            out[tag] = mech_preds(te, wf) @ beta
        trP = np.flatnonzero(R['DAY'] < cut)
        direct = ridgeC(R, trP, yP[trP], dec(R, wP, trP, cut), RIDGE_LAM, n)
        out['direct'] = direct(te)
        out['direct_fit'] = out['direct'] + (out['fit'] - out['add'])     # DUNCAN-style points + composed fit delta
        # movers: offensive player whose team now differs from his main team over the prior year
        prior = np.flatnonzero((R['DAY'] < cut) & (R['DAY'] >= cut - 365))
        cnt = defaultdict(Counter)
        for r in prior:
            for p in R['O'][r]:
                cnt[p][R['team_o'][r]] += R['poss'][r]
        main_t = {p: c.most_common(1)[0][0] for p, c in cnt.items()}
        mover = np.array([any(main_t.get(p, R['team_o'][r]) != R['team_o'][r] for p in R['O'][r]) for r in te])
        per0 = R['t0'][te] >= 2160
        clutch = per0 & (2880 - R['t0'][te] <= 300) & (np.abs(R['margin'][te]) <= 5)
        per.append(dict(season=season, te=te, pred=out, mover=mover, clutch=clutch))
        print('points', b0, season, f'{time.time() - t0:.0f}s', flush=True)
    test = [p for p in per if p['season'] not in ps.TUNE_SEASONS]
    te = np.concatenate([p['te'] for p in test])
    P = {k: np.concatenate([p['pred'][k] for p in test]) for k in ('direct', 'add', 'fit', 'direct_fit')}
    msk = dict(all=np.ones(len(te), bool), playoff=R['playoff'][te] == 1, regular=R['playoff'][te] == 0,
               clutch=np.concatenate([p['clutch'] for p in test]), mover=np.concatenate([p['mover'] for p in test]))
    msk['non_mover'] = ~msk['mover']
    res = {}
    for k, mk in msk.items():
        r = te[mk]
        E = np.column_stack([(yP[r] - P[a][mk]) ** 2 for a in ('add', 'fit', 'direct')])
        g = boot(R['GI'][r], wP[r], E)
        E2 = np.column_stack([(yP[r] - P[a][mk]) ** 2 for a in ('direct', 'fit')])
        E3 = np.column_stack([(yP[r] - P[a][mk]) ** 2 for a in ('direct', 'direct_fit')])
        res[k] = dict(rows=int(mk.sum()), fit_vs_additive_composed=g[0], direct_vs_additive_composed=g[1],
                      fit_vs_direct=boot(R['GI'][r], wP[r], E2)[0], direct_plus_fit_vs_direct=boot(R['GI'][r], wP[r], E3)[0])
    # game level: margin over the test stints of each game, actual lineups (home minus away points)
    gi = R['GI'][te]; sgn = np.where(R['H'][te] == 1, 1.0, -1.0)
    actual = np.bincount(np.unique(gi, return_inverse=True)[1], sgn * R['pts'][te])
    ug, inv = np.unique(gi, return_inverse=True)
    gp = {a: np.bincount(inv, sgn * P[a] * R['poss'][te]) for a in P}
    E = np.column_stack([(actual - gp[a]) ** 2 for a in ('direct', 'add', 'fit', 'direct_fit')])
    gres = boot(ug, np.ones(len(ug)), E)
    res['game_margin'] = dict(games=int(len(ug)), rmse={a: float(np.sqrt(np.mean((actual - gp[a]) ** 2))) for a in gp},
                              additive_composed_vs_direct=gres[0], fit_composed_vs_direct=gres[1],
                              direct_plus_fit_vs_direct=gres[2])
    return res


def stage_context(Dt, R, every):
    """Q4/Q6: do pair-term gains and coefficients survive game-context controls?"""
    SE = ad.shooting_events(Dt.pix); n = Dt.n
    C_all = context(R, np.arange(len(R['H'])))
    per = {m: [] for m in MECH}; coefs = {m: [] for m in MECH}
    for b0, season in blocks(every):
        t0 = time.time(); cut = sp.dnum(b0)
        Z = ad.skills10(Dt, SE, cut)
        f0 = fit_block(R, Z, cut); f1 = fit_block(R, Z, cut, C_all=C_all)
        for m in MECH:
            y, den, ok = rate(R, m)
            te = np.flatnonzero(ok & (R['DAY'] >= cut) & (R['DAY'] < cut + 30))
            if len(te) < 500:
                continue
            (b_0, c0), (b_1, c1) = f0[m], f1[m]
            pp0 = pair_pred(Z, R['O'][te], R['D'][te], c0); pp1 = pair_pred(Z, R['O'][te], R['D'][te], c1)
            p = [b_0(te), b_0(te) + pp0, b_1(te, C_all[te]), b_1(te, C_all[te]) + pp1]
            per[m].append(dict(season=season, te=te, E=np.column_stack([(y[te] - q) ** 2 for q in p])))
            coefs[m].append(dict(season=season, c0=c0, c1=c1, ctx=b_1.b[2:].tolist()))
        print('context', b0, season, f'{time.time() - t0:.0f}s', flush=True)
    res = {}
    for m in MECH:
        P = [p for p in per[m] if p['season'] not in ps.TUNE_SEASONS]
        if not P:
            continue
        te = np.concatenate([p['te'] for p in P]); E = np.concatenate([p['E'] for p in P])
        y, den, _ = rate(R, m)
        g_no = boot(R['GI'][te], den[te], E[:, [0, 1]])[0]
        g_ctx = boot(R['GI'][te], den[te], E[:, [2, 3]])[0]
        ctx_only = boot(R['GI'][te], den[te], E[:, [0, 2]])[0]
        C = [c for c in coefs[m] if c['season'] not in ps.TUNE_SEASONS]
        corr = float(np.mean([np.corrcoef(c['c0'], c['c1'])[0, 1] for c in C]))
        shrink = float(np.mean([np.linalg.norm(c['c1']) / np.linalg.norm(c['c0']) for c in C]))
        ctx = np.mean([c['ctx'] for c in C], 0)
        res[m] = dict(pair_gain_no_context=g_no, pair_gain_with_context=g_ctx, context_gain=ctx_only,
                      coef_corr_with_vs_without=corr, coef_norm_ratio=shrink,
                      context_effects=dict(zip(CTX_NAMES, ctx.tolist())))
        print(m, res[m], flush=True)
    return res


SHAPE_SK = ['fg3a', 'fg3_pct', 'rim', 'usage', 'ast', 'oreb', 'dreb', 'blk']


def count_feats(Z, O, D):
    ix = [ad.SKILLS10.index(s) for s in SHAPE_SK]
    F = []
    for U in (O, D):
        Zu = Z[U][:, :, ix]
        for sgn in (1, -1):
            cnt = (sgn * Zu > 1).sum(1)                         # rows x skills
            for k in (2, 3):
                F.append((cnt >= k).astype(float))
    return np.concatenate(F, 1)


def stage_shape(Dt, R, every):
    """Q7 thresholds vs pairs; Q9 3P% vs 3PA volume."""
    SE = ad.shooting_events(Dt.pix); n = Dt.n
    i3, ip = ad.SKILLS10.index('fg3a'), ad.SKILLS10.index('fg3_pct')
    arms = ['pairs', 'counts', 'pairs+counts', 'pairs_no3pct', 'pairs_no3pa']
    per = {m: [] for m in MECH}; cc = {m: [] for m in MECH}
    for b0, season in blocks(every):
        t0 = time.time(); cut = sp.dnum(b0)
        Z = ad.skills10(Dt, SE, cut)
        Zn3p = Z.copy(); Zn3p[:, ip] = 0; Zn3a = Z.copy(); Zn3a[:, i3] = 0
        for m in MECH:
            y, den, ok = rate(R, m)
            tr = np.flatnonzero(ok & (R['DAY'] < cut)); te = np.flatnonzero(ok & (R['DAY'] >= cut) & (R['DAY'] < cut + 30))
            if len(te) < 500:
                continue
            base = ridgeC(R, tr, y[tr], dec(R, den, tr, cut), RIDGE_LAM, n)
            rr = tr[R['DAY'][tr] >= cut - pa.TRAIN_DAYS]; res_, wr = y[rr] - base(rr), dec(R, den, rr, cut)
            lam = LAM[m]
            def fe(arm, r):
                if arm == 'counts':
                    return count_feats(Z, R['O'][r], R['D'][r])
                if arm == 'pairs+counts':
                    return np.concatenate([ad.feats(Z, R['O'][r], R['D'][r], ('off', 'def', 'cross')), count_feats(Z, R['O'][r], R['D'][r])], 1)
                ZZ = dict(pairs=Z, pairs_no3pct=Zn3p, pairs_no3pa=Zn3a)[arm]
                return ad.feats(ZZ, R['O'][r], R['D'][r], ('off', 'def', 'cross'))
            pred = [base(te)]
            for arm in arms:
                c = ad.wridge(fe(arm, rr), res_, wr, [lam])[lam]
                pred.append(base(te) + fe(arm, te) @ c)
                if arm == 'pairs+counts':
                    cc[m].append(dict(season=season, c=c[-count_feats(Z, R['O'][:1], R['D'][:1]).shape[1]:].tolist()))
            per[m].append(dict(season=season, te=te, E=np.column_stack([(y[te] - q) ** 2 for q in pred])))
        print('shape', b0, season, f'{time.time() - t0:.0f}s', flush=True)
    names = [f'{side}_{"hi" if sgn > 0 else "lo"}_{s}_ge{k}' for side in ('off', 'def') for sgn in (1, -1) for k in (2, 3) for s in SHAPE_SK]
    # count_feats order: side, sign, k, skill
    res = {}
    for m in MECH:
        P = [p for p in per[m] if p['season'] not in ps.TUNE_SEASONS]
        if not P:
            continue
        te = np.concatenate([p['te'] for p in P]); E = np.concatenate([p['E'] for p in P])
        y, den, _ = rate(R, m)
        g = boot(R['GI'][te], den[te], E)
        out = {a: g[i] for i, a in enumerate(arms)}
        out['counts_on_top_of_pairs'] = boot(R['GI'][te], den[te], E[:, [1, 3]])[0]
        C = np.array([c['c'] for c in cc[m] if c['season'] not in ps.TUNE_SEASONS])
        mu, sd = C.mean(0), C.std(0)
        top = sorted(range(len(mu)), key=lambda j: -abs(mu[j]))[:10]
        out['top_count_terms'] = [dict(term=names[j], effect_pp=round(100 * float(mu[j]), 3),
                                       block_sd_pp=round(100 * float(sd[j]), 3)) for j in top]
        res[m] = out
        print(m, {a: out[a]['gain_pct'] for a in arms}, flush=True)
    return res


KEY_TERMS = [('oreb', 'off', 'oreb', 'oreb'), ('rim', 'off', 'rim', 'rim'), ('efg', 'off', 'usage', 'usage'),
             ('efg', 'off', 'ast', 'ast'), ('rim', 'off', 'rim', 'fg3_pct'), ('rim', 'off', 'rim', 'fg3a'),
             ('three', 'off', 'fg3a', 'fg3a'), ('efg', 'off', 'fg3_pct', 'fg3_pct'), ('oreb', 'def', 'dreb', 'dreb'),
             ('tov', 'off', 'usage', 'usage'), ('ft', 'off', 'usage', 'usage'), ('three', 'off', 'rim', 'rim')]


def stage_eras(Dt, R, every):
    """Q11: one season at a time (in-sample, descriptive), key pair terms with game-bootstrap SE."""
    SE = ad.shooting_events(Dt.pix); n = Dt.n
    seasons = sorted(set(R['season'].astype(int)))
    res = {}
    for s in seasons:
        rows_s = np.flatnonzero(R['season'] == s)
        if len(rows_s) < 20000:
            continue
        start = int(R['DAY'][rows_s].min())
        first = start <= int(R['DAY'].min()) + 30          # no earlier data: skills from mid-season (noted in output)
        Z = ad.skills10(Dt, SE, start + 150 if first else start)
        out = {}
        for m in sorted({t[0] for t in KEY_TERMS}):
            y, den, ok = rate(R, m)
            r = rows_s[ok[rows_s]]
            base = ridgeC(R, r, y[r], den[r], RIDGE_LAM, n)
            F = ad.feats(Z, R['O'][r], R['D'][r], ('off', 'def', 'cross')); res_ = y[r] - base(r)
            c = ad.wridge(F, res_, den[r], [LAM[m]])[LAM[m]]
            ug, inv = np.unique(R['GI'][r], return_inverse=True); rng = np.random.default_rng(0)
            cs = []
            for _ in range(30):
                gsel = rng.integers(0, len(ug), len(ug)); wb = np.bincount(gsel, minlength=len(ug))[inv].astype(float)
                cs.append(ad.wridge(F, res_, den[r] * wb, [LAM[m]])[LAM[m]])
            cs = np.array(cs)
            for (mm, kind, a, b) in KEY_TERMS:
                if mm != m:
                    continue
                i, j = sorted((ad.SKILLS10.index(a), ad.SKILLS10.index(b)))
                Bs = [ad.to_B(x[:NO] if kind == 'off' else x[NO:2 * NO], K)[i, j] for x in cs]
                B0 = ad.to_B(c[:NO] if kind == 'off' else c[NO:2 * NO], K)[i, j]
                out[f'{m}:{kind}:{a}x{b}'] = dict(effect_pp=round(100 * float(B0), 4), se_pp=round(100 * float(np.std(Bs)), 4))
        out['skills_from_midseason'] = bool(first)
        res[int(s)] = out
        print('eras', s, out, flush=True)
    return res


def stage_transition(Dt, R, every):
    """Q10: pair-term gains for early-offense (<= 8 s after gaining the ball) vs half-court shots."""
    SE = ad.shooting_events(Dt.pix); n = Dt.n
    mechs = [f'{m}_{t}' for m in ('rim', 'three', 'efg') for t in ('tr', 'hc')]
    per = {m: [] for m in mechs}
    for b0, season in blocks(every):
        t0 = time.time(); cut = sp.dnum(b0)
        Z = ad.skills10(Dt, SE, cut)
        fits = fit_block(R, Z, cut, mechs=mechs)
        for m in mechs:
            y, den, ok = rate(R, m)
            te = np.flatnonzero(ok & (R['DAY'] >= cut) & (R['DAY'] < cut + 30))
            if len(te) < 300:
                continue
            base, c = fits[m]
            p0 = base(te); p1 = p0 + pair_pred(Z, R['O'][te], R['D'][te], c)
            per[m].append(dict(season=season, te=te, E=np.column_stack([(y[te] - p0) ** 2, (y[te] - p1) ** 2]),
                               fitvar=float(np.average((p1 - p0) ** 2, weights=den[te]))))
        print('transition', b0, season, f'{time.time() - t0:.0f}s', flush=True)
    res = {}
    for m in mechs:
        P = [p for p in per[m] if p['season'] not in ps.TUNE_SEASONS]
        if not P:
            continue
        te = np.concatenate([p['te'] for p in P]); E = np.concatenate([p['E'] for p in P])
        y, den, _ = rate(R, m)
        g = boot(R['GI'][te], den[te], E)[0]
        # explained variance per trial: SSE reduction / total trials (comparable across splits)
        g['sse_reduction_per_trial'] = float((E[:, 0] - E[:, 1]) @ den[te] / den[te].sum())
        g['trials'] = float(den[te].sum()); g['rate'] = float(np.average(y[te], weights=den[te]))
        g['fit_sd_pp'] = round(100 * float(np.sqrt(np.mean([p['fitvar'] for p in P]))), 3)
        res[m] = g
        print(m, g, flush=True)
    return res


def compose_beta(R, fits, Z, cut):
    """points per possession ~ mechanism rates (fit-adjusted predictions on training rows)."""
    rr = np.flatnonzero((R['DAY'] < cut) & (R['DAY'] >= cut - pa.TRAIN_DAYS))
    cols = [np.ones(len(rr))] + [fits[m][0](rr) + pair_pred(Z, R['O'][rr], R['D'][rr], fits[m][1]) for m in MECH]
    X = np.column_stack(cols); w = dec(R, R['poss'], rr, cut)
    return np.linalg.lstsq(X * np.sqrt(w)[:, None], (R['pts'][rr] / R['poss'][rr]) * np.sqrt(w), rcond=None)[0]


def unit_fit(Z, fits, beta, U):
    """offensive and defensive fit of 5-man units U (rows x 5) in points per 100, vs an average opponent:
    offense pairs move the unit's own mechanism rates, defense pairs the opponent's; cross terms vanish at z = 0."""
    Fo = ad.pair_feats(Z, U)
    off = sum(beta[1 + i] * (Fo @ fits[m][1][:NO]) for i, m in enumerate(MECH))
    de = sum(beta[1 + i] * (Fo @ fits[m][1][NO:2 * NO]) for i, m in enumerate(MECH))
    return 100 * off, 100 * de          # de > 0 = more points allowed


def unit_add(fits, beta, U, n):
    off = sum(beta[1 + i] * fits[m][0].theta[U].sum(1) for i, m in enumerate(MECH))
    de = sum(beta[1 + i] * fits[m][0].theta[n + U].sum(1) for i, m in enumerate(MECH))
    return 100 * off, 100 * de


def team_rotations(R, lo, hi, top=10):
    """team -> top players by offensive possessions in [lo, hi) and the 5-man units actually played (possessions)."""
    rows = np.flatnonzero((R['DAY'] >= lo) & (R['DAY'] < hi))
    pp = defaultdict(Counter); units = defaultdict(Counter); tot = Counter()
    for r in rows:
        t = int(R['team_o'][r]); u = tuple(sorted(R['O'][r]))
        units[t][u] += R['poss'][r]; tot[t] += R['poss'][r]
        for p in u:
            pp[t][p] += R['poss'][r]
    return {t: dict(players=[p for p, _ in pp[t].most_common(top)], share={p: v / tot[t] for p, v in pp[t].items()},
                    units=units[t], poss=tot[t]) for t in pp}


def names_map(Dt):
    inv = {i: p for p, i in Dt.pix.items()}
    try:
        from nba_api.stats.static import players, teams
        nm = {int(q['id']): q['full_name'] for q in players.get_players()}
        tm = {int(q['id']): q['abbreviation'] for q in teams.get_teams()}
    except Exception:
        nm, tm = {}, {}
    return (lambda i: nm.get(int(inv[i]), str(inv[i]))), (lambda t: tm.get(int(t), str(t)))


def stage_lineups(Dt, R, every):
    """Q2 fit spread within rosters; Q3 do coaches play good-fit units; Q14 player x team fit."""
    SE = ad.shooting_events(Dt.pix); n = Dt.n; nm, tmn = names_map(Dt)
    res = {}
    # Q3 on 2025-26 with coefficients from before that season (no circularity)
    s_rows = np.flatnonzero(R['season'] == 2026); start, end = int(R['DAY'][s_rows].min()), int(R['DAY'][s_rows].max()) + 1
    Z = ad.skills10(Dt, SE, start); fits = fit_block(R, Z, start); beta = compose_beta(R, fits, Z, start)
    rot = team_rotations(R, start, end)
    X, Yp, Ex, TT = [], [], [], []
    for t, d in rot.items():
        P = d['players']
        if len(P) < 10:
            continue
        U = np.array(list(combinations(P, 5)))
        fo, fd = unit_fit(Z, fits, beta, U); ao, adf = unit_add(fits, beta, U, n)
        expo = np.prod([[d['share'][p] for p in u] for u in U], 1)
        poss = np.array([d['units'].get(tuple(sorted(u)), 0.0) for u in U])
        for i in range(len(U)):
            X.append([ao[i] - adf[i], fo[i] - fd[i]]); Yp.append(poss[i]); Ex.append(expo[i] * d['poss']); TT.append(t)
    X, Yp, Ex = np.array(X), np.array(Yp), np.array(Ex)
    Xs = (X - X.mean(0)) / X.std(0)
    # Poisson regression of unit possessions on additive and fit quality, offset log(exposure), team effects
    import statsmodels.api as smx
    tdum = pd.get_dummies(pd.Series(TT).astype(str), drop_first=True).values.astype(float)
    M = smx.GLM(Yp, np.column_stack([np.ones(len(Xs)), Xs, tdum]), family=smx.families.Poisson(),
                offset=np.log(Ex + 1e-9)).fit(cov_type='HC0')
    res['coach_selection_2025_26'] = dict(units=int(len(Xs)), coef_additive_per_sd=float(M.params[1]),
                                          se_additive=float(M.bse[1]), coef_fit_per_sd=float(M.params[2]),
                                          se_fit=float(M.bse[2]), sd_additive_pts100=float(X[:, 0].std()),
                                          sd_fit_pts100=float(X[:, 1].std()))
    print('coach selection', res['coach_selection_2025_26'], flush=True)
    # Q2 + Q14 on current rosters with coefficients at today's cut
    cut = int(R['DAY'].max()) + 1; lo = sp.dnum('2026-10-01')
    Z = ad.skills10(Dt, SE, cut); fits = fit_block(R, Z, cut); beta = compose_beta(R, fits, Z, cut)
    rot = team_rotations(R, lo, cut)
    teams = {}
    for t, d in rot.items():
        P = d['players']
        if len(P) < 10:
            continue
        U = np.array(list(combinations(P, 5)))
        fo, fd = unit_fit(Z, fits, beta, U); ao, adf = unit_add(fits, beta, U, n)
        fit, add = fo - fd, ao - adf
        top_add = np.argsort(-add)[:25]
        most = max(d['units'].items(), key=lambda kv: kv[1])[0]
        mi = next((i for i, u in enumerate(U) if tuple(sorted(u)) == most), None)
        b, w = int(np.argmax(fit)), int(np.argmin(fit))
        teams[tmn(t)] = dict(fit_range_all=float(fit.max() - fit.min()), fit_sd_all=float(fit.std()),
                             fit_range_top25_additive=float(fit[top_add].max() - fit[top_add].min()),
                             best_fit=[nm(p) for p in U[b]], best_fit_value=float(fit[b]),
                             worst_fit=[nm(p) for p in U[w]], worst_fit_value=float(fit[w]),
                             most_played=[nm(p) for p in most], most_played_fit=None if mi is None else float(fit[mi]),
                             most_played_fit_pct=None if mi is None else float((fit < fit[mi]).mean()))
    res['teams_2026_27'] = teams
    print('teams', {k: round(v['fit_range_all'], 2) for k, v in teams.items()}, flush=True)
    # Q14: each high-minute player's fit with every team's other top-8 (possession-weighted), points per 100
    allp = Counter()
    for t, d in rot.items():
        for p in d['players'][:6]:
            allp[p] += d['share'][p] * d['poss']
    stars = [p for p, _ in allp.most_common(60)]
    def pair_val(p, q):
        Fo = ad.pair_feats(Z, np.array([[p, q, q, q, q]]))      # not used: pair value computed directly below
    Bo = {m: ad.to_B(fits[m][1][:NO], K) for m in MECH}; Bd = {m: ad.to_B(fits[m][1][NO:2 * NO], K) for m in MECH}
    def pv(p, q):
        return 100 * sum(beta[1 + i] * (Z[p] @ Bo[m] @ Z[q] - Z[p] @ Bd[m] @ Z[q]) for i, m in enumerate(MECH))
    pt = {}
    for p in stars:
        vals = {}
        for t, d in rot.items():
            mates = [q for q in d['players'][:8] if q != p][:7]
            if len(mates) < 7:
                continue
            wq = np.array([d['share'][q] for q in mates]); wq = 4 * wq / wq.sum()   # 4 teammates on court
            vals[tmn(t)] = float(sum(wq[i] * pv(p, q) for i, q in enumerate(mates)))
        if vals:
            v = sorted(vals.items(), key=lambda kv: kv[1])
            pt[nm(p)] = dict(range=v[-1][1] - v[0][1], best=v[-3:][::-1], worst=v[:3])
    res['player_team_fit'] = pt
    return res


def stage_replace(Dt, R, every):
    """Q15: conditional logit over candidates when one regular starter is absent."""
    SE = ad.shooting_events(Dt.pix); n = Dt.n
    TG = teams_by_game(); gids = R['gids']
    # starters per (game, team): offensive lineup of the earliest row of that team in the game
    first = {}
    order = np.lexsort((R['t0'], R['GI']))
    for r in order:
        key = (int(R['GI'][r]), int(R['team_o'][r]))
        if key not in first:
            first[key] = (r, tuple(sorted(R['O'][r])))
    played = defaultdict(set); mins = defaultdict(Counter)
    for r in range(len(R['H'])):
        key = (int(R['GI'][r]), int(R['team_o'][r]))
        for p in R['O'][r]:
            played[key].add(int(p)); mins[key][int(p)] += R['poss'][r]
    team_games = defaultdict(list)
    for (g, t), (r, st) in first.items():
        team_games[t].append((int(R['DAY'][r]), g))
    cases = []
    season_fit = {}
    for t, lst in team_games.items():
        lst.sort()
        for k in range(10, len(lst)):
            day, g = lst[k]
            prev = [first[(gg, t)][1] for _, gg in lst[k - 10:k]]
            cnt = Counter(p for st in prev for p in st)
            regular = [p for p, c in cnt.items() if c >= 7]
            if len(regular) != 5:
                continue
            st = set(first[(g, t)][1]); absent = [p for p in regular if p not in played[(g, t)]]
            if len(absent) != 1 or len(st - set(regular)) != 1:
                continue
            chosen = next(iter(st - set(regular))); rest = [p for p in regular if p != absent[0]]
            cands = [p for p in played[(g, t)] if p not in rest]
            if chosen not in cands or len(cands) < 3:
                continue
            prev_min = Counter()
            for _, gg in lst[k - 10:k]:
                prev_min.update(mins[(gg, t)])
            cases.append(dict(day=day, absent=absent[0], rest=rest, cands=cands, chosen=chosen,
                              prev=[prev_min[p] for p in cands]))
    print('replacement cases', len(cases), flush=True)
    # skills / fit coefficients at the start of each season
    feats_, ch, grp = [], [], []
    for ci, c in enumerate(cases):
        s = [k for k in sorted(set(R['season'].astype(int))) if R['DAY'][R['season'] == k].min() <= c['day']][-1]
        if s == int(R['season'].min()):
            continue                                       # first season: no earlier data for skills
        if s not in season_fit:
            start = int(R['DAY'][R['season'] == s].min())
            Z = ad.skills10(Dt, SE, start); fits = fit_block(R, Z, start); beta = compose_beta(R, fits, Z, start)
            season_fit[s] = (Z, fits, beta)
        Z, fits, beta = season_fit[s]
        for p in c['cands']:
            U = np.array([sorted(c['rest'] + [p])])
            fo, fd = unit_fit(Z, fits, beta, U); ao, adf = unit_add(fits, beta, U, n)
            sim = -np.linalg.norm(Z[p] - Z[c['absent']])
            feats_.append([ao[0] - adf[0], fo[0] - fd[0], sim, np.log1p(c['prev'][c['cands'].index(p)])])
            ch.append(int(p == c['chosen'])); grp.append(ci)
    Xf = np.array(feats_); ch = np.array(ch); grp = np.array(grp)
    Xs = (Xf - Xf.mean(0)) / Xf.std(0)
    from scipy.optimize import minimize
    def nll(b):
        u = Xs @ b; mx = np.maximum.reduceat(u, np.flatnonzero(np.r_[True, grp[1:] != grp[:-1]]))
        ex = np.exp(u - np.repeat(mx, np.bincount(grp)))
        den = np.bincount(grp, ex); return -(np.sum(u[ch == 1] - np.repeat(mx, np.bincount(grp))[ch == 1]) - np.sum(np.log(den)))
    out = {}
    names = ['additive_quality', 'fit_with_other_4', 'similarity_to_absent', 'prior_minutes']
    for label, cols in (('all', [0, 1, 2, 3]), ('no_minutes', [0, 1, 2])):
        b0 = np.zeros(len(cols))
        Xc = Xs[:, cols]
        def f(b):
            u = Xc @ b; ex = np.exp(u - u.max()); den = np.bincount(grp, ex)
            return -(np.sum(u[ch == 1]) - np.sum(np.log(den[np.unique(grp)])) - len(np.unique(grp)) * 0) + 0
        def f2(b):
            u = Xc @ b; m_ = u.max(); ex = np.exp(u - m_); den = np.bincount(grp, ex)[np.unique(grp)]
            return -(np.sum(u[ch == 1]) - np.sum(np.log(den) + m_))
        sol = minimize(f2, b0, method='BFGS')
        se = np.sqrt(np.diag(sol.hess_inv))
        out[label] = {names[c]: dict(coef_per_sd=float(sol.x[i]), se=float(se[i])) for i, c in enumerate(cols)}
    out['cases'] = len(cases); out['mean_candidates'] = float(len(ch) / max(len(cases), 1))
    print('replace', out, flush=True)
    return out


def stage_boris(Dt, R, every):
    """Q8: train pair terms on 2025-26 rows, test on 2026-27 to date: skills vs BORIS role mixes vs both."""
    SE = ad.shooting_events(Dt.pix); n = Dt.n
    mix = json.load(open(ROOT / 'results/archetypes/mix.json'))
    inv = {i: p for p, i in Dt.pix.items()}
    def mixmat(side, ncol):
        M = np.zeros((n, ncol)); have = np.zeros(n, bool)
        for pid, v in mix['players'][side].items():
            i = Dt.pix.get(int(pid))
            bs = v.get('by_season', {}).get('2026')
            if i is not None and bs:
                M[i] = bs; have[i] = True
        mu = M[have].mean(0); sd = M[have].std(0) + 1e-9
        M[have] = (M[have] - mu) / sd; M[~have] = 0
        return M
    Bo, Bd = mixmat('off', 6), mixmat('def', 5)
    cut = sp.dnum('2026-10-01')
    Zs = ad.skills10(Dt, SE, cut)
    bases = dict(skills=Zs, boris=np.concatenate([Bo, Bd], 1), both=np.concatenate([Zs, Bo, Bd], 1))
    res = {}
    for m in MECH:
        y, den, ok = rate(R, m)
        tr = np.flatnonzero(ok & (R['DAY'] < cut)); te = np.flatnonzero(ok & (R['DAY'] >= cut))
        base = ridgeC(R, tr, y[tr], dec(R, den, tr, cut), RIDGE_LAM, n)
        rr = np.flatnonzero(ok & (R['season'] == 2026)); res_, wr = y[rr] - base(rr), den[rr]
        pred = [base(te)]
        for k, Z in bases.items():
            F = ad.feats(Z, R['O'][rr], R['D'][rr], ('off', 'def', 'cross'))
            lams = [0.3, 3.0, 30.0]
            sols = ad.wridge(F, res_, wr, lams)
            # penalty: 5-fold by game within 2025-26
            gi = R['GI'][rr] % 5; sse = {l: 0.0 for l in lams}
            for f in range(5):
                a, b = gi != f, gi == f
                s2 = ad.wridge(F[a], res_[a], wr[a], lams)
                for l in lams:
                    sse[l] += float(np.sum(wr[b] * (res_[b] - F[b] @ s2[l]) ** 2))
            l = min(sse, key=sse.get)
            pred.append(base(te) + ad.feats(Z, R['O'][te], R['D'][te], ('off', 'def', 'cross')) @ sols[l])
        E = np.column_stack([(y[te] - q) ** 2 for q in pred])
        g = boot(R['GI'][te], den[te], E)
        res[m] = dict(test_rows=int(len(te)), **{k: g[i] for i, k in enumerate(bases)})
        print('boris', m, res[m], flush=True)
    return res


def stage_tracking(Dt, R, every):
    """Q5/Q9/Q16: tracked half-court possessions. Targets per possession: offense paint occupancy (sum of shares),
    offense spacing (corner + above-break), defense paint packing, mean defender-to-nearest-attacker distance,
    'between man and basket'. Additive ridge over the 10 players + pair terms; 5-fold CV by game, both seasons."""
    SE = ad.shooting_events(Dt.pix); n = Dt.n
    res = {}
    for season, f in ((2026, 'poss_2026.npz'), (2027, 'poss_2027.npz')):
        z = np.load(ROOT / 'results/archetypes' / f, allow_pickle=True)
        off, de, fo, fd = z['off'], z['deff'], z['fo'], z['fd']
        offf, deff = list(z['off_f']), list(z['def_f'])
        keep = np.array([all(int(p) in Dt.pix for p in o) and all(int(p) in Dt.pix for p in d) for o, d in zip(off, de)])
        O = np.array([[Dt.pix[int(p)] for p in o] for o in off[keep]]); D = np.array([[Dt.pix[int(p)] for p in d] for d in de[keep]])
        fo, fd = fo[keep], fd[keep]; gid = z['gid'][keep]
        start = sp.dnum(f'{season - 1}-10-01')
        Z = ad.skills10(Dt, SE, start)
        T = dict(off_paint=fo[:, :, offf.index('paint')].sum(1),
                 off_spacing=(fo[:, :, offf.index('corner')] + fo[:, :, offf.index('above_break')]).sum(1),
                 def_paint=fd[:, :, deff.index('paint')].sum(1),
                 def_dman=fd[:, :, deff.index('d_man')].mean(1),
                 def_between=fd[:, :, deff.index('between')].mean(1))
        ug, gi = np.unique(gid, return_inverse=True); fold = gi % 5
        Rt = dict(O=O, D=D, H=np.zeros(len(O)))
        out = {}
        Fp = ad.feats(Z, O, D, ('off', 'def', 'cross'))
        So = Z[O].sum(1)
        for tname, y in T.items():
            ok = np.isfinite(y); w = ok.astype(float); y = np.where(ok, y, 0)
            pred0 = np.zeros(len(y)); pred1 = np.zeros(len(y)); predL = np.zeros(len(y))
            for k in range(5):
                tr, te = np.flatnonzero((fold != k) & ok), np.flatnonzero((fold == k) & ok)
                base = ridgeC(Rt, tr, y[tr], w[tr], 300.0, n)
                pred0[te] = base(te)
                c = ad.wridge(Fp[tr], y[tr] - base(tr), w[tr], [3.0])[3.0]
                pred1[te] = pred0[te] + Fp[te] @ c
            # full-sample coefficients for interpretation
            allr = np.flatnonzero(ok)
            base = ridgeC(Rt, allr, y[allr], w[allr], 300.0, n); r_ = y[allr] - base(allr)
            c = ad.wridge(Fp[allr], r_, w[allr], [3.0])[3.0]
            Bo = ad.to_B(c[:NO], K); Bd_ = ad.to_B(c[NO:2 * NO], K); Cx = c[2 * NO:].reshape(K, K)
            terms = [(f'off:{ad.SKILLS10[i]}x{ad.SKILLS10[j]}', Bo[i, j]) for i in range(K) for j in range(i, K)] + \
                    [(f'cross:{ad.SKILLS10[i]}->{ad.SKILLS10[j]}', Cx[i, j]) for i in range(K) for j in range(K)]
            terms.sort(key=lambda kv: -abs(kv[1]))
            # gravity: opponent-lineup linear skill sums (3P% vs 3PA) on the additive residual, defense targets
            Xg = np.column_stack([So[allr], np.ones(len(allr))])
            bg = np.linalg.lstsq(Xg, r_ + 0 * r_, rcond=None)[0]
            sel = ok
            E = np.column_stack([(y[sel] - pred0[sel]) ** 2, (y[sel] - pred1[sel]) ** 2])
            g = boot(gi[sel], np.ones(sel.sum()), E)[0]
            out[tname] = dict(mean=float(y[ok].mean()), sd=float(y[ok].std()), pair_gain=g,
                              top_terms=[(a, round(float(b), 4)) for a, b in terms[:10]],
                              key_terms={k: round(float(v), 4) for k, v in terms if k in (
                                  'off:rimxrim', 'off:fg3axfg3a', 'off:fg3_pctxfg3_pct', 'off:rimxfg3_pct', 'off:rimxfg3a',
                                  'off:usagexusage', 'off:orebxoreb')},
                              note='gravity regression is on the additive residual, so linear opponent-skill sums are '
                                   'mostly absorbed by player effects; see gravity below')
        # gravity proper: per possession, defense targets on the offense lineup's skill sums + defense player effects
        for tname in ('def_paint', 'def_dman', 'def_between'):
            y = T[tname]; ok = np.isfinite(y)
            Xs_ = So[ok][:, [ad.SKILLS10.index(s) for s in ('fg3a', 'fg3_pct', 'rim', 'usage', 'ast', 'oreb')]]
            cols = np.concatenate([D[ok]], 1)
            m_ = int(ok.sum())
            Xd = csr_matrix((np.ones(m_ * 5), (np.repeat(np.arange(m_), 5), cols.ravel())), shape=(m_, n))
            A = hstack([Xd, csr_matrix(np.column_stack([Xs_, np.ones(m_)]) * 10)]).tocsr()
            sol = lsqr(A, y[ok], damp=np.sqrt(300.0), atol=1e-8, btol=1e-8, iter_lim=3000)[0]
            coef = sol[n:n + 6] * 10
            # game bootstrap of the gravity coefficients (20 draws)
            gk = gi[ok]; ugk = np.unique(gk); rng = np.random.default_rng(1); bsc = []
            for _ in range(20):
                pick = rng.integers(0, len(ugk), len(ugk)); wts = np.bincount(pick, minlength=len(ugk))[np.searchsorted(ugk, gk)]
                sw = np.sqrt(wts.astype(float))
                s2 = lsqr(csr_matrix(A.multiply(sw[:, None])), y[ok] * sw, damp=np.sqrt(300.0), atol=1e-8, btol=1e-8, iter_lim=3000)[0]
                bsc.append(s2[n:n + 6] * 10)
            se = np.std(bsc, 0)
            out[tname]['gravity_per_sd_of_lineup_sum'] = {s: dict(coef=round(float(coef[i]), 4), se=round(float(se[i]), 4))
                                                          for i, s in enumerate(('fg3a', 'fg3_pct', 'rim', 'usage', 'ast', 'oreb'))}
        res[season] = dict(possessions=int(len(O)), games=int(len(ug)), targets=out)
        print('tracking', season, {k: v['pair_gain'] for k, v in out.items()}, flush=True)
    return res


STAGES = dict(points=stage_points, context=stage_context, shape=stage_shape, eras=stage_eras,
              transition=stage_transition, lineups=stage_lineups, replace=stage_replace, boris=stage_boris,
              tracking=stage_tracking)


def main():
    stage = sys.argv[1]; every = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    Dt = ps.PData()
    if stage == 'transition':
        R = build(Dt.pix, files=tuple(f.replace('ms2_', 'ms3_') for f in pa.FILES), early_cut=8)
    else:
        R = build(Dt.pix)
    print('rows', len(R['H']), flush=True)
    res = STAGES[stage](Dt, R, every)
    DST.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(DST / f'more_{stage}.json', 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print('done', stage, flush=True)


if __name__ == '__main__':
    main()
