"""DUNCAN interpretability layer (DUNCAN_NEXT2.md, "Interpretability layer"). Descriptive only: it refits duncan-2
exactly as live_forecast.py does for a date, checks the refit against the published ratings, and explains them.
Nothing here changes the model, a forecast, the calibration, or anything the live test scores.

Rating orientation in all outputs: offense o = theta[:n] (points per 100 added on offense), defense dv = -theta[n:]
(points per 100 prevented; higher = better, like DARKO d_dpm), net = o + dv.

Per player and side (o, dv, net), with   theta = prior + pm_corr + mover_pull   (exact):
  prior_base, prior_scoring (volume + shooting efficiency), prior_playmaking, prior_rebounding, prior_defstats, prior_minutes,
  prior_lowmin     the box+minutes SPM prior m split exactly: the SPM is a ridge of plain RAPM (luck target) on
                   standardised box features Z, so m = intercept + sum_j coef_j Z_ij; each group is the sum of
                   coef_j Z_ij over its features. prior_base = the intercept (the value of a player with mean features).
                   Players with <= 50 decayed minutes get the minutes-weighted mean prior of low-minute players
                   (prior_lowmin), as in ms_spm._spm_prior.
  pm_corr          ridge plus-minus correction theta_ridge - m (lambda 3000, luck target, 365-day recency).
  mover_pull       (k - 1) * pm_corr, k = 0.5 for movers (current DARKO team != team of most possessions in the last
                   120 days), else 0.
  luck_pm          effect of the luck adjustment on the correction: k * (ridge(luck target, m) - ridge(raw target, m)),
                   same prior m. Included in pm_corr, not an extra term.
  luck_total       final rating minus the rating of the same recipe run entirely on the raw target (prior refit too).
  new_games        the part of the correction due to games since the previous published date:
                   k * (ridge(all rows before date) - ridge(rows before prev date)), same target, prior and decay date.
  sd               approximate posterior SD: sqrt(sigma^2 diag((X'WX + P)^-1)), X = stint design with the two
                   intercept columns, W = possessions x recency decay (the fit's weights, read as precision weights),
                   P = lambda on player columns (lambda / SC^2 on intercepts, as the fit), sigma^2 = sum w r^2 / (N - df),
                   df = trace of the hat matrix. Conditional on the prior mean and lambda; ignores prior-fit
                   uncertainty, within-game correlation and the mover pull (which would scale it by k).

  python duncan_explain.py fit 2026-12-03 2026-12-04      (PC; refit, check vs published npz, write parquet/json)
  python duncan_explain.py diff 2026-12-03 2026-12-04     (what changed)
  python duncan_explain.py games 2026-12-04               (per-game DUNCAN vs DARKO breakdown)
  python duncan_explain.py figs 2026-12-04                (figures)
  python duncan_explain.py ingame 2026-12-04 [-pm] [GAME]  (how each model's view moved during played games)
"""
import gzip, json, sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from masked_paths import ROOT

OUT = ROOT / 'results/explain'
LAT = ROOT / 'results/latent'
LIVE = next((p for p in (Path(r'C:\Users\LukeB\dev\court-live'), Path.home() / 'code/court-live') if p.exists()), None)
LAM, K_MV, ALPHA = 3000.0, 0.5, 0.5          # duncan-2 (live_forecast.VERSIONS)
TOL = 0.05
# scoring volume and shooting efficiency share one group: the ridge splits them across collinear features (pts +, fga -,
# pts x ts), so separate volume / efficiency groups would be large and opposite-signed and not meaningful
GROUPS = {'scoring': ['pts', 'fga', 'fg3a', 'fta', 'ts', 'pts_x_ts'], 'playmaking': ['ast', 'tov'],
          'rebounding': ['oreb', 'dreb'], 'defstats': ['stl', 'blk', 'pf'], 'minutes': ['mpg', 'log_min']}
FEATS = ['pts', 'fga', 'fg3a', 'fta', 'oreb', 'dreb', 'ast', 'stl', 'blk', 'tov', 'pf', 'ts', 'pts_x_ts', 'mpg', 'log_min']
PARTS = ['prior_base'] + [f'prior_{g}' for g in GROUPS] + ['prior_lowmin']


def darko_rows(day):
    """The raw DARKO table saved by live_forecast for `day`, decoded as live_forecast.darko_table."""
    p = json.loads(gzip.open(LIVE / 'data/darko' / f'{day}.json.gz').read())
    d = [n for n in p['nodes'] if n and n.get('type') == 'data'][-1]['data']

    def dec(i):
        v = d[i]
        if isinstance(v, dict):
            return {k: dec(j) for k, j in v.items()}
        if isinstance(v, list):
            return [dec(j) for j in v]
        return v
    r = dec(0)
    cols = dict(zip(r['players']['keys'], r['players']['values']))
    return [dict(zip(cols, v)) for v in zip(*cols.values())]


def published_dates():
    return sorted(f.stem for f in (LIVE / 'data/ratings').glob('20*.npz'))


# ----------------------------------------------------------------------------------------------------- fit (PC)
def fit(days):
    import ms_spm as sp
    from ms_fix import FData
    from scipy.sparse import csr_matrix, hstack
    from sklearn.linear_model import Ridge
    Dt = FData(); n = Dt.n
    calls = []
    ridge0 = Dt.ridge

    def ridge(rows, y, m, lam, cut):   # record the plain-RAPM call made inside spm_prior
        r = ridge0(rows, y, m, lam, cut); calls.append((lam, not np.any(m), r)); return r
    Dt.ridge = ridge
    gl = pd.read_parquet(LAT / 'gamelogs.parquet')
    names = gl.sort_values('game_date').groupby('player_id').player_name.last().to_dict()
    pubs = published_dates()
    OUT.mkdir(parents=True, exist_ok=True)
    for day in days:
        cut = sp.dnum(day); rows = np.flatnonzero(Dt.DAY < cut)
        yL = Dt.luck_target(cut, ALPHA)
        calls.clear()
        m = Dt.spm_prior(cut, yL)
        th0 = [r for lam, z, r in calls if z and lam == sp.LAM_TARGET][-1][0]   # plain RAPM on the luck target
        th, b = Dt.ridge(rows, yL, m, LAM, cut)
        # mover pull: exactly live_forecast.main
        dkx = {int(r['nba_id']): r for r in darko_rows(day)}
        k = np.ones(2 * n)
        rec = np.flatnonzero((Dt.DAY < cut) & (Dt.DAY >= cut - 120))
        cnt = {}
        for i in rec:
            for p_ in Dt.O[i]:
                cnt[(p_, Dt.off_team[i])] = cnt.get((p_, Dt.off_team[i]), 0) + Dt.W[i]
        last = {}
        for (p_, t_), w_ in cnt.items():
            if w_ > last.get(p_, (0, 0))[1]:
                last[p_] = (t_, w_)
        for p_, (t_, _) in last.items():
            cur = dkx.get(int(Dt.pids[p_]), {}).get('tm_id')
            if cur and cur != t_:
                k[p_] *= K_MV; k[n + p_] *= K_MV
        theta = m + k * (th - m)

        # refit check against the published ratings
        z = np.load(LIVE / 'data/ratings' / f'{day}.npz', allow_pickle=True)
        zp = {int(p): i for i, p in enumerate(z['pids'])}; zn = len(zp)
        common = [p for p in zp if p in Dt.pix]
        a = np.r_[[theta[Dt.pix[p]] for p in common], [theta[n + Dt.pix[p]] for p in common], b]
        c = np.r_[[z['theta'][zp[p]] for p in common], [z['theta'][zn + zp[p]] for p in common], z['b']]
        dmax = float(np.abs(a - c).max())
        print(day, 'refit vs published: max abs diff', round(dmax, 6), 'over', len(common), 'players; published-only',
              len(zp) - len(common), flush=True)
        if dmax > TOL:
            sys.exit(f'refit does not match the published ratings for {day} ({dmax:.4f} > {TOL}); stopping')

        # exact prior decomposition (replicates ms_spm._spm_prior and checks it equals m)
        F, mins = Dt.box_features(cut)
        ok = mins > 50
        mu, sdv = F[ok].mean(0), F[ok].std(0) + 1e-9
        Z = (F - mu) / sdv; sw = np.minimum(mins[ok], 3000)
        parts = {}
        coefs = {}
        for blk, sign, side in ((0, 1, 'o'), (1, -1, 'dv')):
            t = sign * th0[blk * n:(blk + 1) * n]
            reg = Ridge(alpha=10.0).fit(Z[ok], t[ok], sample_weight=sw)
            contrib = Z * reg.coef_
            pred = reg.intercept_ + contrib.sum(1)
            low = ok & (mins < 300)
            dflt = np.average(pred[low], weights=np.maximum(mins[low], 1)) if low.any() else 0.0
            P = {'prior_base': np.where(ok, reg.intercept_, 0.0), 'prior_lowmin': np.where(ok, 0.0, dflt)}
            for g, fs in GROUPS.items():
                P[f'prior_{g}'] = np.where(ok, contrib[:, [FEATS.index(f) for f in fs]].sum(1), 0.0)
            tot = sum(P.values())
            for j, f in enumerate(FEATS):   # per-feature terms (sum within a group = the group column)
                P[f'feat_{f}'] = np.where(ok, contrib[:, j], 0.0)
            err = np.abs(tot - sign * m[blk * n:(blk + 1) * n]).max()
            assert err < 1e-8, f'prior decomposition does not reproduce m ({err})'
            parts[side] = P
            coefs[side] = dict(intercept=float(reg.intercept_), coef=dict(zip(FEATS, reg.coef_.round(5).tolist())),
                               feature_mean=dict(zip(FEATS, mu.round(5).tolist())), feature_sd=dict(zip(FEATS, sdv.round(5).tolist())),
                               lowmin_default=float(dflt))

        # luck: same prior with the raw target; and the whole recipe on the raw target
        th_rawm, _ = Dt.ridge(rows, Dt.Y, m, LAM, cut)
        m_raw = Dt.spm_prior(cut, Dt.Y)
        th_raw, _ = Dt.ridge(rows, Dt.Y, m_raw, LAM, cut)
        theta_raw = m_raw + k * (th_raw - m_raw)
        luck_pm = k * (th - th_rawm)
        luck_total = theta - theta_raw
        # new games since the previous published date
        prev = max([d for d in pubs if d < day], default=None)
        if prev:
            th_prev, _ = Dt.ridge(np.flatnonzero(Dt.DAY < sp.dnum(prev)), yL, m, LAM, cut)
            new_games = k * (th - th_prev)
        else:
            new_games = np.full(2 * n, np.nan)

        # approximate posterior SD
        w = Dt.W[rows] * 0.5 ** ((cut - Dt.DAY[rows]) / sp.HL); swr = np.sqrt(w)
        A = hstack([Dt.X[rows], csr_matrix(np.column_stack([np.ones(len(rows)), Dt.H[rows]]))]).tocsr()
        Aw = csr_matrix(A.multiply(swr[:, None]))
        Gd = (Aw.T @ Aw).toarray()
        pen = np.r_[np.full(2 * n, LAM), np.full(2, LAM / sp.SC ** 2)]
        Ginv = np.linalg.inv(Gd + np.diag(pen))
        r = yL[rows] - A @ np.r_[th, b]
        df = float(np.sum(Ginv * Gd))   # trace(Ginv Gd), both symmetric
        sigma2 = float(np.sum(w * r ** 2) / (len(rows) - df))
        cov = sigma2 * Ginv[:2 * n, :2 * n]
        sd_o, sd_d = np.sqrt(np.diag(cov)[:n]), np.sqrt(np.diag(cov)[n:])
        sd_net = np.sqrt(np.maximum(sd_o ** 2 + sd_d ** 2 - 2 * np.diag(cov[:n, n:]), 0))   # net = o - d_theta

        # exposure: possessions on court, decayed and this season
        poss = np.bincount(Dt.O[rows].ravel(), np.repeat(Dt.W[rows], 5), n) + np.bincount(Dt.D[rows].ravel(), np.repeat(Dt.W[rows], 5), n)
        poss_dec = np.bincount(Dt.O[rows].ravel(), np.repeat(w, 5), n) + np.bincount(Dt.D[rows].ravel(), np.repeat(w, 5), n)
        s0 = date.fromordinal(cut); season_start = sp.dnum(f'{s0.year - (s0.month < 8)}-08-01')
        cs = rows[Dt.DAY[rows] >= season_start]
        poss_season = np.bincount(Dt.O[cs].ravel(), np.repeat(Dt.W[cs], 5), n) + np.bincount(Dt.D[cs].ravel(), np.repeat(Dt.W[cs], 5), n)
        newr = rows[Dt.DAY[rows] >= sp.dnum(prev)] if prev else rows[:0]
        poss_new = np.bincount(Dt.O[newr].ravel(), np.repeat(Dt.W[newr], 5), n) + np.bincount(Dt.D[newr].ravel(), np.repeat(Dt.W[newr], 5), n)

        sl = {'o': slice(0, n), 'dv': slice(n, 2 * n)}
        sg = {'o': 1, 'dv': -1}
        df_ = pd.DataFrame({'pid': np.array(Dt.pids, int), 'name': [names.get(p, str(p)) for p in Dt.pids],
                            'darko_team': [dkx.get(int(p), {}).get('team_name') for p in Dt.pids],
                            'mover': k[:n] < 1, 'k': k[:n], 'box_minutes_decayed': mins,
                            'poss_total': poss / 2, 'poss_decayed': poss_dec / 2, 'poss_season': poss_season / 2,
                            'poss_new_games': poss_new / 2, 'sd_o': sd_o, 'sd_dv': sd_d, 'sd_net': sd_net})
        for side in ('o', 'dv'):
            s, g = sl[side], sg[side]
            for p_ in parts[side]:
                df_[f'{side}_{p_}'] = parts[side][p_]
            df_[f'{side}_prior'] = g * m[s]
            df_[f'{side}_pm_corr'] = g * (th - m)[s]
            df_[f'{side}_mover_pull'] = g * ((k - 1) * (th - m))[s]
            df_[f'{side}_theta'] = g * theta[s]
            df_[f'{side}_luck_pm'] = g * luck_pm[s]
            df_[f'{side}_luck_total'] = g * luck_total[s]
            df_[f'{side}_luck_prior'] = g * (m - m_raw)[s]
            df_[f'{side}_new_games'] = g * new_games[s]
        for c in PARTS + ['prior', 'pm_corr', 'mover_pull', 'theta', 'luck_pm', 'luck_total', 'luck_prior', 'new_games']:
            df_[f'net_{c}'] = df_[f'o_{c}'] + df_[f'dv_{c}']
        for side in ('o', 'dv', 'net'):   # exactness check
            e = (df_[[f'{side}_{p_}' for p_ in PARTS]].sum(1) + df_[f'{side}_pm_corr'] + df_[f'{side}_mover_pull'] - df_[f'{side}_theta']).abs().max()
            assert e < 1e-8, (side, e)
        df_['darko_o'] = [dkx.get(int(p), {}).get('o_dpm') for p in Dt.pids]
        df_['darko_d'] = [dkx.get(int(p), {}).get('d_dpm') for p in Dt.pids]
        df_['darko_x_minutes'] = [dkx.get(int(p), {}).get('x_minutes') for p in Dt.pids]
        df_ = df_[df_.poss_total > 0].sort_values('net_theta', ascending=False).reset_index(drop=True)
        df_.to_parquet(OUT / f'{day}.parquet', index=False)
        meta = dict(date=day, model_version='duncan-2', arm='spm_lpit_h', lam=LAM, k_mover=K_MV, luck_alpha=ALPHA,
                    intercept=float(b[0]), home=float(b[1]), refit_max_abs_diff=dmax, refit_players=len(common),
                    prev_published=prev, sigma2=sigma2, df=df, rows=int(len(rows)), movers=int((k[:n] < 1).sum()),
                    spm=coefs, groups=GROUPS, method=__doc__.split('Per player')[1].split('python duncan_explain')[0].strip(),
                    players=df_.head(60)[['pid', 'name', 'net_theta', 'o_theta', 'dv_theta', 'sd_net']].round(3).to_dict('records'))
        json.dump(meta, open(OUT / f'{day}.json', 'w'), indent=1)
        print(day, 'wrote', OUT / f'{day}.parquet', 'sigma2', round(sigma2, 1), 'df', round(df, 1), flush=True)


# ------------------------------------------------------------------------------------------------- what changed
def diff(d1, d2):
    a, b = pd.read_parquet(OUT / f'{d1}.parquet'), pd.read_parquet(OUT / f'{d2}.parquet')
    x = b.merge(a, on='pid', how='left', suffixes=('', '_prev'))
    out = x[['pid', 'name', 'darko_team', 'poss_new_games']].copy()
    out['net_prev'] = x.net_theta_prev; out['net'] = x.net_theta; out['d_net'] = x.net_theta - x.net_theta_prev
    out['d_o'] = x.o_theta - x.o_theta_prev; out['d_dv'] = x.dv_theta - x.dv_theta_prev
    for c in PARTS + ['prior']:
        out[f'd_{c}'] = x[f'net_{c}'] - x[f'net_{c}_prev']
    corr = (x.net_pm_corr + x.net_mover_pull) - (x.net_pm_corr_prev + x.net_mover_pull_prev)
    out['d_correction'] = corr                       # pm correction incl. mover pull
    out['d_corr_new_games'] = x.net_new_games       # part of today's correction due to the added games
    out['d_corr_other'] = corr - x.net_new_games    # decay of older games, prior shift, mover status
    out['mover_changed'] = x.mover != x.mover_prev
    out = out.dropna(subset=['d_net']).sort_values('d_net', key=np.abs, ascending=False).reset_index(drop=True)
    out.to_parquet(OUT / f'diff_{d1}_{d2}.parquet', index=False)
    s = dict(from_=d1, to=d2, players=len(out), played_new=int((out.poss_new_games > 0).sum()),
             mean_abs_change_all=float(out.d_net.abs().mean()),
             mean_abs_change_played=float(out.d_net[out.poss_new_games > 0].abs().mean()),
             mean_abs_change_idle=float(out.d_net[out.poss_new_games == 0].abs().mean()),
             share_of_abs_change={c: float(out[c].abs().sum() / out.d_net.abs().sum())
                                  for c in ['d_prior', 'd_corr_new_games', 'd_corr_other']},
             top=out.head(25).round(3).to_dict('records'))
    json.dump(s, open(OUT / f'diff_{d1}_{d2}.json', 'w'), indent=1, default=str)
    pd.set_option('display.width', 220)
    print(out.head(15)[['name', 'poss_new_games', 'net_prev', 'net', 'd_net', 'd_prior', 'd_corr_new_games', 'd_corr_other']].round(2))
    print({k: v for k, v in s.items() if k != 'top'})


# ------------------------------------------------------------------------------------------------- game breakdown
def games(day, run=''):
    fc = json.load(open(LIVE / 'forecasts' / f'{day}{run}.json'))
    z = np.load(LIVE / 'data/ratings' / f'{day}.npz', allow_pickle=True)   # the ratings the forecast used
    pix = {int(p): i for i, p in enumerate(z['pids'])}; th, bb = z['theta'], z['b']; n = len(pix)
    dkx = {int(r['nba_id']): r for r in darko_rows(day)}
    ex = pd.read_parquet(OUT / f'{day}.parquet').set_index('pid') if (OUT / f'{day}.parquet').exists() else None
    cal = fc['calibration']
    he_o = cal['ours']['intercept'] / cal['ours']['slope']; he_d = cal['darko']['intercept'] / cal['darko']['slope']
    v = lambda x: -1.0 if x is None else float(x)
    rows, summ = [], []
    for g in fc['games']:
        if 'ours_p' not in g:
            continue
        for tag, hk, ak, om, dm in (('', 'home_minutes', 'away_minutes', 'ours_margin', 'darko_margin'),
                                    ('_inj', 'home_minutes_inj', 'away_minutes_inj', 'ours_inj_margin', 'darko_inj_margin')):
            R = [dict(game=g['code'], minutes=tag or 'projected', player='home edge', pid=0, side='', share=np.nan,
                      duncan_net=np.nan, darko_net=np.nan, duncan=bb[1] + he_o, darko=he_d)]
            for side, key, sgn in (('home', hk, 1), ('away', ak, -1)):
                for p, s in g[key]:
                    rated = p in pix
                    net = th[pix[p]] - th[n + pix[p]] if rated else 0.0
                    dn = v(dkx.get(p, {}).get('o_dpm')) + v(dkx.get(p, {}).get('d_dpm'))
                    r = dict(game=g['code'], minutes=tag or 'projected', player=dkx.get(p, {}).get('player_name', str(p)), pid=p,
                             side=side, share=s, duncan_net=net if rated else np.nan, darko_net=dn,
                             duncan=sgn * s * net, darko=sgn * s * dn)
                    if ex is not None and p in ex.index:
                        e = ex.loc[p]
                        r.update(duncan_prior=sgn * s * e.net_prior, duncan_corr=sgn * s * (e.net_pm_corr + e.net_mover_pull),
                                 duncan_luck=sgn * s * e.net_luck_total, sd_net=e.sd_net)
                    R.append(r)
            d = pd.DataFrame(R); d['disagreement'] = d.duncan - d.darko
            chk_o = d.duncan.sum() - he_o - g[om]; chk_d = d.darko.sum() - he_d - g[dm]
            assert abs(chk_o) < 1e-2 and abs(chk_d) < 1e-2, (g['code'], chk_o, chk_d)
            d = d.reindex(d.disagreement.abs().sort_values(ascending=False).index)
            rows.append(d)
            summ.append(dict(game=g['code'], minutes=tag or 'projected', duncan_margin=g[om], darko_margin=g[dm],
                             duncan_cal_points=float(d.duncan.sum()), darko_cal_points=float(d.darko.sum()),
                             ours_p=g['ours' + tag + '_p'], darko_p=g['darko' + tag + '_p'],
                             top=d.head(6)[['player', 'side', 'share', 'duncan_net', 'darko_net', 'disagreement']].round(3).to_dict('records')))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(OUT / f'games_{day}{run}.parquet', index=False)
    json.dump(dict(date=day, note='points on each model\'s calibrated scale: home edge = DUNCAN b_home + intercept/slope, '
                   'DARKO intercept/slope (its frozen logistic map has no separate home term); players: +/- share x net',
                   games=summ), open(OUT / f'games_{day}{run}.json', 'w'), indent=1, default=float)
    for s in summ:
        print(s['game'], s['minutes'], 'DUNCAN', round(s['duncan_cal_points'], 2), 'DARKO', round(s['darko_cal_points'], 2),
              '|', ', '.join(f"{t['player']} {t['disagreement']:+.2f}" for t in s['top'][:4]))


# ------------------------------------------------------------------------------------------------------- figures
HL_, HLL, SL, SLL, WARM, INK = '#2B6CB0', '#9CC3EA', '#8A95A5', '#D5DAE1', '#C05621', '#2D3440'


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({'font.family': 'Helvetica Neue', 'font.size': 9, 'axes.edgecolor': SL, 'axes.labelcolor': INK,
                         'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
                         'axes.titlelocation': 'left', 'figure.dpi': 200, 'savefig.bbox': 'tight', 'legend.frameon': False})


def figs(day, run=''):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    _style()
    fd = OUT / 'figs'; fd.mkdir(parents=True, exist_ok=True)
    ex = pd.read_parquet(OUT / f'{day}.parquet')
    ex['darko_net'] = ex.darko_o.astype(float) + ex.darko_d.astype(float)
    rot = ex[(ex.darko_x_minutes.fillna(0) >= 20) & (ex.poss_season >= 300)].copy()
    rot['gap'] = rot.net_theta - rot.darko_net

    # (a) waterfalls: four top stars by DARKO, the two largest disagreements among 28+ minute players
    stars = rot.sort_values('darko_net', ascending=False).head(4)
    big = rot[(rot.darko_x_minutes >= 28) & ~rot.pid.isin(stars.pid)]
    pick = pd.concat([stars, big.loc[big.gap.abs().sort_values(ascending=False).index[:2]]])
    steps = [('League base', 'net_prior_base'), ('Scoring & efficiency', 'net_prior_scoring'),
             ('Playmaking', 'net_prior_playmaking'), ('Rebounding', 'net_prior_rebounding'),
             ('Def. stats', 'net_prior_defstats'), ('Minutes', 'net_prior_minutes'),
             ('Plus-minus', 'net_pm_corr'), ('Mover pull', 'net_mover_pull')]
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.6), sharex=True)
    for ax, (_, r) in zip(axs.ravel(), pick.iterrows()):
        items = [(lab, r[c]) for lab, c in steps if lab != 'Mover pull' or r.mover]
        if abs(r.net_prior_lowmin) > 1e-12:
            items.insert(1, ('Low-minutes default', r.net_prior_lowmin))
        cum = 0.0
        y = np.arange(len(items) + 1)[::-1]
        for yi, (lab, val) in zip(y, items):
            pm = lab in ('Plus-minus', 'Mover pull')
            col = SL if lab == 'League base' else (WARM if pm else (HL_ if val >= 0 else HLL))
            ax.barh(yi, val, left=cum, color=col, height=0.66, alpha=0.55 if pm and val < 0 else 1, lw=0)
            cum += val
        ax.barh(y[-1], r.net_theta, color=INK, height=0.66, lw=0)
        ax.errorbar(r.net_theta, y[-1], xerr=1.96 * r.sd_net, color=SL, lw=1, capsize=2)
        ax.plot([r.darko_net], [y[-1]], marker='D', color=WARM, ms=5, mec='white', mew=0.6, zorder=5)
        ax.set_yticks(y); ax.set_yticklabels([l for l, _ in items] + ['DUNCAN net'], fontsize=7.5)
        ax.axvline(0, color=SL, lw=0.6)
        ax.set_title(f"{r['name']}" + (' (mover)' if r.mover else ''), fontsize=9.5, pad=14)
        ax.text(0, 1.015, f"DUNCAN {r.net_theta:+.1f} ± {1.96 * r.sd_net:.1f}   DARKO {r.darko_net:+.1f}   "
                f"luck adj. {r.net_luck_total:+.1f}", transform=ax.transAxes, ha='left', va='bottom', fontsize=7.2, color=SL)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color=SLL, lw=0.5); ax.set_axisbelow(True)
    for ax in axs[1]:
        ax.set_xlabel('points per 100 possessions (net)')
    fig.legend(handles=[Patch(color=SL, label='league base (mean box profile)'), Patch(color=HL_, label='box prior: stat group (+)'),
                        Patch(color=HLL, label='box prior: stat group (−)'), Patch(color=WARM, label='plus-minus correction (incl. luck adj.)'),
                        Patch(color=INK, label='final DUNCAN net (95% band)'),
                        plt.Line2D([], [], marker='D', color=WARM, ls='', ms=5, label='DARKO net')],
               loc='lower center', ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f'Where DUNCAN ratings come from, {day}', x=0.01, ha='left', fontsize=11, fontweight='bold')
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(fd / f'waterfall_{day}.png'); plt.close(fig)

    # (b) rating vs uncertainty
    fig, ax = plt.subplots(figsize=(7, 4.6))
    sz = 6 + 30 * (rot.darko_x_minutes - 20) / 20
    ax.scatter(rot.net_theta, rot.sd_net, s=sz, c=np.where(rot.mover, WARM, HL_), alpha=0.75, lw=0)
    lab = pd.concat([rot.nlargest(5, 'net_theta'), rot.nlargest(4, 'sd_net'), rot.nsmallest(3, 'net_theta')]).drop_duplicates('pid')
    placed = []
    for _, r in lab.sort_values('sd_net', ascending=False).iterrows():   # simple vertical repel
        ty = r.sd_net
        for px, py in sorted(placed, key=lambda t: -t[1]):
            if abs(r.net_theta - px) < 2.6 and abs(ty - py) < 0.012:
                ty = py - 0.012
        placed.append((r.net_theta, ty))
        ax.annotate(r['name'], (r.net_theta, r.sd_net), xytext=(r.net_theta + 0.12, ty + 0.003), textcoords='data',
                    fontsize=7, color=INK, arrowprops=dict(arrowstyle='-', color=SL, lw=0.5) if abs(ty - r.sd_net) > 1e-9 else None)
    ax.set_xlabel('DUNCAN net rating (points per 100)'); ax.set_ylabel('approx. posterior SD (points per 100)')
    ax.grid(color=SLL, lw=0.5); ax.set_axisbelow(True)
    ax.scatter([], [], c=HL_, s=15, label='stayed'); ax.scatter([], [], c=WARM, s=15, label='mover (pulled halfway to prior)')
    ax.legend(loc='lower right', fontsize=7.5)
    ax.set_title(f'Rating and uncertainty, rotation players ({len(rot)}; DARKO projected ≥ 20 min), {day}')
    fig.savefig(fd / f'uncertainty_{day}.png'); plt.close(fig)

    # (c) game breakdown: the game with the largest DUNCAN-DARKO gap (projected minutes, the headline forecast)
    G = pd.read_parquet(OUT / f'games_{day}{run}.parquet'); G = G[G.minutes == 'projected']
    gap = G.groupby('game').disagreement.sum()
    code = gap.abs().idxmax(); d = G[G.game == code].copy()
    he = d[d.player == 'home edge']; d = d[d.player != 'home edge']
    d = d.reindex(d.disagreement.abs().sort_values(ascending=False).index)
    show = pd.concat([he, d.head(10)]); rest = d.iloc[10:]; d = pd.concat([he, d])
    lab = [('home edge' if p == 'home edge' else f"{p} ({'H' if s == 'home' else 'A'})") for p, s in zip(show.player, show.side)]
    vd, vk = list(show.duncan), list(show.darko)
    if len(rest):
        lab.append(f'other {len(rest)} players'); vd.append(rest.duncan.sum()); vk.append(rest.darko.sum())
    lab.append('total (calibrated points)'); vd.append(d.duncan.sum()); vk.append(d.darko.sum())
    y = np.arange(len(lab))[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 0.36 * len(lab) + 1.3))
    ax.barh(y + 0.18, vd, height=0.34, color=HL_, label='DUNCAN', lw=0)
    ax.barh(y - 0.18, vk, height=0.34, color=SL, label='DARKO', lw=0)
    for yi, a_, b_ in zip(y, vd, vk):
        ax.text(max(a_, b_, 0) + 0.12, yi, f'{a_ - b_:+.2f}', va='center', fontsize=7, color=WARM)
    ax.axhline(y[-1] + 0.5, color=SL, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=7.5); ax.tick_params(axis='y', length=0)
    ax.axvline(0, color=INK, lw=0.6)
    ax.grid(axis='x', color=SLL, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel('contribution to home margin (points: ± minutes share × net rating; home edge from frozen calibration)\n'
                  'orange numbers: DUNCAN − DARKO', fontsize=8)
    hm = code.split('/')[1]
    ax.set_title(f'{hm[3:]} (home) vs {hm[:3]}, {day}: why DUNCAN and DARKO disagree')
    ax.legend(loc='lower left', fontsize=7.5)
    x0, x1 = ax.get_xlim(); ax.set_xlim(x0, x1 + 0.6)
    fig.savefig(fd / f'game_{day}_{hm}.png'); plt.close(fig)
    print('figures in', fd)


# ------------------------------------------------------------------------------------------------------- in-game
def ingame(day, run='', only=None):
    """How each model's view of a played game rises and falls over its 48 minutes (descriptive, after the fact).
    Uses the ratings and forecast published for `day` (nothing refit) and the game's real stints
    (results/latent/ms2_stints_2627.pkl). Per stint, with p = mean of the two teams' possessions:
      expected margin   p/100 x (home edge + sum net(home five) - sum net(away five)); DUNCAN home edge = b_home,
                        DARKO home edge = its calibrated home points spread over the game by possession share.
                        Each player's part is +/- p/100 x net, so the per-player parts add up exactly.
      win probability   what the pregame forecast implies once the score so far is known: final margin ~
                        N(score now + m x f, sigma^2 f), f = share of regulation left, sigma = 1.702 / slope of the
                        model's frozen logistic calibration, m = sigma x Phi^-1(forecast p) so minute 0 equals the
                        published probability. It does not know who is on the floor next; it is not a scored model.
    Writes results/explain/ingame_{day}{run}.parquet (per stint) and .json (per game, per player), and figures."""
    import pickle
    from scipy.stats import norm
    S = pickle.load(open(LAT / 'ms2_stints_2627.pkl', 'rb')); G = S['games']
    fc = json.load(open(LIVE / 'forecasts' / f'{day}{run}.json'))
    z = np.load(LIVE / 'data/ratings' / f'{day}.npz', allow_pickle=True)
    pix = {int(p): i for i, p in enumerate(z['pids'])}; th, bb = z['theta'], z['b']; n = len(pix)
    dkx = {int(r['nba_id']): r for r in darko_rows(day)}
    cal = fc['calibration']; he_d = cal['darko']['intercept'] / cal['darko']['slope']
    v = lambda x: -1.0 if x is None else float(x)
    name = lambda p: dkx.get(p, {}).get('player_name', str(p))
    net_u = lambda p: float(th[pix[p]] - th[n + pix[p]]) if p in pix else 0.0
    net_d = lambda p: v(dkx.get(p, {}).get('o_dpm')) + v(dkx.get(p, {}).get('d_dpm'))
    by = {}
    for st in S['stints']:
        by.setdefault(st['game_id'], []).append(st)
    frames, summ = [], []
    for g in fc['games']:
        if 'ours_p' not in g or g['gid'] not in by or (only and only not in g['code']):
            continue
        st = sorted(by[g['gid']], key=lambda x: x['t0'])
        tot = sum(np.mean(x['poss_team']) for x in st); rows = []
        for x in st:
            hf, af = x['lineup']; pp = np.mean(x['poss_team']) / 100
            r = dict(game=g['code'], t0=x['t0'] / 60, t1=x['t1'] / 60, margin0=x['score0'][1] - x['score0'][0],
                     pts_home=x['pts'][0], pts_away=x['pts'][1], poss=2 * pp * 100,
                     exp_duncan=pp * (bb[1] + sum(map(net_u, hf)) - sum(map(net_u, af))),
                     exp_darko=pp * 100 * he_d / tot + pp * (sum(map(net_d, hf)) - sum(map(net_d, af))),
                     home_five=[name(p) for p in hf], away_five=[name(p) for p in af])
            rows.append(r)
        d = pd.DataFrame(rows); frames.append(d)
        fin = G[g['gid']]['final']
        P = {}
        for p in {p for x in st for side in x['lineup'] for p in side}:
            sg = 1 if any(p in x['lineup'][0] for x in st) else -1
            on = [x for x in st if p in x['lineup'][0] or p in x['lineup'][1]]
            pm = sum(np.mean(x['poss_team']) / 100 for x in on)
            P[p] = dict(player=name(p), side='home' if sg > 0 else 'away', minutes=sum(x['t1'] - x['t0'] for x in on) / 60,
                        duncan=sg * pm * net_u(p), darko=sg * pm * net_d(p), rated_by_duncan=p in pix,
                        on_court_pm=sum((x['pts'][0] - x['pts'][1]) for x in on))   # toward home, like the expected parts
        wp = {}
        for tag, key in (('duncan', 'ours'), ('darko', 'darko')):
            sig = 1.702 / cal[key]['slope']; m = sig * norm.ppf(g[key + '_p'])
            f = np.clip(1 - d.t0 / 48, 1e-6, None)
            wp[tag] = norm.cdf((d.margin0 + m * f) / (sig * np.sqrt(f)))
            d['wp_' + tag] = wp[tag]
        summ.append(dict(game=g['code'], final_home_away=list(fin), final_margin=fin[0] - fin[1],
                         pregame=dict(duncan_p=g['ours_p'], darko_p=g['darko_p'], duncan_margin=g['ours_margin'], darko_margin=g['darko_margin']),
                         expected_from_real_lineups=dict(duncan=float(d.exp_duncan.sum()), darko=float(d.exp_darko.sum())),
                         stint_points_margin=int(d.pts_home.sum() - d.pts_away.sum()),
                         players=sorted(P.values(), key=lambda q: -abs(q['duncan']))))
    if not summ:
        print('no played games with stints for', day, run); return
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(OUT / f'ingame_{day}{run}.parquet', index=False)
    json.dump(dict(date=day, run=run or 'am', note=ingame.__doc__, games=summ), open(OUT / f'ingame_{day}{run}.json', 'w'), indent=1, default=float)
    for sm in summ:
        print(sm['game'], 'final', sm['final_margin'], '| pregame DUNCAN', sm['pregame']['duncan_margin'], 'DARKO', sm['pregame']['darko_margin'],
              '| from real lineups DUNCAN', round(sm['expected_from_real_lineups']['duncan'], 1), 'DARKO', round(sm['expected_from_real_lineups']['darko'], 1))
        ingame_fig(day, run, sm, out[out.game == sm['game']])


def ingame_fig(day, run, sm, d):
    import matplotlib.pyplot as plt
    _style()
    fd = OUT / 'figs'; fd.mkdir(parents=True, exist_ok=True)
    code = sm['game'].split('/')[1]; away, home = code[:3], code[3:]
    end = max(48, d.t1.max())
    fig = plt.figure(figsize=(9.6, 10))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 0.9, 1.35], hspace=0.62)
    a1, a2, a3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    t = np.r_[d.t0.values, d.t1.values[-1]]
    act = np.r_[d.margin0.values, sm['final_margin']]
    for ax in (a1, a2):
        for q in range(12, int(end), 12):
            ax.axvline(q, color=SLL, lw=0.6, zorder=0)
        ax.set_xlim(0, end)
    for ax in (a1, a2):
        ax.set_xticks([6, 18, 30, 42] + ([50.5] if end > 48 else []))
        ax.set_xticklabels(['Q1', 'Q2', 'Q3', 'Q4'] + (['OT'] if end > 48 else []))
        ax.tick_params(axis='x', length=0)
    a1.axhline(0, color=SL, lw=0.6)
    a1.step(t, act, where='post', color=INK, lw=1.6, label='actual score')
    a1.plot(t, np.r_[0, d.exp_duncan.cumsum().values], color=HL_, lw=2, label='DUNCAN expected, given who was on the floor')
    a1.plot(t, np.r_[0, d.exp_darko.cumsum().values], color=SL, lw=2, ls='--', label='DARKO expected')
    a1.set_ylabel(f'{home} lead (points)')
    a1.tick_params(axis='x', pad=2)
    a1.set_title(f'{away} at {home}, {day}: score vs what each model expected')
    a1.legend(loc='upper left', bbox_to_anchor=(0, -0.13), ncol=3, fontsize=8)
    a1.annotate(f'final {sm["final_margin"]:+d}', (t[-1], act[-1]), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8)
    tw = np.r_[d.t0.values, t[-1]]
    a2.axhline(0.5, color=SL, lw=0.6)
    a2.step(tw, np.r_[d.wp_duncan.values, float(sm['final_margin'] > 0)], where='post', color=HL_, lw=2, label='DUNCAN')
    a2.step(tw, np.r_[d.wp_darko.values, float(sm['final_margin'] > 0)], where='post', color=SL, lw=2, ls='--', label='DARKO')
    a2.set_ylim(0, 1); a2.set_yticks([0, 0.25, 0.5, 0.75, 1]); a2.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    a2.set_ylabel(f'{home} win probability')
    a2.set_title(f'Win probability as the game went (starts at the pregame forecast: DUNCAN {sm["pregame"]["duncan_p"]:.0%}, DARKO {sm["pregame"]["darko_p"]:.0%})')
    a2.legend(loc='upper left', bbox_to_anchor=(0, -0.13), ncol=2, fontsize=8)
    P = sorted(sm['players'], key=lambda q: -q['minutes'])[:14]
    P = sorted(P, key=lambda q: q['duncan'])
    y = np.arange(len(P))
    a3.axvline(0, color=SL, lw=0.6)
    a3.barh(y + 0.2, [q['duncan'] for q in P], 0.38, color=HL_, label='DUNCAN expected')
    a3.barh(y - 0.2, [q['darko'] for q in P], 0.38, color=SLL, label='DARKO expected')
    a3.scatter([q['on_court_pm'] for q in P], y, s=22, color=WARM, zorder=3, label=f'actual score margin while on court (toward {home})')
    a3.set_yticks(y); a3.set_yticklabels([f"{q['player']} ({home if q['side'] == 'home' else away}, {q['minutes']:.0f} min)" for q in P], fontsize=8)
    a3.set_xlabel(f'points toward {home}')
    a3.set_title('Who moved the expected line: each player\'s rating x possessions played (14 most minutes)')
    a3.legend(loc='upper left', bbox_to_anchor=(0, -0.17), ncol=3, fontsize=8)
    fig.text(0.01, 0.015, 'Expected lines use the ratings published that morning and the real lineups, so they are what each model '
             'would have predicted had it known the rotations. Win probability uses only the pregame forecast and the score.',
             fontsize=7, color=SL)
    fig.savefig(fd / f'ingame_{day}{run}_{code}.png'); plt.close(fig)
    print('  figure', fd / f'ingame_{day}{run}_{code}.png')


if __name__ == '__main__':
    cmd, *args = sys.argv[1:]
    {'fit': lambda: fit(args), 'diff': lambda: diff(*args), 'games': lambda: games(*args), 'figs': lambda: figs(*args), 'ingame': lambda: ingame(*args)}[cmd]()
