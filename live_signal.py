"""DUNCAN_NEXT.md S1: stint-level live scoring of duncan-2 vs DARKO, with frozen linear maps.

Three steps, in this order (the protocol requires the maps to be committed before any live stint is scored):

  python live_signal.py extract        (PC: needs results/latent/ms2_stints_2627.pkl)
      Fit window 2026-10-28 .. 2026-11-26: for every game day d in it, duncan-2 is refit at cutoff d exactly as
      live_forecast.py does (spm_lpit_h, half point-in-time luck target, box prior, ridge lambda 3000, 0.5 pull for
      movers), on games before d only. Player offense / defense sums for that day's stints are saved, with DARKO's
      point-in-time o_dpm / d_dpm from results/benchmarks/darko_history.json (no saved DARKO tables exist before
      2026-11-27). Live window (>= 2026-11-27): only the raw stint rows (ten player ids, home flag, targets,
      possessions) are written; nothing is predicted or scored here.
      Writes results/live_signal/fit_rows.npz and live_rows.npz.
  python live_signal.py fit            (Mac or PC)
      Possession-weighted least squares of stint points per 100 on (intercept, home, offense sum, defense sum), one
      map per model, fit on fit_rows only. Writes results/live_signal/maps.json with a SHA-256 of the coefficients.
  python live_signal.py score          (Mac: needs court-live data/ratings and data/darko)
      Applies the frozen maps to live stints: DUNCAN from court-live data/ratings/{date}.npz (the latest published
      file dated on or before the game date when that day has none), DARKO from data/darko/{date}.json.gz (missing
      -1, as live). Possession-weighted SSE / R2 of points per 100 and of the luck-adjusted targets, DUNCAN minus
      DARKO, paired game bootstrap (2,000 draws, seed 0).
  python live_signal.py all            (Mac) S1 score + S2 (margin RMSE) + S3 (DraftKings close from court-edge
      data/odds.jsonl) on the games court-live score.py counts, per run; writes results/live_signal/s123.json.
      score.collect() rewrites court-live data/scoring_audit.json: restore it afterwards with
      git -C ~/code/court-live checkout -- data/scoring_audit.json
"""
import gzip, hashlib, json, sys
from datetime import date
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTD = HERE / 'results' / 'live_signal'
FIT_FROM, FIT_TO, LIVE_FROM = '2026-10-28', '2026-11-26', '2026-11-27'
LAM, K_MV = 3000.0, 0.5      # duncan-2 (live_forecast.VERSIONS)
LIVE = Path.home() / 'code' / 'court-live'


def dnum(s):
    return date.fromisoformat(str(s)[:10]).toordinal()


def dstr(o):
    return date.fromordinal(int(o)).isoformat()


# ---------------------------------------------------------------- extract (PC)
def duncan2_at(Dt, cut):
    """duncan-2 ratings at cutoff `cut` (ordinal), as live_forecast.main() but with each player's current team taken
    from his most recent stint before the cutoff (DARKO's tm_id is not saved for these dates)."""
    import ms_spm as sp
    y_ = Dt.luck_target(cut, 0.5); m_ = Dt.spm_prior(cut, y_)
    th, b = Dt.ridge(np.flatnonzero(Dt.DAY < cut), y_, m_, LAM, cut)
    k = np.ones(2 * Dt.n)
    rec = np.flatnonzero((Dt.DAY < cut) & (Dt.DAY >= cut - 120))
    cnt = {}
    for i in rec:
        for p_ in Dt.O[i]:
            cnt[(p_, Dt.off_team[i])] = cnt.get((p_, Dt.off_team[i]), 0) + Dt.W[i]
    last = {}
    for (p_, t_), w_ in cnt.items():
        if w_ > last.get(p_, (0, 0))[1]:
            last[p_] = (t_, w_)
    past = np.flatnonzero(Dt.DAY < cut)
    cur = {}   # latest stint before the cutoff (only players with a stint in the 120 days can be movers)
    order = rec[np.argsort(Dt.DAY[rec], kind='stable')]
    for i in order:
        for p_ in Dt.O[i]:
            cur[p_] = Dt.off_team[i]
        for p_ in Dt.D[i]:
            cur[p_] = Dt.def_team[i]
    for p_, (t_, _) in last.items():
        c = cur.get(p_)
        if c and c != t_:
            k[p_] *= K_MV; k[Dt.n + p_] *= K_MV
    th = m_ + k * (th - m_)
    # live npz files contain only players already in the stint data; anyone else contributes 0 (calibrate_live.our_margin)
    seen = np.zeros(Dt.n, bool); seen[Dt.O[past].ravel()] = True; seen[Dt.D[past].ravel()] = True
    th[:Dt.n][~seen] = 0.0; th[Dt.n:][~seen] = 0.0
    return th, b


def extract():
    sys.path.insert(0, str(HERE))
    import ms_stint_eval as se
    from ms_fix import FData
    Dt = FData(); n = Dt.n
    OUTD.mkdir(parents=True, exist_ok=True)
    gid = np.array(Dt.gids)[Dt.GI]
    f0, f1, l0 = dnum(FIT_FROM), dnum(FIT_TO), dnum(LIVE_FROM)
    Dk = se.load_darko_od()
    fit = np.flatnonzero((Dt.DAY >= f0) & (Dt.DAY <= f1))
    cols = {k: np.zeros(len(fit)) for k in ('du_o', 'du_d', 'dk_o', 'dk_d')}
    pos = {r: j for j, r in enumerate(fit)}
    for day in sorted(set(Dt.DAY[fit])):
        rows = fit[Dt.DAY[fit] == day]; j = [pos[r] for r in rows]
        th, b = duncan2_at(Dt, int(day))
        cols['du_o'][j] = th[Dt.O[rows]].sum(1); cols['du_d'][j] = th[n + Dt.D[rows]].sum(1)
        o, d = se.darko_vec(Dk, Dt.pids, dstr(day))
        cols['dk_o'][j] = o[Dt.O[rows]].sum(1); cols['dk_d'][j] = d[Dt.D[rows]].sum(1)
        print(dstr(day), len(rows), 'rows', 'darko rated', int((o > -1).sum()), flush=True)
    np.savez(OUTD / 'fit_rows.npz', day=Dt.DAY[fit], gid=gid[fit], H=Dt.H[fit], Y=Dt.Y[fit], YL=Dt.YL[fit],
             W=Dt.W[fit], **cols)
    live = np.flatnonzero(Dt.DAY >= l0)
    P = np.array(Dt.pids)
    # point-in-time full luck removal at each game's own date (sensitivity target)
    ylp = np.zeros(len(live))
    for day in sorted(set(Dt.DAY[live])):
        m = Dt.DAY[live] == day
        ylp[m] = Dt.luck_target(int(day), 1.0)[live[m]]
    np.savez(OUTD / 'live_rows.npz', day=Dt.DAY[live], gid=gid[live], H=Dt.H[live], Y=Dt.Y[live], YL=Dt.YL[live],
             YLP=ylp, W=Dt.W[live], O=P[Dt.O[live]], D=P[Dt.D[live]])
    print('fit rows', len(fit), 'games', len(set(gid[fit])), '| live rows', len(live), 'games', len(set(gid[live])),
          dstr(Dt.DAY[live].min()) if len(live) else '', dstr(Dt.DAY[live].max()) if len(live) else '')


# ---------------------------------------------------------------- fit (frozen maps)
def wls(X, y, w):
    A = np.column_stack([np.ones(len(y))] + X); sw = np.sqrt(w)
    return np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]


def maps_hash(maps):
    return hashlib.sha256(json.dumps(maps, sort_keys=True).encode()).hexdigest()


def fit():
    F = dict(np.load(OUTD / 'fit_rows.npz', allow_pickle=True))
    assert F['day'].max() < dnum(LIVE_FROM)
    y, w, h = F['Y'], F['W'], F['H']
    maps = {}
    for k, o, d in (('duncan', 'du_o', 'du_d'), ('darko', 'dk_o', 'dk_d')):
        c = wls([h, F[o], F[d]], y, w)
        maps[k] = dict(zip(('intercept', 'home', 'offense_sum', 'defense_sum'), map(float, c)))
    doc = dict(protocol='DUNCAN_NEXT.md S1 (court-model 2e5eb53)', fit_window=[FIT_FROM, FIT_TO],
               rows=int(len(y)), games=int(len(set(F['gid']))), possessions=float(w.sum()), target='points per 100',
               features='intercept, home, sum of the 5 offensive players offense ratings, sum of the 5 defensive players defense ratings',
               duncan_ratings='duncan-2 refit at each game day (cutoff = that day, games before it only), live_forecast.py algorithm; current team for the mover pull = team of the player\'s latest stint before the cutoff',
               darko_ratings='results/benchmarks/darko_history.json point-in-time (latest row strictly before the day, future_game rows dropped; values after 2026-11-18 not in the copy; recomputed history, see DARKO_HISTORY.md); unrated -1',
               maps=maps, sha256=maps_hash(maps))
    json.dump(doc, open(OUTD / 'maps.json', 'w'), indent=1)
    print(json.dumps(doc, indent=1))


# ---------------------------------------------------------------- score (live)
def darko_rows(day):
    p = json.loads(gzip.open(LIVE / 'data' / 'darko' / f'{day}.json.gz').read())
    d = [nd for nd in p['nodes'] if nd and nd.get('type') == 'data'][-1]['data']

    def dec(i):
        v = d[i]
        if isinstance(v, dict):
            return {k: dec(j) for k, j in v.items()}
        if isinstance(v, list):
            return [dec(j) for j in v]
        return v
    r = dec(0)
    cols = dict(zip(r['players']['keys'], r['players']['values']))
    v = lambda x: -1.0 if x is None else float(x)
    return {int(a): (v(o), v(de)) for a, o, de in zip(cols['nba_id'], cols['o_dpm'], cols['d_dpm'])}, r.get('ratingsThrough')


def ratings_file(day):
    fs = sorted(f for f in (LIVE / 'data' / 'ratings').glob('20*.npz') if f.stem <= day)
    return fs[-1]


def score(draws=2000, seed=0):
    M = json.load(open(OUTD / 'maps.json'))
    assert maps_hash(M['maps']) == M['sha256'], 'maps.json altered'
    L = dict(np.load(OUTD / 'live_rows.npz', allow_pickle=True))
    days = sorted(set(L['day'])); used = {}
    feat = {k: np.zeros(len(L['day'])) for k in ('du_o', 'du_d', 'dk_o', 'dk_d')}
    for dy in days:
        ds = dstr(dy); m = np.flatnonzero(L['day'] == dy)
        rf = ratings_file(ds); z = np.load(rf, allow_pickle=True)
        pix = {int(p): i for i, p in enumerate(z['pids'])}; th = z['theta']; n = len(pix)
        tO = lambda p: th[pix[p]] if p in pix else 0.0
        tD = lambda p: th[n + pix[p]] if p in pix else 0.0
        dk, through = darko_rows(ds)
        for r in m:
            feat['du_o'][r] = sum(tO(int(p)) for p in L['O'][r]); feat['du_d'][r] = sum(tD(int(p)) for p in L['D'][r])
            feat['dk_o'][r] = sum(dk.get(int(p), (-1.0, -1.0))[0] for p in L['O'][r])
            feat['dk_d'][r] = sum(dk.get(int(p), (-1.0, -1.0))[1] for p in L['D'][r])
        used[ds] = dict(duncan_ratings=rf.name, duncan_through=str(z['through']) if 'through' in z else None,
                        darko_through=through, rows=int(len(m)))
    pred = {}
    for k, o, d in (('duncan', 'du_o', 'du_d'), ('darko', 'dk_o', 'dk_d')):
        c = M['maps'][k]
        pred[k] = c['intercept'] + c['home'] * L['H'] + c['offense_sum'] * feat[o] + c['defense_sum'] * feat[d]
    games = np.unique(L['gid']); gpos = {g: i for i, g in enumerate(games)}; gi = np.array([gpos[g] for g in L['gid']])
    w = L['W']; G = len(games)
    rng = np.random.default_rng(seed); bs = rng.integers(0, G, (draws, G))
    res = dict(maps_sha256=M['sha256'], rows=int(len(w)), games=int(G), possessions=float(w.sum()),
               dates=[dstr(days[0]), dstr(days[-1])], inputs=used)
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    for tgt, name in (('Y', 'points_per_100'), ('YL', 'luck_adjusted'), ('YLP', 'luck_adjusted_pit')):
        y = L[tgt]
        sse = {k: np.bincount(gi, w * (y - pred[k]) ** 2, G) for k in pred}
        sst = np.bincount(gi, w * (y - np.average(y, weights=w)) ** 2, G)
        wg = np.bincount(gi, w, G)
        e = {}
        for k in pred:
            e[k] = dict(mse=float(sse[k].sum() / w.sum()), r2=float(1 - sse[k].sum() / sst.sum()))
        d_mse = [(sse['duncan'][b].sum() - sse['darko'][b].sum()) / wg[b].sum() for b in bs]
        d_r2 = [(sse['darko'][b].sum() - sse['duncan'][b].sum()) / sst[b].sum() for b in bs]
        e['duncan_minus_darko'] = dict(mse=e['duncan']['mse'] - e['darko']['mse'], mse_ci=q(d_mse),
                                       r2=e['duncan']['r2'] - e['darko']['r2'], r2_ci=q(d_r2))
        res[name] = e
    return res



# ---------------------------------------------------------------- S2 / S3 (forecast margins, market)
ESPN = {'GS': 'GSW', 'NO': 'NOP', 'NY': 'NYK', 'SA': 'SAS', 'UTAH': 'UTA', 'WSH': 'WAS'}
ODDS = Path.home() / 'code' / 'court-edge' / 'data' / 'odds.jsonl'


def counted_rows():
    """Games score.py counts, per run (score.collect(); it rewrites court-live data/scoring_audit.json, which the
    caller restores with git checkout)."""
    sys.path.insert(0, str(LIVE))
    import score
    rows, *_ = score.collect()
    return {run: [r for r in rr if r['ver'] == 'duncan-2'] for run, rr in rows.items()}


def market():
    out = {}
    for line in ODDS.open():
        r = json.loads(line)
        sp_ = ((r.get('close') or {}).get('home') or {}).get('spread')
        h, a = ESPN.get(r['home'], r['home']), ESPN.get(r['away'], r['away'])
        out[(r['date'], a + h)] = dict(close=None if sp_ is None else -sp_, final=r['home_pts'] - r['away_pts'],
                                       open=None if not r.get('open') else (None if r['open']['home']['spread'] is None else -r['open']['home']['spread']))
    return out


def s2_s3(rows, draws=2000, seed=0, espn_finals=True):
    """espn_finals: final margin from ESPN's box score (court-edge odds.jsonl) instead of score.py's Game Pulse
    reconstruction, which is wrong for a few games (see final_mismatch_vs_espn)."""
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    mk = market()
    res = {}
    for run, rr in rows.items():
        if espn_finals:
            rr = [dict(r, margin=mk[(r['date'], r['code'].split('/')[-1])]['final']) for r in rr]
        y = np.array([r['margin'] for r in rr], float); G = len(rr)
        rng = np.random.default_rng(seed); bs = rng.integers(0, G, (draws, G))
        S2 = dict(games=G, dates=[rr[0]['date'], rr[-1]['date']] if rr else None)
        for a, b in (('ours', 'darko'), ('ours_inj', 'darko_inj')):
            ea = np.array([r['m'][a] for r in rr]) - y; eb = np.array([r['m'][b] for r in rr]) - y
            d = [rmse(ea[i]) - rmse(eb[i]) for i in bs]
            S2[a] = rmse(ea); S2[b] = rmse(eb)
            S2[f'{a}_minus_{b}'] = dict(rmse=rmse(ea) - rmse(eb), ci=q(d))
        # S3: games with a DraftKings close; final margins cross-checked against ESPN's
        keep, mkt, bad = [], [], []
        for i, r in enumerate(rr):
            m = mk.get((r['date'], r['code'].split('/')[-1]))
            if m and m['close'] is not None:
                if m['final'] != r['margin']:
                    bad.append(r['gid'])
                keep.append(i); mkt.append(m['close'])
        k = np.array(keep); x0 = np.array(mkt, float); yk = y[k]; Gk = len(k)
        rng = np.random.default_rng(seed); bk = rng.integers(0, Gk, (draws, Gk))
        S3 = dict(games=Gk, missing_close=G - Gk, final_mismatch_vs_espn=bad, market_rmse=rmse(x0 - yk))
        em = x0 - yk
        for name in ('ours', 'darko', 'ours_inj', 'darko_inj'):
            xm = np.array([rr[i]['m'][name] for i in k], float)
            e = xm - yk; dx = xm - x0; ry = yk - x0
            beta = lambda i: float(dx[i] @ ry[i] / (dx[i] @ dx[i]))
            S3[name] = dict(rmse=rmse(e), rmse_minus_market=rmse(e) - rmse(em),
                            rmse_minus_market_ci=q([rmse(e[i]) - rmse(em[i]) for i in bk]),
                            beta=beta(np.arange(Gk)), beta_ci=q([beta(i) for i in bk]),
                            corr_model_market=float(np.corrcoef(xm, x0)[0, 1]))
        for a, b in (('ours', 'darko'), ('ours_inj', 'darko_inj')):
            ea = np.array([rr[i]['m'][a] for i in k]) - yk; eb = np.array([rr[i]['m'][b] for i in k]) - yk
            S3[f'{a}_minus_{b}'] = dict(rmse=rmse(ea) - rmse(eb), ci=q([rmse(ea[i]) - rmse(eb[i]) for i in bk]))
        res[run] = dict(S2=S2, S3=S3)
    return res


def all_():
    s1 = score()
    rows = counted_rows()
    out = dict(S1=s1, finals_espn=s2_s3(rows), finals_scorepy=s2_s3(rows, espn_finals=False),
               note='S2/S3 use only games score.py counts (duncan-2, receipt before tip), am and pm runs separately; '
                    'paired game bootstrap 2000 draws seed 0. finals_espn = final margins from ESPN (primary); '
                    'finals_scorepy = the Game Pulse finals score.py uses, which disagree with ESPN on some games')
    json.dump(out, open(OUTD / 's123.json', 'w'), indent=1)
    print('wrote', OUTD / 's123.json')


if __name__ == '__main__':
    {'extract': extract, 'fit': fit, 'score': lambda: print(json.dumps(score(), indent=1)), 'all': all_}[sys.argv[1]]()
