"""SPORTVU.md Test A: the frozen duncan-3 mover rule on the 2016 trade deadline, tracking from SportVU 2015-16.

  python sportvu_d3.py export   (PC) BORIS possessions + BOWEN trajectories from the SportVU archive
                                     -> results/archetypes/poss_2016.npz, results/world/traj_2016.npz
  python sportvu_d3.py reps     (PC) BORIS mixture + attacker descriptors -> results/world/chrono_dl2016/
  WM_SEASONS=2016 WM_CUT=2016-02-18 WM_DIR=chrono_dl2016 python world_model.py      (PC GPU) -> chrono_dl2016/pred.npz
  python sportvu_d3.py test     (PC) -> results/sportvu/d3_2016.json
Rule, movers, scheme depth, role crowding and scoring as corrected_movers_trk.py (one event).
"""
import json, sys
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd

from masked_paths import ROOT

ZIP = Path(r'D:\sportvu-2015\NBA-2015-16-SportVU-Tracking.zip')
TAG, CUT, NAME = 'dl2016', '2016-02-18', '2016 deadline'
OUT = ROOT / 'results/sportvu'


def export():
    import archetypes
    archetypes.ARCHIVES.clear(); archetypes.ARCHIVES[2016] = ZIP
    archetypes.main()
    import traj_export
    assert traj_export.ARCHIVES is archetypes.ARCHIVES
    traj_export.main()


def reps():
    import archetype_mix as am
    z = dict(np.load(am.A / 'poss_2016.npz')); OFF_F = list(z['off_f'])
    sel = z['date'] < CUT; assert sel.all()
    Fraw = z['fo'][sel].reshape(-1, len(OFF_F)); pid = z['off'][sel].reshape(-1)
    gm, R = am.fit(am.prep(Fraw, OFF_F), am.K_OFF)
    by = defaultdict(list)
    for r, p in enumerate(pid):
        by[int(p)].append(r)
    mix = {str(p): R[rows].mean(0).round(4).tolist() for p, rows in by.items() if len(rows) >= 60}
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs_1316.parquet'); gl = gl[(gl.game_date < CUT) & (gl.game_date >= '2015-07-01')]
    tot = gl.groupby('player_id')[['min', 'fg3a', 'fg3m', 'fta', 'ast', 'fga']].sum()
    lg3 = tot.fg3m.sum() / tot.fg3a.sum(); rows = {}
    for p, v in tot.iterrows():
        m = max(v['min'], 1)
        rows[int(p)] = [36 * v.fg3a / m, (v.fg3m + 150 * lg3) / (v.fg3a + 150), 36 * v.fta / m, 36 * v.ast / m, 0.0] + \
                       (mix.get(str(int(p))) or [np.nan] * am.K_OFF)
    A = np.array(list(rows.values()), float); mu = np.nanmean(A, 0); sd = np.nanstd(A, 0) + 1e-9
    desc = {'all': {str(p): np.nan_to_num((np.array(r) - mu) / sd).round(3).tolist() for p, r in rows.items()}}
    out = ROOT / 'results/world' / f'chrono_{TAG}'; out.mkdir(parents=True, exist_ok=True)
    json.dump(mix, open(out / 'boris_mix.json', 'w')); json.dump(desc, open(out / 'desc.json', 'w'))
    meta = dict(cut=CUT, tracked_possessions=int(sel.sum()), tracked_games=int(len(np.unique(z['gid']))),
                players_with_mix=len(mix), players_with_desc=len(rows), source='SportVU 2015-16 (SPORTVU.md)')
    json.dump(meta, open(out / 'meta.json', 'w'), indent=1); print(meta)


def test():
    import ms_spm as sp
    import ms_stint_eval as se
    import fresh1516 as fr
    from corrected_movers import tx_team_at, LAMS_PIT
    from corrected_movers_trk import team_schemes
    from ms_movers import MIN_PRE, MIN_POST
    Dt = fr.FData(); n = Dt.n; Dk = fr.load_darko(); pid_of = np.array(Dt.pids)
    season = np.array([Dt.G[Dt.gids[g]]['season'] for g in Dt.GI])
    tx = defaultdict(list)
    for r in json.load(open(ROOT / 'results/latent/transactions.json')):
        if r['PLAYER_ID'] and r['Transaction_Type'] in ('Trade', 'Signing', 'AwardOnWaivers', 'Waive'):
            tx[int(r['PLAYER_ID'])].append((r['TRANSACTION_DATE'][:10], r['Transaction_Type'], int(r['TEAM_ID'])))
    for v in tx.values():
        v.sort()
    cut = sp.dnum(CUT)
    post = (Dt.DAY >= cut) & (season == season[np.flatnonzero(Dt.DAY >= cut)[0]])
    pre = (Dt.DAY < cut) & (Dt.DAY >= cut - 300)
    a, b, lastg = defaultdict(float), defaultdict(float), {}
    for i in np.flatnonzero(pre):
        for p in Dt.O[i]:
            a[(p, Dt.off_team[i])] += Dt.W[i]
            if Dt.DAY[i] >= lastg.get(p, (0, 0))[0]:
                lastg[p] = (Dt.DAY[i], Dt.off_team[i])
        for p in Dt.D[i]:
            a[(p, Dt.def_team[i])] += Dt.W[i]
    for i in np.flatnonzero(post):
        for p in Dt.O[i]:
            b[(p, Dt.off_team[i])] += Dt.W[i]
        for p in Dt.D[i]:
            b[(p, Dt.def_team[i])] += Dt.W[i]
    last = {}
    for (p, t), w in a.items():
        if w >= MIN_PRE and w > last.get(p, (0, 0))[1]:
            last[p] = (t, w)
    newt = {}; mv = np.zeros(n, bool); el = np.zeros(n, bool)
    for p, (t0, _) in last.items():
        ld, lt = lastg[p]
        tc = tx_team_at(tx, int(pid_of[p]), lt, date.fromordinal(int(ld)).isoformat(), CUT)
        if tc is not None and tc != t0:
            newt[p] = tc; mv[p] = True; el[p] = b.get((p, tc), 0) >= MIN_POST
    S, n_pred = team_schemes(TAG, CUT)
    M = {int(k): np.array(v) for k, v in json.load(open(ROOT / 'results/world' / f'chrono_{TAG}' / 'boris_mix.json')).items()}
    roster = defaultdict(list)
    for (p, t), w in a.items():
        roster[t].append((p, w))

    def occ(t, ex):
        v = [(M[int(pid_of[p])], w) for p, w in roster.get(t, []) if p != ex and int(pid_of[p]) in M]
        if not v:
            return None
        W_ = np.array([w for _, w in v]); return (np.array([q for q, _ in v]) * W_[:, None]).sum(0) / W_.sum()
    ds, dr = {}, {}
    for p, tn in newt.items():
        to = last[p][0]
        if to in S and tn in S:
            ds[p] = abs(S[tn] - S[to])
        pm, on, oo = M.get(int(pid_of[p])), occ(tn, p), occ(to, p)
        if pm is not None and on is not None and oo is not None:
            dr[p] = abs(float(pm @ on) - float(pm @ oo))

    def zs(d):
        if len(d) < 3:
            return {}
        v = np.array(list(d.values())); return {p: (x - v.mean()) / (v.std() + 1e-9) for p, x in d.items()}
    zr, zd = zs(dr), zs(ds)
    info = dict(cut=CUT, tx_movers=int(mv.sum()), eligible=int(el.sum()), with_scheme=len(ds), with_role=len(dr),
                pred_possessions=n_pred, teams_with_scheme=len(S))
    y = Dt.luck_target(cut, 0.5); m = Dt.spm_prior(cut, y); trn = np.flatnonzero(Dt.DAY < cut)
    vrow = np.flatnonzero((Dt.DAY >= cut - sp.VAL_DAYS) & (Dt.DAY < cut))
    pr = lambda th, bb, r: bb[0] + bb[1] * Dt.H[r] + th[Dt.O[r]].sum(1) + th[n + Dt.D[r]].sum(1)
    vcut = int(Dt.DAY[vrow].min()); yv = Dt.luck_target(vcut, 0.5); mvv = Dt.spm_prior(vcut, yv); trv = np.flatnonzero(Dt.DAY < vcut)
    best, bsse = None, np.inf
    for L in LAMS_PIT:
        t_, b_ = Dt.ridge(trv, yv, mvv, L, vcut); p_ = pr(t_, b_, vrow); c_ = se.lin_fit([p_, Dt.H[vrow]], Dt.Y[vrow], Dt.W[vrow])
        s_ = float(np.sum(Dt.W[vrow] * (Dt.Y[vrow] - se.lin_pred(c_, [p_, Dt.H[vrow]])) ** 2))
        if s_ < bsse:
            best, bsse = L, s_
    info['lam_pit'] = best
    rows = np.flatnonzero(post); Y, W = Dt.Y[rows], Dt.W[rows]; ybar = np.average(Dt.Y[vrow], weights=Dt.W[vrow])
    strata = {'tx': mv[Dt.O[rows]].any(1) | mv[Dt.D[rows]].any(1), 'eligible': el[Dt.O[rows]].any(1) | el[Dt.D[rows]].any(1)}
    preds = {}
    for Ltag, L in (('3000', 3000.0), ('pit', best)):
        th, bb = Dt.ridge(trn, y, m, L, cut)
        for an, bo, bd in (('flat', 0.0, 0.0), ('trk', 0.15, 0.15), ('placebo', -0.15, -0.15)):
            k = np.ones(2 * n)
            for p in newt:
                k[p] = np.clip(0.5 - bo * zr.get(p, 0.0), 0.05, 0.95); k[n + p] = np.clip(0.5 - bd * zd.get(p, 0.0), 0.05, 0.95)
            t2 = m + k * (th - m); c = se.lin_fit([pr(t2, bb, vrow), Dt.H[vrow]], Dt.Y[vrow], Dt.W[vrow])
            preds[f'{an}_{Ltag}'] = se.lin_pred(c, [pr(t2, bb, rows), Dt.H[rows]])
    o_, d_ = se.darko_vec(Dk, Dt.pids, CUT); dkf = lambda r: [o_[Dt.O[r]].sum(1), d_[Dt.D[r]].sum(1), Dt.H[r]]
    preds['darko'] = se.lin_pred(se.lin_fit(dkf(vrow), Dt.Y[vrow], Dt.W[vrow]), dkf(rows))
    se_ = {an: W * (Y - pv) ** 2 for an, pv in preds.items()}; st = W * (Y - ybar) ** 2
    ug, gi = np.unique(Dt.GI[rows], return_inverse=True); rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(ug), len(ug)) for _ in range(2000)]
    res = dict(event=info, strata={})
    for strat, mk in strata.items():
        S_t = np.bincount(gi, st * mk, len(ug)); E = {an: np.bincount(gi, v * mk, len(ug)) for an, v in se_.items()}
        out = {}
        for an in E:
            out[an] = dict(r2=round(float(1 - E[an].sum() / S_t.sum()), 6))
            refs = [f"flat_{an.split('_')[1]}"] if an.startswith(('trk', 'placebo')) else []
            for r_ in refs + ['darko']:
                if r_ == an:
                    continue
                g = [(E[r_][i].sum() - E[an][i].sum()) / S_t[i].sum() for i in idx]
                out[an][f'gain_vs_{r_}'] = round(float((E[r_].sum() - E[an].sum()) / S_t.sum()), 6)
                out[an][f'gain_vs_{r_}_ci'] = np.percentile(g, [2.5, 97.5]).round(6).tolist()
        res['strata'][strat] = out
    res['primary_trk_minus_flat_3000_tx'] = res['strata']['tx']['trk_3000']
    res['primary_pass'] = res['strata']['tx']['trk_3000']['gain_vs_flat_3000_ci'][0] > 0
    OUT.mkdir(parents=True, exist_ok=True); json.dump(res, open(OUT / 'd3_2016.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'export': export, 'reps': reps, 'test': test}[sys.argv[1]]()
