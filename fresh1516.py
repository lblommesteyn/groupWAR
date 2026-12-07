"""FRESH1516.md: frozen duncan-2 vs DARKO, pregame, on 2014-15 and 2015-16 (data 2013-16 only).

  python fresh1516.py run       (PC) per block -> results/fresh1516/{b0}.npz
  python fresh1516.py summary        -> results/fresh1516/summary.json
"""
import json, sys, time
from datetime import date, timedelta
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import ms_spm as sp
import ms_stint_eval as se
import next_common as nc
from ms_fit import Pregame

OUT = nc.ROOT / 'results/fresh1516'
LAT = nc.ROOT / 'results/latent'
BM = nc.ROOT / 'results/benchmarks'
SEASONS = (2015, 2016)     # 2016 = 2015-16 (primary)


class FData(nc.NData):
    def __init__(self):
        sp.Data.__init__(self, files=('ms2_stints_1316.pkl',), gamelogs='gamelogs_1316.parquet')
        assert max(g['date'] for g in self.G.values()) < '2016-07-01'
        gm = pd.read_parquet(LAT / 'games_1316.parquet').drop_duplicates('game_id')
        self.GM = {str(r.game_id): r for r in gm.itertuples()}
        gid = np.array(self.gids)[self.GI]
        h = np.array([int(self.GM[g].team_id_home) for g in gid]); a = np.array([int(self.GM[g].team_id_away) for g in gid])
        self.off_team = np.where(self.H == 1, h, a); self.def_team = np.where(self.H == 1, a, h)
        self.gix = {g: i for i, g in enumerate(self.gids)}


def load_darko():
    H = json.load(open(BM / 'darko_history.json')); H2 = json.load(open(BM / 'darko_history_1316.json'))
    for k, v in H2.items():
        H.setdefault(k, v)
    out = {}
    for p, h in H.items():
        if 'o_dpm' not in h:
            continue
        rows = sorted((d, o, de) for d, o, de, f in zip(h['date'], h['o_dpm'], h['d_dpm'], h.get('future_game', [0] * len(h['date'])))
                      if o is not None and de is not None and not f)
        out[int(p)] = ([r[0] for r in rows], [(r[1], r[2]) for r in rows])
    return out


def blocks(Dt, season):
    ds = sorted(str(r.game_date)[:10] for r in Dt.GM.values() if int(r.season) == season)
    b = [date.fromisoformat(ds[0]) + timedelta(days=30)]; end = date.fromisoformat(ds[-1]) + timedelta(days=1)
    while b[-1] < end:
        b.append(min(b[-1] + timedelta(days=30), end))
    return [(str(x), str(y)) for x, y in zip(b[:-1], b[1:])]


def games_between(Dt, lo, hi):
    return sorted((g for g, r in Dt.GM.items() if lo <= str(r.game_date)[:10] < hi), key=lambda g: (str(Dt.GM[g].game_date), g))


def d2_fit(Dt, cut):
    rows = np.flatnonzero((Dt.DAY < cut) & (Dt.DAY >= cut - 10))     # point-in-time movers (AUDIT d2_nohs)
    th, b, *_ = nc.duncan2(Dt, cut, rows)
    return th, b


def run():
    Dt = FData(); PG = Pregame(Dt, gamelogs='gamelogs_1316.parquet'); Dk = load_darko(); OUT.mkdir(parents=True, exist_ok=True)
    win = lambda gs: np.array([int(Dt.GM[g].pts_home > Dt.GM[g].pts_away) for g in gs])
    for season in SEASONS:
        for b0, b1 in blocks(Dt, season):
            t0 = time.time()
            vcut_s = str(date.fromisoformat(b0) - timedelta(days=sp.VAL_DAYS))
            val = [g for g in games_between(Dt, vcut_s, b0) if PG.teams(g) is not None]
            test = [g for g in games_between(Dt, b0, b1) if PG.teams(g) is not None]
            yv, yt = win(val), win(test)
            cut, vcut = sp.dnum(b0), sp.dnum(vcut_s)
            fv, ft = d2_fit(Dt, vcut), d2_fit(Dt, cut)
            save = dict(gid=np.array(test), win=yt, season=season, n_val=len(val))
            xv = np.array([PG.ours(*fv, g) for g in val]); xt = np.array([PG.ours(*ft, g) for g in test])
            save['d2'] = LogisticRegression(C=1e4).fit(xv[:, None], yv).predict_proba(xt[:, None])[:, 1]
            dv = np.array([PG.darko(Dk, vcut_s, g) for g in val]); dt = np.array([PG.darko(Dk, b0, g) for g in test])
            save['darko'] = LogisticRegression(C=1e4).fit(dv[:, None], yv).predict_proba(dt[:, None])[:, 1]
            save['blend'] = (save['d2'] + save['darko']) / 2
            # stint R2 on test games with stints (validation linear map), as Block.score / Block.darko
            vr = Dt.rows_for([g for g in val if g in Dt.gix]); tr = Dt.rows_for([g for g in test if g in Dt.gix])
            ybar = np.average(Dt.Y[vr], weights=Dt.W[vr])
            lc = se.lin_fit([Dt.pred_rows(*fv, vr), Dt.H[vr]], Dt.Y[vr], Dt.W[vr])
            ps = se.lin_pred(lc, [Dt.pred_rows(*ft, tr), Dt.H[tr]])
            o, d = se.darko_vec(Dk, Dt.pids, vcut_s); o2, d2 = se.darko_vec(Dk, Dt.pids, b0)
            lk = se.lin_fit([o[Dt.O[vr]].sum(1), d[Dt.D[vr]].sum(1), Dt.H[vr]], Dt.Y[vr], Dt.W[vr])
            pk = se.lin_pred(lk, [o2[Dt.O[tr]].sum(1), d2[Dt.D[tr]].sum(1), Dt.H[tr]])
            save.update(sst=np.sum(Dt.W[tr] * (Dt.Y[tr] - ybar) ** 2), d2_sse=np.sum(Dt.W[tr] * (Dt.Y[tr] - ps) ** 2),
                        darko_sse=np.sum(Dt.W[tr] * (Dt.Y[tr] - pk) ** 2), b0=b0, b1=b1)
            np.savez(OUT / f'{b0}.npz', **save)
            print(season, b0, len(val), len(test), {k: round(float(nc.ll(save[k], yt).mean()), 4) for k in ('d2', 'darko', 'blend')},
                  f'{time.time() - t0:.0f}s', flush=True)


def summary():
    Z = sorted((dict(np.load(f, allow_pickle=True)) for f in OUT.glob('*.npz')), key=lambda z: str(z['b0']))
    res = {}
    for season in SEASONS:
        S = [z for z in Z if int(z['season']) == season]; nb = len(S)
        y = np.concatenate([z['win'] for z in S]); blk = np.concatenate([np.full(len(z['win']), i) for i, z in enumerate(S)])
        L = {k: nc.ll(np.concatenate([z[k] for z in S]), y) for k in ('d2', 'darko', 'blend')}
        bb = np.random.default_rng(0).integers(0, nb, (2000, nb)); idx = [np.flatnonzero(blk == i) for i in range(nb)]
        ns = np.array([len(i) for i in idx])

        def diff(a, b):
            dd = L[a] - L[b]; s = np.array([dd[i].sum() for i in idx]); bd = s[bb].sum(1) / ns[bb].sum(1)
            return dict(d=round(float(dd.mean()), 5), ci=[round(float(x), 5) for x in np.percentile(bd, [2.5, 97.5])])
        sst = sum(float(z['sst']) for z in S)
        res[str(season)] = dict(
            blocks=nb, games=int(len(y)), home_win=round(float(y.mean()), 3),
            log_loss={k: round(float(v.mean()), 5) for k, v in L.items()},
            d2_minus_darko=diff('d2', 'darko'), blend_minus_darko=diff('blend', 'darko'), blend_minus_d2=diff('blend', 'd2'),
            stint_r2={k: round(1 - sum(float(z[f'{k}_sse']) for z in S) / sst, 5) for k in ('d2', 'darko')},
            by_block={str(z['b0']): dict(n=int(len(z['win'])), **{k: round(float(nc.ll(z[k], z['win']).mean()), 4)
                                                                  for k in ('d2', 'darko')}) for z in S})
    nc.jdump(res, OUT / 'summary.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'run': run, 'summary': summary}[sys.argv[1]]()
