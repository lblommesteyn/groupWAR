"""FORECAST_ADJ.md: star-absence adjustments to duncan-2 pregame margins (next5 harness).
  python forecast_adj.py   (PC; needs results/star_absence/{team_games,star_out,stars,deltas}.parquet) -> results/forecast_adj/summary.json
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import next_common as nc
import next4 as n4
import next5 as n5
from floor_ceiling import block_skills, SK
from ms_fit import Pregame

OUT = nc.ROOT / 'results/forecast_adj'; OUT.mkdir(parents=True, exist_ok=True)
SA = nc.ROOT / 'results/star_absence'
TUNE = (2021, 2022)


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-9 and nb > 1e-9 else 0.0


def main():
    TG = pd.read_parquet(SA / 'team_games.parquet'); so = set(map(tuple, pd.read_parquet(SA / 'star_out.parquet').values))
    S = pd.read_parquet(SA / 'stars.parquet'); D = pd.read_parquet(SA / 'deltas.parquet').dropna(subset=['team'])
    t = TG[TG.season.isin(TUNE)]
    c = -(np.average(t.r[t.out], weights=t.w[t.out]) - np.average(t.r[~t.out], weights=t.w[~t.out]))
    sv = S.set_index(['season', 'team'])
    E = D[D.season.isin(TUNE) & (D.w_out >= 200)].copy(); E['w'] = 2 / (1 / E.w_out + 1 / E.w_in)
    E['sim'] = [cos(r[SK].values.astype(float), sv.loc[(s, tm)][SK].values.astype(float)) if (s, tm) in sv.index and np.linalg.norm(r[SK].values.astype(float)) > 1e-9 else np.nan
                for (_, r), s, tm in zip(E.iterrows(), E.season, E.team)]
    E = E.dropna(subset=['sim']); X = np.column_stack([np.ones(len(E)), E.sim]); W = np.sqrt(E.w.values)
    beta = float(np.linalg.lstsq(X * W[:, None], E.d.values * W, rcond=None)[0][1])
    print('c', c, 'beta', beta, flush=True)
    Dt = n5.D5(); PG = Pregame(Dt); n = Dt.n
    gl = pd.read_parquet(nc.LAT / 'gamelogs.parquet'); gl['game_date'] = gl.game_date.astype(str).str[:10]
    BL = [(w, *x) for w in ('tune', 'test') for x in nc.blocks(w)]; first_b0 = {}
    for _, f, season, b0 in BL:
        first_b0.setdefault(season, b0)
    Z = {s: block_skills(gl, b0, Dt.pix, n) for s, b0 in first_b0.items()}
    Vs = []; per = []
    def feats(g, season):
        T = PG.teams(g)
        if T is None or g not in Dt.gtm:
            return None
        out = []
        for side, tm in zip(T, Dt.gtm[g]):
            star = int(sv.loc[(season, tm)].star) if (season, tm) in sv.index else None
            o = (g, tm) in so
            V = 0.0
            if o and star is not None:
                svec = sv.loc[(season, tm)][SK].values.astype(float)
                V = sum((sh / 5) * cos(Z[season][Dt.pix[p]], svec) for p, sh in side if p in Dt.pix)
            out.append((o, V))
        return out
    # V-bar from tuning star-out team-games
    for _, f, season, b0 in BL:
        if season in TUNE:
            B = nc.Block(Dt, f, season, b0)
            for g in B.test:
                F = feats(g, season)
                if F:
                    Vs += [V for o, V in F if o]
    vbar = float(np.mean(Vs)); print('Vbar', vbar, len(Vs), flush=True)
    for which, f, season, b0 in BL:
        B = nc.Block(Dt, f, season, b0); Rt = np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz')
        fv, ft = (Rt['thv'], Rt['bv'], None), (Rt['th'], Rt['b'], None)
        xv, xt = n4.pre_margins(Dt, PG, fv, B.val), n4.pre_margins(Dt, PG, ft, B.test)
        def adj(gs, x, arm):
            y = x.copy()
            for i, g in enumerate(gs):
                F = feats(g, season)
                if F is None or np.isnan(y[i]):
                    continue
                for k, (o, V) in enumerate(F):
                    if not o:
                        continue
                    sgn = 1.0 if k == 0 else -1.0
                    if arm in ('R1', 'R3'):
                        y[i] -= sgn * c
                    if arm in ('R2', 'R3'):
                        y[i] += sgn * beta * (V - vbar)
            return y
        iv, it = ~np.isnan(xv), ~np.isnan(xt)
        souts = np.array([any(o for o, _ in (feats(g, season) or [])) for g in B.test])
        row = dict(which=which, b0=b0, n=int(it.sum()), n_out=int((it & souts).sum()))
        for arm in ('R0', 'R1', 'R2', 'R3'):
            av, at = (xv, xt) if arm == 'R0' else (adj(B.val, xv, arm), adj(B.test, xt, arm))
            p = LogisticRegression(C=1e4).fit(av[iv][:, None], B.yv[iv]).predict_proba(at[it][:, None])[:, 1]
            ll = nc.ll(p, B.yt[it]); row[f'{arm}_ll'] = float(ll.sum()); row[f'{arm}_ll_out'] = float(ll[souts[it]].sum())
        per.append(row); print(which, b0, {k: round(v, 3) for k, v in row.items() if k.endswith('_ll')}, flush=True)
    P = pd.DataFrame(per); res = dict(c=c, beta=beta, vbar=vbar); rng = np.random.default_rng(0)
    for which in ('tune', 'test'):
        Q = P[P.which == which].reset_index(drop=True); bb = rng.integers(0, len(Q), (2000, len(Q))); r = {}
        for arm in ('R1', 'R2', 'R3'):
            d = (Q[f'{arm}_ll'] - Q['R0_ll']).values; nn = Q.n.values; do = (Q[f'{arm}_ll_out'] - Q['R0_ll_out']).values; no = Q.n_out.values
            bs = d[bb].sum(1) / nn[bb].sum(1)
            r[arm] = dict(d_ll=float(d.sum() / nn.sum()), ci=np.percentile(bs, [2.5, 97.5]).round(5).tolist(), p=float(min(1, 2 * min((bs >= 0).mean(), (bs <= 0).mean()))),
                          d_ll_star_out_games=float(do.sum() / max(no.sum(), 1)), star_out_games=int(no.sum()))
        if which == 'tune':
            ks = sorted(r, key=lambda a: r[a]['p']); run = 0.0
            for i, a in enumerate(ks):
                run = max(run, min(1.0, (len(ks) - i) * r[a]['p'])); r[a]['holm_p'] = run
        res[which] = r
    for a in ('R1', 'R2', 'R3'):
        res['tune'][a]['pass'] = bool(res['tune'][a]['ci'][1] < 0 and res['tune'][a]['holm_p'] < 0.05 and res['test'][a]['d_ll'] <= 0)
    nc.jdump(res, OUT / 'summary.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
