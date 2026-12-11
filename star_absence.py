"""STAR_ABSENCE.md: star absences as a natural experiment for floor raisers.
  python star_absence.py   (PC) -> results/star_absence/summary.json, deltas.parquet
"""
import json
from collections import defaultdict
import numpy as np
import pandas as pd

import next_common as nc
import next5 as n5
from floor_ceiling import block_skills, SK

OUT = nc.ROOT / 'results/star_absence'; OUT.mkdir(parents=True, exist_ok=True)
MIN_OUT = 200.0


def main():
    Dt = n5.D5(); n = Dt.n
    gl = pd.read_parquet(nc.LAT / 'gamelogs.parquet'); gl['game_date'] = gl.game_date.astype(str).str[:10]
    gl['gid'] = gl.game_id.astype(str).str.zfill(10); gl['player_id'] = gl.player_id.astype(int); gl['team_id'] = gl.team_id.astype(int)
    BL = nc.blocks('all'); block_of = {}
    for f, season, b0 in BL:
        B = nc.Block(Dt, f, season, b0)
        for g in B.test:
            block_of[g] = (b0, season)
    first_b0 = {}
    for f, season, b0 in BL:
        first_b0.setdefault(season, b0)
    R = {b0: np.load(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz') for _, _, b0 in BL}
    # season of each game id by block; stars per team-season
    gl = gl[gl.gid.isin(block_of)].copy(); gl['season'] = [block_of[g][1] for g in gl.gid]
    stars = {}
    for (season, t), G in gl.groupby(['season', 'team_id']):
        Rt = R[first_b0[season]]; th = Rt['th']; net = th[:n] - th[n:]
        mins = G[~G.gid.str.startswith('004')].groupby('player_id')['min'].sum(); cand = [p for p, m in mins.items() if m >= 1000 and p in Dt.pix]
        if cand:
            stars[(season, t)] = max(cand, key=lambda p: net[Dt.pix[p]])
    pt = dict(zip(zip(gl.gid, gl.player_id), gl.team_id))
    team_games = gl.groupby(['season', 'team_id']).apply(lambda G: sorted(set(zip(G.game_date, G.gid)))).to_dict()
    star_out = set()   # (gid, team)
    for (season, t), gs in team_games.items():
        s = stars.get((season, t))
        if s is None:
            continue
        on = [pt.get((g, s)) == t for _, g in gs]
        idx = np.flatnonzero(on)
        if len(idx) == 0:
            continue
        for i, (_, g) in enumerate(gs):
            if not on[i] and idx[0] < i < idx[-1]:
                star_out.add((g, t))
    # runs of >= 3 consecutive star-out games
    long_out = set()
    for (season, t), gs in team_games.items():
        flags = [(g, t) in star_out for _, g in gs]; i = 0
        while i < len(flags):
            if flags[i]:
                j = i
                while j < len(flags) and flags[j]:
                    j += 1
                if j - i >= 3:
                    long_out.update((g, t) for _, g in gs[i:j])
                i = j
            else:
                i += 1
    print('stars', len(stars), 'star-out team-games', len(star_out), 'in runs >= 3', len(long_out), flush=True)
    # residuals per row with ratings of the game's block
    gid_row = np.array(Dt.gids)[Dt.GI]; rows = np.flatnonzero(np.isin(gid_row, list(block_of)))
    res = np.full(len(Dt.Y), np.nan)
    by_b0 = defaultdict(list)
    for r in rows:
        by_b0[block_of[gid_row[r]][0]].append(r)
    for b0, rr in by_b0.items():
        rr = np.array(rr); res[rr] = Dt.Y[rr] - Dt.pred_rows(R[b0]['th'], R[b0]['b'], rr)
    # accumulate per (player, season, out flag, long flag)
    acc = defaultdict(lambda: np.zeros(2)); team_acc = defaultdict(list)
    for r in rows:
        g = gid_row[r]; season = block_of[g][1]; w = Dt.W[r]
        for side, players, sign, t in ((0, Dt.O[r], 1.0, Dt.off_team[r]), (1, Dt.D[r], -1.0, Dt.def_team[r])):
            s = stars.get((season, int(t)))
            if s is None:
                continue
            out = (g, int(t)) in star_out; lng = (g, int(t)) in long_out
            team_acc[(g, int(t))].append((sign * res[r] * w, w, out))
            for p in players:
                pid = Dt.pids[p]
                if pid == s:
                    continue
                acc[(pid, season, out, False)] += [sign * res[r] * w, w]
                if lng:
                    acc[(pid, season, True, True)] += [sign * res[r] * w, w]
    D = []
    keys = {(p, s) for p, s, _, _ in acc}
    for p, s in keys:
        a_in, a_out, a_long = acc.get((p, s, False, False)), acc.get((p, s, True, False)), acc.get((p, s, True, True))
        if a_in is None or a_out is None or a_in[1] <= 0 or a_out[1] <= 0:
            continue
        D.append(dict(pid=p, season=s, d=a_out[0] / a_out[1] - a_in[0] / a_in[1], w_out=a_out[1], w_in=a_in[1],
                      d_long=(a_long[0] / a_long[1] - a_in[0] / a_in[1]) if a_long is not None and a_long[1] > 0 else np.nan,
                      w_long=a_long[1] if a_long is not None else 0.0))
    D = pd.DataFrame(D)
    team_of = gl.groupby(['season', 'player_id']).team_id.agg(lambda x: x.value_counts().index[0]).to_dict()
    D['team'] = [team_of.get((s, p)) for s, p in zip(D.season, D.pid)]
    # usage and skills z at season start
    Z = {s: block_skills(gl, first_b0[s], Dt.pix, n) for s in first_b0}
    for j, sk in enumerate(SK):
        D[sk] = [Z[s][Dt.pix[p], j] for p, s in zip(D.pid, D.season)]
    D['star'] = [stars.get((s_, t)) for s_, t in zip(D.season, D.team)]
    D.to_parquet(OUT / 'deltas.parquet')
    SZ = pd.DataFrame([dict(season=s_, team=t, star=p, **{sk: Z[s_][Dt.pix[p], j] for j, sk in enumerate(SK)}) for (s_, t), p in stars.items()])
    SZ.to_parquet(OUT / 'stars.parquet')
    rng = np.random.default_rng(0)

    def wls_coef(d, x, ycol='d', wcol='w'):
        X = np.column_stack([np.ones(len(d)), d[x].values]); W = d[wcol].values
        return np.linalg.lstsq(X * np.sqrt(W)[:, None], d[ycol].values * np.sqrt(W), rcond=None)[0][1]

    def boot(d, x, ycol='d', wcol='w'):
        cl = d.groupby(['season', 'team']).indices; keys_ = list(cl); bs = []
        for _ in range(2000):
            pick = rng.integers(0, len(keys_), len(keys_)); idx = np.concatenate([cl[keys_[i]] for i in pick])
            bs.append(wls_coef(d.iloc[idx], x, ycol, wcol))
        return dict(coef=float(wls_coef(d, x, ycol, wcol)), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(), n=int(len(d)))

    E = D[D.w_out >= MIN_OUT].dropna(subset=['team']).copy(); E['w'] = 2 / (1 / E.w_out + 1 / E.w_in)
    out = {'counts': dict(stars=len(stars), star_out_team_games=len(star_out), long_runs_team_games=len(long_out), player_seasons=int(len(E)))}
    out['S1_usage'] = boot(E, 'usage'); out['S1_usage']['pass'] = bool(out['S1_usage']['ci'][0] > 0)
    out['S1_other_skills'] = {sk: boot(E, sk) for sk in SK if sk != 'usage'}
    L = D[D.w_long >= MIN_OUT].dropna(subset=['team', 'd_long']).copy(); L['w'] = 2 / (1 / L.w_long + 1 / L.w_in)
    out['S1_long_runs'] = boot(L, 'usage', ycol='d_long') if len(L) > 30 else dict(n=int(len(L)))
    # S2: team residual out vs in, game cluster
    tg = [(sum(a for a, _, _ in v) / sum(w for _, w, _ in v), sum(w for _, w, _ in v), v[0][2]) for v in team_acc.values()]
    T = pd.DataFrame(tg, columns=['r', 'w', 'out'])
    diff = lambda T_: np.average(T_.r[T_.out], weights=T_.w[T_.out]) - np.average(T_.r[~T_.out], weights=T_.w[~T_.out])
    bs = [diff(T.iloc[rng.integers(0, len(T), len(T))]) for _ in range(2000)]
    out['S2_team'] = dict(diff_pts100=float(diff(T)), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(), out_games=int(T.out.sum()), in_games=int((~T.out).sum()))
    # S3: cross-season r
    P = E.pivot_table(index='pid', columns='season', values='d'); pairs = []
    for s in sorted(P.columns)[:-1]:
        if s + 1 in P.columns:
            j = P[[s, s + 1]].dropna(); pairs += list(zip(j[s], j[s + 1]))
    if len(pairs) > 10:
        a = np.array(pairs); r = np.corrcoef(a.T)[0, 1]
        bsr = [np.corrcoef(a[i].T)[0, 1] for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))]
        out['S3_trait'] = dict(r=float(r), ci=np.percentile(bsr, [2.5, 97.5]).round(3).tolist(), pairs=len(a))
    nc.jdump(out, OUT / 'summary.json'); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
