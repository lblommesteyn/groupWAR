"""IGGY v1 (protocol IGGY_V1.md, recorded before results): minutes when players leave AND arrive.

  python iggy_v1.py build      -> results/iggy_v1/rows.parquet, pairs.pkl   (PC: needs the stint files)
  python iggy_v1.py fit        -> V0, P1, P2 (gradient boosting) + Z (pairwise set network) -> preds.parquet
  python iggy_v1.py eval       -> results/iggy_v1/eval.json
  python iggy_v1.py smoke      -> tiny end-to-end run on 2 teams (code check only, never reported)
Conditional on realised participation (who is out, who is in), like v0. Games before 2026-11-27 only.
"""
import json, pickle, sys, time
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import iggy_minutes as ig
from masked_paths import ROOT
from provenance import provenance

LAT = ROOT / 'results/latent'; OUT = ROOT / 'results/iggy_v1'
CUT = ig.BENCHMARK_CUTOFF; ROLE = ig.ROLE; SEED = 0
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
SMOKE = False


# ---------------------------------------------------------------- data
def shared_minutes():
    """per (game, team): on-court seconds per player and shared seconds per pair, from the stints."""
    gl = pd.read_parquet(LAT / 'gamelogs.parquet'); team_of = {(g, int(p)): int(t) for g, p, t in zip(gl.game_id, gl.player_id, gl.team_id)}
    ON, SH = defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(float))
    for f in ('ms2_stints.pkl', 'ms2_stints_2325.pkl', 'ms2_stints_2526.pkl', 'ms2_stints_2627.pkl'):
        for s in pickle.load(open(LAT / f, 'rb'))['stints']:
            g = s['game_id']; dt = float(s['t1'] - s['t0'])
            if dt <= 0:
                continue
            for side in s['lineup']:
                ts = [team_of.get((g, int(p))) for p in side]; t = max(set(ts), key=ts.count) if any(ts) else None
                if t is None:
                    continue
                ps = sorted(int(p) for p in side)
                for a in range(5):
                    ON[(g, t)][ps[a]] += dt
                    for b in range(a + 1, 5):
                        SH[(g, t)][(ps[a], ps[b])] += dt
    return ON, SH


def build():
    gl = pd.read_parquet(LAT / 'gamelogs.parquet')
    gl = gl[~gl.playoff & (gl['min'] > 0) & (pd.to_datetime(gl.game_date) < pd.Timestamp(CUT))].copy()
    gl['d'] = pd.to_datetime(gl.game_date)
    ST = ig.starters()
    gl['start'] = [((g, int(p)) in ST) for g, p in zip(gl.game_id, gl.player_id)]
    tot = gl.groupby(['game_id', 'team_id'])['min'].transform('sum'); gl['min240'] = np.where(tot > 0, gl['min'] * 240.0 / tot, 0.0)
    # player-level history anywhere (previous team included): cumulative minutes for last-10-games-anywhere
    ph = {p: (h.d.values, h['min'].values.astype(float), h.team_id.values) for p, h in gl.sort_values('d').groupby('player_id')}
    teams = sorted(gl.team_id.unique())
    if SMOKE:
        teams = teams[:2]
    rows = []
    for t in teams:
        g = gl[gl.team_id == t]
        games = g.drop_duplicates('game_id').sort_values('d')[['game_id', 'd']].values
        gix = {gid: i for i, (gid, _) in enumerate(games)}
        pids = np.sort(g.player_id.unique()); pix = {p: j for j, p in enumerate(pids)}
        M = np.full((len(games), len(pids)), np.nan); S = np.zeros_like(M); Y = np.zeros_like(M)
        for r in g.itertuples():
            i, j = gix[r.game_id], pix[r.player_id]; M[i, j] = r.min; S[i, j] = r.start; Y[i, j] = r.min240
        dates = pd.to_datetime(games[:, 1]).values
        sea = np.array([d.year + (d.month >= 8) for d in pd.to_datetime(games[:, 1])])
        for k in range(1, len(games)):
            same = np.flatnonzero(sea[:k] == sea[k])
            if len(same) >= 10:
                win = np.arange(k - 10, k); mode = 'regular'
            else:
                prev = np.flatnonzero(sea[:k] == sea[k] - 1)
                if len(prev) < 10:
                    continue
                win = np.r_[prev[-10:], same]; win = win[-10:] if len(same) else prev[-10:]
                win = prev[-10:]; mode = 'opener'
            prevM = M[win]; played = ~np.isnan(prevM)
            lo = np.searchsorted(dates, dates[k] - np.timedelta64(30, 'D'))
            recent = (~np.isnan(M[lo:k])).any(0) if mode == 'regular' else played.any(0)
            now = ~np.isnan(M[k])
            lo365 = np.searchsorted(dates, dates[k] - np.timedelta64(365, 'D'))
            seen365 = (~np.isnan(M[lo365:k])).any(0)
            for j in np.flatnonzero(recent | now):
                n_ = played[:, j].sum()
                base = float(np.nanmean(prevM[:, j])) if n_ else 0.0
                kind = 'cand' if recent[j] else ('returner' if seen365[j] else 'arrival')
                # games with the team in his current run (a gap > 30 days starts a new run), capped at 10
                gi = np.flatnonzero(~np.isnan(M[:k, j]))
                if len(gi):
                    gaps = np.flatnonzero(np.diff(dates[gi]) > np.timedelta64(30, 'D'))
                    s0 = gaps[-1] + 1 if len(gaps) else 0
                    since = len(gi) - s0
                    started_late = len(gaps) > 0 or dates[gi[0]] > dates[0] + np.timedelta64(30, 'D')
                else:
                    since, started_late = 0, True
                fresh = kind == 'cand' and since < 10 and started_late
                rows.append((games[k, 0], games[k, 1], int(t), int(pids[j]), mode, kind, base, float(np.nansum(prevM[:, j])) / 10.0, n_ / 10.0,
                             float(S[win, j][played[:, j]].mean()) if n_ else 0.0, float(Y[k, j]), bool(now[j]), int(min(since, 10)), bool(fresh)))
    D = pd.DataFrame(rows, columns=['gid', 'd', 'team', 'pid', 'mode', 'kind', 'base', 'mins10', 'avail', 'startr', 'y', 'played', 'since', 'fresh'])
    D['d'] = pd.to_datetime(D.d); D['season'] = D.d.dt.year + (D.d.dt.month >= 8)
    D['rot'] = D.mins10 >= 10; D['absent'] = D.rot & ~D.played & (D.kind == 'cand')
    # previous-team / anywhere history
    any10, rank_any, lastsea = [], [], []
    for p, d, s in zip(D.pid, D.d, D.season):
        ds, mn, tm = ph[p]; k = np.searchsorted(ds, np.datetime64(d))
        any10.append(float(mn[max(0, k - 10):k].mean()) if k else 0.0)
        ls = (pd.to_datetime(ds[:k]).year + (pd.to_datetime(ds[:k]).month >= 8)) == s - 1
        lastsea.append(float(mn[:k][ls].mean()) if ls.any() else 0.0)
    D['mpg_any10'] = any10; D['mpg_lastsea'] = lastsea
    D['is_arr'] = (D.kind == 'arrival').astype(float); D['is_ret'] = (D.kind == 'returner').astype(float)
    D['is_open'] = (D['mode'] == 'opener').astype(float)
    D['new_any'] = ((D.kind != 'cand') | D.fresh).astype(float)
    return D, gl


def role_vectors(D, gl):
    pg = {}
    for p, h in gl.sort_values('d').groupby('player_id'):
        c = np.vstack([np.zeros((1, len(ROLE) + 1)), np.cumsum(h[['min'] + ROLE].values.astype(float), 0)])
        pg[p] = (h.d.values, c)
    rv = {}
    for p, d in D[['pid', 'd']].drop_duplicates().itertuples(index=False):
        ds, c = pg[p]; k = np.searchsorted(ds, np.datetime64(d)); s_ = c[k] - c[max(0, k - 40)]
        rv[(p, d)] = None if s_[0] < 100 else 36 * s_[1:] / s_[0]
    mu, sd = ig.fit_role_scaler(rv)
    return {k: ((v - mu) / sd if v is not None else None) for k, v in rv.items()}, pg


def pair_features(D, gl):
    """per team-game: pairwise sub_ij (from shared minutes in the team's previous 10 games), role similarity,
    past response of i when j was absent. Returns dict (gid, team) -> (pids, matrices) and pooled node features."""
    ON, SH = shared_minutes()
    rv, pg = role_vectors(D, gl)
    tg = {t: g.drop_duplicates('game_id').sort_values('d').game_id.tolist() for t, g in gl.groupby('team_id')}
    pos = {t: {gid: i for i, gid in enumerate(v)} for t, v in tg.items()}
    hist = defaultdict(list)          # (team, i, j) -> [(d, delta)] (v0 definition, pairwise)
    P = {}; pooled = np.zeros((len(D), 8))
    D = D.sort_values(['d', 'gid', 'team']).reset_index(drop=True)
    for (gid, team), g in D.groupby(['gid', 'team'], sort=False):
        d = g.d.iloc[0]; k = pos[team][gid]; win = tg[team][max(0, k - 10):k]
        on = defaultdict(float); sh = defaultdict(float); T = 0.0
        for w in win:
            o = ON.get((w, team), {}); T += max(sum(o.values()) / 5.0, 1.0)
            for p, v in o.items():
                on[p] += v
            for pr, v in SH.get((w, team), {}).items():
                sh[pr] += v
        ps = g.pid.values.astype(int); n = len(ps)
        sub = np.zeros((n, n)); has = np.zeros((n, n)); sim = np.zeros((n, n)); resp = np.zeros((n, n)); hasr = np.zeros((n, n))
        V = [rv.get((p, d)) for p in ps]
        for a in range(n):
            for b in range(n):
                if a == b:
                    continue
                pa, pb = ps[a], ps[b]
                if on[pa] > 600 and on[pb] > 600 and T > 0:
                    exp = on[pa] * on[pb] / T; s_ = sh[(min(pa, pb), max(pa, pb))]
                    sub[a, b] = float(np.clip(1 - s_ / max(exp, 1e-9), -1, 1)); has[a, b] = 1
                if V[a] is not None and V[b] is not None:
                    sim[a, b] = float(V[a] @ V[b]) / len(V[a])
                past = [x for (dd, x) in hist.get((team, pa, pb), []) if (d - dd).days <= 365]
                if past:
                    resp[a, b] = float(np.mean(past)); hasr[a, b] = 1
        ab = g.absent.values; arr = (g.kind.values != 'cand'); base = g.base.values; m10 = g.mpg_any10.values
        for a, idx in enumerate(g.index):
            w = base * ab; w[a] = 0
            if w.sum() > 0:
                pooled[idx, 0] = (w * sub[a]).sum() / w.sum(); pooled[idx, 1] = (w * sim[a]).sum() / w.sum()
                pooled[idx, 2] = (w * np.clip(sub[a], 0, None) * np.clip(sim[a], 0, None)).sum()
                pooled[idx, 3] = max((sub[a, b] for b in range(n) if ab[b] and b != a), default=0.0)
            wa = m10 * arr; wa[a] = 0
            if wa.sum() > 0:
                pooled[idx, 4] = (wa * sim[a]).sum() / wa.sum(); pooled[idx, 5] = (wa * np.clip(sim[a], 0, None)).sum()
                pooled[idx, 6] = wa.sum()
            pooled[idx, 7] = has[a].sum()
        P[(gid, team)] = dict(pids=ps, sub=sub.astype(np.float32), has=has.astype(np.int8), sim=sim.astype(np.float32),
                              resp=resp.astype(np.float32), hasr=hasr.astype(np.int8))
        for r in g.itertuples():
            if not r.absent and r.played:
                for j in g.pid[g.absent]:
                    hist[(team, r.pid, j)].append((d, r.y - r.base))
    for c, name in enumerate(['sub_abs', 'sim_abs', 'subsim_abs', 'submax_abs', 'sim_arr', 'simpos_arr', 'arr_min', 'n_pairs']):
        D[name] = pooled[:, c]
    return D, P


FEATS = {'V0': ig.FEATS['B2'],
         'P1': ig.FEATS['B2'] + ['is_arr', 'is_ret', 'is_open', 'new_any', 'since', 'mpg_any10', 'mpg_lastsea'],
         }
FEATS['P2'] = FEATS['P1'] + ['sub_abs', 'sim_abs', 'subsim_abs', 'submax_abs', 'sim_arr', 'simpos_arr', 'arr_min', 'n_pairs']


def cmd_build():
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    D, gl = build(); print('rows', len(D), f'{time.time() - t0:.0f}s', flush=True)
    rv, pg = role_vectors(D, gl)
    D = ig.add_features(D, pg); print('v0 features', f'{time.time() - t0:.0f}s', flush=True)
    D, P = pair_features(D, gl); print('pairs', len(P), f'{time.time() - t0:.0f}s', flush=True)
    D.to_parquet(OUT / ('rows_smoke.parquet' if SMOKE else 'rows.parquet')); pickle.dump(P, open(OUT / ('pairs_smoke.pkl' if SMOKE else 'pairs.pkl'), 'wb'))
    print(D.groupby(['season', 'mode', 'kind']).size().to_string(), flush=True)


# ---------------------------------------------------------------- models
def fit_hgb(D):
    tr = (D.season <= 2024) & ~D.absent
    return {k: HistGradientBoostingRegressor(**HGB).fit(D.loc[tr, f].values, D.loc[tr, 'y'].values) for k, f in FEATS.items()}


def project_all(D, raw):
    out = np.zeros(len(D))
    for (gid, team), g in D.groupby(['gid', 'team'], sort=False):
        ix = g.index.values; av = ~g.absent.values
        cap = np.minimum(ig.CAP, np.maximum(np.maximum(g.base.values, g.mpg_any10.values)[av], 10.0) + 14.0)
        out[ix[av]] = ig.project(raw[ix[av]], cap)
    return out


NODE = FEATS['P1']; PAIR = ['sub', 'has', 'sim', 'resp', 'hasr', 'absj', 'arrj', 'basej', 'm10j']


def sets(D, P, mu, sd):
    """team-game sets: node features [n, F], pair features [n, n, Fp], mask, target."""
    S = []
    for (gid, team), g in D.groupby(['gid', 'team'], sort=False):
        p = P[(gid, team)]; assert list(p['pids']) == list(g.pid.values.astype(int))
        x = ((g[NODE].values - mu) / sd).astype(np.float32); n = len(g)
        absj = np.tile(g.absent.values.astype(np.float32), (n, 1)); arrj = np.tile((g.kind.values != 'cand').astype(np.float32), (n, 1))
        bj = np.tile((g.base.values / 30).astype(np.float32), (n, 1)); mj = np.tile((g.mpg_any10.values / 30).astype(np.float32), (n, 1))
        e = np.stack([p['sub'], p['has'], p['sim'], p['resp'] / 10, p['hasr'], absj, arrj, bj, mj], -1).astype(np.float32)
        S.append((g.index.values, x, e, (~g.absent.values), g.y.values.astype(np.float32)))
    return S


def fit_z(D, P, epochs_max=40):
    import torch, torch.nn as nn
    torch.manual_seed(SEED); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tr = D.season <= 2024; mu = D.loc[tr, NODE].values.mean(0); sd = D.loc[tr, NODE].values.std(0) + 1e-6
    allS = sets(D, P, mu, sd); seas = {gid_team: s for gid_team, s in zip(D.groupby(['gid', 'team'], sort=False).groups, D.groupby(['gid', 'team'], sort=False).season.first())}
    keys = list(D.groupby(['gid', 'team'], sort=False).groups)
    trS = [s for k, s in zip(keys, allS) if seas[k] <= 2024]; vaS = [s for k, s in zip(keys, allS) if seas[k] == 2025]
    F, Fp, H = len(NODE), len(PAIR), 64

    class Z(nn.Module):
        def __init__(self):
            super().__init__()
            self.node = nn.Sequential(nn.Linear(F, H), nn.GELU(), nn.Linear(H, H))
            self.pair = nn.Sequential(nn.Linear(2 * H + Fp, H), nn.GELU(), nn.Linear(H, H))
            self.out = nn.Sequential(nn.Linear(3 * H, H), nn.GELU(), nn.Linear(H, 1))

        def forward(self, x, e, m):            # x [B,n,F], e [B,n,n,Fp], m [B,n] (valid teammate)
            h = self.node(x); n = x.shape[1]
            hp = torch.cat([h[:, :, None].expand(-1, -1, n, -1), h[:, None].expand(-1, n, -1, -1), e], -1)
            msg = self.pair(hp); mm = (m[:, None, :] & ~torch.eye(n, dtype=torch.bool, device=x.device)[None])[..., None]
            s = (msg * mm).sum(2); mx = msg.masked_fill(~mm, -1e4).max(2).values
            return self.out(torch.cat([h, s, mx], -1)).squeeze(-1) * 10 + 15

    def batch(S):
        n = max(len(s[1]) for s in S); B = len(S)
        x = np.zeros((B, n, F), np.float32); e = np.zeros((B, n, n, Fp), np.float32); m = np.zeros((B, n), bool); y = np.zeros((B, n), np.float32); av = np.zeros((B, n), bool)
        for b, (_, xs, es, a, ys) in enumerate(S):
            k = len(xs); x[b, :k] = xs; e[b, :k, :k] = es; m[b, :k] = True; y[b, :k] = ys; av[b, :k] = a
        T = lambda z: torch.as_tensor(z, device=dev)
        return T(x), T(e), T(m), T(y), T(av)

    net = Z().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); rng = np.random.default_rng(SEED)
    best, best_state, log = 1e9, None, []
    for ep in range(epochs_max):
        net.train(); order = rng.permutation(len(trS))
        for s in range(0, len(order), 64):
            x, e, m, y, av = batch([trS[i] for i in order[s:s + 64]])
            pred = net(x, e, m & av); loss = ((pred - y).abs() * (m & av)).sum() / (m & av).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); err = 0.0; cnt = 0
        with torch.no_grad():
            for s in range(0, len(vaS), 256):
                x, e, m, y, av = batch(vaS[s:s + 256]); pred = net(x, e, m & av)
                err += float(((pred - y).abs() * (m & av)).sum()); cnt += int((m & av).sum())
        log.append(dict(epoch=ep, val_raw_mae=err / cnt)); print('Z epoch', ep, round(err / cnt, 4), flush=True)
        if err / cnt < best - 1e-4:
            best, best_state = err / cnt, {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif ep - max(i for i, l in enumerate(log) if l['val_raw_mae'] == best) >= 5:
            break
    net.load_state_dict(best_state); net.eval(); raw = np.zeros(len(D))
    with torch.no_grad():
        for s in range(0, len(allS), 256):
            chunk = allS[s:s + 256]; x, e, m, y, av = batch(chunk); pred = net(x, e, m & av).cpu().numpy()
            for b, (ix, *_ ) in enumerate(chunk):
                raw[ix] = pred[b, :len(ix)]
    return raw, log


def cmd_fit():
    name = 'smoke' if SMOKE else ''
    D = pd.read_parquet(OUT / f'rows{"_" + name if name else ""}.parquet'); P = pickle.load(open(OUT / f'pairs{"_" + name if name else ""}.pkl', 'rb'))
    D = D.reset_index(drop=True)
    for c in NODE + FEATS['P2']:
        D[c] = D[c].astype(float)
    models = fit_hgb(D)
    for k, mdl in models.items():
        D[f'pred_{k}'] = project_all(D, mdl.predict(D[FEATS[k]].values))
    raw, log = fit_z(D, P)
    D['pred_Z'] = project_all(D, raw)
    D[['gid', 'd', 'team', 'pid', 'season', 'mode', 'kind', 'since', 'fresh', 'absent', 'played', 'base', 'mpg_any10', 'y', 'n_abs',
       'pred_V0', 'pred_P1', 'pred_P2', 'pred_Z']].to_parquet(OUT / f'preds{"_" + name if name else ""}.parquet')
    json.dump(log, open(OUT / 'z_log.json', 'w'), indent=1)


# ---------------------------------------------------------------- evaluation
def cmd_eval():
    D = pd.read_parquet(OUT / ('preds_smoke.parquet' if SMOKE else 'preds.parquet'))
    te = (D.season >= 2026) & ~D.absent
    tg = D.groupby(['gid', 'team'])
    has_new = tg.kind.transform(lambda k: (k != 'cand').any()) | tg.fresh.transform('any')
    strata = {'a_one_absence': te & (D['mode'] == 'regular') & (D.n_abs == 1),
              'b_multi_absence': te & (D['mode'] == 'regular') & (D.n_abs >= 2),
              'c_games_with_arrival_or_returner': te & (D['mode'] == 'regular') & has_new,
              'd_arrival_returner_rows': te & (D['mode'] == 'regular') & ((D.kind != 'cand') | D.fresh),
              'e_season_opener': te & (D['mode'] == 'opener')}
    arms = ['V0', 'P1', 'P2', 'Z']; rng = np.random.default_rng(SEED); res = dict(provenance=provenance(__file__, ['results/iggy_v1/preds.parquet']))
    def boot(a, b, m):
        key = (D.loc[m, 'gid'] + '_' + D.loc[m, 'team'].astype(str)).values; ug, gi = np.unique(key, return_inverse=True)
        da = np.bincount(gi, np.abs(D.loc[m, f'pred_{a}'] - D.loc[m, 'y']) - np.abs(D.loc[m, f'pred_{b}'] - D.loc[m, 'y']), len(ug)); cn = np.bincount(gi, minlength=len(ug))
        bs = [da[i].sum() / cn[i].sum() for i in (rng.integers(0, len(ug), len(ug)) for _ in range(2000))]
        return dict(mean=round(float(da.sum() / cn.sum()), 4), ci=np.percentile(bs, [2.5, 97.5]).round(4).tolist())
    for s, m in strata.items():
        r = dict(rows=int(m.sum()), team_games=int(D.loc[m, ['gid', 'team']].drop_duplicates().shape[0]))
        for a in arms:
            r[f'mae_{a}'] = round(float(np.abs(D.loc[m, f'pred_{a}'] - D.loc[m, 'y']).mean()), 3)
        r['P1_minus_V0'] = boot('P1', 'V0', m); r['P2_minus_P1'] = boot('P2', 'P1', m); r['Z_minus_P2'] = boot('Z', 'P2', m)
        res[s] = r
    res['decisions'] = {
        'gains_fixed_P1_vs_V0': {s: res[s]['P1_minus_V0']['ci'][1] < 0 for s in ('c_games_with_arrival_or_returner', 'd_arrival_returner_rows', 'e_season_opener')},
        'substitutes_P2_vs_P1': {s: res[s]['P2_minus_P1']['ci'][1] < 0 for s in ('a_one_absence', 'b_multi_absence')},
        'learned_pairs_Z_vs_P2': {s: res[s]['Z_minus_P2']['ci'][1] < 0 for s in strata}}
    # concentration (secondary): one-absence test games, freed minutes taken by the actual top gainer
    conc = defaultdict(list); rho = defaultdict(list)
    for _, g in D[strata['a_one_absence']].groupby(['gid', 'team']):
        gain = g.y - g.base; freed = gain.clip(lower=0).sum()
        if freed < 5 or len(g) < 5:
            continue
        top = gain.values.argmax(); conc['actual'].append(gain.values[top] / freed)
        for a in arms:
            pg_ = np.clip((g[f'pred_{a}'] - g.base).values, 0, None); tot = pg_.sum()
            conc[a].append(pg_.max() / tot if tot >= 1 else 0.0)                  # share of predicted gain to one player
            conc[f'{a}_gives_top_gainer_share'].append(pg_[top] / tot if tot >= 1 else 0.0)
            rho[a].append(pd.Series((g[f'pred_{a}'] - g.base).values).corr(pd.Series(gain.values), method='spearman'))
    res['concentration_one_absence'] = {k: round(float(np.nanmean(v)), 3) for k, v in conc.items()}
    res['gain_rank_corr_one_absence'] = {k: round(float(np.nanmean(v)), 3) for k, v in rho.items()}
    json.dump(res, open(OUT / ('eval_smoke.json' if SMOKE else 'eval.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'provenance'}, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'smoke':
        SMOKE = True; cmd_build(); cmd_fit(); cmd_eval()
    else:
        {'build': cmd_build, 'fit': cmd_fit, 'eval': cmd_eval}[cmd]()
