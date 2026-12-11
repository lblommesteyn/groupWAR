"""DECISIONS.md v2: learned action values Q(state, action) for cuts, screener action, pass target, shot vs pass.
  python decisions_q.py build   -> results/decisions/q_{cuts,screens,passes}.parquet (states, actions, outcomes)
  python decisions_q.py eval    -> results/decisions/q_summary.json
"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from masked_paths import ROOT
from decisions_moves import H, MT, HOOP, RIMPT, is3, seg_min, gates

OUT = ROOT / 'results/decisions'
WIN = 3000


def game(task):
    gid, scr = task
    try:
        d = np.load(H / f'{gid}.npz'); a = np.load(MT / f'{gid}.npz')
    except FileNotFoundError:
        return [], [], []
    pos = d['pos'].astype(np.float32); meta = d['meta']; asg = a['assign']
    k, t, holder = meta[:, 0], meta[:, 1], meta[:, 2]; off = meta[:, 5:10]; T = len(meta)
    same = np.r_[False, (k[1:] == k[:-1]) & (np.abs(t[1:] - t[:-1] - 200) < 60)]; run = np.cumsum(~same)
    rim = np.linalg.norm(pos - HOOP, axis=-1)
    hs = np.full(T, -1)
    for j in range(5):
        hs[off[:, j] == holder] = j
    sc = lambda i: meta[i, 4] / 1000 if meta[i, 4] >= 0 else np.nan
    d1 = lambda i, j: float(np.linalg.norm(pos[i, 5:] - pos[i, j], axis=1).min())
    P, C, S = [], [], []
    last = None
    for i in range(T):
        if hs[i] < 0:
            continue
        if last is not None and hs[i] != hs[last] and k[i] == k[last] and t[i] - t[last] <= 2000 and (off[i] == off[last]).all():
            A, B = hs[last], hs[i]; D = pos[last, 5:]
            for j in range(5):
                if j != A:
                    P.append(dict(gid=gid, k=int(k[last]), t=int(t[last]), passer=int(off[last, A]), recv=int(off[last, j]), chosen=j == B,
                                  dist=float(rim[last, j]), three=bool(is3(pos[last, j])), d1=d1(last, j), lane=seg_min(D, pos[last, A], pos[last, j])))
        last = i
    for i in range(0, T, 5):
        h = hs[i]
        if h < 0 or rim[i, h] < 17:
            continue
        fut = [q for q in range(i + 1, min(i + 7, T)) if run[q] == run[i]]
        hdef = np.flatnonzero(asg[i] == h); keep = [q for q in range(5) if q not in hdef]
        dhelp = float(np.linalg.norm(pos[i, 5 + np.array(keep)] - RIMPT, axis=1).min()) if keep else np.nan
        for j in range(5):
            if j == h or rim[i, j] < 15 or (pos[i, j, 0] >= HOOP[0] - 19 and abs(pos[i, j, 1]) < 8):
                continue
            cut = False
            if len(fut) >= 4:
                e = fut[-1]; path = np.linalg.norm(np.diff(pos[[i] + fut, j], axis=0), axis=1).sum()
                cut = rim[e, j] <= rim[i, j] - 8 and path / ((t[e] - t[i]) / 1000) >= 10
            od = np.flatnonzero(asg[i] == j)
            gs_ = float(rim[i, j] - rim[i, 5 + od[0]]) if len(od) else np.nan
            C.append(dict(gid=gid, k=int(k[i]), t=int(t[i]), player=int(off[i, j]), cut=bool(cut), dist=float(rim[i, j]), three=bool(is3(pos[i, j])),
                          d1=d1(i, j), goalside=gs_, dhelp=dhelp, h_rim=float(rim[i, h]), h_d1=d1(i, h), shot_clock=sc(i)))
    idx = {(int(a_), int(b_)): q for q, (a_, b_) in enumerate(meta[:, :2])}
    for e in scr:
        i0 = idx.get((e['k'], e['t']))
        if i0 is None:
            continue
        ids = list(off[i0]); dids = list(meta[i0, 10:15])
        if e['screener'] not in ids or e['dh'] not in dids:
            continue
        s, dh = ids.index(e['screener']), dids.index(e['dh']); i1 = i0 + 2
        if i1 >= T or run[i1] != run[i0]:
            continue
        fut = [q for q in range(i0, min(i0 + 9, T)) if run[q] == run[i0]]
        dr = rim[fut[-1], s] - rim[i0, s]
        act = 'roll' if dr <= -8 and rim[fut[-1], s] < 15 else 'pop' if rim[fut[-1], s] >= 20 else 'stay'
        D = pos[i1, 5:]; Sx = pos[i1, s]; u = (Sx - HOOP) / (np.linalg.norm(Sx - HOOP) + 1e-9); pop = HOOP + 24 * u
        keep = [q for q in range(5) if q != dh]
        S.append(dict(gid=gid, k=e['k'], t=e['t'], act=act, roll_d1=float(np.linalg.norm(D[keep] - RIMPT, axis=1).min()),
                      pop_d1=float(np.linalg.norm(D - pop, axis=1).min()), s_rim=float(rim[i1, s]), s_d1=d1(i1, s)))
    return P, C, S


def epv_lookup():
    v3 = np.load(ROOT / 'results/epv/v3.npz'); c = np.load(ROOT / 'results/epv/out3/epv3_cf.npz')
    games = v3['games']; gi = c['gi']; meta = c['meta']; fold = c['fold']; ok = c['kind'] != 2; yv = c['y'].astype(float)
    epv = c['epv'].astype(float); cal = np.zeros_like(epv)
    if (fold < 0).all():  # TRACK2627 frozen apply: calibration line from the reference season (EPV_CAL_REF = its epv3_cf.npz)
        r = np.load(os.environ['EPV_CAL_REF']); ok_r = r['kind'] != 2
        a, b = np.polyfit(r['epv'][ok_r].astype(float), r['y'][ok_r].astype(float), 1); cal = a * epv + b; fold = np.zeros(0)
    for f in np.unique(fold):
        tr = ok & (fold != f); a, b = np.polyfit(epv[tr], yv[tr], 1); cal[fold == f] = a * epv[fold == f] + b
    E, Pp, Pe = {}, {}, {}
    gs = games[gi].astype(str); kk = meta[:, 0].astype(int); tt = meta[:, 1].astype(np.int64)
    for g_, k_, t_, v_, y_ in zip(gs, kk, tt, cal, yv):
        E[(g_, k_, t_ // 200)] = v_; Pp[(g_, k_)] = y_; Pe[(g_, k_)] = max(Pe.get((g_, k_), 0), t_)
    return E, Pp, Pe


def outcome(df, E, Pp, Pe):
    y = np.full(len(df), np.nan)
    for n, (g_, k_, t_) in enumerate(zip(df.gid.values, df.k.values, df.t.values)):
        key = (g_, int(k_)); tq = int(t_) + WIN
        if key not in Pp:
            continue
        if Pe[key] <= tq:
            y[n] = Pp[key]
        else:
            for dd in (0, -1, 1, -2, 2):
                v = E.get(key + (tq // 200 + dd,))
                if v is not None:
                    y[n] = v; break
    return y


def build():
    scr = pd.read_parquet(ROOT / 'results/pnr_cov/v3_screens.parquet')
    by = defaultdict(list)
    for r in scr[['gid', 'k', 't', 'screener', 'dh']].to_dict('records'):
        by[r['gid']].append(r)
    gids = sorted(f.stem for f in H.glob('00*.npz')); P, C, S = [], [], []
    with ProcessPoolExecutor(8) as ex:
        for n, (p, c, s) in enumerate(ex.map(game, [(g, by.get(g, [])) for g in gids], chunksize=4)):
            P += p; C += c; S += s
            if n % 100 == 0:
                print(n, len(gids), len(P), len(C), len(S), flush=True)
    E, Pp, Pe = epv_lookup(); print('epv loaded', flush=True)
    P = pd.DataFrame(P); C = pd.DataFrame(C); S = pd.DataFrame(S)
    ch = P[P.chosen]; yP = pd.Series(outcome(ch, E, Pp, Pe), index=ch.index); P['y'] = yP.reindex(P.index)
    C['y'] = outcome(C, E, Pp, Pe)
    S = S.merge(scr[['gid', 'k', 't', 'short', 'screener', 'handler', 'depth_c', 'gap_c', 'attach_c', 'tag_c', 'depth_q', 'gap_q', 'attach_q', 'tag_q']],
                on=['gid', 'k', 't']).rename(columns={'short': 'y'})
    for n_, df in (('passes', P), ('cuts', C), ('screens', S)):
        df.to_parquet(OUT / f'q_{n_}.parquet'); print(n_, len(df), 'y present', round(float(df.y.notna().mean()), 3), flush=True)


def skills():
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet')
    gl = gl[(gl.game_date >= '2025-10-01') & (gl.game_date <= '2026-04-12') & (gl.playoff == 0)]
    b = gl.groupby('player_id')[['min', 'fg3a', 'fg3m', 'fta', 'ast']].sum(); lg = b.fg3m.sum() / b.fg3a.sum(); m = b['min'].clip(lower=1)
    return pd.DataFrame({'p3a': 36 * b.fg3a / m, 'p3p': (b.fg3m + 150 * lg) / (b.fg3a + 150), 'pfta': 36 * b.fta / m, 'past': 36 * b.ast / m})


def folds(g):
    ug = np.unique(g); fo = dict(zip(ug, np.random.default_rng(0).integers(0, 5, len(ug)))); return np.array([fo[x] for x in g])


REG = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=200, random_state=0)


def cross_q(X, y, fo, alt_X):
    """Fit on rows with y, predict Q for each matrix in alt_X (list) on held-out folds."""
    out = [np.full(len(y), np.nan) for _ in alt_X]; ok = ~np.isnan(y)
    for q in range(5):
        tr, te = ok & (fo != q), fo == q
        m = HistGradientBoostingRegressor(**REG).fit(X[tr], y[tr])
        for o, A in zip(out, alt_X):
            o[te] = m.predict(A[te])
    return out


def cross_p(X, lab, fo):
    p = np.zeros((len(lab), len(np.unique(lab))))
    for q in range(5):
        tr, te = fo != q, fo == q
        m = HistGradientBoostingClassifier(**REG).fit(X[tr], lab[tr]); p[te] = m.predict_proba(X[te])
    return p


def calib(q, y):
    ok = ~np.isnan(q) & ~np.isnan(y)
    c = pd.DataFrame({'q': q[ok], 'y': y[ok], 'd': pd.qcut(q[ok], 10, labels=False, duplicates='drop')}).groupby('d').mean()
    return round(float(np.polyfit(c.q, c.y, 1)[0]), 3)


def evaluate():
    SK = skills(); res = {}
    # cuts
    C = pd.read_parquet(OUT / 'q_cuts.parquet'); fo = folds(C.gid.values)
    st = ['dist', 'd1', 'goalside', 'dhelp', 'h_rim', 'h_d1', 'shot_clock']
    Xs = np.column_stack([C[c].values for c in st] + [C.three.astype(float)])
    a = C.cut.values.astype(float)
    q_cut, q_stay, q_ch = cross_q(np.column_stack([Xs, a]), C.y.values, fo, [np.column_stack([Xs, np.ones(len(C))]), np.column_stack([Xs, np.zeros(len(C))]), np.column_stack([Xs, a])])
    pr = cross_p(Xs, C.cut.values.astype(int), fo)[:, 1]
    alt_ok = np.where(C.cut, 1 - pr >= 0.02, pr >= 0.02)
    best = np.where(alt_ok, np.maximum(q_cut, q_stay), q_ch)
    C['dq'] = q_ch - best
    C[['gid', 'player', 'dq']].to_parquet(OUT / 'dq_cuts.parquet')
    g1 = {'cut': calib(q_ch[C.cut.values], C.y.values[C.cut.values]), 'stay': calib(q_ch[~C.cut.values], C.y.values[~C.cut.values])}
    res['cuts'] = dict(G1=g1, G1_pass=all(0.8 <= v <= 1.2 for v in g1.values()), alt_excluded=round(float(1 - alt_ok.mean()), 3),
                       mean_q_cut_minus_stay=round(float(np.nanmean(q_cut - q_stay)), 4))
    if res['cuts']['G1_pass']:
        res['cuts'].update(gates(C[C.dq.notna()], 'player', 'cuts'))
    print('cuts', {k: v for k, v in res['cuts'].items() if 'role_relative' not in k}, flush=True)
    # screens
    S = pd.read_parquet(OUT / 'q_screens.parquet'); S = S[S.y.notna()].reset_index(drop=True); fo = folds(S.gid.values)
    S['s3a'] = S.screener.map(SK.p3a).fillna(SK.p3a.median()); S['sast'] = S.screener.map(SK.past).fillna(SK.past.median())
    S['h3'] = S.handler.map(SK.p3a * SK.p3p).fillna((SK.p3a * SK.p3p).median()); S['hfta'] = S.handler.map(SK.pfta).fillna(SK.pfta.median())
    st = ['depth_c', 'gap_c', 'attach_c', 'tag_c', 'depth_q', 'gap_q', 'attach_q', 'tag_q', 'roll_d1', 'pop_d1', 's_rim', 's_d1', 's3a', 'sast', 'h3', 'hfta']
    Xs = S[st].values.astype(float); acts = ['roll', 'pop', 'stay']; ai = S.act.map({a_: i for i, a_ in enumerate(acts)}).values
    oh = lambda i: np.eye(3)[np.full(len(S), i) if np.isscalar(i) else i]
    qs = cross_q(np.column_stack([Xs, oh(ai)]), S.y.values, fo, [np.column_stack([Xs, oh(i)]) for i in range(3)] + [np.column_stack([Xs, oh(ai)])])
    Q = np.column_stack(qs[:3]); qch = qs[3]; pr = cross_p(Xs, ai, fo)
    Qm = np.where(pr >= 0.02, Q, -np.inf); Qm[np.arange(len(S)), ai] = qch
    S['dq'] = qch - Qm.max(1)
    g1 = {a_: calib(qch[ai == i], S.y.values[ai == i]) for i, a_ in enumerate(acts)}
    res['screens'] = dict(G1=g1, G1_pass=all(0.8 <= v <= 1.2 for v in g1.values()), alt_excluded=round(float((pr < 0.02).mean()), 3),
                          best_action_share=pd.Series(np.array(acts)[Qm.argmax(1)]).value_counts(normalize=True).round(3).to_dict(),
                          chosen_share=S.act.value_counts(normalize=True).round(3).to_dict())
    if res['screens']['G1_pass']:
        res['screens'].update(gates(S[S.dq.notna()], 'screener', 'screens'))
    print('screens', {k: v for k, v in res['screens'].items() if 'role_relative' not in k}, flush=True)
    # passes (option level)
    P = pd.read_parquet(OUT / 'q_passes.parquet'); fo = folds(P.gid.values)
    P['r3a'] = P.recv.map(SK.p3a).fillna(SK.p3a.median()); P['r3p'] = P.recv.map(SK.p3p).fillna(SK.p3p.median()); P['rfta'] = P.recv.map(SK.pfta).fillna(SK.pfta.median())
    P['lane_c'] = P.lane.clip(upper=30)
    oc = ['dist', 'd1', 'lane_c', 'r3a', 'r3p', 'rfta']
    X = np.column_stack([P[c].values for c in oc] + [P.three.astype(float)])
    y = np.where(P.chosen, P.y.values, np.nan)
    (q,) = cross_q(X, y, fo, [X]); pr = cross_p(X, P.chosen.values.astype(int), fo)[:, 1]
    P['q'] = q; P['avail'] = (pr >= 0.02) | P.chosen
    grp = P.groupby(['gid', 'k', 't', 'passer'])
    best = P[P.avail].groupby(['gid', 'k', 't', 'passer']).q.max()
    ch = P[P.chosen].set_index(['gid', 'k', 't', 'passer'])
    ch = ch[~ch.index.duplicated()]
    dec = pd.DataFrame({'gid': ch.index.get_level_values(0), 'passer': ch.index.get_level_values(3), 'q': ch.q.values, 'y': ch.y.values,
                        'best': best.reindex(ch.index).values})
    dec['dq'] = dec.q - np.maximum(dec.q, dec.best)
    dec[['gid', 'passer', 'dq']].to_parquet(OUT / 'dq_passes.parquet')
    res['passes'] = dict(G1={'pass': calib(dec.q.values, dec.y.values)}, alt_excluded=round(float(1 - P.avail.mean()), 3))
    res['passes']['G1_pass'] = 0.8 <= res['passes']['G1']['pass'] <= 1.2
    if res['passes']['G1_pass']:
        res['passes'].update(gates(dec[dec.dq.notna()], 'passer', 'passes'))
    print('passes', {k: v for k, v in res['passes'].items() if 'role_relative' not in k}, flush=True)
    # shot vs pass: pass Q model (fit on all chosen passes) applied to shot-time teammate options
    ok = ~np.isnan(y); m = HistGradientBoostingRegressor(**REG).fit(X[ok], y[ok]); mp = HistGradientBoostingClassifier(**REG).fit(X, P.chosen.values.astype(int))
    O = pd.read_parquet(OUT / 'shot_options.parquet'); O = O[O.front]
    O['r3a'] = O.mate.map(SK.p3a).fillna(SK.p3a.median()); O['r3p'] = O.mate.map(SK.p3p).fillna(SK.p3p.median()); O['rfta'] = O.mate.map(SK.pfta).fillna(SK.pfta.median())
    O['lane_c'] = O.lane.clip(upper=30)
    XO = np.column_stack([O[c].values for c in oc] + [O.three.astype(float)])
    O['q'] = m.predict(XO); O = O[mp.predict_proba(XO)[:, 1] >= 0.02]
    bp = O.groupby(['game_id', 'event_id']).q.max()
    sh = pd.read_json(ROOT / 'results/embed/shots_xfg.jsonl', lines=True, dtype={'game_id': str})
    al = pd.read_json(ROOT / 'results/shots/alignment.jsonl', lines=True, dtype={'game_id': str})
    sh['event_id'] = al.event_id.values; sh = sh[sh.xb.notna() & sh.trk_ok]
    sh['shoot'] = sh.xb * np.where(sh.three, 3, 2)
    sh['bp'] = [bp.get((g_, e_), -np.inf) for g_, e_ in zip(sh.game_id, sh.event_id)]
    sh['dq'] = sh.shoot - np.maximum(sh.shoot, sh.bp); sh = sh.rename(columns={'game_id': 'gid'})
    res['shots'] = dict(share_pass_better=round(float((sh.bp > sh.shoot).mean()), 4), mean_dq=round(float(sh.dq.mean()), 4))
    res['shots'].update(gates(sh, 'shooter', 'shots'))
    print('shots', {k: v for k, v in res['shots'].items() if 'role_relative' not in k}, flush=True)
    json.dump(res, open(OUT / 'q_summary.json', 'w'), indent=1, default=str)


def shots_fixed():
    """Shot vs pass on one outcome scale: Q(shoot) learned from what followed similar shots (DECISIONS fix)."""
    SK = skills(); E, Pp, Pe = epv_lookup()
    P = pd.read_parquet(OUT / 'q_passes.parquet')
    for c, f in (('r3a', 'p3a'), ('r3p', 'p3p'), ('rfta', 'pfta')):
        P[c] = P.recv.map(SK[f]).fillna(SK[f].median())
    P['lane_c'] = P.lane.clip(upper=30); oc = ['dist', 'd1', 'lane_c', 'r3a', 'r3p', 'rfta']
    X = np.column_stack([P[c].values for c in oc] + [P.three.astype(float)]); y = np.where(P.chosen, P.y.values, np.nan); ok = ~np.isnan(y)
    m = HistGradientBoostingRegressor(**REG).fit(X[ok], y[ok]); mp = HistGradientBoostingClassifier(**REG).fit(X, P.chosen.values.astype(int))
    O = pd.read_parquet(OUT / 'shot_options.parquet'); O = O[O.front].copy()
    for c, f in (('r3a', 'p3a'), ('r3p', 'p3p'), ('rfta', 'pfta')):
        O[c] = O.mate.map(SK[f]).fillna(SK[f].median())
    O['lane_c'] = O.lane.clip(upper=30); XO = np.column_stack([O[c].values for c in oc] + [O.three.astype(float)])
    O['q'] = m.predict(XO); O = O[mp.predict_proba(XO)[:, 1] >= 0.02]
    bp = O.groupby(['game_id', 'event_id']).q.max()
    F = pd.DataFrame([json.loads(l) for l in open(ROOT / 'results/shots/features.jsonl')]); F = F[F.trk_ok == True]
    allr = [json.loads(l) for l in open(ROOT / 'results/shots/alignment.jsonl')]; xfg = [json.loads(l) for l in open(ROOT / 'results/embed/shots_xfg.jsonl')]
    xb = {(r['game_id'], r['event_id']): x['xb'] for r, x in zip(allr, xfg) if x.get('xb') is not None}
    F['xb'] = [xb.get((g_, e_)) for g_, e_ in zip(F.game_id, F.event_id)]; F = F[F.xb.notna()]
    tm = pd.read_parquet(OUT / 'shot_times.parquet')
    S = F.rename(columns={'game_id': 'gid'}).merge(tm, on=['gid', 'event_id'])
    S['y'] = outcome(S, E, Pp, Pe); S = S[S.y.notna()].reset_index(drop=True)
    S['xpts'] = S.xb * np.where(S.three, 3, 2); S['dist'] = np.hypot(S.pbp_x, S.pbp_y)
    Xs = S[['xpts', 'dist', 'd1']].values.astype(float); Xs = np.column_stack([Xs, S.three.astype(float)])
    (qs,) = cross_q(Xs, S.y.values, folds(S.gid.values), [Xs])
    S['q_shoot'] = qs; S['bp'] = [bp.get((g_, e_), -np.inf) for g_, e_ in zip(S.gid, S.event_id)]
    S['dq'] = S.q_shoot - np.maximum(S.q_shoot, S.bp)
    S[['gid', 'shooter', 'dq']].to_parquet(OUT / 'dq_shots.parquet')
    res = dict(shots_tracked=int(len(F)), matched_with_outcome=int(len(S)), G1_shoot=calib(S.q_shoot.values, S.y.values),
               mean_q_shoot=round(float(S.q_shoot.mean()), 4), mean_y=round(float(S.y.mean()), 4), mean_xpts=round(float(S.xpts.mean()), 4),
               share_with_pass_option=round(float(np.isfinite(S.bp).mean()), 4), share_pass_better=round(float((S.bp > S.q_shoot).mean()), 4))
    res['G1_pass'] = 0.8 <= res['G1_shoot'] <= 1.2
    if res['G1_pass']:
        res.update(gates(S.rename(columns={'shooter': 'shooter'}), 'shooter', 'shots'))
    json.dump(res, open(OUT / 'q_shots_fixed.json', 'w'), indent=1, default=str)
    print({k: v for k, v in res.items() if 'role_relative' not in k})
    for k in ('best_role_relative', 'worst_role_relative'):
        if k in res:
            print(k, [(d['name'], round(d['role_rel'], 3)) for d in res[k]])


if __name__ == '__main__':
    {'build': build, 'eval': evaluate, 'shots': shots_fixed}[sys.argv[1]]()
