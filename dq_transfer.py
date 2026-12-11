"""TRACK2627 P2 + DQ traits: the 2025-26 action-value models, fit once on every 2025-26 decision, applied frozen to
another season's decisions (no refit on that season).

Run from the season's copy of the repo (ROOT = that copy; its results/decisions q_*.parquet, shot_options.parquet,
shot_times.parquet built by decisions_moves / decisions_shot / decisions_q build). REF_ROOT = the 2025-26 repo.
Receiver / shooter skills are 2025-26 box rates (decisions_q.skills) for both seasons: known before 2026-27 starts.
  REF_ROOT=~/code/court-model EPV_CAL_REF=.../epv3_cf.npz python dq_transfer.py
  -> results/decisions/dq_{cuts,passes,shots}.parquet (frozen) and results/decisions/transfer.json (G1 per action)
"""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

import decisions_q as dq
from masked_paths import ROOT

REF = Path(os.environ['REF_ROOT']); RD = REF / 'results/decisions'; CD = ROOT / 'results/decisions'
REG = dq.REG


def lookup(root, frozen):
    c = np.load(root / 'results/epv/out3/epv3_cf.npz'); v3 = np.load(root / 'results/epv/v3.npz')
    epv = c['epv'].astype(float); yv = c['y'].astype(float); ok = c['kind'] != 2
    if frozen:
        r = np.load(os.environ['EPV_CAL_REF']); okr = r['kind'] != 2; a, b = np.polyfit(r['epv'][okr].astype(float), r['y'][okr].astype(float), 1)
        cal = a * epv + b
    else:
        cal = np.zeros_like(epv)
        for f in np.unique(c['fold']):
            tr = ok & (c['fold'] != f); a, b = np.polyfit(epv[tr], yv[tr], 1); cal[c['fold'] == f] = a * epv[c['fold'] == f] + b
    E, Pp, Pe = {}, {}, {}
    gs = v3['games'][c['gi']].astype(str); kk = c['meta'][:, 0].astype(int); tt = c['meta'][:, 1].astype(np.int64)
    for g_, k_, t_, v_, y_ in zip(gs, kk, tt, cal, yv):
        E[(g_, k_, t_ // 200)] = v_; Pp[(g_, k_)] = y_; Pe[(g_, k_)] = max(Pe.get((g_, k_), 0), t_)
    return E, Pp, Pe


def shot_table(root, frozen):
    F = pd.DataFrame([json.loads(l) for l in open(root / 'results/shots/features.jsonl')]); F = F[F.trk_ok == True]
    allr = [json.loads(l) for l in open(root / 'results/shots/alignment.jsonl')]; xfg = [json.loads(l) for l in open(root / 'results/embed/shots_xfg.jsonl')]
    xb = {(r['game_id'], r['event_id']): x['xb'] for r, x in zip(allr, xfg) if x.get('xb') is not None}
    F['xb'] = [xb.get((g_, e_)) for g_, e_ in zip(F.game_id, F.event_id)]; F = F[F.xb.notna()]
    tm = pd.read_parquet(root / 'results/decisions/shot_times.parquet')
    S = F.rename(columns={'game_id': 'gid'}).merge(tm, on=['gid', 'event_id'])
    S['y'] = dq.outcome(S, *lookup(root, frozen)); S = S[S.y.notna()].reset_index(drop=True)
    S['xpts'] = S.xb * np.where(S.three, 3, 2); S['dist'] = np.hypot(S.pbp_x, S.pbp_y)
    return S


def pass_X(P, SK, who):
    P = P.copy()
    for c, f in (('r3a', 'p3a'), ('r3p', 'p3p'), ('rfta', 'pfta')):
        P[c] = P[who].map(SK[f]).fillna(SK[f].median())
    P['lane_c'] = P.lane.clip(upper=30)
    return np.column_stack([P[c].values for c in ['dist', 'd1', 'lane_c', 'r3a', 'r3p', 'rfta']] + [P.three.astype(float)])


def main():
    SK = dq.skills(); res = {}
    # cuts
    st = ['dist', 'd1', 'goalside', 'dhelp', 'h_rim', 'h_d1', 'shot_clock']
    Cr, Cc = pd.read_parquet(RD / 'q_cuts.parquet'), pd.read_parquet(CD / 'q_cuts.parquet')
    xs = lambda C: np.column_stack([C[c].values for c in st] + [C.three.astype(float)])
    Xr = xs(Cr); ok = Cr.y.notna().values
    m = HistGradientBoostingRegressor(**REG).fit(np.column_stack([Xr, Cr.cut.astype(float)])[ok], Cr.y.values[ok])
    mp = HistGradientBoostingClassifier(**REG).fit(Xr, Cr.cut.values.astype(int))
    Xc = xs(Cc); a = Cc.cut.values.astype(float)
    q_cut, q_stay, q_ch = (m.predict(np.column_stack([Xc, v])) for v in (np.ones(len(Cc)), np.zeros(len(Cc)), a))
    pr = mp.predict_proba(Xc)[:, 1]; alt_ok = np.where(Cc.cut, 1 - pr >= 0.02, pr >= 0.02)
    Cc['dq'] = q_ch - np.where(alt_ok, np.maximum(q_cut, q_stay), q_ch)
    Cc[['gid', 'player', 'dq']].to_parquet(CD / 'dq_cuts.parquet')
    cm = Cc.cut.values
    res['cuts'] = dict(n=int(len(Cc)), G1={'cut': dq.calib(q_ch[cm], Cc.y.values[cm]), 'stay': dq.calib(q_ch[~cm], Cc.y.values[~cm])})
    # screens (G1 only; failed in 2025-26, reported for completeness)
    Sr, Sc = (pd.read_parquet(d / 'q_screens.parquet') for d in (RD, CD)); Sr = Sr[Sr.y.notna()]; Sc = Sc[Sc.y.notna()]
    for S_ in (Sr, Sc):
        S_['s3a'] = S_.screener.map(SK.p3a).fillna(SK.p3a.median()); S_['sast'] = S_.screener.map(SK.past).fillna(SK.past.median())
        S_['h3'] = S_.handler.map(SK.p3a * SK.p3p).fillna((SK.p3a * SK.p3p).median()); S_['hfta'] = S_.handler.map(SK.pfta).fillna(SK.pfta.median())
    sst = ['depth_c', 'gap_c', 'attach_c', 'tag_c', 'depth_q', 'gap_q', 'attach_q', 'tag_q', 'roll_d1', 'pop_d1', 's_rim', 's_d1', 's3a', 'sast', 'h3', 'hfta']
    acts = ['roll', 'pop', 'stay']; ai = lambda S_: S_.act.map({a_: i for i, a_ in enumerate(acts)}).values
    oh = lambda i: np.eye(3)[i]
    m = HistGradientBoostingRegressor(**REG).fit(np.column_stack([Sr[sst].values.astype(float), oh(ai(Sr))]), Sr.y.values)
    qc = m.predict(np.column_stack([Sc[sst].values.astype(float), oh(ai(Sc))]))
    res['screens'] = dict(n=int(len(Sc)), G1={a_: dq.calib(qc[ai(Sc) == i], Sc.y.values[ai(Sc) == i]) for i, a_ in enumerate(acts)})
    # passes (option level)
    Pr, Pc = pd.read_parquet(RD / 'q_passes.parquet'), pd.read_parquet(CD / 'q_passes.parquet')
    Xr = pass_X(Pr, SK, 'recv'); yr = np.where(Pr.chosen, Pr.y.values, np.nan); okr = ~np.isnan(yr)
    mq = HistGradientBoostingRegressor(**REG).fit(Xr[okr], yr[okr]); mpp = HistGradientBoostingClassifier(**REG).fit(Xr, Pr.chosen.values.astype(int))
    Xc = pass_X(Pc, SK, 'recv'); Pc['q'] = mq.predict(Xc); Pc['avail'] = (mpp.predict_proba(Xc)[:, 1] >= 0.02) | Pc.chosen
    key = ['gid', 'k', 't', 'passer']; best = Pc[Pc.avail].groupby(key).q.max()
    ch = Pc[Pc.chosen].set_index(key); ch = ch[~ch.index.duplicated()]
    dec = pd.DataFrame({'gid': ch.index.get_level_values(0), 'passer': ch.index.get_level_values(3), 'q': ch.q.values, 'y': ch.y.values,
                        'best': best.reindex(ch.index).values})
    dec['dq'] = dec.q - np.maximum(dec.q, dec.best); dec[['gid', 'passer', 'dq']].to_parquet(CD / 'dq_passes.parquet')
    res['passes'] = dict(n=int(len(dec)), G1={'pass': dq.calib(dec.q.values, dec.y.values)})
    # shot vs pass: Q(shoot) fit on 2025-26 shots, pass-option Q as above
    Sr = shot_table(REF, False); Sc = shot_table(ROOT, True)
    xs_ = lambda S_: np.column_stack([S_[['xpts', 'dist', 'd1']].values.astype(float), S_.three.astype(float)])
    ms = HistGradientBoostingRegressor(**REG).fit(xs_(Sr), Sr.y.values); Sc['q_shoot'] = ms.predict(xs_(Sc))
    O = pd.read_parquet(CD / 'shot_options.parquet'); O = O[O.front].copy(); XO = pass_X(O, SK, 'mate')
    O['q'] = mq.predict(XO); O = O[mpp.predict_proba(XO)[:, 1] >= 0.02]; bp = O.groupby(['game_id', 'event_id']).q.max()
    Sc['bp'] = [bp.get((g_, e_), -np.inf) for g_, e_ in zip(Sc.gid, Sc.event_id)]
    Sc['dq'] = Sc.q_shoot - np.maximum(Sc.q_shoot, Sc.bp); Sc[['gid', 'shooter', 'dq']].to_parquet(CD / 'dq_shots.parquet')
    res['shots'] = dict(n=int(len(Sc)), G1={'shoot': dq.calib(Sc.q_shoot.values, Sc.y.values)},
                        mean_y=round(float(Sc.y.mean()), 4), mean_q_shoot=round(float(Sc.q_shoot.mean()), 4))
    for v in res.values():
        v['G1_pass'] = all(0.8 <= x <= 1.2 for x in v['G1'].values())
    json.dump(res, open(CD / 'transfer.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
