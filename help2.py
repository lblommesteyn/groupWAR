"""Cost-aware help experiment: opportunity / helper rows from results/help2/frames (HELP2.md).

Three layers, kept separate:
 1. PRE-DECISION (frame i = t_d and earlier only): opportunity = an attacker holding the ball (raw holder at t_d,
    which carries the ball <= 0.6 s back, never forward) >= 18 ft from the rim, rim-ward speed >= 8 ft/s over the last
    0.2 s, all ten players directly observed at t_d (pe = 0.5), previous frame in the same run; 3 s refractory per run.
    Velocities: backward differences. Assignment: forward-filtered HMM (holder_fix.filtered_assign), no smoothing.
    Opportunity state: driver rim distance, |y|, rim-ward speed, speed; on-ball defender gap and goal-side depth;
    defenders within 10 ft of the rim; shot clock; seconds into the possession; period.
    Per off-ball defender j: distance to driver, to rim, to the driver-rim segment, |y|, same side as the driver;
    his man m (filtered), man rim distance, corner, beyond-arc, j-m distance, distance from m to the nearest OTHER
    defender at t_d (pre-decision geometry only), assignment posterior; double flag (m is the driver).
 2. ACTION (t_d -> t_d + 1.0 s, j only): help = distance(j, driver) closed; left = distance(j, m) gained.
 3. RESPONSES AND OUTCOMES (after t_d; never inputs): teammate coverage of m = nearest other defender to m at +1.0 s
    and +2.0 s; rotated = within 6 ft at +1.0 s; driver penetration = driver within 6 ft of the rim within 2.0 s;
    open catch = (cleaned holder) an attacker other than the driver gains the ball within 2.5 s with no defender
    within 6 ft; open catch by m; breakdown = penetration or open catch; possession points.
Quality fields: actors' pe at +1.0 s, max implied speed over the action window, truncation (run ends early).
  python help2.py -> results/help2/rows.pkl (opportunities with helper lists)
"""
import pickle, zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from masked_paths import ROOT
import holder_fix as hf

F = ROOT / 'results/help2/frames'; OUT = ROOT / 'results/help2'
HOOP = np.array([41.75, 0.0])


def seg_dist(p, a, b):
    ab = b - a; t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-6), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def game(gid):
    d = np.load(F / f'{gid}.npz')
    pos = d['pos'].astype(float); ball = d['ball'].astype(float); pe = d['pe'].astype(float); meta = d['meta']; pts = d['pts']
    k, t, holder = meta[:, 0], meta[:, 1], meta[:, 2]; ids = meta[:, 5:15]; T = len(t)
    same = np.r_[False, (k[1:] == k[:-1]) & (np.abs(t[1:] - t[:-1] - 200) < 60)]; run = np.cumsum(~same)
    asg, conf = hf.filtered_assign(pos.astype(np.float32), ball.astype(np.float32), meta)
    hclean = hf.clean_holder(meta)
    rim = np.linalg.norm(pos - HOOP, axis=-1)
    hs = np.full(T, -1)
    for j in range(5):
        hs[ids[:, j] == holder] = j
    hsc = np.full(T, -1)
    for j in range(5):
        hsc[ids[:, j] == hclean] = j
    first = {}
    for i in range(T):
        first.setdefault(int(k[i]), int(t[i]))
    def at(i, ms):
        tgt = t[i] + ms; j = int(np.searchsorted(t, tgt))
        for q in (j, j - 1):
            if 0 <= q < T and run[q] == run[i] and abs(t[q] - tgt) <= 100:
                return q
        return None
    rows = []; last = {}
    for i in range(1, T):
        h = hs[i]
        if h < 0 or not same[i] or rim[i, h] < 18 or pe[i, h] > 0.5 or pe[i - 1, h] > 0.5:
            continue
        vr = -(rim[i, h] - rim[i - 1, h]) / ((t[i] - t[i - 1]) / 1000)
        if vr < 8 or t[i] - last.get(run[i], -1e18) < 3000:
            continue
        last[run[i]] = t[i]
        i10, i20 = at(i, 1000), at(i, 2000)
        if i10 is None:
            continue
        dj = np.linalg.norm(np.diff(pos[i - 1:i10 + 1, h], axis=0), axis=-1) / (np.diff(t[i - 1:i10 + 1]) / 1000)
        drv = pos[i, h]; sp = np.linalg.norm(pos[i, h] - pos[i - 1, h]) / ((t[i] - t[i - 1]) / 1000)
        on_c = [x for x in range(5) if asg[i, x] == h]
        d0 = min(on_c, key=lambda x: np.linalg.norm(pos[i, 5 + x] - drv)) if on_c else int(np.argmin(np.linalg.norm(pos[i, 5:] - drv, axis=1)))
        # outcomes (after t_d)
        fut = [q for q in range(i + 1, T) if run[q] == run[i] and t[q] - t[i] <= 2500]
        pen = any(rim[q, h] <= 6 for q in fut if t[q] - t[i] <= 2000)
        catches = []
        for q in fut:
            c = hsc[q]
            if c >= 0 and c != h and (q == 0 or hsc[q - 1] != c):
                catches.append((c, float(np.linalg.norm(pos[q, 5:] - pos[q, c], axis=1).min())))
        open_by = {c for c, dd in catches if dd >= 6}
        trunc = (not fut) or t[fut[-1]] - t[i] < 2400
        helpers = []
        for j in range(5):
            if j == d0:
                continue
            m = int(asg[i, j]); P_ = pos[i, 5 + j]
            others = [x for x in range(5) if x != j]
            dother = float(min(np.linalg.norm(pos[i, 5 + x] - pos[i, m]) for x in others))
            cov10 = float(min(np.linalg.norm(pos[i10, 5 + x] - pos[i10, m]) for x in others))
            cov20 = float(min(np.linalg.norm(pos[i20, 5 + x] - pos[i20, m]) for x in others)) if i20 is not None else np.nan
            seg = pos[i:i10 + 1, [h, 5 + j]]
            vmax = float((np.linalg.norm(np.diff(seg, axis=0), axis=-1) / (np.diff(t[i:i10 + 1])[:, None] / 1000)).max()) if i10 > i else 0.0
            helpers.append(dict(
                helper=int(ids[i, 5 + j]), man=int(ids[i, m]), double=m == h,
                j_drv=float(np.linalg.norm(P_ - drv)), j_rim=float(rim[i, 5 + j]), j_path=seg_dist(P_, drv, HOOP), j_y=float(abs(P_[1])),
                j_strong=float(np.sign(P_[1]) == np.sign(drv[1])), man_rim=float(rim[i, m]),
                man_corner=bool(pos[i, m, 0] > 33 and abs(pos[i, m, 1]) > 19), man_three=bool(rim[i, m] >= 22 or (pos[i, m, 0] > 33 and abs(pos[i, m, 1]) > 21)),
                man_dj=float(np.linalg.norm(pos[i, m] - P_)), man_dother=dother, conf=float(conf[i, j]),
                help=float(np.linalg.norm(P_ - drv) - np.linalg.norm(pos[i10, 5 + j] - pos[i10, h])),
                left=float(np.linalg.norm(pos[i10, 5 + j] - pos[i10, m]) - np.linalg.norm(P_ - pos[i, m])),
                cov10=cov10, cov20=cov20, rotated=cov10 <= 6, man_open_catch=m in open_by and m != h,
                pos=[[round(float(v), 2) for v in pos[q, c]] for q in (i, i10) for c in (5 + j, h, m)],   # P0 D0 M0 P1 D1 M1
                pe0=float(max(pe[i, 5 + j], pe[i, m])), pe10=float(max(pe[i10, h], pe[i10, 5 + j], pe[i10, m])), vmax=vmax))
        rows.append(dict(gid=gid, k=int(k[i]), t=int(t[i]), period=int(meta[i, 3]), driver=int(ids[i, h]), onball=int(ids[i, 5 + d0]),
                         offense=[int(x) for x in ids[i, :5]], defense=[int(x) for x in ids[i, 5:]],
                         drv_rim=float(rim[i, h]), drv_y=float(abs(drv[1])), drv_vr=float(vr), drv_speed=float(sp),
                         drv_vmax=float(dj.max()), d0_observed=bool(pe[i, 5 + d0] <= 0.5),
                         d0_gap=float(np.linalg.norm(pos[i, 5 + d0] - drv)), d0_depth=float(rim[i, h] - rim[i, 5 + d0]),
                         n_paint=int((rim[i, 5:] < 10).sum()), shot_clock=float(meta[i, 4]) / 1000 if meta[i, 4] >= 0 else np.nan,
                         sec_in_poss=(int(t[i]) - first[int(k[i])]) / 1000,
                         pen=pen, open_catch=bool(open_by), breakdown=bool(pen or open_by), pts=int(pts[k[i]]) if k[i] < len(pts) else np.nan,
                         truncated=trunc, helpers=helpers))
    return gid, rows


def main():
    import os
    gids = sorted(p.stem for p in F.glob(os.environ.get('HELP2_GLOB', '*') + '.npz'))
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet')
    gl = gl[gl.game_id.isin(gids)]
    team = {(r.game_id, int(r.player_id)): int(r.team_id) for r in gl.itertuples()}
    date = gl.groupby('game_id').game_date.first().to_dict()
    R = []
    with ProcessPoolExecutor(8) as ex:
        for gid, rows in ex.map(game, gids, chunksize=4):
            for r in rows:
                r['date'] = date.get(gid); r['season'] = 2026 if gid.startswith('00225') else 2027
                r['off_team'] = team.get((gid, r['driver'])); r['def_team'] = team.get((gid, r['onball']))
                r['team_ok'] = (r['off_team'] is not None and r['def_team'] not in (None, r['off_team'])
                                and all(team.get((gid, p)) == r['off_team'] for p in r['offense'])
                                and all(team.get((gid, p)) == r['def_team'] for p in r['defense']))
            R += rows
    pickle.dump(R, open(OUT / os.environ.get('HELP2_OUT', 'rows.pkl'), 'wb'))
    print('opportunities', len(R), {s: sum(r['season'] == s for r in R) for s in (2026, 2027)}, 'missing date', sum(r['date'] is None for r in R))


if __name__ == '__main__':
    main()
