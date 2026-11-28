"""Off-ball events for OFFBALL.md: basket cuts (CUT) and drive help (HELP), from holes.py 5 Hz half-court frames
(offense attacks +x, hoop at (41.75, 0)) + matchups.py assignments. Development data (2025-26) only.

Cut (tracking_metrics.py rule): off-ball attacker m, ball held by a teammate at the end frame, rim distance falls
>= 10 ft over 1.2 s (6 frames at 5 Hz) and ends <= 8 ft; 3 s refractory per player. ts = start, tc = end,
te = tc + 0.4 s.
  response  space = sum of open_i over the other four attackers at te minus at ts (holes field excess space within
            5 ft of each attacker; a model of space, not points). Descriptive: drawn = defenders other than the
            cutter's assigned one moving >= 3 ft closer to him ts -> te; sep = cutter's nearest-defender distance at tc;
            fed = cutter holds the ball within 1 s of tc.
  context at ts: cutter rim distance, |y|, speed; holder rim distance; ball x, |y|; cutter-defender gap; defenders
            within 10 ft of the rim; teammates' open space at ts; team A at ts; shot clock; seconds into possession.
Drive (tracking_metrics.py rule): same holder, rim distance >= 20 ft at s and <= 10 ft at e within 3 s.
  per off-ball defender j (not the nearest defender to the driver at s):
  response  collapse = distance(j, driver) at s minus at e (ft closed).
  context at s: j's distance to driver and to rim, |y| side relative to ball, j's assigned man (matchups) and that
            man's rim distance, corner flag, distance from j; driver speed; drive duration; shot clock.
Quality per event: pe (0.5 = observed) of actors at each key frame, assignment posterior, alternative assignment
(nearest attacker), max implied speed (plausibility), team consistency (actor ids in the right lineup).
Outputs results/offball/{cuts,helps}{,_step2}.pkl
  python offball.py build | build2
"""
import pickle, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from masked_paths import ROOT

H = ROOT / 'results/holes'; M = ROOT / 'results/matchups'; OUT = ROOT / 'results/offball'
HOOP = np.array([41.75, 0.0])


def frames(gid, step):
    d = np.load(H / f'{gid}.npz'); a = np.load(M / f'{gid}.npz'); sl = slice(None, None, step)
    f = lambda k, src=d: src[k][sl]
    F = dict(pos=f('pos').astype(np.float32), vel=f('vel').astype(np.float32), ball=f('ball').astype(np.float32),
             pe=f('pe').astype(np.float32), meta=f('meta'), open_i=f('open_i').astype(np.float32),
             A=f('A').astype(np.float32), asg=f('assign', a), conf=f('conf', a).astype(np.float32))
    import holder_fix                                   # opt-in HOLDER_CLEAN / CAUSAL variants (default: unchanged)
    return holder_fix.apply(F, gid)


def game(task):
    gid, step = task
    try:
        F = frames(gid, step)
    except FileNotFoundError:
        return gid, [], []
    pos, vel, meta, pe, asg, conf, op, A, ball = (F[k] for k in ('pos', 'vel', 'meta', 'pe', 'asg', 'conf', 'open_i', 'A', 'ball'))
    k, t, holder = meta[:, 0], meta[:, 1], meta[:, 2]; ids = meta[:, 5:15]; T = len(t); dt = 200 * step
    same = np.r_[False, (k[1:] == k[:-1]) & (np.abs(t[1:] - t[:-1] - dt) < 60 * step)]
    run = np.cumsum(~same)
    rim = np.linalg.norm(pos - HOOP, axis=-1)
    hs = np.full(T, -1)
    for j in range(5):
        hs[ids[:, j] == holder] = j
    first = {}
    for i in range(T):
        first.setdefault(int(k[i]), int(t[i]))
    def at(i, ms):
        tgt = t[i] + ms; j = int(np.searchsorted(t, tgt))
        best = None
        for q in (j - 1, j):
            if 0 <= q < T and run[q] == run[i] and abs(t[q] - tgt) <= 100 * step:
                best = q if best is None or abs(t[q] - tgt) < abs(t[best] - tgt) else best
        return best
    def maxspeed(i0, i1, slots):
        if i1 <= i0:
            return 0.0
        d = np.linalg.norm(np.diff(pos[i0:i1 + 1, slots], axis=0), axis=-1) / (np.diff(t[i0:i1 + 1])[:, None] / 1000)
        return float(d.max())
    sc = lambda i: float(meta[i, 4]) / 1000
    cuts, helps = [], []
    # ---- cuts ----
    last = {}
    for i in range(T):
        ts = at(i, -1200)
        if ts is None or hs[i] < 0:
            continue
        for m in range(5):
            if m == hs[i] or m == hs[ts]:
                continue
            if rim[ts, m] - rim[i, m] >= 10 and rim[i, m] <= 8 and t[i] - last.get(int(ids[i, m]), -1e18) > 3000:
                last[int(ids[i, m])] = t[i]
                te = at(i, 400)
                dm = np.flatnonzero(asg[ts] == m)
                dm = int(dm[np.argmin(np.linalg.norm(pos[ts, 5 + dm] - pos[ts, m], axis=1))]) if len(dm) else -1
                dnear = int(np.argmin(np.linalg.norm(pos[ts, 5:] - pos[ts, m], axis=1)))
                mates = [x for x in range(5) if x != m]
                fed = False
                for q in range(i + 1, T):
                    if run[q] != run[i] or t[q] - t[i] > 1000:
                        break
                    if hs[q] == m:
                        fed = True; break
                e = dict(gid=gid, k=int(k[i]), t=int(t[i]), ts=int(t[ts]), te=int(t[te]) if te is not None else -1,
                         cutter=int(ids[i, m]), holder=int(ids[i, hs[i]]), cdef=int(ids[i, 5 + dm]) if dm >= 0 else -1,
                         cdef_near=int(ids[i, 5 + dnear]), period=int(meta[i, 3]), shot_clock=sc(ts),
                         sec_in_poss=(int(t[ts]) - first[int(k[i])]) / 1000,
                         c_rim=float(rim[ts, m]), c_y=float(abs(pos[ts, m, 1])), c_speed=float(np.linalg.norm(vel[ts, m])),
                         h_rim=float(rim[ts, hs[ts]]) if hs[ts] >= 0 else float(rim[i, hs[i]]),
                         ball_x=float(ball[ts, 0]), ball_y=float(abs(ball[ts, 1])),
                         c_gap=float(np.linalg.norm(pos[ts, 5 + dm] - pos[ts, m])) if dm >= 0 else np.nan,
                         d_paint=int((rim[ts, 5:] < 10).sum()), mates_open0=float(op[ts, mates].sum()), A0=float(A[ts]),
                         space=float(op[te, mates].sum() - op[ts, mates].sum()) if te is not None else np.nan,
                         dA=float(A[te] - A[ts]) if te is not None else np.nan,
                         drawn=int(sum(np.linalg.norm(pos[ts, 5 + q] - pos[ts, m]) - np.linalg.norm(pos[te, 5 + q] - pos[te, m]) >= 3
                                       for q in range(5) if q != dm)) if te is not None else -1,
                         sep=float(np.linalg.norm(pos[i, 5:] - pos[i, m], axis=1).min()), fed=fed,
                         pe_c=[float(pe[x, m]) for x in (ts, i, te if te is not None else i)],
                         pe_d=[float(pe[x, 5 + dm]) if dm >= 0 else np.nan for x in (ts, i)],
                         conf=float(conf[ts, dm]) if dm >= 0 else np.nan, assign_is_nearest=dm == dnear,
                         vmax=maxspeed(ts, te if te is not None else i, list(range(10))),
                         team_ok=bool(ids[i, m] != 0 and ids[i, hs[i]] != 0))
                cuts.append(e)
    # ---- drives and help ----
    seg_start = 0
    for i in range(1, T + 1):
        if i < T and hs[i] == hs[i - 1] and hs[i] >= 0 and run[i] == run[i - 1]:
            continue
        a, b = seg_start, i - 1; seg_start = i
        h = hs[a]
        if h < 0 or b - a < 2:
            continue
        s = None; e_ = None
        for q in range(a, b + 1):
            if rim[q, h] >= 20:
                s = q
            elif s is not None and rim[q, h] <= 10 and t[q] - t[s] <= 3000:
                e_ = q; break
        if e_ is None:
            continue
        ond = int(np.argmin(np.linalg.norm(pos[s, 5:] - pos[s, h], axis=1)))
        did = len(helps)
        for j in range(5):
            if j == ond:
                continue
            man = int(asg[s, j]); near_att = int(np.argmin(np.linalg.norm(pos[s, :5] - pos[s, 5 + j], axis=1)))
            helps.append(dict(gid=gid, k=int(k[s]), t=int(t[s]), te=int(t[e_]), drive=f'{gid}:{int(t[s])}',
                              driver=int(ids[s, h]), helper=int(ids[s, 5 + j]), man=int(ids[s, man]), onball=int(ids[s, 5 + ond]),
                              man_is_driver=man == h, period=int(meta[s, 3]), shot_clock=sc(s),
                              sec_in_poss=(int(t[s]) - first[int(k[s])]) / 1000, dur=(int(t[e_]) - int(t[s])) / 1000,
                              j_drv=float(np.linalg.norm(pos[s, 5 + j] - pos[s, h])), j_rim=float(rim[s, 5 + j]),
                              j_side=float(np.sign(pos[s, 5 + j, 1]) == np.sign(pos[s, h, 1])), j_y=float(abs(pos[s, 5 + j, 1])),
                              man_rim=float(rim[s, man]), man_corner=bool(pos[s, man, 0] > 33 and abs(pos[s, man, 1]) > 20),
                              man_gap=float(np.linalg.norm(pos[s, man] - pos[s, 5 + j])), drv_speed=float(np.linalg.norm(vel[s, h])),
                              drv_rim0=float(rim[s, h]),
                              collapse=float(np.linalg.norm(pos[s, 5 + j] - pos[s, h]) - np.linalg.norm(pos[e_, 5 + j] - pos[e_, h])),
                              man_open_e=float(op[e_, man]),
                              pe_h=[float(pe[s, h]), float(pe[e_, h])], pe_j=[float(pe[s, 5 + j]), float(pe[e_, 5 + j])],
                              conf=float(conf[s, j]), assign_is_nearest=man == near_att,
                              vmax=maxspeed(s, e_, [h, 5 + j]), team_ok=bool(ids[s, h] != 0 and ids[s, 5 + j] != 0)))
    return gid, cuts, helps


def build(step=1):
    OUT.mkdir(parents=True, exist_ok=True)
    gids = sorted(f.stem for f in M.glob('*.npz') if f.stem.startswith('00225'))
    C, Hh = [], []
    with ProcessPoolExecutor(8) as ex:
        for gid, c, h in ex.map(game, [(g, step) for g in gids], chunksize=4):
            C += c; Hh += h
    pg = pickle.load(open(ROOT / 'results/embed/player_games.pkl', 'rb'))
    side = {}
    for gid in gids:
        v = pg[gid]
        for st in v['stints']:
            for j, tm in ((0, v['home']), (1, v['away'])):
                for p in st['lineup'][j]:
                    side[(gid, p)] = tm
    for e in C:
        e['date'] = pg[e['gid']]['date']; e['off_team'] = side.get((e['gid'], e['cutter'])); e['def_team'] = side.get((e['gid'], e['cdef']))
        e['team_ok'] = e['team_ok'] and e['off_team'] is not None and side.get((e['gid'], e['holder'])) == e['off_team'] and e['def_team'] not in (None, e['off_team'])
    for e in Hh:
        e['date'] = pg[e['gid']]['date']; e['off_team'] = side.get((e['gid'], e['driver'])); e['def_team'] = side.get((e['gid'], e['helper']))
        e['team_ok'] = e['team_ok'] and e['off_team'] is not None and e['def_team'] not in (None, e['off_team']) and side.get((e['gid'], e['man'])) == e['off_team']
    import os
    suf = ('' if step == 1 else f'_step{step}') + ('_clean' if os.environ.get('HOLDER_CLEAN') == '1' else '') + ('_causal' if os.environ.get('CAUSAL') == '1' else '')
    pickle.dump(C, open(OUT / f'cuts{suf}.pkl', 'wb')); pickle.dump(Hh, open(OUT / f'helps{suf}.pkl', 'wb'))
    print('step', step, 'games', len(gids), 'cuts', len(C), 'help rows', len(Hh), 'drives', len({e['drive'] for e in Hh}))


if __name__ == '__main__':
    build(2 if sys.argv[1:] == ['build2'] else 1)
