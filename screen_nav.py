"""Screen navigation (SCREEN_NAV.md): per ball screen, the screened on-ball defender's pre-screen situation, his
response, and data-quality indicators. Development data only (2025-26 archive, all dates before 2026-11-27).

Detection is pnr.py's rule set, re-expressed with time windows instead of frame counts so it can be re-run on
frames thinned to 2.5 Hz (step=2). At step=1 it must reproduce pnr.py's events exactly (checked by `check`).

Per screen (t0 = pnr.py screen frame; H handler, S screener, DH = H's assigned defender at t0, DS = S's defender
0.4 s before t0):
  pre-screen information (t0 - 0.4 s, before the screen contact): DH-H gap, DH goal-side depth, H speed and rim
  distance, H court side, S-H distance, DS depth and distance to H, shot clock, period, seconds into the possession
  response: gap = DH-H distance at t0 + 0.8 s (also 0.6 / 1.0 s for sensitivity); beaten = H closer to the rim than
  DH at t0 + 0.8 s
  eligibility flags: ds_takes (DS assigned to H in most frames 0.6-1.6 s: a switch decided by the screener's man),
  response frame present in the same possession with H still holding the ball
  quality: position-error estimate pe (0.5 ft = observed sample; larger = interpolated across a gap) for H, DH, S, DS
  at t0 - 0.4, t0, t0 + 0.8 s; DH assignment confidence (matchups HMM posterior) at t0; frame timestamps.
Outputs: results/screen_nav/events.pkl (step 1), events_step2.pkl (2.5 Hz)
  python screen_nav.py check | build | build2 | archive_quality
"""
import gzip, json, pickle, sys, zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from masked_paths import ROOT, ARCHIVE

H = ROOT / 'results/holes'; M = ROOT / 'results/matchups'; OUT = ROOT / 'results/screen_nav'
HOOP = np.array([41.75, 0.0])


def frames(gid, step=1):
    d = np.load(H / f'{gid}.npz'); a = np.load(M / f'{gid}.npz')
    sl = slice(None, None, step)
    F = dict(pos=d['pos'].astype(np.float32)[sl], vel=d['vel'].astype(np.float32)[sl], meta=d['meta'][sl],
             pe=d['pe'].astype(np.float32)[sl], asg=a['assign'][sl], conf=a['conf'].astype(np.float32)[sl])
    import holder_fix                                   # opt-in HOLDER_CLEAN / CAUSAL variants (default: unchanged)
    return holder_fix.apply(F, gid, d['ball'].astype(np.float32)[sl])


def detect(F, step=1):
    """pnr.py screen rules with time windows. Returns list of (i0, h, s, dh, ds, cov)."""
    pos, vel, meta, asg = F['pos'], F['vel'], F['meta'], F['asg']
    k, t, holder = meta[:, 0], meta[:, 1], meta[:, 2]; off = meta[:, 5:10]
    T = len(meta); dt = 200 * step
    hs = np.full(T, -1)
    for j in range(5):
        hs[off[:, j] == holder] = j
    rim = np.linalg.norm(pos - HOOP, axis=-1); spd = np.linalg.norm(vel, axis=-1)
    same = np.r_[False, (k[1:] == k[:-1]) & (np.abs(t[1:] - t[:-1] - dt) < 60 * step)]
    run = np.cumsum(~same)
    n = lambda c: max(1, int(round(c / step)))          # frame-count thresholds scale with the frame rate
    cand = defaultdict(list)
    for i in range(T):
        h = hs[i]
        if h < 0 or rim[i, h] < 17 or spd[i, h] < 4:
            continue
        dh = np.flatnonzero(asg[i] == h)
        if len(dh) == 0:
            continue
        dh = dh[np.argmin(np.linalg.norm(pos[i, 5 + dh] - pos[i, h], axis=1))]
        for s in range(5):
            if s == h or spd[i, s] > 6:
                continue
            if np.linalg.norm(pos[i, s] - pos[i, 5 + dh]) < 4.5 and np.linalg.norm(pos[i, s] - pos[i, h]) < 8:
                cand[(run[i], h, s)].append((i, dh))
    out = []
    for (r, h, s), fr in cand.items():
        groups, cur = [], [fr[0]]
        for f in fr[1:]:
            if t[f[0]] - t[cur[-1][0]] <= 3000:
                cur.append(f)
            else:
                groups.append(cur); cur = [f]
        groups.append(cur)
        for gq in groups:
            i0, dh = min(gq, key=lambda f: np.linalg.norm(pos[f[0], s] - pos[f[0], 5 + f[1]]))
            p0 = i0 - n(2)
            pre = max(p0, 0) if run[max(p0, 0)] == r else i0
            ds_c = np.flatnonzero(asg[pre] == s); ds_c = ds_c[ds_c != dh]
            if len(ds_c) == 0:
                continue
            ds = ds_c[np.argmin(np.linalg.norm(pos[pre, 5 + ds_c] - pos[pre, s], axis=1))]
            post = [i for i in range(i0 + 1, min(i0 + n(8) + 1, T)) if run[i] == r]
            held = [i for i in post if hs[i] == h]
            if len(held) < n(3):
                continue
            dH = lambda i, d_: float(np.linalg.norm(pos[i, 5 + d_] - pos[i, h]))
            both = sum(dH(i, dh) < 6 and dH(i, ds) < 6 for i in held)
            late = [i for i in held if i >= i0 + n(3)]
            sw = sum(asg[i, ds] == h and asg[i, dh] != h for i in late)
            depth = [rim[i, h] - rim[i, 5 + ds] for i in held[:n(5)]]
            near = [dH(i, ds) for i in held[:n(5)]]
            if both >= n(3):
                c = 'blitz'
            elif late and sw > len(late) / 2:
                c = 'switch'
            elif np.median(depth) >= 8 and min(near) >= 7:
                c = 'drop'
            elif min(near) < 7 and depth[int(np.argmin(near))] < 5:
                c = 'show'
            else:
                c = 'soft'
            out.append((i0, h, s, int(dh), int(ds), c, run))
    return out


def features(gid, step=1):
    try:
        F = frames(gid, step)
    except FileNotFoundError:
        return gid, []
    pos, meta, pe, asg, conf, vel = F['pos'], F['meta'], F['pe'], F['asg'], F['conf'], F['vel']
    k, t, holder = meta[:, 0], meta[:, 1], meta[:, 2]; off = meta[:, 5:10]; de = meta[:, 10:15]
    T = len(meta)
    rim = np.linalg.norm(pos - HOOP, axis=-1)
    first = {}
    for i in range(T):
        first.setdefault(int(k[i]), int(t[i]))
    ev = []
    for i0, h, s, dh, ds, c, run in detect(F, step):
        r = run[i0]
        def at(ms, exact=True):
            """frame index at t0 + ms in the same contiguous run (nearest within half a frame), else None."""
            tgt = t[i0] + ms
            j = int(np.searchsorted(t, tgt))
            best = None
            for q in (j - 1, j):
                if 0 <= q < T and run[q] == r and abs(t[q] - tgt) <= 100 * step:
                    best = q if best is None or abs(t[q] - tgt) < abs(t[best] - tgt) else best
            return best
        ip = at(-400); ip = ip if ip is not None else i0
        d = lambda i, a_, b_: float(np.linalg.norm(pos[i, a_] - pos[i, b_]))
        resp = {}
        for ms in (600, 800, 1000):
            j = at(ms)
            ok = j is not None and holder[j] == off[j, h]
            resp[ms] = (d(j, 5 + dh, h) if j is not None else np.nan, bool(ok), int(t[j]) if j is not None else -1, j)
        j8 = resp[800][3]
        lt = [at(ms) for ms in (600, 800, 1000, 1200, 1400, 1600)]
        lt = [j for j in lt if j is not None and holder[j] == off[j, h]]
        ds_takes = bool(lt) and sum(asg[j, ds] == h for j in lt) > len(lt) / 2
        pes = lambda i: [float(pe[i, x]) for x in (h, 5 + dh, s, 5 + ds)] if i is not None else [np.nan] * 4
        ev.append(dict(
            gid=gid, k=int(k[i0]), t=int(t[i0]), t_pre=int(t[ip]), handler=int(off[i0, h]), screener=int(off[i0, s]),
            dh=int(de[i0, dh]), ds=int(de[i0, ds]), cov=c, period=int(meta[i0, 3]), shot_clock=float(meta[i0, 4]) / 1000,
            sec_in_poss=(int(t[i0]) - first[int(k[i0])]) / 1000,
            # pre-screen information (t0 - 0.4 s)
            gap0=d(ip, 5 + dh, h), depth0=float(rim[ip, h] - rim[ip, 5 + dh]), h_speed=float(np.linalg.norm(vel[ip, h])),
            h_rim=float(rim[ip, h]), h_side=float(abs(pos[ip, h, 1])), s_h=d(ip, s, h), s_dh=d(ip, s, 5 + dh),
            ds_depth0=float(rim[ip, h] - rim[ip, 5 + ds]), ds_h0=d(ip, 5 + ds, h), dh_speed0=float(np.linalg.norm(vel[ip, 5 + dh])),
            # responses
            gap06=resp[600][0], gap08=resp[800][0], gap10=resp[1000][0],
            held06=resp[600][1], held08=resp[800][1], held10=resp[1000][1], t_resp=resp[800][2],
            beaten08=bool(j8 is not None and rim[j8, h] < rim[j8, 5 + dh]),
            ds_takes=ds_takes,
            # quality
            pe_pre=pes(ip), pe_t0=pes(i0), pe_08=pes(j8), conf_dh=float(conf[i0, dh]),
            dh_nearest=bool(np.argmin([d(i0, 5 + x, h) for x in range(5)]) == dh)))
    return gid, ev


def gids():
    return sorted(f.stem for f in M.glob('*.npz'))


def check(n=12):
    """step=1 detection must reproduce pnr.py's events (same game, possession, time, players, coverage)."""
    import pnr
    bad = 0
    for gid in gids()[:: max(1, len(gids()) // n)][:n]:
        _, a = pnr.game(gid)
        _, b = features(gid, 1)
        ka = sorted((e['k'], e['t'], e['handler'], e['screener'], e['dh'], e['ds'], e['cov']) for e in a)
        kb = sorted((e['k'], e['t'], e['handler'], e['screener'], e['dh'], e['ds'], e['cov']) for e in b)
        bad += ka != kb
        print(gid, len(ka), len(kb), 'OK' if ka == kb else 'MISMATCH')
    print('mismatched games:', bad)
    return bad


def build(step=1):
    OUT.mkdir(parents=True, exist_ok=True)
    E = []
    with ProcessPoolExecutor(8) as ex:
        for gid, ev in ex.map(features, gids(), [step] * len(gids()), chunksize=4):
            E += ev
    pg = pickle.load(open(ROOT / 'results/embed/player_games.pkl', 'rb'))
    for e in E:
        v = pg.get(e['gid'], {})
        e['date'] = v.get('date'); e['def_team'] = v.get('team', {}).get(e['dh']); e['off_team'] = v.get('team', {}).get(e['handler'])
    import os
    name = ('events' if step == 1 else f'events_step{step}') + ('_clean' if os.environ.get('HOLDER_CLEAN') == '1' else '') + ('_causal' if os.environ.get('CAUSAL') == '1' else '') + '.pkl'
    pickle.dump(E, open(OUT / name, 'wb'))
    print('step', step, 'games', len(gids()), 'screens', len(E))


def _arch(task):
    base, want = task
    out = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        for line in gzip.open(z.open(base + 'tracking.jsonl.gz'), 'rt'):
            r = json.loads(line)
            if r.get('timestamp_ms') in want:
                q = r.get('quality') or {}
                out[r['timestamp_ms']] = dict(si=q.get('source_interpolated'), ci=q.get('clock_interpolated'),
                                              obs=q.get('observed_players'), all10=q.get('all_ten_and_ball_observed'))
    return base, out


def archive_quality(n_games=40, seed=0):
    """Source-side quality flags (archive frame `quality`) at the pre, t0 and response frames, for a sample of games."""
    E = pickle.load(open(OUT / 'events.pkl', 'rb'))
    rng = np.random.default_rng(seed)
    gs = sorted({e['gid'] for e in E}); pick = set(rng.choice(gs, min(n_games, len(gs)), replace=False))
    with zipfile.ZipFile(ARCHIVE) as z:
        bases = {nm.rstrip('/').split('/')[-2]: nm.rsplit('tracking.jsonl.gz', 1)[0] for nm in z.namelist() if nm.endswith('/tracking.jsonl.gz')}
    tasks = []
    for g in pick:
        want = {x for e in E if e['gid'] == g for x in (e['t_pre'], e['t'], e['t_resp']) if x > 0}
        tasks.append((bases[g], want))
    Q = {}
    with ProcessPoolExecutor(8) as ex:
        for base, out in ex.map(_arch, tasks):
            Q[base.rstrip('/').split('/')[-1]] = out
    pickle.dump(Q, open(OUT / 'archive_quality.pkl', 'wb'))
    print('games', len(Q), 'frames', sum(len(v) for v in Q.values()))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'build'
    if cmd == 'check':
        sys.exit(check())
    if cmd == 'build':
        build(1)
    if cmd == 'build2':
        build(2)
    if cmd == 'archive_quality':
        archive_quality()
