"""PNR_COVERAGE v3 screen table: every ball screen (no ball-holding requirement), defence geometry before / at / after
contact, the four players and the defenders, spacing, score and clock, and two outcomes.

Detection: pnr.py's screen rules (handler >= 17 ft from the rim and moving > 4 ft/s; teammate S nearly stationary
< 6 ft/s within 4.5 ft of the handler's assigned defender and within 8 ft of the handler; consecutive frames grouped,
same handler/screener within 3 s = same screen; t0 = frame where S is closest to DH). pnr.py's requirement that the
handler keep the ball in 3 of the next 8 frames is dropped.

Geometry (ft) at t0 - 0.4 s (pre), t0 (contact) and t0 + 0.4 s (post):
  depth = rim(H) - rim(DS); gap = |DS - H|; attach = |DH - H|; under = rim(S) - rim(DH); tag = nearest defender other than DS and DH to S (help)
Context: handler rim distance and speed at pre; shot clock; period; game clock (s left in period); score margin for the
offense at t0; spacers = other three offensive players >= 22 ft from the rim at t0 (count, and their ids).
Outcomes:
  short = value of what the screen produced within 4 s: the first offensive field-goal attempt released in (t0, t0+4 s]
          scores its expected points (cross-fitted xFG x 2 or 3); else, if the possession ends in the window, its points;
          else the calibrated cross-fit EPV v3 nearest t0 + 4 s in the same possession
  pts   = possession points
Output: results/pnr_cov/v3_screens.parquet       python pnr_v3.py   (Mac)
"""
import gzip, json, zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from masked_paths import ROOT, ARCHIVE
from epv_data import score_track

H = ROOT / 'results/holes'; M = ROOT / 'results/matchups'; OUT = ROOT / 'results/pnr_cov'
HOOP = np.array([41.75, 0.0])
WIN = 4000


def raw_times(z, base):
    T, GC = [], []
    for line in gzip.open(z.open(base + 'tracking.jsonl.gz'), 'rt'):
        f = json.loads(line)
        if not f.get('period'):
            continue
        T.append(f['timestamp_ms']); GC.append(f.get('game_clock_ms') if f.get('game_clock_ms') is not None else np.nan)
    return np.array(T, np.int64), np.array(GC, float)


def game(task):
    gid, base, shots = task
    try:
        d = np.load(H / f'{gid}.npz'); a = np.load(M / f'{gid}.npz')
    except FileNotFoundError:
        return gid, []
    with zipfile.ZipFile(ARCHIVE) as z:
        Traw, GC = raw_times(z, base)
        sts, ssc = score_track(z, base)
    sts = np.array(sts, np.int64)
    rel = [(int(Traw[i]), per, sh, xp, mp) for i, per, sh, xp, mp in shots if i is not None and 0 <= i < len(Traw)]
    pos = d['pos'].astype(np.float32); vel = d['vel'].astype(np.float32); meta = d['meta']; asg = a['assign']
    k, t, holder = meta[:, 0], meta[:, 1], meta[:, 2]; off = meta[:, 5:10]; de = meta[:, 10:15]
    T = len(meta)
    hs = np.full(T, -1)
    for j in range(5):
        hs[off[:, j] == holder] = j
    rim = np.linalg.norm(pos - HOOP, axis=-1); spd = np.linalg.norm(vel, axis=-1)
    same = np.r_[False, (k[1:] == k[:-1]) & (np.abs(t[1:] - t[:-1] - 200) < 60)]
    run = np.cumsum(~same)
    kend = {}
    for i in range(T):
        kend[int(k[i])] = int(t[i])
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
    ev = []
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
            ip = i0 - 2 if i0 >= 2 and run[i0 - 2] == r else None
            ds_c = np.flatnonzero(asg[ip if ip is not None else i0] == s); ds_c = ds_c[ds_c != dh]
            if len(ds_c) == 0:
                continue
            ref = ip if ip is not None else i0
            ds = int(ds_c[np.argmin(np.linalg.norm(pos[ref, 5 + ds_c] - pos[ref, s], axis=1))])
            e = dict(gid=gid, k=int(k[i0]), t=int(t[i0]), handler=int(off[i0, h]), screener=int(off[i0, s]),
                     dh=int(de[i0, dh]), ds=int(de[i0, ds]), period=int(meta[i0, 3]),
                     shot_clock=meta[i0, 4] / 1000 if meta[i0, 4] >= 0 else np.nan, has_pre=ip is not None)
            for tag_, i in (('p', ip), ('c', i0), ('q', i0 + 2 if i0 + 2 < T and run[i0 + 2] == r else None)):
                if i is None:
                    continue
                P = pos[i]; dist = lambda u, v: float(np.linalg.norm(P[u] - P[v]))
                e.update({f'depth_{tag_}': float(rim[i, h] - rim[i, 5 + ds]), f'gap_{tag_}': dist(5 + ds, h),
                          f'attach_{tag_}': dist(5 + dh, h), f'under_{tag_}': float(rim[i, s] - rim[i, 5 + dh]),
                          f'tag_{tag_}': min(dist(5 + q, s) for q in range(5) if q not in (ds, dh))})
            if ip is not None:
                e.update(h_rim0=float(rim[ip, h]), h_speed0=float(spd[ip, h]))
            others = [j for j in range(5) if j not in (h, s)]
            e['spacers'] = int(sum(rim[i0, j] >= 22 for j in others)); e['others'] = [int(off[i0, j]) for j in others]
            j = np.searchsorted(Traw, t[i0]); j = min(max(j, 0), len(Traw) - 1)
            e['clock'] = GC[j] / 1000 if np.isfinite(GC[j]) else np.nan
            js = np.searchsorted(sts, t[i0], side='right') - 1
            sc = ssc[js] if js >= 0 else (0, 0)
            e['score'] = sc
            offset = set(int(x) for x in off[i0])
            sh = sorted((rt, xp, shooter, mp) for rt, per, shooter, xp, mp in rel if per == e['period'] and shooter in offset and t[i0] < rt <= t[i0] + WIN)
            e['shot_xpts'] = sh[0][1] if sh else np.nan
            e['shot_t'] = sh[0][0] if sh else np.nan
            e['shooter'] = sh[0][2] if sh else -1
            e['shot_pts'] = sh[0][3] if sh else np.nan
            e['k_end'] = kend[int(k[i0])]
            ev.append(e)
    return gid, ev


def main():
    allr = [json.loads(l) for l in open(ROOT / 'results/shots/alignment.jsonl')]
    xfg = [json.loads(l) for l in open(ROOT / 'results/embed/shots_xfg.jsonl')]
    assert len(allr) == len(xfg)
    shots = defaultdict(list)
    for r, x in zip(allr, xfg):
        assert r['game_id'] == x['game_id'] and r['shooter'] == x['shooter']
        p = x['xb'] if x.get('xb') is not None else x['xa']
        shots[r['game_id']].append((r.get('release_idx') if r.get('aligned') else None, r['period'], r['shooter'], p * (3 if r['three'] else 2), (3 if r['three'] else 2) * bool(r['made'])))
    with zipfile.ZipFile(ARCHIVE) as zz:
        bases = sorted(n.rsplit('tracking.jsonl.gz', 1)[0] for n in zz.namelist() if n.endswith('tracking.jsonl.gz'))
    tasks = [(b.rstrip('/').rsplit('/', 1)[1], b, shots.get(b.rstrip('/').rsplit('/', 1)[1], [])) for b in bases]
    tasks = [x for x in tasks if (H / f'{x[0]}.npz').exists()]
    E = []
    with ProcessPoolExecutor(8) as ex:
        for n, (gid, ev) in enumerate(ex.map(game, tasks, chunksize=2)):
            E += ev
            if n % 50 == 0:
                print(n, len(tasks), len(E), flush=True)
    # EPV (calibrated, cross-fit) and possession points, as pnr.py
    v3 = np.load(ROOT / 'results/epv/v3.npz'); c = np.load(ROOT / 'results/epv/out3/epv3_cf.npz')
    games = v3['games']; gi = c['gi']; meta = c['meta']; fold = c['fold']; ok = c['kind'] != 2; yv = c['y'].astype(float)
    epv = c['epv'].astype(float); cal = np.zeros_like(epv)
    if (fold < 0).all():  # TRACK2627 frozen apply: calibration line from the reference season (EPV_CAL_REF)
        import os
        r = np.load(os.environ['EPV_CAL_REF']); okr = r['kind'] != 2
        a, b = np.polyfit(r['epv'][okr].astype(float), r['y'][okr].astype(float), 1); cal = a * epv + b; fold = np.zeros(0)
    for f in np.unique(fold):
        tr = ok & (fold != f); a, b = np.polyfit(epv[tr], yv[tr], 1); cal[fold == f] = a * epv[fold == f] + b
    E_at, P_at, P_end = {}, {}, {}
    for i in range(len(epv)):
        key = (str(games[gi[i]]), int(meta[i, 0])); E_at[key + (int(meta[i, 1]) // 200,)] = cal[i]; P_at[key] = yv[i]
        P_end[key] = max(P_end.get(key, 0), int(meta[i, 1]))
    for e in E:
        key = (e['gid'], e['k']); e['pts'] = P_at.get(key, np.nan)
        tq = e['t'] + WIN
        ep = next((E_at[key + (tq // 200 + dd,)] for dd in (0, -1, 1, -2, 2) if key + (tq // 200 + dd,) in E_at), np.nan)
        e['k_end'] = P_end.get(key, e['k_end'])  # EPV frames run to the next possession's start (holes frames stop earlier)
        if np.isfinite(e['shot_xpts']):
            e['short'], e['short_kind'] = e['shot_xpts'], 'shot'
        elif e['k_end'] <= tq:
            e['short'], e['short_kind'] = e['pts'], 'ended'
        else:
            e['short'], e['short_kind'] = ep, 'epv'
    df = pd.DataFrame(E)
    df['score_h'] = df.score.map(lambda s: s[0]); df['score_a'] = df.score.map(lambda s: s[1]); df = df.drop(columns='score')
    OUT.mkdir(parents=True, exist_ok=True); df.to_parquet(OUT / 'v3_screens.parquet')
    print('screens', len(df), 'kinds', df.short_kind.value_counts().to_dict(), 'short nan', round(float(df.short.isna().mean()), 4))


if __name__ == '__main__':
    main()
