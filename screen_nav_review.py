"""Blinded replay review for screen navigation (SCREEN_NAV.md section 2).

build: 90 clips from the development periods only (before 2026-03-23), stratified:
  60  detected screens: 5 coverage labels x 3 response terciles x 4
  10  detected screens with low defender-assignment confidence (DH posterior < 0.45)
  10  detected screens with an interpolated H/DH/S/DS coordinate at the screen frame (pe > 0.5 ft)
  10  decoys: near-screen moments the detector did NOT call a screen (handler 17+ ft out with the ball, a teammate
      within 8 ft of him and 4.5-7 ft from his defender, no detected screen within 3 s)
Each clip: 4 s at 5 Hz starting a random 0.8-2.4 s before t0, in the same contiguous half-court run; ten players + ball, timestamps,
per-player position-error estimate (pe; hollow marker = interpolated). Offense O1-O5 and defense D1-D5 are shuffled
per clip, nothing marks the handler, screener, defender, screen frame or detector label, and clip order is random.
Writes review/screen_nav/clips.json (no labels), review/screen_nav/key.json (detector values; reviewers must not open
it), review/screen_nav/index.html (self-contained page; answers saved in the browser and exported as JSON).
score LABELS.json [LABELS2.json ...]: agreement of human answers with the key (screen yes/no, timing, roles,
defender, coverage, data problems; inter-rater agreement if 2+ files).
  python screen_nav_review.py build | score labels.json ...
"""
import json, pickle, sys
from collections import Counter, defaultdict
import numpy as np
from masked_paths import ROOT
import screen_nav as sn

OUT = ROOT / 'review/screen_nav'
TEST_START = '2026-03-23'
PRE, POST = 8, 12   # frames before / after t0 at 5 Hz (1.6 s, 2.4 s)


def clip(gid, t0, rng):
    F = sn.frames(gid, 1); d = np.load(sn.H / f'{gid}.npz')
    meta, pos, pe = F['meta'], F['pos'], F['pe']; ball = d['ball'].astype(float)
    t = meta[:, 1]; k = meta[:, 0]
    i0 = int(np.searchsorted(t, t0))
    pre = int(rng.integers(4, 13)); post = PRE + POST - pre      # random offset: the screen is not at a fixed frame
    same = np.r_[False, (k[1:] == k[:-1]) & (np.abs(t[1:] - t[:-1] - 200) < 60)]
    lo = i0
    while lo > i0 - pre and lo > 0 and same[lo]:
        lo -= 1
    hi = i0
    while hi < i0 + post and hi + 1 < len(t) and same[hi + 1]:
        hi += 1
    po, pd_ = rng.permutation(5), rng.permutation(5)
    order = list(po) + list(5 + pd_)
    ids = [int(x) for x in meta[i0, 5:15]]
    names = {ids[j]: (f'O{list(po).index(j) + 1}' if j < 5 else f'D{list(pd_).index(j - 5) + 1}') for j in range(10)}
    fr = []
    for i in range(lo, hi + 1):
        fr.append(dict(ms=int(t[i]), shot_clock=round(float(meta[i, 4]) / 1000, 1),
                       p=[[round(float(pos[i, j, 0]), 1), round(float(pos[i, j, 1]), 1), round(float(pe[i, j]), 1)] for j in order],
                       b=[round(float(ball[i, 0]), 1), round(float(ball[i, 1]), 1)]))
    labels = [names[ids[j]] for j in order]
    return dict(frames=fr, players=labels, start_ms=int(t[lo]), end_ms=int(t[hi]), period=int(meta[i0, 3])), names


def decoys(E, n, rng):
    det = defaultdict(list)
    for e in E:
        det[e['gid']].append(e['t'])
    out = []
    gs = sorted({e['gid'] for e in E})
    for gid in rng.permutation(gs):
        if len(out) >= n:
            break
        F = sn.frames(gid, 1); pos, meta, asg, vel = F['pos'], F['meta'], F['asg'], F['vel']
        off = meta[:, 5:10]; holder = meta[:, 2]; t = meta[:, 1]
        rim = np.linalg.norm(pos - sn.HOOP, axis=-1)
        c = []
        for i in range(10, len(t) - 15, 3):
            h = [j for j in range(5) if off[i, j] == holder[i]]
            if not h:
                continue
            h = h[0]
            if rim[i, h] < 17:
                continue
            dh = np.flatnonzero(asg[i] == h)
            if not len(dh):
                continue
            dh = dh[0]
            for s in range(5):
                if s != h and np.linalg.norm(pos[i, s] - pos[i, h]) < 8 and 4.5 <= np.linalg.norm(pos[i, s] - pos[i, 5 + dh]) < 7:
                    if all(abs(t[i] - x) > 3000 for x in det[gid]):
                        c.append((int(t[i]), int(off[i, h]), int(off[i, s]), int(meta[i, 10 + dh])))
        if c:
            tt, h, s, dh = c[rng.integers(len(c))]
            out.append(dict(gid=gid, t=tt, handler=h, screener=s, dh=dh, kind='decoy'))
    return out


def build(seed=0):
    rng = np.random.default_rng(seed)
    E = pickle.load(open(ROOT / 'results/screen_nav/events.pkl', 'rb'))
    dev = [e for e in E if e['gid'].startswith('00225') and e['date'] < TEST_START]
    pick = []
    used = set()
    def take(rows, n, kind):
        rows = [r for r in rows if (r['gid'], r['t']) not in used]
        for j in rng.choice(len(rows), min(n, len(rows)), replace=False):
            r = rows[j]; used.add((r['gid'], r['t'])); pick.append({**r, 'kind': kind})
    for cov in ('blitz', 'drop', 'show', 'soft', 'switch'):
        rows = [e for e in dev if e['cov'] == cov and np.isfinite(e['gap08'])]
        q = np.percentile([e['gap08'] for e in rows], [33.3, 66.7])
        for b, (a_, b_) in enumerate(((-1, q[0]), (q[0], q[1]), (q[1], 1e9))):
            take([e for e in rows if a_ < e['gap08'] <= b_], 4, f'screen:{cov}:gap_tercile{b + 1}')
    take([e for e in dev if e['conf_dh'] < .45], 10, 'screen:low_assignment_confidence')
    take([e for e in dev if max(e['pe_t0']) > .5], 10, 'screen:interpolated_coordinate')
    pick += decoys(dev, 10, rng)
    order = rng.permutation(len(pick))
    clips, key = [], {}
    for n_, j in enumerate(order):
        r = pick[j]
        cid = f'c{n_ + 1:03d}'
        c, names = clip(r['gid'], r['t'], rng)
        clips.append(dict(id=cid, **c))
        key[cid] = dict(kind=r['kind'], gid=r['gid'], t0_ms=r['t'], date=r.get('date'),
                        handler=names.get(r['handler']), screener=names.get(r['screener']), dh=names.get(r['dh']),
                        ds=names.get(r.get('ds')), coverage=r.get('cov'), gap08=r.get('gap08'), ds_takes=r.get('ds_takes'),
                        conf_dh=r.get('conf_dh'), pe_t0=r.get('pe_t0'),
                        player_ids={v: k for k, v in names.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(version='screen-nav-review-1', seed=seed, clips=clips), open(OUT / 'clips.json', 'w'), separators=(',', ':'))
    json.dump(key, open(OUT / 'key.json', 'w'), indent=1, default=float)
    html = (OUT / 'template.html').read_text().replace('/*CLIPS*/null', json.dumps(dict(clips=clips), separators=(',', ':')))
    (OUT / 'index.html').write_text(html)
    print('clips', len(clips), Counter(v['kind'].split(':')[0] for v in key.values()))


def score(files):
    key = json.load(open(OUT / 'key.json'))
    L = [json.load(open(f))['answers'] for f in files]
    R = {}
    for n, lab in enumerate(L):
        s = Counter(); tot = Counter()
        for cid, a in lab.items():
            k = key[cid]; det = not k['kind'].startswith('decoy')
            if a.get('screen') in ('yes', 'no'):
                tot['screen'] += 1; s['screen'] += (a['screen'] == 'yes') == det
                tot['precision_den'] += det; s['precision'] += det and a['screen'] == 'yes'
                tot['decoy'] += not det; s['decoy_called_screen'] += (not det) and a['screen'] == 'yes'
            if det and a.get('screen') == 'yes':
                for f in ('handler', 'screener', 'dh'):
                    if a.get(f):
                        tot[f] += 1; s[f] += a[f] == k[f]
                if a.get('frame_ms'):
                    tot['timing_within_0.4s'] += 1; s['timing_within_0.4s'] += abs(a['frame_ms'] - k['t0_ms']) <= 400
                if a.get('coverage') and a['coverage'] != 'unclear':
                    tot['coverage'] += 1; s['coverage'] += a['coverage'] == k['coverage']
            for p in a.get('problems', []):
                s['problem:' + p] += 1
        R[f'rater{n + 1}'] = {k_: (s[k_] / tot[k_] if k_ in tot and tot[k_] else s[k_]) for k_ in set(s) | set(tot)}
        R[f'rater{n + 1}']['n_answered'] = len(lab)
    if len(L) > 1:
        common = set(L[0]) & set(L[1])
        R['inter_rater_screen_agreement'] = float(np.mean([L[0][c].get('screen') == L[1][c].get('screen') for c in common])) if common else None
    json.dump(R, open(OUT / 'review_scores.json', 'w'), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build()
    else:
        score(sys.argv[2:])
