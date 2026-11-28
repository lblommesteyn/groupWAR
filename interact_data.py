"""Windows for the possession-interaction pilot (INTERACT.md). Development data only: 2025-26 regular season and the
2026-27 games before the reserved holdout (<= 2026-11-26), from results/help2/frames (help2_frames.py; both feeds,
offense attacking +x, hoop at (41.75, 0)).

Window at prediction time t (frame index i): history = frames i-9..i (2 s at 5 Hz), future = i+1..i+10 (2 s), all in
one contiguous possession run (same possession, consecutive frames 200 +- 60 ms apart). Stride 5 frames (1 s).
INPUTS (only information available at t):
  per agent (5 attackers, 5 defenders, ball) and history frame: x, y; observed flag (players: pe == 0.5 ft, i.e. a real
  sample at that frame; an interpolated coordinate used a LATER sample, so it is masked and replaced by the last
  observed value carried forward; ball: frames require an observed ball); frames since last observation.
  per frame: shot clock (s, -1 unknown), seconds into the possession, feed (0 = 2025-26 archive, 1 = 2026-27 CourtSketch).
  No velocities (the model differences positions itself), no holder labels, no defender assignments.
TARGETS (future; may use future information, never inputs):
  fut [10, 11, 2] positions of every agent at t+0.2 .. t+2.0 s (pe-masked: fmask), receiver, pen, open_catch (see
  INTERACT.md target audit), computed from a holder sequence cleaned with holder_fix.clean_holder.
Output: results/interact/{split}.npz
  python interact_data.py
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from masked_paths import ROOT
import holder_fix as hf

F = ROOT / 'results/help2/frames'; OUT = ROOT / 'results/interact'
HOOP = np.array([41.75, 0.0]); HIST, FUT, STRIDE = 10, 10, 5
SEED = 0


def labels(meta, pos, hold, i, h0, min_hold=2, open_ft=6.0, pen_ft=6.0, step=1):
    """receiver (attacker slot 0-4 or 5 = none), pen, open catch within the 2 s future of frame i."""
    ids = meta[:, 5:15]; T = len(meta)
    hs = np.full(T, -1)
    for j in range(5):
        hs[ids[:, j] == hold] = j
    rec, oc, pen = 5, 0, 0
    fut = list(range(i + step, i + FUT + 1, step))
    for n, q in enumerate(fut):
        c = hs[q]
        if c >= 0 and np.linalg.norm(pos[q, c] - HOOP) <= pen_ft:
            pen = 1
        if rec == 5 and c >= 0 and c != h0:
            run = [r for r in fut[n:n + min_hold] if hs[r] == c]
            if len(run) >= min(min_hold, len(fut) - n):
                rec = c
                if np.linalg.norm(pos[q, 5:] - pos[q, c], axis=1).min() >= open_ft:
                    oc = 1
    return rec, pen, oc


def game(gid):
    d = np.load(F / f'{gid}.npz')
    return gid, windows(d['pos'].astype(np.float32), d['ball'].astype(np.float32), d['pe'].astype(np.float32), d['meta'])


def windows(pos, ball, pe, meta):
    k, t = meta[:, 0], meta[:, 1]; T = len(t)
    same = np.r_[False, (k[1:] == k[:-1]) & (np.abs(t[1:] - t[:-1] - 200) < 60)]
    run = np.cumsum(~same)
    hold_clean = hf.clean_holder(meta); hold_raw = meta[:, 2]
    first = {}
    for q in range(T):
        first.setdefault(int(k[q]), int(t[q]))
    # observed flags and carry-forward of the last observed coordinate (causal)
    obs = np.concatenate([pe <= 0.5, np.ones((T, 1), bool)], 1)                      # [T, 11]
    xy = np.concatenate([pos, ball[:, None]], 1)                                      # [T, 11, 2]
    cf = xy.copy(); since = np.zeros((T, 11), np.float32); last = xy[0].copy(); lastt = np.zeros(11)
    for q in range(T):
        if q == 0 or run[q] != run[q - 1]:
            last = xy[q].copy(); lastt = np.full(11, q)
        o = obs[q]
        last[o] = xy[q][o]; lastt[o] = q
        cf[q] = last; since[q] = q - lastt
    X, M, S, G, Y, YM, LBL, LBLA, idx = [], [], [], [], [], [], [], [], []
    for i in range(HIST - 1, T - FUT, STRIDE):
        if run[i - HIST + 1] != run[i] or run[i + FUT] != run[i]:
            continue
        h = slice(i - HIST + 1, i + 1); f = slice(i + 1, i + FUT + 1)
        sc = float(meta[i, 4]) / 1000 if meta[i, 4] >= 0 else -1.0
        G.append([sc, (int(t[i]) - first[int(k[i])]) / 1000])
        X.append(cf[h]); M.append(obs[h]); S.append(since[h])
        Y.append(xy[f]); YM.append(obs[f])
        hsl = np.flatnonzero(meta[i, 5:10] == hold_clean[i]); h0 = int(hsl[0]) if len(hsl) else -1
        LBL.append(labels(meta, pos, hold_clean, i, h0))
        hsr = np.flatnonzero(meta[i, 5:10] == hold_raw[i]); h0r = int(hsr[0]) if len(hsr) else -1
        LBLA.append(labels(meta, pos, hold_raw, i, h0r) + labels(meta, pos, hold_clean, i, h0, min_hold=1) + labels(meta, pos, hold_clean, i, h0, min_hold=3)
                    + labels(meta, pos, hold_clean, i, h0, open_ft=5.0) + labels(meta, pos, hold_clean, i, h0, open_ft=7.0)
                    + labels(meta, pos, hold_clean, i, h0, step=2) + (h0,))
        idx.append([int(k[i]), int(t[i])])
    if not X:
        return None
    return dict(X=np.array(X, np.float16), M=np.array(M), S=np.array(S, np.float16), G=np.array(G, np.float32),
                     Y=np.array(Y, np.float16), YM=np.array(YM), L=np.array(LBL, np.int8), LA=np.array(LBLA, np.int8), idx=np.array(idx, np.int64))


def splits():
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet')
    date = gl.groupby('game_id').game_date.first().to_dict()
    have = sorted(p.stem for p in F.glob('*.npz'))
    a = sorted([g for g in have if g.startswith('00225')], key=lambda g: (date[g], g))
    b = sorted([g for g in have if g.startswith('00226') and date.get(g, '9') <= '2026-11-26'], key=lambda g: (date[g], g))
    rng = np.random.default_rng(SEED)
    pick = lambda lst, n: sorted(rng.choice(lst, min(n, len(lst)), replace=False).tolist(), key=lambda g: (date[g], g))
    a_tr = [g for g in a if date[g] < '2026-03-01']; a_va = [g for g in a if '2026-03-01' <= date[g] < '2026-03-23']; a_te = [g for g in a if date[g] >= '2026-03-23']
    b_tr = [g for g in b if date[g] < '2026-11-08']; b_va = [g for g in b if '2026-11-08' <= date[g] < '2026-11-13']; b_te = [g for g in b if date[g] >= '2026-11-13']
    return dict(train=pick(a_tr, 400) + pick(b_tr, 60), val=pick(a_va, 25) + pick(b_va, 15),
                test_2526=pick(a_te, 60), test_2627=pick(b_te, 60)), date


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S, date = splits(); json.dump(S, open(OUT / 'splits.json', 'w'), indent=1)
    for name, gids in S.items():
        parts = []
        with ProcessPoolExecutor(8) as ex:
            for gid, d in ex.map(game, gids, chunksize=2):
                if d is not None:
                    d['game'] = np.full(len(d['X']), int(gid)); d['feed'] = np.full(len(d['X']), 0 if gid.startswith('00225') else 1, np.int8)
                    parts.append(d)
        cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.savez_compressed(OUT / f'{name}.npz', **cat)
        print(name, 'games', len(gids), 'windows', len(cat['X']), {f: int((cat['feed'] == f).sum()) for f in (0, 1)})


if __name__ == '__main__':
    main()
