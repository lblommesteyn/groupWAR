"""SCHEME_FP.md action grammar: tokens per half-court possession, plus per-player holding runs (F3).
Run from a season's repo copy (ROOT = that copy):
  python actions.py   -> results/scheme/actions.parquet (gid, k, t, token, actor, team), runs.parquet, poss.parquet
"""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from masked_paths import ROOT

H = ROOT / 'results/holes'; MT = ROOT / 'results/matchups'; OUT = ROOT / 'results/scheme'
RIM = np.array([41.75, 0.0])
CTX = {}


def init(ctx):
    CTX.update(ctx)


def game(gid):
    h = np.load(H / f'{gid}.npz'); meta = h['meta']; pos = h['pos'].astype(np.float32); vel = h['vel'].astype(np.float32)
    mt = MT / f'{gid}.npz'; assign = np.load(mt)['assign'] if mt.exists() else None
    k, t, hold = meta[:, 0], meta[:, 1], meta[:, 2].copy(); ids = meta[:, 5:15]
    # implementation note (before results): the holder drops out mid-dribble; bridge gaps <= 1 s (or a defender
    # flicker) when the same offensive player holds before and after, in the same possession
    off = np.array([hold[i] in ids[i, :5] for i in range(len(hold))]); hold[~off] = 0
    i = 0
    while i < len(hold):
        if hold[i] == 0 and i > 0 and hold[i - 1]:
            j = i
            while j < len(hold) and hold[j] == 0:
                j += 1
            if j < len(hold) and hold[j] == hold[i - 1] and k[j] == k[i - 1] and t[j] - t[i - 1] <= 1000 + 200:
                hold[i:j] = hold[i - 1]
            i = j
        else:
            i += 1
    rim = np.linalg.norm(pos - RIM, axis=-1); spd = np.linalg.norm(vel, axis=-1)
    bs = CTX['bs'].get(gid, []); toks = []; runs = []
    # holding runs (offensive holder), same possession, gaps <= 400 ms
    R = []; i = 0; n = len(t)
    while i < n:
        hp = hold[i]
        if hp and hp in ids[i, :5]:
            j = i
            while j + 1 < n and hold[j + 1] == hp and k[j + 1] == k[i] and t[j + 1] - t[j] <= 400:
                j += 1
            R.append((i, j, int(hp), int(k[i]))); i = j + 1
        else:
            i += 1
    for a, b, p, kk in R:
        sl = list(ids[a, :5]).index(p); d = rim[a:b + 1, sl]; tt = t[a:b + 1]; dur = (tt[-1] - tt[0]) / 1000
        drive = post = iso = bsh = False
        for x in range(len(d)):
            y = np.searchsorted(tt, tt[x] + 3000, side='right')
            seg = d[x:y]
            if len(seg) and (d[x] - seg.min() >= 8) and seg.min() <= 12:
                drive = True; toks.append((gid, kk, int(tt[x + int(np.argmin(seg))]), 'DRIVE', p)); break
        inz = (d >= 4) & (d <= 16)
        if inz.any():
            best = cur = 0
            for f in inz:
                cur = cur + 1 if f else 0; best = max(best, cur)
            if best * 0.2 >= 1.5 and spd[a:b + 1, sl][inz].mean() < 4:
                post = True; toks.append((gid, kk, int(tt[0]), 'POST', p))
        sc = [s for s in bs if s[0] == kk and tt[0] <= s[1] <= tt[-1]]
        bsh = any(s[2] == p for s in sc)
        if dur >= 5 and not sc:
            iso = True; toks.append((gid, kk, int(tt[0]), 'ISO', p))
        runs.append((gid, p, kk, drive, post, iso, bsh))
    # passes between consecutive runs in the same possession
    for (a1, b1, p1, k1), (a2, b2, p2, k2) in zip(R, R[1:]):
        if k1 != k2 or p1 == p2 or t[a2] - t[b1] > 2000:
            continue
        s1 = list(ids[b1, :5]).index(p1)
        if p2 not in ids[b1, :5]:
            continue
        s2 = list(ids[b1, :5]).index(p2); s2r = list(ids[a2, :5]).index(p2)
        gap = np.linalg.norm(pos[b1, s1] - pos[b1, s2]); dp, dr = rim[b1, s1], rim[a2, s2r]; dy = abs(pos[b1, s1, 1] - pos[a2, s2r, 1])
        if gap <= 5:
            tok = 'DHO'
        elif dr <= 15 and dp >= 18:
            tok = 'PASS_ENTRY'
        elif dp <= 12 and dr >= 22:
            tok = 'PASS_KICK'
        elif dp >= 20 and dr >= 20 and dy >= 25:
            tok = 'PASS_SKIP'
        elif dp >= 18 and dr >= 18:
            tok = 'PASS_SWING'
        else:
            tok = 'PASS_OTHER'
        toks.append((gid, k1, int(t[b1]), tok, p1))
    # off-ball screens
    if assign is not None:
        last = {}
        for f in range(n):
            hp = hold[f]
            for s in range(5):
                if ids[f, s] == hp or spd[f, s] >= 3:
                    continue
                for c in range(5):
                    if c == s or ids[f, c] == hp or spd[f, c] <= 8:
                        continue
                    dj = np.flatnonzero(assign[f] == c)
                    if len(dj) == 0 or np.linalg.norm(pos[f, s] - pos[f, c]) > 6:
                        continue
                    if np.min(np.linalg.norm(pos[f, 5 + dj] - pos[f, s], axis=-1)) <= 4:
                        key = (int(ids[f, s]), int(ids[f, c]))
                        if key not in last or t[f] - last[key] > 2000:
                            toks.append((gid, int(k[f]), int(t[f]), 'OFFSCR', key[0]))
                        last[key] = t[f]
    for s in bs:
        toks.append((gid, s[0], s[1], 'BS', s[2]))
    lastc = {}
    for kk, tt_, p in CTX['cuts'].get(gid, []):
        if p not in lastc or tt_ - lastc[p] > 3000:
            toks.append((gid, kk, tt_, 'CUT', p))
        lastc[p] = tt_
    for kk, tt_, z, p in CTX['shots'].get(gid, []):
        toks.append((gid, kk, tt_, z, p))
    poss = pd.DataFrame({'k': k, 'o': ids[:, 0]}).groupby('k').o.first()
    return toks, runs, [(gid, int(kk), int(o)) for kk, o in poss.items()]


def main():
    sc = pd.read_parquet(ROOT / 'results/pnr_cov/v3_screens.parquet')
    bs = defaultdict(list)
    for g, kk, tt, hd in zip(sc.gid, sc.k, sc.t, sc.handler):
        bs[g].append((int(kk), int(tt), int(hd)))
    cu = pd.read_parquet(ROOT / 'results/decisions/q_cuts.parquet', columns=['gid', 'k', 't', 'player', 'cut']); cu = cu[cu.cut].sort_values(['gid', 't'])
    cuts = defaultdict(list)
    for g, kk, tt, p in zip(cu.gid, cu.k, cu.t, cu.player):
        cuts[g].append((int(kk), int(tt), int(p)))
    st = pd.read_parquet(ROOT / 'results/decisions/shot_times.parquet')
    F = pd.DataFrame([json.loads(l) for l in open(ROOT / 'results/shots/features.jsonl')])
    F = F[['game_id', 'event_id', 'three', 'dist_pbp', 'shooter']].rename(columns={'game_id': 'gid'})
    st = st.merge(F, on=['gid', 'event_id'])
    shots = defaultdict(list)
    for g, kk, tt, th, dd, p in zip(st.gid, st.k, st.t, st.three, st.dist_pbp, st.shooter):
        shots[g].append((int(kk), int(tt), 'SHOT_3' if th else ('SHOT_RIM' if dd <= 4 else 'SHOT_MID'), int(p)))
    gids = sorted(f.stem for f in H.glob('00*.npz')); T, RU, PO = [], [], []
    with ProcessPoolExecutor(8, initializer=init, initargs=(dict(bs=dict(bs), cuts=dict(cuts), shots=dict(shots)),)) as ex:
        for i, (a, b, c) in enumerate(ex.map(game, gids, chunksize=2)):
            T += a; RU += b; PO += c
            if i % 100 == 0:
                print(i, len(gids), len(T), flush=True)
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl['gid'] = gl.game_id.astype(str).str.zfill(10)
    pt = dict(zip(zip(gl.gid, gl.player_id.astype(int)), gl.team_id.astype(int)))
    OUT.mkdir(parents=True, exist_ok=True)
    A = pd.DataFrame(T, columns=['gid', 'k', 't', 'token', 'actor']); A['team'] = [pt.get((g, p)) for g, p in zip(A.gid, A.actor)]
    A.sort_values(['gid', 'k', 't']).to_parquet(OUT / 'actions.parquet')
    P = pd.DataFrame(PO, columns=['gid', 'k', 'o']); P['team'] = [pt.get((g, p)) for g, p in zip(P.gid, P.o)]; P.to_parquet(OUT / 'poss.parquet')
    U = pd.DataFrame(RU, columns=['gid', 'player', 'k', 'drive', 'post', 'iso', 'bs']); U['team'] = [pt.get((g, p)) for g, p in zip(U.gid, U.player)]; U.to_parquet(OUT / 'runs.parquet')
    print(A.token.value_counts().to_string()); print('possessions', len(P), 'runs', len(U))


if __name__ == '__main__':
    main()
