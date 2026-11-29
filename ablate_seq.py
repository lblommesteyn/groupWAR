"""Game-log sequence models for the rating ablation (ABLATE.md: arms wm, mask). Mac (MPS).

Per player, his games in order (2019-20 .. 2025-26 only; nothing after 2026-07-01): token = [minutes/36, 11 box stats
per 36 (pts fga fg3a fta oreb dreb ast stl blk tov pf; clipped, standardized on the training games), rest days / 10
(clipped at 10), home flag].
  wm   causal transformer; target = the next game's [minutes/36, standardized rates]; loss = MSE on minutes +
       minutes-weighted MSE on rates. Feature at a cutoff = prediction for the next game from his last <= 64 games
       before the cutoff (12 dims).
  mask bidirectional; 20% of tokens replaced by a mask vector and reconstructed (same weighted loss). Feature = mean
       final-layer embedding over his last <= 40 games before the cutoff, projected to 16 PCs fit on that cutoff's
       players.
One model of each kind per test season, trained on games before that season's first validation cutoff.
Output: results/ablate/seqfeat.pkl {cut_date: {'pids': [...], 'wm': [n,12], 'mask': [n,16]}}
  python ablate_seq.py
"""
import pickle, time
from datetime import date, timedelta
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from masked_paths import ROOT

OUT = ROOT / 'results/ablate'; DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
BOX = ['pts', 'fga', 'fg3a', 'fta', 'oreb', 'dreb', 'ast', 'stl', 'blk', 'tov', 'pf']
CTX, D, EPOCHS, BS, LR = 64, 64, 6, 256, 1e-3
BLOCKS = ('2021_2021-01-21 2021_2021-02-20 2021_2021-03-22 2021_2021-04-21 2021_2021-05-21 2021_2021-06-20 2021_2021-07-20 '
          '2022_2021-11-18 2022_2021-12-18 2022_2022-01-17 2022_2022-02-16 2022_2022-03-18 2022_2022-04-17 2022_2022-05-17 '
          '2022_2022-06-16 2023_2022-11-17 2023_2022-12-17 2023_2023-01-16 2023_2023-02-15 2023_2023-03-17 2023_2023-04-16 '
          '2023_2023-05-16 2024_2023-11-23 2024_2023-12-23 2024_2024-01-22 2024_2024-02-21 2024_2024-03-22 2024_2024-04-21 '
          '2024_2024-05-21 2025_2024-11-21 2025_2024-12-21 2025_2025-01-20 2025_2025-02-19 2025_2025-03-21 2025_2025-04-20 '
          '2025_2025-05-20 2025_2025-06-19 2026_2025-11-20 2026_2025-12-20 2026_2026-01-19 2026_2026-02-18 2026_2026-03-20 '
          '2026_2026-04-19 2026_2026-05-19').split()


def cuts_by_season():
    S = {}
    for b in BLOCKS:
        se, b0 = b.split('_'); v = str(date.fromisoformat(b0) - timedelta(days=30))
        S.setdefault(int(se), set()).update([b0, v])
    return {se: sorted(c) for se, c in S.items()}


def load_games():
    g = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet')
    g = g[(g.game_date < '2026-07-01') & (g['min'] > 0)].sort_values(['player_id', 'game_date'])
    g['rest'] = g.groupby('player_id').game_date.transform(lambda s: pd.to_datetime(s).diff().dt.days).fillna(10).clip(0, 10)
    g['home'] = g.matchup.str.contains('vs.').astype(float)
    m = g['min'].values.astype(float)
    R = np.stack([36 * g[c].values / np.maximum(m, 1) for c in BOX], 1)
    R = np.clip(R, 0, np.percentile(R, 99.5, axis=0))
    return g, m, R


class Seq(nn.Module):
    def __init__(self, causal):
        super().__init__()
        self.causal = causal; self.inp = nn.Linear(14, D); self.pos = nn.Embedding(CTX, D); self.mask_tok = nn.Parameter(torch.zeros(14))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 4 * D, 0.0, batch_first=True, norm_first=True), 2)
        self.out = nn.Linear(D, 12)

    def forward(self, x, pad, maskpos=None):
        if maskpos is not None:
            x = torch.where(maskpos[..., None], self.mask_tok.expand_as(x), x)
        h = self.inp(x) + self.pos.weight[None, :x.shape[1]]
        am = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device), 1) if self.causal else None
        h = self.enc(h, mask=am, src_key_padding_mask=pad)
        return self.out(h), h


def tokens(m, R, rest, home, mu, sd):
    return np.column_stack([m / 36, (R - mu) / sd, rest / 10, home]).astype(np.float32)


def player_index(g):
    starts = {}; p = g.player_id.values
    for i in range(len(p)):
        if i == 0 or p[i] != p[i - 1]:
            starts[p[i]] = [i, i]
        starts[p[i]][1] = i + 1
    return starts


def windows(idx, dates, cut, L):
    """(start, end) of every player's last <= L games before cut."""
    out = {}
    for p, (a, b) in idx.items():
        e = a + int(np.searchsorted(dates[a:b], cut))
        if e > a:
            out[p] = (max(a, e - L), e)
    return out


def train(causal, X, idx, dates, cut, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    segs = []
    for p, (a, b) in idx.items():
        e = a + int(np.searchsorted(dates[a:b], cut))
        for s in range(a, e - 1, CTX // 2):
            segs.append((s, min(s + CTX, e)))
    net = Seq(causal).to(DEV); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=0.01)
    steps = EPOCHS * max(1, len(segs) // BS)
    for step in range(steps):
        bb = rng.choice(len(segs), BS)
        x = np.zeros((BS, CTX, 14), np.float32); pad = np.ones((BS, CTX), bool)
        for k, j in enumerate(bb):
            s, e = segs[j]; x[k, :e - s] = X[s:e]; pad[k, :e - s] = False
        x = torch.as_tensor(x, device=DEV); padt = torch.as_tensor(pad, device=DEV)
        w = x[..., :1].clamp(max=1.0)                                                   # minutes weight
        if causal:
            pred, _ = net(x, padt)
            tgt, valid, wt = x[:, 1:, :12], ~padt[:, 1:], w[:, 1:]
            pred = pred[:, :-1]
        else:
            mp = torch.as_tensor(rng.random((BS, CTX)) < 0.2, device=DEV) & ~padt
            pred, _ = net(x, padt, mp); tgt, valid, wt = x[..., :12], mp, w
        err = (pred - tgt) ** 2
        loss = ((err[..., :1] + (err[..., 1:] * wt).mean(-1, keepdim=True)) * valid[..., None]).sum() / valid.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            print('  ', 'wm' if causal else 'mask', step, '/', steps, round(loss.item(), 4), flush=True)
    return net.eval()


def features(net, causal, X, idx, dates, cut, pids_all):
    W = windows(idx, dates, cut, CTX if causal else 40); ps = sorted(W)
    out = np.zeros((len(ps), 12 if causal else D), np.float32)
    with torch.no_grad():
        for s in range(0, len(ps), 512):
            chunk = ps[s:s + 512]; L = max(W[p][1] - W[p][0] for p in chunk)
            x = np.zeros((len(chunk), L, 14), np.float32); pad = np.ones((len(chunk), L), bool); last = []
            for k, p in enumerate(chunk):
                a, e = W[p]; x[k, :e - a] = X[a:e]; pad[k, :e - a] = False; last.append(e - a - 1)
            pred, h = net(torch.as_tensor(x, device=DEV), torch.as_tensor(pad, device=DEV))
            if causal:
                out[s:s + len(chunk)] = pred[torch.arange(len(chunk)), torch.as_tensor(last)].cpu().numpy()
            else:
                m = (~torch.as_tensor(pad, device=DEV)).float()[..., None]
                out[s:s + len(chunk)] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
    return ps, out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g, m, R = load_games(); dates = g.game_date.values.astype(str); idx = player_index(g)
    res = {}; t0 = time.time()
    for se, cuts in cuts_by_season().items():
        tcut = cuts[0]; tr = dates < tcut
        mu, sd = R[tr].mean(0), R[tr].std(0) + 1e-6
        X = tokens(m, R, g.rest.values, g.home.values, mu, sd)
        nets = {kind: train(kind == 'wm', X, idx, dates, tcut) for kind in ('wm', 'mask')}
        for c in cuts:
            ps, fw = features(nets['wm'], True, X, idx, dates, c, None)
            ps2, fm = features(nets['mask'], False, X, idx, dates, c, None)
            assert ps == ps2
            Z = fm - fm.mean(0); U, S_, Vt = np.linalg.svd(Z, full_matrices=False)
            res[c] = dict(pids=[int(p) for p in ps], wm=fw, mask=(Z @ Vt[:16].T).astype(np.float32))
        print('season', se, 'train cut', tcut, 'cuts', len(cuts), f'{time.time() - t0:.0f}s', flush=True)
    pickle.dump(res, open(OUT / 'seqfeat.pkl', 'wb'))
    print('cuts', len(res))


if __name__ == '__main__':
    main()
