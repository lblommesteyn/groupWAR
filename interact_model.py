"""Models for the possession-interaction pilot (INTERACT.md).

One network, two attention patterns (identical parameters, inputs and training budget):
  interact : token (agent a, frame t) attends to every agent's tokens at frames <= t (dynamic fully connected graph;
             attention logits get a learned bias from the pair's distance, team relation and time gap)
  temporal : token (a, t) attends only to its own agent's tokens at frames <= t and to the clock tokens
             (no cross-agent information anywhere, including the output heads)
  geo      : temporal attention pattern, plus 9 hand-built relational features per agent token and frame
             (geo_features; INTERACT.md section 8): engineered geometry instead of learned cross-agent attention
Tokens: 11 agents (5 attackers, 5 defenders, ball) + 1 clock token per history frame (10 frames, 2 s). Agent token
features: x, y (scaled), observed flag, frames since last observation, causal frame-to-frame displacement of the
carried-forward position. Clock token: shot clock, seconds into possession, feed, unknown-shot-clock flag.
Heads on each agent's last-frame token:
  trajectory: K = 6 modes x 10 future steps x 2 (displacement from the last known position) + mode logits (per agent)
  receiver: one logit per attacker + a "no new receiver" logit from the ball token (6-way softmax)
  penetration / open catch: per-attacker logits combined by noisy-OR (P = 1 - prod(1 - sigmoid))
Extrapolation baseline: constant velocity from the last two carried-forward positions; events from small logistic
rules on extrapolated geometry, fit on the training split.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HOOP = (41.75, 0.0); K, FUT, HIST, NA = 6, 10, 10, 11


def build_inputs(X, M, S, G, gstats):
    """numpy batch -> tensors. X [B,10,11,2] carried-forward xy; M observed; S frames since obs; G [B,3] (shot clock, sec in poss, feed)."""
    X = torch.as_tensor(np.asarray(X, np.float32)); M = torch.as_tensor(np.asarray(M, np.float32)); S = torch.as_tensor(np.asarray(S, np.float32))
    d = torch.zeros_like(X); d[:, 1:] = X[:, 1:] - X[:, :-1]
    feat = torch.cat([X[..., :1] / 47, X[..., 1:] / 25, M[..., None], S[..., None] / 10, d / 3], -1)      # [B,10,11,6]
    G = np.asarray(G, np.float32); sc = G[:, 0]; unk = (sc < 0).astype(np.float32)
    g = np.stack([np.where(sc < 0, 0, (sc - gstats[0]) / gstats[1]), (G[:, 1] - gstats[2]) / gstats[3], G[:, 2], unk], 1)
    return feat, torch.as_tensor(g, dtype=torch.float32), X


NGEO = 9


def _seg_dist(p, a, b):
    """distance from points p [...,2] to segments a->b [...,2] (broadcast)."""
    ab = b - a; t = (((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-6)).clamp(0, 1)
    return (a + t[..., None] * ab - p).norm(dim=-1)


def geo_features(X):
    """X [B,T,11,2] carried-forward positions -> [B,T,11,9] per-frame relational features (INTERACT.md section 8)."""
    att, dfn, ball = X[..., :5, :], X[..., 5:10, :], X[..., 10, :]
    hoop = torch.tensor(HOOP, device=X.device)
    dball = (X - ball[..., None, :]).norm(dim=-1)                                            # [B,T,11]
    drim = (X - hoop).norm(dim=-1)
    D = (att[..., :, None, :] - dfn[..., None, :, :]).norm(dim=-1)                            # [B,T,5 att,5 def]
    Da = (att[..., :, None, :] - att[..., None, :, :]).norm(dim=-1) + torch.eye(5, device=X.device) * 1e3
    Dd = (dfn[..., :, None, :] - dfn[..., None, :, :]).norm(dim=-1) + torch.eye(5, device=X.device) * 1e3
    so_a = D.sort(-1).values; so_d = D.transpose(-1, -2).sort(-1).values
    near1 = torch.cat([so_a[..., 0], so_d[..., 0], dball[..., :5].min(-1).values[..., None]], -1)
    near2 = torch.cat([so_a[..., 1], so_d[..., 1], dball[..., 5:10].min(-1).values[..., None]], -1)
    mate = torch.cat([Da.min(-1).values, Dd.min(-1).values, dball[..., 5:10].min(-1).values[..., None]], -1)
    # lanes: L[b,t,i_def,j_att] = distance of defender i to the ball->attacker j segment
    L = _seg_dist(dfn[..., :, None, :], ball[..., None, None, :], att[..., None, :, :])
    lane = torch.cat([L.min(-2).values, L.min(-1).values, torch.zeros_like(dball[..., :1])], -1)
    ca = F_onehot_min(dball[..., :5]); cd = F_onehot_min(dball[..., 5:10])
    close = torch.cat([ca, cd, torch.zeros_like(dball[..., :1])], -1)
    within = torch.cat([(D < 6).float().sum(-1), (D < 6).float().sum(-2), torch.zeros_like(dball[..., :1])], -1) / 3
    nd_idx = D.argmin(-1); na_idx = D.argmin(-2)                                              # nearest def per att, nearest att per def
    rim_a, rim_d = drim[..., :5], drim[..., 5:10]
    gs_a = (rim_d.gather(-1, nd_idx) < rim_a).float(); gs_d = (rim_d < rim_a.gather(-1, na_idx)).float()
    goal = torch.cat([gs_a, gs_d, torch.zeros_like(dball[..., :1])], -1)
    return torch.stack([dball / 20, drim / 30, near1 / 10, near2 / 10, mate / 10, lane / 10, close, within, goal], -1)


def F_onehot_min(d):
    return Fn.one_hot(d.argmin(-1), d.shape[-1]).float()


class Block(nn.Module):
    def __init__(self, D, H):
        super().__init__()
        self.H = H; self.qkv = nn.Linear(D, 3 * D); self.o = nn.Linear(D, D)
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D); self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, h, bias):
        B, L, D = h.shape; q, k, v = self.qkv(self.n1(h)).view(B, L, 3, self.H, D // self.H).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)) / math.sqrt(D // self.H) + bias                       # bias [B,H,L,L] (-inf = masked)
        h = h + self.o((a.softmax(-1) @ v).transpose(1, 2).reshape(B, L, D))
        return h + self.ff(self.n2(h))


class Net(nn.Module):
    def __init__(self, mode, D=64, layers=3, H=4):
        super().__init__()
        assert mode in ('interact', 'temporal', 'geo'); self.mode = mode; self.H = H
        self.inp = nn.Linear(6 + (NGEO if mode == 'geo' else 0), D); self.cin = nn.Linear(4, D)
        self.typ = nn.Embedding(4, D); self.time = nn.Embedding(HIST, D)
        self.edge = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, H))
        self.blocks = nn.ModuleList([Block(D, H) for _ in range(layers)]); self.norm = nn.LayerNorm(D)
        self.traj = nn.Linear(D, K * FUT * 2 + K); self.rec = nn.Linear(D, 1); self.none = nn.Linear(D, 1)
        self.pen = nn.Linear(D, 1); self.oc = nn.Linear(D, 1)
        types = torch.tensor([0] * 5 + [1] * 5 + [2] + [3]); self.register_buffer('types', types)

    def mask_bias(self, X, dev):
        """[B,H,L,L] additive: structural mask (-inf) + learned edge bias (interact mode only uses it across agents)."""
        B = X.shape[0]; T, A = HIST, NA + 1; L = T * A
        tt = torch.arange(T, device=dev).repeat_interleave(A); aa = torch.arange(A, device=dev).repeat(T)
        allowed = tt[None, :] <= tt[:, None]                                                   # causal over frames
        if self.mode in ('temporal', 'geo'):
            allowed = allowed & ((aa[None, :] == aa[:, None]) | (aa[None, :] == NA))           # own agent + clock tokens
        P = torch.cat([X, torch.zeros(B, T, 1, 2, device=dev)], 2).reshape(B, L, 2)            # clock token at origin
        dist = torch.cdist(P, P) / 30
        ty = self.types[aa]; team = (ty[None, :] == ty[:, None]).float(); clk = ((aa[None, :] == NA) | (aa[:, None] == NA)).float()
        gap = (tt[:, None] - tt[None, :]).float() / HIST
        e = torch.stack([dist, team.expand(B, L, L), clk.expand(B, L, L), gap.expand(B, L, L)], -1)
        bias = self.edge(e).permute(0, 3, 1, 2)
        return bias.masked_fill(~allowed, float('-inf'))

    def forward(self, feat, g, X):
        B = feat.shape[0]; dev = feat.device
        if self.mode == 'geo':
            feat = torch.cat([feat, geo_features(X)], -1)
        h = self.inp(feat) + self.typ(self.types[:NA])[None, None] + self.time.weight[None, :, None]
        c = (self.cin(g)[:, None, :] + self.typ.weight[3][None, None] + self.time.weight[None])[:, :, None]     # clock tokens [B,10,1,D]
        h = torch.cat([h, c], 2).reshape(B, HIST * (NA + 1), -1)
        bias = self.mask_bias(X, dev)
        for b in self.blocks:
            h = b(h, bias)
        h = self.norm(h).view(B, HIST, NA + 1, -1)[:, -1, :NA]                                # last frame, 11 agents
        tr = self.traj(h); modes = tr[..., :K * FUT * 2].view(B, NA, K, FUT, 2) * 5; ml = tr[..., K * FUT * 2:]
        rec = torch.cat([self.rec(h[:, :5]).squeeze(-1), self.none(h[:, 10])], 1)            # [B,6]
        pen = self.pen(h[:, :5]).squeeze(-1); oc = self.oc(h[:, :5]).squeeze(-1)             # per-attacker logits
        return modes, ml, rec, pen, oc


def noisy_or_logp(z):
    """per-attacker logits [B,5] -> log P(any), log P(none)"""
    lnone = Fn.logsigmoid(-z).sum(1)
    return torch.log1p(-torch.exp(lnone).clamp(max=1 - 1e-6)), lnone


def losses(out, last, Y, YM, L):
    modes, ml, rec, pen, oc = out
    fut = Y - last[:, None]                                                                  # [B,10,11,2] displacement
    fut = fut.permute(0, 2, 1, 3)[:, :, None]                                               # [B,11,1,10,2]
    m = YM.permute(0, 2, 1)[:, :, None].float()                                              # [B,11,1,10]
    err = ((modes - fut).norm(dim=-1) * m).sum(-1) / m.sum(-1).clamp(min=1)                  # [B,11,K] ADE per mode
    best = err.argmin(-1)
    l_traj = err.gather(-1, best[..., None]).squeeze(-1).mean() / 10
    l_mode = Fn.cross_entropy(ml.reshape(-1, K), best.reshape(-1))
    l_rec = Fn.cross_entropy(rec, L[:, 0].long())
    lp1, lp0 = noisy_or_logp(pen); lo1, lo0 = noisy_or_logp(oc)
    yp, yo = L[:, 1].float(), L[:, 2].float()
    l_pen = -(yp * lp1 + (1 - yp) * lp0).mean(); l_oc = -(yo * lo1 + (1 - yo) * lo0).mean()
    return l_traj + l_mode + l_rec + l_pen + l_oc, dict(traj=l_traj.item(), rec=l_rec.item(), pen=l_pen.item(), oc=l_oc.item())


def extrapolate(X):
    """constant velocity from the last two carried-forward positions -> [B,10,11,2]"""
    X = np.asarray(X, np.float32); v = X[:, -1] - X[:, -2]
    return X[:, -1][:, None] + v[:, None] * np.arange(1, FUT + 1)[None, :, None, None]


def extrap_features(X):
    """geometry of the extrapolated future for the baseline event rules."""
    E = extrapolate(X); ball = E[:, :, 10]; att = E[:, :, :5]; dfn = E[:, :, 5:10]
    dball = np.linalg.norm(att - ball[:, :, None], axis=-1)                                  # [B,10,5]
    nd = np.linalg.norm(att[:, :, :, None] - dfn[:, :, None], axis=-1).min(-1)               # nearest defender [B,10,5]
    rim = np.linalg.norm(att - np.array(HOOP), axis=-1)
    now_ball = np.linalg.norm(np.asarray(X, np.float32)[:, -1, :5] - np.asarray(X, np.float32)[:, -1, 10][:, None], axis=-1)
    return dict(dball_min=dball.min(1), dball_end=dball[:, -1], nd_end=nd[:, -1], rim_min=rim.min(1), now_ball=now_ball)
