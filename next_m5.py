"""DUNCAN_NEXT.md M5: schedule context in the calibration.

Game features (from the games tables in next_common.GAMES_FILES; regular season + playoffs, games before 2026-11-27):
  rest_home, rest_away   days since the team's previous game minus 1, capped at 3 (3 if no game in the last 30 days)
  b2b_home, b2b_away     previous game the day before
  travel_away            great-circle km / 1000 from the away team's previous game's arena (its own arena if no game
                         in the last 30 days) to this game's arena
  tz_away                UTC offset of this arena minus that of the previous location, hours (+ = moved east), on the
                         game date (US DST rule; Phoenix none)
Arena = home team's arena (Raptors' 2020-21 home games in Tampa; Clippers at Intuit Dome from 2024-25). Neutral-site
games (international, NBA Cup knockout in Las Vegas) are treated as at the home team's arena; play-in games are not in
the tables, so they are missing from rest / travel.
Calibration with features: p = sigma(alpha + beta margin + gamma . f), where alpha, beta are the model's usual block
calibration (30 days before b0) and gamma is fit point-in-time with that calibrated logit as an offset, on all games
before the block's cutoff that have an out-of-sample calibrated forecast (the test games of every earlier ms_bench
block), features standardised on that pool, L2 penalty with C = 1.0 (sklearn convention), no extra intercept.
Margin RMSE (secondary): the model's margin prediction plus a ridge (alpha 1.0) of its residual on the same features,
same pool. Arms: m5_duncan2_sched (vs duncan2), m5_darko_sched (vs darko_cal). No free parameters.
  python next_m5.py run | summary
"""
import json, math, sys
from datetime import date, timedelta
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import next_common as nc

C_RIDGE = 1.0
FEATS = ['rest_home', 'rest_away', 'b2b_home', 'b2b_away', 'travel_away', 'tz_away']
FROZEN = nc.NEXT / 'm5_frozen.json'
# team id -> (lat, lon, standard UTC offset, observes DST)
ARENA = {
    1610612737: (33.7573, -84.3963, -5, 1),   # ATL State Farm Arena
    1610612738: (42.3662, -71.0621, -5, 1),   # BOS TD Garden
    1610612739: (41.4965, -81.6882, -5, 1),   # CLE Rocket Mortgage FieldHouse
    1610612740: (29.9490, -90.0821, -6, 1),   # NOP Smoothie King Center
    1610612741: (41.8807, -87.6742, -6, 1),   # CHI United Center
    1610612742: (32.7905, -96.8103, -6, 1),   # DAL American Airlines Center
    1610612743: (39.7487, -105.0077, -7, 1),  # DEN Ball Arena
    1610612744: (37.7680, -122.3877, -8, 1),  # GSW Chase Center
    1610612745: (29.7508, -95.3621, -6, 1),   # HOU Toyota Center
    1610612746: (34.0430, -118.2673, -8, 1),  # LAC Crypto.com Arena (Intuit Dome from 2024-25, below)
    1610612747: (34.0430, -118.2673, -8, 1),  # LAL Crypto.com Arena
    1610612748: (25.7814, -80.1870, -5, 1),   # MIA Kaseya Center
    1610612749: (43.0451, -87.9172, -6, 1),   # MIL Fiserv Forum
    1610612750: (44.9795, -93.2761, -6, 1),   # MIN Target Center
    1610612751: (40.6826, -73.9754, -5, 1),   # BKN Barclays Center
    1610612752: (40.7505, -73.9934, -5, 1),   # NYK Madison Square Garden
    1610612753: (28.5392, -81.3839, -5, 1),   # ORL Kia Center
    1610612754: (39.7640, -86.1555, -5, 1),   # IND Gainbridge Fieldhouse
    1610612755: (39.9012, -75.1720, -5, 1),   # PHI Wells Fargo Center
    1610612756: (33.4457, -112.0712, -7, 0),  # PHX Footprint Center (no DST)
    1610612757: (45.5316, -122.6668, -8, 1),  # POR Moda Center
    1610612758: (38.5802, -121.4997, -8, 1),  # SAC Golden 1 Center
    1610612759: (29.4270, -98.4375, -6, 1),   # SAS Frost Bank Center
    1610612760: (35.4634, -97.5151, -6, 1),   # OKC Paycom Center
    1610612761: (43.6435, -79.3791, -5, 1),   # TOR Scotiabank Arena
    1610612762: (40.7683, -111.9011, -7, 1),  # UTA Delta Center
    1610612763: (35.1382, -90.0506, -6, 1),   # MEM FedExForum
    1610612764: (38.8981, -77.0209, -5, 1),   # WAS Capital One Arena
    1610612765: (42.3411, -83.0553, -5, 1),   # DET Little Caesars Arena
    1610612766: (35.2251, -80.8392, -5, 1),   # CHA Spectrum Center
}
TAMPA = (27.9427, -82.4519, -5, 1)            # Raptors 2020-21 (Amalie Arena)
INTUIT = (33.9447, -118.3417, -8, 1)          # Clippers from 2024-25


def arena(team, d):
    if team == 1610612761 and '2020-12-01' <= d <= '2021-06-30':
        return TAMPA
    if team == 1610612746 and d >= '2024-10-01':
        return INTUIT
    return ARENA[team]


def utc_offset(loc, d):
    lat, lon, std, dst = loc
    y = int(d[:4])
    second_sun_mar = date(y, 3, 8) + timedelta(days=(6 - date(y, 3, 8).weekday()) % 7)
    first_sun_nov = date(y, 11, 1) + timedelta(days=(6 - date(y, 11, 1).weekday()) % 7)
    return std + (1 if dst and second_sun_mar <= date.fromisoformat(d) < first_sun_nov else 0)


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def schedule_features():
    T = nc.games_table()
    G = sorted(((d, g, h, a) for g, (h, a, d) in T.items() if g[:3] in ('002', '004')))
    last = {}    # team -> (date, location of that game)
    out = {}
    for d, g, h, a in G:
        loc = arena(h, d); f = {}
        for side, t in (('home', h), ('away', a)):
            prev = last.get(t)
            gap = (date.fromisoformat(d) - date.fromisoformat(prev[0])).days if prev else 999
            recent = gap <= 30
            f[f'rest_{side}'] = min(gap - 1, 3) if recent else 3
            f[f'b2b_{side}'] = int(gap == 1)
            if side == 'away':
                src = prev[1] if recent else arena(a, d)
                f['travel_away'] = km(src, loc) / 1000
                f['tz_away'] = utc_offset(loc, d) - utc_offset(src, d)
        for t in (h, a):
            last[t] = (d, loc)
        out[g] = [f[k] for k in FEATS]
    return out


def fit_gamma(Z, off, y):
    def obj(g):
        z = off + Z @ g; p = 1 / (1 + np.exp(-z))
        l = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * g @ g / C_RIDGE
        return l, Z.T @ (p - y) + g / C_RIDGE
    return minimize(obj, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B').x


def run():
    SF = schedule_features()
    lg = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1))
    for model, src in (('duncan2', 'duncan2'), ('darko', 'darko')):
        pool = dict(F=[], off=[], y=[], res=[])
        for f, season, b0 in nc.blocks('all'):
            z = dict(np.load(nc.NEXT / src / f'{b0}.npz', allow_pickle=True))
            F = np.array([SF[g] for g in z['gid']], float)
            if pool['y']:
                PF = np.concatenate(pool['F']); mu, sd = PF.mean(0), PF.std(0) + 1e-9
                Zp = (PF - mu) / sd; g = fit_gamma(Zp, np.concatenate(pool['off']), np.concatenate(pool['y']))
                r = np.concatenate(pool['res'])
                dlt = np.linalg.solve(Zp.T @ Zp + C_RIDGE * np.eye(len(FEATS)), Zp.T @ r)
                Zt = (F - mu) / sd
            else:
                g = dlt = np.zeros(len(FEATS)); Zt = np.zeros_like(F)
            p = 1 / (1 + np.exp(-(lg(z['p']) + Zt @ g))); mhat = z['mhat'] + Zt @ dlt
            d = nc.NEXT / f'm5_{model}_sched'; d.mkdir(parents=True, exist_ok=True)
            np.savez(d / f'{b0}.npz', gid=z['gid'], win=z['win'], margin=z['margin'], sst=z['sst'], season=season,
                     p=p, mhat=mhat, gamma=g, delta=dlt, feats=F, pool=len(np.concatenate(pool['y'])) if pool['y'] else 0)
            pool['F'].append(F); pool['off'].append(lg(z['p'])); pool['y'].append(z['win']); pool['res'].append(z['margin'] - z['mhat'])
            print(model, b0, 'pool', sum(map(len, pool['y'])) - len(F), 'gamma', np.round(g, 3), flush=True)


def summary():
    res = {}
    for which in ('test', 'tune'):
        res[which] = dict(duncan2_sched=nc.compare('m5_duncan2_sched', which=which),
                          darko_sched=nc.compare('m5_darko_sched', ref='darko', which=which, darko=False))
    A = nc.load_arm('m5_duncan2_sched', 'test'); Bk = nc.load_arm('m5_darko_sched', 'test')
    res['gamma_mean_test_blocks'] = dict(duncan2=dict(zip(FEATS, np.mean([a['gamma'] for a in A], 0).round(4).tolist())),
                                         darko=dict(zip(FEATS, np.mean([a['gamma'] for a in Bk], 0).round(4).tolist())))
    F = np.concatenate([a['feats'] for a in A])
    res['feature_means_test'] = dict(zip(FEATS, F.mean(0).round(3).tolist()))
    nc.jdump(res, nc.NEXT / 'm5_test.json'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    run() if sys.argv[1] == 'run' else summary()
