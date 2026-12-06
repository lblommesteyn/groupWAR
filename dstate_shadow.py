"""Shadow duncan-state forecast (protocol: DSTATE_SHADOW.md + court-live HOLDOUT.md). Never changes duncan-2.

After the PC's pm forecast (forecasts/{date}-pm.json) is written and pushed, re-forecast the same games with the SAME
playing time (that file's DARKO-minute shares, with and without the injury adjustment), the SAME DARKO margins and
probabilities, changing only our ratings (frozen dstate.py, refit on all games before the date, movers = current
DARKO team differs from the team of most possessions in the last 120 days, pulled halfway, exactly as duncan-2 live)
and our calibration (frozen live_calib_dstate.json).
  d3_p      duncan-state probability          blend_d3_p  mean of d3_p and darko_p (the pm file's)
  *_inj_*   the same with injury-adjusted minutes
Writes {LIVE}/forecasts/shadow/{date}-pm-dstate.json (model_version duncan-state-shadow-1; never overwritten).
  python dstate_shadow.py [--date D] [--live DIR] [--out FILE]   (PC daily, after live_forecast.py --run pm)
"""
import argparse, gzip, hashlib, json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

import dstate as d3
import ms_spm as sp
from calibrate_live import our_margin
from masked_paths import ROOT

MODEL_VERSION = 'duncan-state-shadow-1'
OUT = ROOT / 'results/latent'
CALIB = OUT / 'live_calib_dstate.json'


def darko_teams(path):
    p = json.loads(gzip.open(path).read())
    d = [n for n in p['nodes'] if n and n.get('type') == 'data'][-1]['data']

    def dec(i):
        v = d[i]
        if isinstance(v, dict):
            return {k: dec(j) for k, j in v.items()}
        if isinstance(v, list):
            return [dec(j) for j in v]
        return v
    r = dec(0)
    cols = dict(zip(r['players']['keys'], r['players']['values']))
    return {int(a): b for a, b in zip(cols['nba_id'], cols['tm_id'])}


def ratings(day, tm):
    rf = OUT / f'live_ratings_dstate_{day}.npz'
    if rf.exists():
        z = np.load(rf, allow_pickle=True)
        return {int(p): i for i, p in enumerate(z['pids'])}, z['theta'], z['b'], str(z['through'])
    from ms_fix import FData
    Dt = FData(); Z = d3.state_matrix(d3.LIVE); assert len(Z) == len(Dt.Y)
    cut = sp.dnum(day)
    m_, th, coef = d3.fit(Dt, cut, Z)
    k = np.ones(2 * Dt.n)
    rec = np.flatnonzero((Dt.DAY < cut) & (Dt.DAY >= cut - 120))   # movers, as live_forecast.py (duncan-2)
    cnt = {}
    for i in rec:
        for p_ in Dt.O[i]:
            cnt[(p_, Dt.off_team[i])] = cnt.get((p_, Dt.off_team[i]), 0) + Dt.W[i]
    last = {}
    for (p_, t_), w_ in cnt.items():
        if w_ > last.get(p_, (0, 0))[1]:
            last[p_] = (t_, w_)
    for p_, (t_, _) in last.items():
        cur = tm.get(int(Dt.pids[p_]))
        if cur and cur != t_:
            k[p_] *= d3.K_MV; k[Dt.n + p_] *= d3.K_MV
    th = m_ + k * (th - m_); b = coef[:2]
    through = max(Dt.G[g]['date'] for g in Dt.gids if sp.dnum(Dt.G[g]['date']) < cut)
    np.savez(rf, pids=np.array(Dt.pids), theta=th, b=b, through=through, state_coef=coef[2:])
    return Dt.pix, th, b, through


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', default=str(date.today()))
    ap.add_argument('--live', default=r'C:\Users\LukeB\dev\court-live')
    ap.add_argument('--out', help='write here instead of forecasts/shadow (dry runs)')
    a = ap.parse_args()
    live = Path(a.live); day = a.date
    f = Path(a.out) if a.out else live / 'forecasts' / 'shadow' / f'{day}-pm-dstate.json'
    if f.exists():
        print('shadow forecast already exists; preserving original:', f); return
    src = live / 'forecasts' / f'{day}-pm.json'
    if not src.exists():
        print('no pm forecast for', day); return
    pm_bytes = src.read_bytes(); pm = json.loads(pm_bytes)
    cal = json.load(open(CALIB))['ours']
    prob = lambda x: float(1 / (1 + np.exp(-(cal['intercept'] + cal['slope'] * x))))
    pix, th, b, through = ratings(day, darko_teams(live / 'data' / 'darko' / f'{day}.json.gz'))
    h = hashlib.sha256(th.tobytes() + np.asarray(b).tobytes()).hexdigest()[:12]
    out = []
    for g in pm['games']:
        if 'ours_p' not in g:
            out.append({k: g[k] for k in ('gid', 'home_id', 'away_id', 'code') if k in g} | {'skipped': g.get('skipped')}); continue
        T = ([tuple(x) for x in g['home_minutes']], [tuple(x) for x in g['away_minutes']])
        Ti = ([tuple(x) for x in g['home_minutes_inj']], [tuple(x) for x in g['away_minutes_inj']])
        mo, mi = our_margin(pix, th, b, T), our_margin(pix, th, b, Ti)
        po, pi = prob(mo), prob(mi)
        out.append(dict(gid=g['gid'], home_id=g['home_id'], away_id=g['away_id'], code=g['code'],
                        d3_margin=round(float(mo), 3), d3_p=round(po, 4), d3_inj_margin=round(float(mi), 3), d3_inj_p=round(pi, 4),
                        darko_p=g['darko_p'], darko_inj_p=g['darko_inj_p'], duncan2_p=g['ours_p'], duncan2_inj_p=g['ours_inj_p'],
                        blend_d3_p=round((po + g['darko_p']) / 2, 4), blend_d3_inj_p=round((pi + g['darko_inj_p']) / 2, 4),
                        unrated_by_us=[p for p, _ in T[0] + T[1] if p not in pix]))
    code_hash = hashlib.sha256(b''.join(Path(__file__).with_name(n).read_bytes().replace(b'\r\n', b'\n')
                                        for n in ('dstate.py', 'dstate_shadow.py'))).hexdigest()[:16]
    doc = dict(date=day, model_version=MODEL_VERSION, generated_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
               source_forecast=f'forecasts/{day}-pm.json', source_sha256=hashlib.sha256(pm_bytes).hexdigest(),
               ratings_through=through, ratings_hash=h, code_hash=code_hash, calibration=cal,
               injury_report=pm.get('injury_report'), games=out)
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open('x') as handle:
        json.dump(doc, handle, indent=1)
    for g in out:
        if 'd3_p' in g:
            print(f"{g['code']:>18} d3 {g['d3_inj_p']:.3f}  duncan2 {g['duncan2_inj_p']:.3f}  darko {g['darko_inj_p']:.3f}")
    print('wrote', f, 'ratings through', through)


if __name__ == '__main__':
    main()
