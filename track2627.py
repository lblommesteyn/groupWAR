"""TRACK2627 P1 (traits persist across seasons) + drift check.   python track2627.py -> results/track2627/p1.json
Inputs: results/floor_ceiling/tracking_traits.parquet (2025-26) and tracking_traits_2627.parquet (2026-27, built in
the 2026-27 copy by tracking_traits.py with frozen models; minimums as Part E)."""
import json
import numpy as np
import pandas as pd
from masked_paths import ROOT

TRK = ['gravity', 'shot_dq', 'cut_dq', 'pass_dq', 'respect']
OUT = ROOT / 'results/track2627'; OUT.mkdir(parents=True, exist_ok=True)


def main():
    a = pd.read_parquet(ROOT / 'results/floor_ceiling/tracking_traits.parquet'); b = pd.read_parquet(ROOT / 'results/floor_ceiling/tracking_traits_2627.parquet')
    a.index = a.index.astype(int); b.index = b.index.astype(int); rng = np.random.default_rng(0); res = {'traits': {}}
    for t in TRK:
        j = pd.concat([a[t], b[t]], axis=1, keys=['s26', 's27']).dropna()
        x, y = j.s26.values, j.s27.values; r = float(np.corrcoef(x, y)[0, 1])
        bs = np.array([np.corrcoef(x[i], y[i])[0, 1] for i in (rng.integers(0, len(x), len(x)) for _ in range(2000))])
        drift = float((b[t].mean() - a[t].mean()) / a[t].std())
        res['traits'][t] = dict(players=int(len(j)), r=round(r, 3), ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(),
                                p_r_le_0p2=float((bs <= 0.2).mean()), drift_sd=round(drift, 3),
                                n26=int(a[t].notna().sum()), n27=int(b[t].notna().sum()))
    ps = sorted(TRK, key=lambda t: res['traits'][t]['p_r_le_0p2']); m = len(ps); run = 0.0
    for i, t in enumerate(ps):  # Holm step-down on H0: r <= 0.2
        run = max(run, min(1.0, (m - i) * res['traits'][t]['p_r_le_0p2'])); res['traits'][t]['holm_p'] = round(run, 4)
    for t, v in res['traits'].items():
        v['pass'] = bool(v['r'] >= 0.4 and v['ci'][0] > 0.2 and v['holm_p'] < 0.05)
    json.dump(res, open(OUT / 'p1.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
