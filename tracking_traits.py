"""FLOOR_CEILING Part E: per-player tracking traits (2025-26) -> results/floor_ceiling/tracking_traits.parquet
gravity (epv_gravity adj_off), shot_dq, cut_dq, pass_dq (decisions_q per-decision tables, means over >= 100 decisions),
respect (minus residual coverage depth as handler, RESPECT model on all 2025-26 regular-season tracked screens)."""
import json, os
import numpy as np
import pandas as pd
from masked_paths import ROOT
import pnr_cov3 as c3
from respect import respect

D = ROOT / 'results/decisions'


def main():
    T = {}
    g = pd.DataFrame(json.load(open(ROOT / 'results/epv/gravity.json'))['players']).set_index('pid')
    T['gravity'] = g.adj_off
    for name, f, who in (('shot_dq', 'dq_shots.parquet', 'shooter'), ('cut_dq', 'dq_cuts.parquet', 'player'), ('pass_dq', 'dq_passes.parquet', 'passer')):
        d = pd.read_parquet(D / f).dropna(); n = d.groupby(who).size(); m = d.groupby(who).dq.mean()
        T[name] = m[n >= 100]
    df = c3.load()
    lo, hi = os.environ.get('RESPECT_WINDOW', '2026-01-19,2026-04-12').split(',')  # TRACK2627: 2026-10-20,2026-11-26
    info = df[(df.date >= lo) & (df.date <= hi) & df.gid.str.startswith('002') & df.depth_c.notna()].reset_index(drop=True)
    rd, n = respect(info, 'depth_c'); T['respect'] = -rd[n >= 50]
    out = pd.DataFrame(T); out.index.name = 'pid'
    out.to_parquet(os.environ.get('TRAITS_OUT', ROOT / 'results/floor_ceiling/tracking_traits.parquet'))
    print(out.describe().round(3)); print(out.notna().sum().to_dict()); print(out.corr().round(2))


if __name__ == '__main__':
    main()
