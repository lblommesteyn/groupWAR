"""Game logs for older seasons into a SEPARATE file (results/latent/gamelogs_<TAG>.parquet), so the live
gamelogs.parquet that duncan-2 reads is never touched. Uses fetch_gamelogs.fetch unchanged.
  python fetch_gamelogs_old.py                          (2013-14 .. 2015-16 -> gamelogs_1316.parquet)
  YEARS=2017,2018,2019 TAG=1619 python fetch_gamelogs_old.py
"""
import os
import pandas as pd
from fetch_gamelogs import fetch
from masked_paths import ROOT

if __name__ == '__main__':
    years = [int(y) for y in os.environ.get('YEARS', '2014,2015,2016').split(',')]
    tag = os.environ.get('TAG', '1316')
    df = pd.concat([fetch(y) for y in years], ignore_index=True)
    df.to_parquet(ROOT / f'results/latent/gamelogs_{tag}.parquet'); print('rows', len(df))
