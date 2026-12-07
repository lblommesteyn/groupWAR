"""Game logs for 2013-14 .. 2015-16 into a SEPARATE file (results/latent/gamelogs_1316.parquet), so the live
gamelogs.parquet that duncan-2 reads is never touched. Uses fetch_gamelogs.fetch unchanged.  python fetch_gamelogs_old.py"""
import pandas as pd
from fetch_gamelogs import fetch
from masked_paths import ROOT

if __name__ == '__main__':
    df = pd.concat([fetch(y) for y in (2014, 2015, 2016)], ignore_index=True)
    df.to_parquet(ROOT / 'results/latent/gamelogs_1316.parquet'); print('rows', len(df))
