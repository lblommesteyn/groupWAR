"""TRK_PRIOR_PO: per player-game player-owned tracking counts for both seasons -> results/po/po_games.parquet
Columns: gid, date, player, runs, drive, post, iso, bs, passes, dho, cut_n, cut_dq_sum, phys_n, speed, acc.
"""
from pathlib import Path
import pandas as pd
from masked_paths import ROOT

R27 = Path.home() / 'code/court-model-2627'; OUT = ROOT / 'results/po'; OUT.mkdir(parents=True, exist_ok=True)


def main():
    gl = pd.read_parquet(ROOT / 'results/latent/gamelogs.parquet'); gl['gid'] = gl.game_id.astype(str).str.zfill(10)
    date = dict(zip(gl.gid, gl.game_date.astype(str).str[:10])); X = []
    for root in (ROOT, R27):
        U = pd.read_parquet(root / 'results/scheme/runs.parquet'); U['player'] = U.player.astype(int)
        u = U.groupby(['gid', 'player']).agg(runs=('drive', 'size'), drive=('drive', 'sum'), post=('post', 'sum'), iso=('iso', 'sum'), bs=('bs', 'sum'))
        A = pd.read_parquet(root / 'results/scheme/actions.parquet'); A = A[A.token.str.startswith('PASS') | (A.token == 'DHO')]; A['actor'] = A.actor.astype(int)
        a = A.assign(dho=A.token == 'DHO').groupby(['gid', 'actor']).agg(passes=('dho', 'size'), dho=('dho', 'sum')); a.index.names = ['gid', 'player']
        c = pd.read_parquet(root / 'results/decisions/dq_cuts.parquet').dropna(); c['player'] = c.player.astype(int)
        c = c.groupby(['gid', 'player']).agg(cut_n=('dq', 'size'), cut_dq_sum=('dq', 'sum'))
        p = pd.read_parquet(root / 'results/scheme/phys.parquet'); p['player'] = p.player.astype(int); p = p[p.frames >= 300]
        p = p.set_index(['gid', 'player'])[['p95_speed', 'p95_acc']].rename(columns={'p95_speed': 'speed', 'p95_acc': 'acc'}); p['phys_n'] = 1
        X.append(u.join(a, how='outer').join(c, how='outer').join(p, how='outer').fillna(0).reset_index())
    X = pd.concat(X, ignore_index=True); X['date'] = X.gid.map(date); X = X.dropna(subset=['date'])
    X.to_parquet(OUT / 'po_games.parquet'); print(X.shape, X.date.min(), X.date.max())


if __name__ == '__main__':
    main()
