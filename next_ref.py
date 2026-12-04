"""Reference arms for DUNCAN_NEXT.md M1-M3, M5: duncan2 (lambda 3000, 0.5 mover pull) and darko_cal on every ms_bench
block, scored by next_common.Block (calibrated p, margin prediction, per-game stint SSE). Also saves the duncan2
ratings per block for reuse (results/next/duncan2_ratings/{b0}.npz).
  python next_ref.py [tune|test|all]      (PC)
"""
import sys, time
import numpy as np
import ms_stint_eval as se
import next_common as nc


def main(which):
    Dt = nc.NData(); Dk = se.load_darko_od()
    (nc.NEXT / 'duncan2_ratings').mkdir(parents=True, exist_ok=True)
    for f, season, b0 in nc.blocks(which):
        t0 = time.time(); B = nc.Block(Dt, f, season, b0)
        thv, bv, mvp, _, mvv = nc.duncan2(Dt, B.vcut, B.vr)
        th, b, mp, _, mvt = nc.duncan2(Dt, B.cut, B.tr)
        r = B.score(Dt, Dt.pred_rows(thv, bv, B.vr), Dt.pred_rows(th, b, B.tr))
        nc.save_block('duncan2', B, r, msb_duncan2=B.P['duncan2'])
        nc.save_block('darko', B, B.darko(Dt, Dk))
        np.savez(nc.NEXT / 'duncan2_ratings' / f'{b0}.npz', pids=np.array(Dt.pids), thv=thv, bv=bv, mv_v=mvv, m_v=mvp,
                 th=th, b=b, mv_t=mvt, m_t=mp)
        print(season, b0, len(B.test), 'games', int(mvt.sum()), 'movers', f'max|p - msb duncan2| {np.abs(r["p"] - B.P["duncan2"]).max():.4f}',
              f'll {nc.ll(r["p"], B.yt).mean():.4f} darko {nc.ll(B.P["darko_cal"], B.yt).mean():.4f}', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'all')
