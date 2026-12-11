"""TRACK2627: apply the frozen 2025-26 EPV v3 (the five cross-fit fold models, averaged) to another season's v3 samples.
No training. Output has the same fields as out3/epv3_cf.npz, so pnr_v3 / decisions_q / epv_gravity read it unchanged.
  python epv3_apply.py <v3 samples .npz> <out .npz>      (PC GPU)
"""
import os, sys
import numpy as np
import torch
from epv3_train import V3, Data, DEV, EPV_DIR, predict

if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]
    D = Data(src); idx = np.arange(len(D.y)); preds = []
    for k in range(5):
        m = V3(False).to(DEV); m.load_state_dict(torch.load(os.path.join(EPV_DIR, 'out3', f'epv3_cf{k}.pt'), map_location=DEV))
        preds.append(predict(m, D, idx)); print('fold model', k, 'done', flush=True)
    epv = np.mean(preds, 0).astype(np.float32); d = np.load(src)
    np.savez_compressed(out, epv=epv, gi=D.gi, games=D.games, meta=D.meta, y=D.y, y2=D.y2, kind=D.kind,
                        fold=np.full(len(epv), -1), fi=d['fi'], L=d['L'])
    print('wrote', out, len(epv), 'mean epv', float(epv.mean()), flush=True)
