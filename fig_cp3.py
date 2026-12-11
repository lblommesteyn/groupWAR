"""'Chris Paul hits a huge 3 to cut the lead to 42': PHX win probability through DAL @ PHX, 2022 WCSF Game 7
(0042100227, 2022-05-15), starting from DUNCAN-2's pregame forecast. Descriptive figure, nothing scored.

Pregame p: duncan-2 pregame (AUDIT.md harness, block 2022-04-17): PHX 63.4%; DARKO 68.7%.
In-game: as duncan_explain.ingame, final margin ~ N(margin now + m f, sigma^2 f), f = share of regulation left,
sigma = 1.702 / slope of the frozen live calibration (live_calib_v2.json), m = sigma Phi^-1(p).
Score path: play-by-play (groupWAR v3 pbp.parquet, extracted to cp3_pbp.csv).
  python fig_cp3.py <cp3_pbp.csv>   -> results/explain/figs/cp3_cut_to_42.png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / 'results/explain/figs'; OUT.mkdir(parents=True, exist_ok=True)
P_PRE = {'DUNCAN': 0.6341, 'DARKO': 0.6874}
SLOPE = {'DUNCAN': 0.14648, 'DARKO': 0.14945}
INK, INK2, GRID, BLUE, RED, GREY = '#191919', '#666666', '#e7e7e7', '#257de0', '#ec4647', '#9c9c9c'


def path(pbp):
    d = pbp[pbp.score.notna()].copy()
    sc = d.score.str.split(' - ', expand=True).astype(int)
    d['margin'] = sc[1] - sc[0]  # home (PHX) minus visitor (DAL)
    mm, ss = d.pctimestring.str.split(':', expand=True).astype(int).T.values
    d['t'] = (d.period - 1) * 12 + 12 - (mm + ss / 60)
    d = d.sort_values(['t', 'eventnum'])
    t = np.r_[0.0, d.t.values, 48.0]; m = np.r_[0, d.margin.values, d.margin.values[-1]]
    return t, m, d


def logwp(t, m, p, slope):
    sig = 1.702 / slope; mu = sig * norm.ppf(p); f = np.clip(1 - t / 48, 1e-9, None)
    return norm.logcdf((m + mu * f) / (sig * np.sqrt(f)))


def main():
    pbp = pd.read_csv(sys.argv[1], dtype={'game_id': str})
    t, m, d = path(pbp)
    shot = d[d.homedescription.fillna('').str.contains('Paul 26\' 3PT')].iloc[0]
    ts = float(shot.t)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                         'axes.edgecolor': '#c2c2c2', 'axes.labelsize': 10.5, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.6), gridspec_kw=dict(height_ratios=[1, 1.1], hspace=0.45))
    for ax in (a1, a2):
        for q in (12, 24, 36):
            ax.axvline(q, color=GRID, lw=0.8, zorder=0)
        ax.set_xticks([6, 18, 30, 42]); ax.set_xticklabels(['Q1', 'Q2', 'Q3', 'Q4']); ax.tick_params(length=0)
    tt = np.linspace(0, 47.99, 2000); mi = m[np.searchsorted(t, tt, side='right') - 1]
    wp = {k: np.exp(logwp(tt, mi, P_PRE[k], SLOPE[k])) for k in P_PRE}
    a1.plot(tt, wp['DARKO'], color=GREY, lw=1.6, ls='--', label='DARKO')
    a1.plot(tt, wp['DUNCAN'], color=BLUE, lw=2.2, label='DUNCAN')
    a1.set_xlim(0, 48); a1.set_ylim(-0.02, 1.02); a1.set_yticks([0, 0.25, 0.5, 0.75, 1]); a1.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    a1.set_ylabel('PHX win probability'); a1.legend(frameon=False, loc='upper right', fontsize=9)
    a1.set_title('Suns win probability, Game 7 vs Dallas (2022)', loc='left', fontsize=12, fontweight='bold')
    a1.annotate(f'pregame {P_PRE["DUNCAN"]:.0%}', (0, P_PRE['DUNCAN']), xytext=(6, 6), textcoords='offset points', fontsize=8.5, color=BLUE)
    a1.scatter([ts], [np.exp(logwp(np.array([ts]), np.array([-42]), P_PRE['DUNCAN'], SLOPE['DUNCAN']))[0]], s=60, color=RED, zorder=4)
    a1.annotate('the shot', (ts, 0.0), xytext=(-60, 38), textcoords='offset points', fontsize=9, color=RED,
                arrowprops=dict(arrowstyle='->', color=RED, lw=1))
    # zoom: log scale around the shot
    z0, z1 = 38.5, 41.5; sel = (tt >= z0) & (tt <= z1)
    lw = logwp(tt[sel], mi[sel], P_PRE['DUNCAN'], SLOPE['DUNCAN']) / np.log(10)
    a2.plot(tt[sel], lw, color=BLUE, lw=2.2, drawstyle='steps-post')
    before = float(logwp(np.array([ts - 1e-4]), np.array([-45]), P_PRE['DUNCAN'], SLOPE['DUNCAN'])[0] / np.log(10))
    after = float(logwp(np.array([ts]), np.array([-42]), P_PRE['DUNCAN'], SLOPE['DUNCAN'])[0] / np.log(10))
    a2.scatter([ts], [after], s=70, color=RED, zorder=4)
    a2.annotate(f'CP3 hits a huge 3\nto cut the lead to 42\n\n{10 ** before:.0e} → {10 ** after:.0e}\n(odds up {10 ** (after - before):.0f}×)', (ts, after), xytext=(18, 10), textcoords='offset points',
                fontsize=9.5, color=RED, fontweight='bold', va='bottom')
    a2.set_xlim(z0, z1)
    lo, hi = np.floor(lw.min()) - 1, np.ceil(lw.max()) + 1
    a2.set_ylim(lo, hi); ks = np.arange(lo, hi + 1, max(1, int((hi - lo) // 5)))
    a2.set_yticks(ks); a2.set_yticklabels([f'$10^{{{int(k)}}}$' for k in ks])
    secs = np.arange(np.ceil(z0 * 2) / 2, z1 + 1e-9, 0.5)
    a2.set_xticks(secs); a2.set_xticklabels([f'{int((48 - s) // 1)}:{int(round(((48 - s) % 1) * 60)):02d}' for s in secs])
    a2.set_xlabel('Q4 clock'); a2.set_ylabel('PHX win probability (log)')
    a2.set_title('Zoomed in, log scale', loc='left', fontsize=11)
    for ax in (a1, a2):
        ax.grid(axis='y', color=GRID, lw=0.7); ax.set_axisbelow(True)
    fig.savefig(OUT / 'cp3_cut_to_42.png', dpi=200, bbox_inches='tight', facecolor='white', pad_inches=0.25)
    print('shot at', shot.pctimestring, shot.score, 'log10 wp before', round(before, 2), 'after', round(after, 2))


if __name__ == '__main__':
    main()
