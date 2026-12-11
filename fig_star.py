"""Follow-up thread figures (clean style): star absences, skills, team vs player.
  python fig_star.py -> results/star_absence/figs/*.png
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from masked_paths import ROOT

OUT = ROOT / 'results/star_absence/figs'; OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, BASE, BLUE, RED, GREY = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#257de0', '#ec4647', '#9c9c9c'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.edgecolor': BASE, 'axes.labelsize': 10.5, 'xtick.labelsize': 9.5, 'ytick.labelsize': 10, 'axes.facecolor': 'white'})


def frame(fig, ax, title, sub):
    h = fig.get_figheight(); y0 = 1 + 0.25 / h
    fig.text(0.01, y0 + 0.08 / h, title, fontsize=15, fontweight='bold', va='bottom', ha='left')
    fig.text(0.01, y0, sub, fontsize=10, color=INK2, va='top', ha='left')
    ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches='tight', facecolor='white', pad_inches=0.25); plt.close(fig)


def scatter():
    D = pd.read_parquet(ROOT / 'results/star_absence/deltas.parquet').dropna(subset=['team'])
    E = D[D.w_out >= 200]; P = E.pivot_table(index='pid', columns='season', values='d'); W = E.pivot_table(index='pid', columns='season', values='w_out')
    xs, ys, ws = [], [], []
    for s in sorted(P.columns)[:-1]:
        if s + 1 in P.columns:
            j = P[[s, s + 1]].dropna()
            xs += list(j[s]); ys += list(j[s + 1]); ws += list(np.sqrt(W.loc[j.index, s] * W.loc[j.index, s + 1]))
    x, y, w = map(np.array, (xs, ys, ws)); r = np.corrcoef(x, y)[0, 1]
    fig, ax = plt.subplots(figsize=(6.2, 5.6)); fig.subplots_adjust(top=0.97)
    lim = 30; xc, yc = np.clip(x, -lim, lim), np.clip(y, -lim, lim)
    ax.scatter(xc, yc, s=6 + 60 * w / w.max(), color=BLUE, alpha=0.35, linewidths=0)
    b = np.polyfit(x, y, 1, w=w); gx = np.array([-lim, lim]); ax.plot(gx, b[0] * gx + b[1], color=RED, lw=2)
    ax.axhline(0, color=BASE, lw=0.8, zorder=0); ax.axvline(0, color=BASE, lw=0.8, zorder=0)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.set_xlabel('Star out, year 1: pts/100 vs expected'); ax.set_ylabel('Star out, year 2: pts/100 vs expected')
    ax.text(0.97, 0.04, f'r = {abs(r) if abs(r) < 0.005 else r:.2f}\n{len(x):,} player pairs', transform=ax.transAxes, ha='right', va='bottom', fontsize=11, fontweight='bold', color=RED)
    frame(fig, ax, 'Stepping up without the star doesn’t repeat', 'Each dot: one player in back-to-back seasons.')
    save(fig, 'star_repeat.png')


def team():
    s = json.load(open(ROOT / 'results/star_absence/summary.json'))['S2_team']
    fig, ax = plt.subplots(figsize=(6.2, 2.4)); fig.subplots_adjust(top=0.9)
    e, (lo, hi) = s['diff_pts100'], s['ci']
    ax.axvline(0, color=INK2, lw=1)
    ax.plot([lo, hi], [0, 0], color=RED, lw=3, solid_capstyle='round'); ax.scatter([e], [0], s=120, color=RED, zorder=3)
    ax.text(e, 0.28, f'{e:+.2f} pts/100', ha='center', fontsize=11, fontweight='bold', color=RED)
    ax.set_xlim(-1.2, 0.6); ax.set_ylim(-0.6, 0.7); ax.set_yticks([])
    ax.set_xlabel('Team without its star vs its remaining ratings (pts/100)')
    for sp in ('left', 'right', 'top'):
        ax.spines[sp].set_visible(False)
    ax.text(-1.18, -0.45, '← worse than ratings', color=INK2, fontsize=9); ax.text(0.58, -0.45, 'better →', color=INK2, fontsize=9, ha='right')
    frame(fig, ax, 'Nobody steps up when the star sits', f'{s["out_games"]:,} star-out team-games vs {s["in_games"]:,} with the star. Line = 95% CI.')
    save(fig, 'star_team.png')


def skills():
    s = json.load(open(ROOT / 'results/star_absence/summary.json')); d = json.load(open(ROOT / 'results/floor_ceiling/partD.json'))['gamma']
    star = {'usage': s['S1_usage']}; star.update(s['S1_other_skills'])
    lab = {'usage': 'Usage', 'ast': 'Assists', 'fg3a': '3PA', 'fta': 'FTA', 'fg3p': '3P%', 'dreb': 'Def. rebounds', 'blk': 'Blocks',
           'stl': 'Steals', 'oreb': 'Off. rebounds', 'tov': 'Turnovers'}
    # common axis: floor lean (> 0 = more valuable when teammates are weak / the star is out)
    keys = sorted(lab, key=lambda k: star[k]['coef'] - d[k]['net'])
    fig, ax = plt.subplots(figsize=(6.6, 5.4)); fig.subplots_adjust(top=0.97); y = np.arange(len(keys))
    ax.axvline(0, color=BASE, lw=1.1)
    for yi, k in zip(y, keys):
        e1, (a1, b1) = -d[k]['net'], (-d[k]['net_ci'][1], -d[k]['net_ci'][0]); e2, (a2, b2) = star[k]['coef'], star[k]['ci']
        ax.plot([a1, b1], [yi + 0.17] * 2, color=GREY, lw=2); ax.scatter([e1], [yi + 0.17], s=50, color=GREY if not (a1 > 0 or b1 < 0) else INK, zorder=3)
        ax.plot([a2, b2], [yi - 0.17] * 2, color=RED if k == 'usage' else BLUE, lw=2)
        ax.scatter([e2], [yi - 0.17], s=50, color='white', edgecolor=RED if k == 'usage' else BLUE, linewidth=2, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([lab[k] for k in keys])
    ax.get_yticklabels()[list(keys).index('usage')].set_fontweight('bold'); ax.get_yticklabels()[list(keys).index('usage')].set_color(RED)
    ax.set_xlabel('Floor lean (pts/100 per SD of skill)'); ax.grid(axis='x', color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.scatter([], [], s=50, color=GREY, label='Lineup-quality test (black = CI excludes 0)'); ax.scatter([], [], s=50, color='white', edgecolor=BLUE, linewidth=2, label='Star-injury test')
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    frame(fig, ax, 'Usage is the only skill that leans floor in both tests', 'Right = worth more when teammates are weak. Lines = 95% CI.')
    save(fig, 'star_skills.png')


def team_vs_player():
    a = json.load(open(ROOT / 'results/scheme/partA.json'))['A1']; f = json.load(open(ROOT / 'results/scheme/fp.json'))['F3']
    rows = [('Shot vs pass grade', a['shot_dq']), ('Pass target grade', a['pass_dq']), ('Gravity', a['gravity']), ('Cut grade', a['cut_dq']),
            ('Drive share', f['drive']), ('Ball screens run', f['bs']), ('Handoff share', f['dho']), ('Post-up share', f['post']), ('Iso share', f['iso'])]
    fig, ax = plt.subplots(figsize=(6.6, 4.8)); fig.subplots_adjust(top=0.97); y = np.arange(len(rows))[::-1]
    for yi, (lab, v) in zip(y, rows):
        ax.plot([v['r_move'], v['r_stay']], [yi, yi], color=BASE, lw=2.5, zorder=1)
        ax.scatter([v['r_stay']], [yi], s=70, color=INK, zorder=3); ax.scatter([v['r_move']], [yi], s=70, color=RED, zorder=3)
    ax.axhline(4.5, color=GRID, lw=1); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-0.2, 1.0); ax.axvline(0, color=BASE, lw=0.8); ax.grid(axis='x', color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.set_xlabel('Year-to-year correlation')
    ax.scatter([], [], s=60, color=INK, label='Same team'); ax.scatter([], [], s=60, color=RED, label='Changed teams'); ax.legend(loc='lower left', frameon=False, fontsize=9)
    frame(fig, ax, 'Passing grades follow the team, style follows the player', 'Top: decision grades and gravity. Bottom: how often a player does each action.')
    save(fig, 'team_vs_player.png')


if __name__ == '__main__':
    scatter(); team(); skills(); team_vs_player(); print(sorted(p.name for p in OUT.glob('*.png')))


def types_fig():
    r = json.load(open(ROOT / 'results/star_absence/types.json'))
    T = sorted(r['types'].items(), key=lambda kv: kv[1]['mean_delta'])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.55)); fig.subplots_adjust(top=0.97)
    y = np.arange(len(T)); a1.axvline(0, color=BASE, lw=1.1)
    for yi, (nm, v) in zip(y, T):
        lo, hi = v['ci']; sig = lo > 0 or hi < 0; c = RED if sig else GREY
        a1.plot([lo, hi], [yi, yi], color=c, lw=2.2); a1.scatter([v['mean_delta']], [yi], s=60, color=c if sig else 'white', edgecolor=c, linewidth=2, zorder=3)
    a1.set_yticks(y); a1.set_yticklabels([f"{nm} ({v['n']})" for nm, v in T]); a1.set_xlabel('Star out vs in: pts/100 vs expected'); a1.grid(axis='x', color=GRID, lw=0.7)
    a1.set_title(f"By player type (joint p = {r['joint']['p_perm']:.2f})", loc='left', fontsize=11); a1.tick_params(length=0)
    D = pd.read_parquet(ROOT / 'results/star_absence/deltas.parquet').dropna(subset=['team']); S = pd.read_parquet(ROOT / 'results/star_absence/stars.parquet')
    SKL = ['usage', 'ast', 'tov', 'fg3a', 'fg3p', 'fta', 'oreb', 'dreb', 'blk', 'stl']; E = D[D.w_out >= 200].copy(); E['w'] = 2 / (1 / E.w_out + 1 / E.w_in)
    sv = S.set_index(['season', 'team'])[SKL]; E = E[[k in sv.index for k in zip(E.season, E.team)]]
    st = sv.loc[list(zip(E.season, E.team))].values; v = E[SKL].values
    E['sim'] = (v * st).sum(1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(st, axis=1) + 1e-9); E = E[np.linalg.norm(v, axis=1) > 1e-9]
    E['bin'] = pd.qcut(E.sim, 5, labels=False); g = E.groupby('bin').apply(lambda d: pd.Series(dict(x=np.average(d.sim, weights=d.w), y=np.average(d.d, weights=d.w), se=np.sqrt(np.average((d.d - np.average(d.d, weights=d.w)) ** 2, weights=d.w) / len(d)))), include_groups=False)
    a2.axhline(0, color=BASE, lw=1.1); a2.errorbar(g.x, g.y, yerr=1.96 * g.se, fmt='o', color=BLUE, ms=7, lw=2, capsize=0)
    sm = r['similarity']; xs = np.array([E.sim.min(), E.sim.max()]); b0 = np.average(E.d, weights=E.w) - sm['coef'] * np.average(E.sim, weights=E.w)
    a2.plot(xs, b0 + sm['coef'] * xs, color=RED, lw=2); a2.grid(color=GRID, lw=0.7); a2.tick_params(length=0)
    a2.set_xlabel('Skill similarity to the star (cosine)'); a2.set_ylabel('Star out vs in (pts/100)')
    a2.set_title(f"Like the star: {sm['coef']:+.2f} per unit (CI {sm['ci'][0]:+.2f} to {sm['ci'][1]:+.2f})", loc='left', fontsize=11)
    frame(fig, a1, 'No player type reliably steps up', 'Players whose skills look most like the star’s pick up more of the slack.')
    save(fig, 'star_types.png')


if __name__ == '__main__':
    types_fig()
