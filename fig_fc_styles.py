"""Floor/ceiling charts in four styles, minimal text.   python fig_fc_styles.py -> results/floor_ceiling/figs/styles/
Each chart x style is its own PNG; sheet_<chart>.png puts the four styles side by side."""
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
from pathlib import Path

R = Path(__file__).parent / 'results/floor_ceiling'; OUT = R / 'figs/styles'; OUT.mkdir(parents=True, exist_ok=True)

STYLES = {
    'clean': dict(bg='#ffffff', ink='#191919', ink2='#666666', grid='#e7e7e7', base='#c2c2c2', blue='#257de0', red='#ec4647',
                  grey='#9c9c9c', mid='#efefef', font='DejaVu Sans', title_size=15, spines='box', grid_axis='x'),
    'dark': dict(bg='#191919', ink='#efefef', ink2='#9c9c9c', grid='#303030', base='#474747', blue='#338ced', red='#eb6263',
                 grey='#6e6e6e', mid='#383838', font='DejaVu Sans', title_size=15, spines='none', grid_axis='x'),
    'journal': dict(bg='#ffffff', ink='#000000', ink2='#333333', grid=None, base='#000000', blue='#257de0', red='#ec4647',
                    grey='#8a8a8a', mid='#efefef', font='DejaVu Serif', title_size=12, spines='L', grid_axis=None),
    'editorial': dict(bg='#fbf6ef', ink='#191919', ink2='#5b5b5b', grid='#e6ddd0', base='#9b8f80', blue='#257de0', red='#ec4647',
                      grey='#a8a095', mid='#efe7dc', font='DejaVu Sans', title_size=17, spines='bottom', grid_axis='x'),
}


def setup(st, figsize):
    S = STYLES[st]
    plt.rcParams.update({'font.family': S['font'], 'text.color': S['ink'], 'axes.labelcolor': S['ink2'], 'xtick.color': S['ink2'],
                         'ytick.color': S['ink2'], 'axes.facecolor': S['bg'], 'figure.facecolor': S['bg'], 'axes.edgecolor': S['base'],
                         'xtick.direction': 'in' if st == 'journal' else 'out', 'ytick.direction': 'in' if st == 'journal' else 'out',
                         'axes.labelsize': 10.5, 'xtick.labelsize': 9.5, 'ytick.labelsize': 10})
    fig, ax = plt.subplots(figsize=figsize)
    return S, fig, ax


def style_axes(ax, S):
    sp = S['spines']
    for k, v in ax.spines.items():
        v.set_visible(sp == 'box' or (sp == 'L' and k in ('left', 'bottom')) or (sp == 'bottom' and k == 'bottom'))
        v.set_color(S['base'])
    ax.grid(False)
    if S['grid_axis']:
        ax.grid(axis=S['grid_axis'], color=S['grid'], lw=0.7); ax.set_axisbelow(True)
    ax.tick_params(length=3 if S['spines'] == 'L' else 0)


def title(fig, S, st, text, sub=None, note=None):
    h = fig.get_figheight(); y0 = 1 + 0.25 / h
    fig.text(0.01, y0 + 0.08 / h, text, fontsize=S['title_size'], fontweight='bold', va='bottom', ha='left', color=S['ink'])
    if sub:
        fig.text(0.01, y0, sub, fontsize=10, va='top', ha='left', color=S['ink2'], linespacing=1.4)
    if st == 'editorial':
        fig.add_artist(plt.Line2D([0.01, 0.09], [y0 + 0.5 / h, y0 + 0.5 / h], color=S['red'], lw=4, transform=fig.transFigure))
    if note:
        fig.text(0.01, -0.06 / h, note, fontsize=8.5, va='top', ha='left', color=S['ink2'], style='italic', linespacing=1.45)


def save(fig, name, S):
    fig.savefig(OUT / name, dpi=200, bbox_inches='tight', facecolor=S['bg'], pad_inches=0.25); plt.close(fig)


# ---------------------------------------------------------------- charts
def reliability(st):
    rows = [('Shot vs pass', 0.89), ('Cut or stay', 0.81), ('Gravity', 0.77), ('Pass target', 0.65), ('Respect', 0.57),
            ('Shot-making', 0.21), ('Floor/ceiling slope', 0.08)]
    S, fig, ax = setup(st, (6.4, 3.6)); fig.subplots_adjust(top=0.84)
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v) in zip(y, rows):
        hi = lab.startswith('Floor')
        ax.barh(yi, v, height=0.62, color=S['ink'] if hi else S['grey'], edgecolor=S['bg'], linewidth=2)
        ax.text(v + 0.02, yi, f'{v:.2f}', va='center', fontsize=9.5, color=S['ink'], fontweight='bold' if hi else 'normal')
    ax.axvline(0.5, color=S['ink2'], lw=0.9, ls=(0, (3, 3)))
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 1); ax.set_xlabel('Split-half reliability  (0 = pure noise, 1 = perfectly repeatable)')
    ax.text(0.51, len(rows) - 0.45, 'usable ≥ 0.5', fontsize=8.5, color=S['ink2'], va='bottom')
    style_axes(ax, S); title(fig, S, st, 'Floor/ceiling isn’t a measurable trait',
          'Each player\'s number measured twice: odd games vs even games.\nIf the two halves agree, it\'s a real trait. If not, it\'s noise.',
          'Floor/ceiling slope = how much a player\'s impact changes as teammates get better. Players with 3,000+ possessions in each half.'); save(fig, f'reliability_{st}.png', S)


def forest_chart(st, data, labels, name, ttl, xlabel, sub=None, note=None):
    keys = sorted(data, key=lambda k: data[k]['net'], reverse=True)
    S, fig, ax = setup(st, (6.4, 0.42 * len(keys) + 1.4)); fig.subplots_adjust(top=1 - 0.75 / (0.42 * len(keys) + 1.4))
    y = np.arange(len(keys))[::-1]
    ax.axvline(0, color=S['base'], lw=1.1, zorder=1)
    for yi, k in zip(y, keys):
        e, (a, b) = data[k]['net'], data[k]['net_ci']
        col = S['grey'] if abs(e) < 0.05 else S['blue'] if e > 0 else S['red']; sig = a > 0 or b < 0
        ax.plot([a, b], [yi, yi], color=col, lw=2.2, solid_capstyle='round', zorder=2)
        ax.scatter([e], [yi], s=64, zorder=3, color=col if sig else S['bg'], edgecolor=col, linewidth=2)
    ax.set_yticks(y); ax.set_yticklabels([labels[k] for k in keys]); ax.set_xlabel(xlabel)
    style_axes(ax, S)
    if S['grid_axis']:
        ax.grid(axis='y', visible=False)
    ax.text(0.99, 1.01, 'ceiling →', transform=ax.transAxes, ha='right', va='bottom', color=S['blue'], fontsize=9, fontweight='bold')
    ax.text(0.01, 1.01, '← floor', transform=ax.transAxes, ha='left', va='bottom', color=S['red'], fontsize=9, fontweight='bold')
    title(fig, S, st, ttl, sub, note); save(fig, f'{name}_{st}.png', S)


def skills(st):
    d = json.load(open(R / 'partD.json'))['gamma']
    lab = {'usage': 'Usage', 'ast': 'Assists', 'fg3a': '3PA', 'fta': 'FTA', 'fg3p': '3P%', 'dreb': 'Def. rebounds', 'blk': 'Blocks',
           'stl': 'Steals', 'oreb': 'Off. rebounds', 'tov': 'Turnovers'}
    forest_chart(st, d, lab, 'skills', 'Usage is a floor skill', 'Extra net pts/100 when a good player is 1 SD higher in this skill',
                 'Does a skill make a good player add MORE than expected (ceiling)\nor LESS than expected (floor) once lineups are already strong?',
                 'Dot = estimate, line = 95% CI. Filled = CI excludes 0. "Expected" = additive lineup model. Box-score skills.')


def tracking(st):
    d = json.load(open(R / 'partE.json'))['tracking_gamma']
    lab = {'gravity': 'Gravity', 'shot_dq': 'Shot vs pass', 'cut_dq': 'Cut or stay', 'pass_dq': 'Pass target', 'respect': 'Respect'}
    forest_chart(st, d, lab, 'tracking', 'Tracking traits: no signal yet', 'Extra net pts/100 when a good player is 1 SD higher in this trait',
                 'Same test using player-tracking traits (2025-26 only).\nEvery line crosses 0: one season is not enough to tell.',
                 'Gravity = defenders drawn. Shot vs pass, Cut or stay, Pass target = decision quality vs the best option. Respect = how tightly guarded.')


def lineups(st):
    b2 = json.load(open(R / 'partB2.json')); oi, pr = b2['opponent_interaction'], b2['protocol']
    S = STYLES[st]; setup(st, (1, 1)); plt.close()
    fig = plt.figure(figsize=(9.2, 3.9)); gs = GridSpec(1, 4, width_ratios=[1, 0.05, 0.32, 1.05], wspace=0.08, figure=fig); fig.subplots_adjust(top=0.82)
    ax, cax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[3])
    z = np.linspace(-2.5, 2.5, 101); ZO, ZD = np.meshgrid(z, z)
    tot = oi['gO'] * ZO ** 2 + oi['gD'] * ZD ** 2 + oi['OxD'] * ZO * ZD; lim = np.abs(tot).max()
    cmap = sns.blend_palette([S['blue'], S['mid'], S['red']], as_cmap=True)
    im = ax.pcolormesh(ZO, ZD, tot, cmap=cmap, vmin=-lim, vmax=lim, shading='auto', rasterized=True)
    ax.contour(ZO, ZD, tot, levels=[0], colors=[S['ink2']], linewidths=0.8)
    cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=8.5)
    ax.set_xlabel('Our offense quality (SD above avg)'); ax.set_ylabel('Their defense quality (SD above avg)'); ax.set_title('Points scored, beyond additive', loc='left', fontsize=11, color=S['ink'])
    cb.set_label('pts/100', color=S['ink2'], fontsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    a = np.linspace(-2.5, 2.5, 101); k, (lo, hi) = pr['gO_minus_gD'], pr['ci']
    ax2.fill_between(a, lo * a ** 2, hi * a ** 2, color=S['grey'], alpha=0.3, lw=0)
    ax2.plot(a, k * a ** 2, color=S['ink'], lw=2); ax2.axhline(0, color=S['base'], lw=1)
    ax2.set_xlabel('Our lineup quality vs an average one (SD)'); ax2.set_ylabel('Net margin beyond additive (pts/100)'); ax2.set_title('Net margin: effect within noise', loc='left', fontsize=11, color=S['ink'])
    style_axes(ax2, S)
    if S['grid_axis']:
        ax2.grid(axis='both', color=S['grid'], lw=0.7)
    title(fig, S, st, 'Matchups change scoring, not margins',
          '"Additive" = just add up the 10 players\' ratings. Left: good offense vs good defense scores less than that adds up to.\nRight: but it hits both teams\' scoring, so the net margin barely moves (grey = 95% CI, includes 0).',
          'SD = standard deviations of lineup quality. 1 SD ≈ a lineup 5.6 pts/100 better than average.'); save(fig, f'lineups_{st}.png', S)


def sheet(chart):
    imgs = [plt.imread(OUT / f'{chart}_{s}.png') for s in STYLES]
    fig, axes = plt.subplots(2, 2, figsize=(16, 16 * imgs[0].shape[0] / imgs[0].shape[1] * 1.08))
    for ax, im, s in zip(axes.ravel(), imgs, STYLES):
        ax.imshow(im); ax.axis('off'); ax.set_title(s, fontsize=13, color='#666666', loc='left', fontfamily='DejaVu Sans')
    fig.patch.set_facecolor('white'); fig.tight_layout(); fig.savefig(OUT / f'sheet_{chart}.png', dpi=110, facecolor='white'); plt.close(fig)


if __name__ == '__main__':
    for st in STYLES:
        reliability(st); skills(st); tracking(st); lineups(st)
    for c in ('reliability', 'skills', 'tracking', 'lineups'):
        sheet(c)
    print('wrote', sorted(p.name for p in OUT.glob('*.png')))
