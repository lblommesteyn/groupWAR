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
    rows = [('Shot/pass DQ  ($Q_{chosen} - Q_{best}$)', 0.89), ('Cut DQ  ($Q_{chosen} - Q_{best}$)', 0.81), ('Gravity  (EPV-adj. defender pull)', 0.77),
            ('Pass-target DQ  ($Q_{chosen} - Q_{best}$)', 0.65), ('Respect  (−resid. PnR drop depth)', 0.57), ('Shot-making  (pts − xPts)', 0.21),
            (r'Floor/ceiling slope  ($\beta$ on teammate $Q$)', 0.08)]
    S, fig, ax = setup(st, (6.4, 3.6)); fig.subplots_adjust(top=0.9)
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v) in zip(y, rows):
        hi = lab.startswith('Floor')
        ax.barh(yi, v, height=0.62, color=S['ink'] if hi else S['grey'], edgecolor=S['bg'], linewidth=2)
        ax.text(v + 0.02, yi, f'{v:.2f}', va='center', fontsize=9.5, color=S['ink'], fontweight='bold' if hi else 'normal')
    ax.axvline(0.5, color=S['ink2'], lw=0.9, ls=(0, (3, 3)))
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 1.05); ax.set_xlabel('Split-half reliability, r(odd games, even games)')
    ax.text(0.51, len(rows) - 0.45, 'usable ≥ 0.5', fontsize=8.5, color=S['ink2'], va='bottom')
    style_axes(ax, S); title(fig, S, st, 'Floor/ceiling isn’t a measurable trait', 'Player-level stability of each measure. Only the slope fails.'); save(fig, f'reliability_{st}.png', S)


def forest_chart(st, data, labels, name, ttl, xlabel, sub=None, note=None):
    keys = sorted(data, key=lambda k: data[k]['net'], reverse=True)
    S, fig, ax = setup(st, (6.4, 0.42 * len(keys) + 1.4)); fig.subplots_adjust(top=1 - 0.4 / (0.42 * len(keys) + 1.4))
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
    lab = {'usage': 'Usage/36  (FGA + 0.44 FTA + TOV)', 'ast': 'AST/36', 'fg3a': '3PA/36', 'fta': 'FTA/36', 'fg3p': '3P%  (shrunk)', 'dreb': 'DREB/36',
           'blk': 'BLK/36', 'stl': 'STL/36', 'oreb': 'OREB/36', 'tov': 'TOV/36'}
    forest_chart(st, d, lab, 'skills', 'Usage is a floor skill', r'$\gamma_{net} = \gamma_O - \gamma_D$   (pts/100 per SD skill × SD player quality)', 'Skill × player-quality interaction on stint margin, net of the additive model.')


def tracking(st):
    d = json.load(open(R / 'partE.json'))['tracking_gamma']
    lab = {'gravity': 'Gravity', 'shot_dq': 'Shot/pass DQ', 'cut_dq': 'Cut DQ', 'pass_dq': 'Pass-target DQ', 'respect': 'Respect'}
    forest_chart(st, d, lab, 'tracking', 'Tracking traits: no signal yet', r'$\gamma_{net} = \gamma_O - \gamma_D$   (pts/100 per SD trait × SD player quality)', 'Same model, tracking traits (2025-26). No γ excludes 0.')


def lineups(st):
    b2 = json.load(open(R / 'partB2.json')); oi, pr = b2['opponent_interaction'], b2['protocol']
    S = STYLES[st]; setup(st, (1, 1)); plt.close()
    fig = plt.figure(figsize=(9.2, 3.9)); gs = GridSpec(1, 4, width_ratios=[1, 0.05, 0.32, 1.05], wspace=0.08, figure=fig); fig.subplots_adjust(top=0.82)
    ax, cax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[3])
    sd = b2['z_sd']; z = np.linspace(-2.5, 2.5, 101); ZO, ZD = np.meshgrid(z, z)
    tot = oi['gO'] * ZO ** 2 + oi['gD'] * ZD ** 2 + oi['OxD'] * ZO * ZD; lim = np.abs(tot).max()
    cmap = sns.blend_palette([S['blue'], S['mid'], S['red']], as_cmap=True)
    im = ax.pcolormesh(ZO * sd, ZD * sd, tot, cmap=cmap, vmin=-lim, vmax=lim, shading='auto', rasterized=True)
    ax.contour(ZO * sd, ZD * sd, tot, levels=[0], colors=[S['ink2']], linewidths=0.8)
    cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=8.5)
    ax.set_xlabel(r'$Q_O$: offensive five, $\Sigma$ DUNCAN (pts/100)'); ax.set_ylabel(r'$Q_D$: defensive five, $\Sigma$ DUNCAN'); ax.set_title(r'Scoring: $\gamma_O z_O^2 + \gamma_D z_D^2 + \gamma_{OD} z_O z_D$', loc='left', fontsize=11, color=S['ink'])
    cb.set_label(r'$\Delta$ pts/100 vs additive', color=S['ink2'], fontsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    a = np.linspace(-2.5, 2.5, 101); k, (lo, hi) = pr['gO_minus_gD'], pr['ci']
    ax2.fill_between(a * sd, lo * a ** 2, hi * a ** 2, color=S['grey'], alpha=0.3, lw=0)
    ax2.plot(a * sd, k * a ** 2, color=S['ink'], lw=2); ax2.axhline(0, color=S['base'], lw=1)
    ax2.set_xlabel(r'$a$: own five, $\Sigma$ DUNCAN vs avg (opponent $b=0$)'); ax2.set_ylabel(r'$\Delta$ margin vs additive (pts/100)'); ax2.set_title(r'Margin: $(\gamma_O - \gamma_D)(a^2 - b^2)$', loc='left', fontsize=11, color=S['ink'])
    style_axes(ax2, S)
    if S['grid_axis']:
        ax2.grid(axis='both', color=S['grid'], lw=0.7)
    title(fig, S, st, 'Matchups change scoring, not margins', r'$\gamma_{OD} < 0$, but O×D cancels in the margin. Only $\gamma_O - \gamma_D$ survives; its 95% CI spans 0.'); save(fig, f'lineups_{st}.png', S)


def sheet(chart):
    imgs = [plt.imread(OUT / f'{chart}_{s}.png') for s in STYLES]
    fig, axes = plt.subplots(2, 2, figsize=(16, 16 * imgs[0].shape[0] / imgs[0].shape[1] * 1.08))
    for ax, im, s in zip(axes.ravel(), imgs, STYLES):
        ax.imshow(im); ax.axis('off'); ax.set_title(s, fontsize=13, color='#666666', loc='left', fontfamily='DejaVu Sans')
    fig.patch.set_facecolor('white'); fig.tight_layout(); fig.savefig(OUT / f'sheet_{chart}.png', dpi=110, facecolor='white'); plt.close(fig)


def all_sheet():
    C = ['reliability', 'skills', 'tracking', 'lineups']
    fig, axes = plt.subplots(4, 4, figsize=(28, 24), gridspec_kw=dict(height_ratios=[1, 1.35, 0.95, 0.85]))
    for i, c in enumerate(C):
        for j, s in enumerate(STYLES):
            ax = axes[i, j]; ax.imshow(plt.imread(OUT / f'{c}_{s}.png')); ax.axis('off')
            if i == 0:
                ax.set_title(s, fontsize=26, color='#444444', pad=14, fontfamily='DejaVu Sans')
    fig.patch.set_facecolor('white'); fig.tight_layout(); fig.savefig(OUT / 'all_styles.png', dpi=90, facecolor='white'); plt.close(fig)


if __name__ == '__main__':
    for st in STYLES:
        reliability(st); skills(st); tracking(st); lineups(st)
    for c in ('reliability', 'skills', 'tracking', 'lineups'):
        sheet(c)
    all_sheet()
    print('wrote', sorted(p.name for p in OUT.glob('*.png')))
