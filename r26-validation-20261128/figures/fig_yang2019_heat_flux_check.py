"""Heat flux on the centrelines of the lid-driven cavity of Yang, Tang & Yang (2019) at Kn = 0.1 (their fig. 7).
(a) q_x on the vertical centreline, (b) q_y on the horizontal centreline, (c) q_x within 0.1 L0 of the lid, (d) q_y within 0.1 L0 of the left wall.
Curves: published BGK discrete-velocity solution (line), published R26 (triangles) and R13 (squares), all vector data of the publisher PDF, every
point; present R26 on 48 x 48 and 64 x 64 (64 x 64: iterate with largest scaled residual 1.5e-5), lines through the nodal values (bilinear
interpolation to the centreline); present DSMC (160 x 160 cells, Maxwell molecules, lid speed five times larger, divided by 5; pool
DSMC_YANG_20261127/fetched_poolB, 57 blocks, 1.14e6 samples per cell).
DSMC line (owner, 28 Nov 2026: the line must be smooth): mean over the 8 cells (0.05 L0) across the centreline; along the centreline a centred
running mean over NC.FIGURE_RUNNING_MEAN_CELLS cells for the cells more than 0.05 L0 from both walls; the cells within 0.05 L0 of a wall are drawn as
sampled, so the wall layer is not smeared.  Band: half the difference of the two half-sample profiles processed in the same way.  The numbers of
NUMBERS_CAVITY use the per-cell values.  Data access and definitions: NUMBERS_CAVITY.py.

    python -B fig_yang2019_heat_flux_check.py   ->  fig_yang2019_heat_flux_check.pdf, .png   (this folder)
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import numpy as np
import style
import NUMBERS_CAVITY as NC
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

KN = 0.1; GRIDS = (48, 64); ZOOM = 0.1                        # width of the near-wall panels in L0
YLAB = {'qx': r'$10^{4}\,q_x/[\rho_0(2RT_0)^{3/2}]$', 'qy': r'$10^{4}\,q_y/[\rho_0(2RT_0)^{3/2}]$'}
XLAB = {'qx': r'$y/L_0$ (centred)', 'qy': r'$x/L_0$ (centred)'}
C_COARSE = plt.cm.Blues(0.62)                                 # coarser grid: lighter blue, dashed


def curves(q):
    """list of (x, 1e4 y, kind, 1e4 half-sample scatter or None) of everything drawn in a panel of quantity q"""
    P = NC.published(KN); D = NC.dsmc_profiles_for_figure(); out = []
    out.append((D[q][0], 1e4 * D[q][1], 'dsmc', 1e4 * D[q][2]))
    out.append((P['dvm'][q][0], 1e4 * P['dvm'][q][1], 'dvm', None))
    for n in GRIDS:
        S = NC.state(KN, n); s = NC.nodes(S, q); out.append((s, 1e4 * NC.profile(S, q, s), 'present%d' % n, None))
    out.append((P['r13'][q][0], 1e4 * P['r13'][q][1], 'r13', None)); out.append((P['r26'][q][0], 1e4 * P['r26'][q][1], 'r26', None))
    return out


def draw(ax, q):
    for x, y, kind, err in curves(q):
        if kind == 'dsmc':
            ax.fill_between(x, y - err, y + err, color=style.C_DSMC, alpha=0.25, lw=0, zorder=2); ax.plot(x, y, color=style.C_DSMC, lw=1.2, zorder=3)
        elif kind == 'dvm': ax.plot(x, y, color=style.C_KINETIC, lw=1.2, zorder=4)
        elif kind == 'present%d' % GRIDS[-1]: ax.plot(x, y, color=style.C_PRESENT, lw=1.3, zorder=5)
        elif kind.startswith('present'): ax.plot(x, y, color=C_COARSE, lw=1.1, ls=(0, (4, 2)), zorder=6)
        elif kind == 'r13': ax.plot(x, y, zorder=7, **style.PUB_R13)
        elif kind == 'r26': ax.plot(x, y, zorder=8, **style.PUB_R26)
    ax.set_xlabel(XLAB[q]); ax.set_ylabel(YLAB[q])


def window(ax, q, x0, x1, pad=0.07):
    """x-range [x0, x1] with y-limits fitted to what is drawn inside it"""
    lo, hi = np.inf, -np.inf
    for x, y, kind, err in curves(q):
        e = 0.0 if err is None else err; m = (x >= x0 - 1e-3) & (x <= x1 + 1e-3)
        ends = np.interp([x0, x1], x, y) if x[0] <= x0 and x[-1] >= x1 and kind not in ('r13', 'r26') else []
        v = np.concatenate([(y - e)[m], (y + e)[m], ends])
        if v.size: lo, hi = min(lo, v.min()), max(hi, v.max())
    d = hi - lo; ax.set_ylim(lo - pad * d, hi + pad * d); w = x1 - x0; ax.set_xlim(x0 - 0.05 * w, x1 + 0.05 * w)


style.apply(); NC.scripts_at_7pt(plt.rcParams['axes.labelsize'])
fig, axs = style.panels(2, 2, 4.85)
draw(axs[0, 0], 'qx'); draw(axs[0, 1], 'qy'); draw(axs[1, 0], 'qx'); draw(axs[1, 1], 'qy')
for ax in axs[0]: ax.set_xlim(-0.55, 0.55); ax.xaxis.set_major_locator(MultipleLocator(0.25))
window(axs[1, 0], 'qx', 0.5 - ZOOM, 0.5); window(axs[1, 1], 'qy', -0.5, -0.5 + ZOOM)
for ax in axs[1]: ax.xaxis.set_major_locator(MultipleLocator(0.02))
style.finish(axs[0, 0], 'a'); style.finish(axs[0, 1], 'b'); style.finish(axs[1, 0], 'c', loc=(0.04, 0.10)); style.finish(axs[1, 1], 'd', loc=(0.86, 0.90))
handles = [Line2D([], [], color=style.C_KINETIC, lw=1.2), Line2D([], [], **style.PUB_R26), Line2D([], [], **style.PUB_R13),
           (Patch(facecolor=style.C_DSMC, alpha=0.25, lw=0), Line2D([], [], color=style.C_DSMC, lw=1.2)),
           Line2D([], [], color=C_COARSE, lw=1.1, ls=(0, (4, 2))), Line2D([], [], color=style.C_PRESENT, lw=1.3)]
labels = ['published DVM (BGK)', 'published R26', 'published R13', 'present DSMC',
          r'present R26, $%d\times%d$' % (GRIDS[0], GRIDS[0]), r'present R26, $%d\times%d$' % (GRIDS[1], GRIDS[1])]
fig.legend(handles, labels, loc='outside lower center', ncols=3, frameon=False, handlelength=2.6, columnspacing=1.8, borderaxespad=0.2)
style.save(fig, HERE / 'fig_yang2019_heat_flux_check'); plt.close(fig)
print('written', HERE / 'fig_yang2019_heat_flux_check.pdf', '; DSMC running mean over', NC.FIGURE_RUNNING_MEAN_CELLS, 'cells beyond', NC.FIGURE_KEEP, 'L0 from the walls')
