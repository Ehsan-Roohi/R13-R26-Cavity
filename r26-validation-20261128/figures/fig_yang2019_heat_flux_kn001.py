"""Heat flux on the centrelines of the lid-driven cavity of Yang, Tang & Yang (2019) at Kn = 0.01 (their fig. 5).
(a) q_x on the vertical centreline, (b) q_y on the horizontal centreline; (c) q_x within 0.05 L0 of the lid, (d) q_y within 0.05 L0 of the left wall.
Curves: published BGK discrete-velocity solution (line), published R26 (triangles) and R13 (squares), all vector data of the publisher PDF; present R26
on 64 x 64, 76 x 76 and 90 x 90 (all converged).
The ordinate of (a) and (b) is limited (YLIM, x 1e-4) so that the interior, where the heat flux is of order 0.1e-4, can be read.  The wall layers that
leave these ranges, below the lid in (a) (down to -1.64e-4) and at the left wall in (b) (up to 0.39e-4), are drawn completely in (c) and (d); the lower
limit of (b) is taken at -0.43 so that the right-wall node (-0.40e-4) stays inside (b).  The script checks that every published point is inside (a), (b)
or inside (c), (d).  Nothing is smoothed or removed from the data.  Data access and definitions: NUMBERS_CAVITY.py.

    python -B fig_yang2019_heat_flux_kn001.py   ->  fig_yang2019_heat_flux_kn001.pdf, .png   (this folder)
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
from matplotlib.ticker import MultipleLocator

KN = 0.01; GRIDS = (64, 76, 90); ZOOM = 0.05                  # width of the near-wall panels in L0
YLIM = {'qx': (-0.3, 0.3), 'qy': (-0.43, 0.3)}                # ordinate range of the full-centreline panels (a), (b), heat flux x 1e4
YLAB = {'qx': r'$10^{4}\,q_x/[\rho_0(2RT_0)^{3/2}]$', 'qy': r'$10^{4}\,q_y/[\rho_0(2RT_0)^{3/2}]$'}
XLAB = {'qx': r'$y/L_0$ (centred)', 'qy': r'$x/L_0$ (centred)'}
LINE = {64: dict(color=plt.cm.Blues(0.50), lw=1.1, ls=(0, (1.6, 1.2))), 76: dict(color=plt.cm.Blues(0.72), lw=1.1, ls=(0, (4, 2))),
        90: dict(color=style.C_PRESENT, lw=1.3)}             # coarser grids: lighter blues, dashed
WINDOW = {'qx': (0.5 - ZOOM, 0.5), 'qy': (-0.5, -0.5 + ZOOM)}  # near-wall panels: below the lid, at the left wall


def curves(q):
    """list of (x, 1e4 y, kind) of everything drawn in a panel of quantity q"""
    P = NC.published(KN); out = [(P['dvm'][q][0], 1e4 * P['dvm'][q][1], 'dvm')]
    for n in GRIDS:
        S = NC.state(KN, n); s = NC.nodes(S, q); out.append((s, 1e4 * NC.profile(S, q, s), n))
    out.append((P['r13'][q][0], 1e4 * P['r13'][q][1], 'r13')); out.append((P['r26'][q][0], 1e4 * P['r26'][q][1], 'r26'))
    return out


def draw(ax, q):
    for x, y, kind in curves(q):
        if kind == 'dvm': ax.plot(x, y, color=style.C_KINETIC, lw=1.2, zorder=4)
        elif kind == GRIDS[-1]: ax.plot(x, y, zorder=5, **LINE[kind])
        elif kind in GRIDS: ax.plot(x, y, zorder=6, **LINE[kind])
        elif kind == 'r13': ax.plot(x, y, zorder=7, **style.PUB_R13)
        elif kind == 'r26': ax.plot(x, y, zorder=8, **style.PUB_R26)
    ax.set_xlabel(XLAB[q]); ax.set_ylabel(YLAB[q])


def window(ax, q, pad=0.07):
    """near-wall x-range with y-limits fitted to what is drawn inside it"""
    x0, x1 = WINDOW[q]; lo, hi = np.inf, -np.inf
    for x, y, kind in curves(q):
        m = (x >= x0 - 1e-3) & (x <= x1 + 1e-3); ends = np.interp([x0, x1], x, y) if kind not in ('r13', 'r26') else []
        v = np.concatenate([y[m], ends])
        if v.size: lo, hi = min(lo, v.min()), max(hi, v.max())
    d = hi - lo; ax.set_ylim(lo - pad * d, hi + pad * d); w = x1 - x0; ax.set_xlim(x0 - 0.05 * w, x1 + 0.05 * w)


for q in ('qx', 'qy'):                                        # every published point is inside the full panel or inside the near-wall panel
    for x, y, kind in curves(q):
        if kind in ('dvm', 'r13', 'r26'):
            assert all((YLIM[q][0] <= b <= YLIM[q][1]) or (WINDOW[q][0] - 1e-3 <= a <= WINDOW[q][1] + 1e-3) for a, b in zip(x, y)), (q, kind)
style.apply(); NC.scripts_at_7pt(plt.rcParams['axes.labelsize'])
fig, axs = style.panels(2, 2, 4.85)
draw(axs[0, 0], 'qx'); draw(axs[0, 1], 'qy'); draw(axs[1, 0], 'qx'); draw(axs[1, 1], 'qy')
for ax, q in zip(axs[0], ('qx', 'qy')): ax.set_xlim(-0.55, 0.55); ax.set_ylim(*YLIM[q]); ax.xaxis.set_major_locator(MultipleLocator(0.25)); ax.yaxis.set_major_locator(MultipleLocator(0.1))
window(axs[1, 0], 'qx'); window(axs[1, 1], 'qy')
for ax in axs[1]: ax.xaxis.set_major_locator(MultipleLocator(0.01))
style.finish(axs[0, 0], 'a'); style.finish(axs[0, 1], 'b', loc=(0.86, 0.90)); style.finish(axs[1, 0], 'c', loc=(0.04, 0.10)); style.finish(axs[1, 1], 'd', loc=(0.86, 0.90))
handles = [Line2D([], [], color=style.C_KINETIC, lw=1.2), Line2D([], [], **style.PUB_R26), Line2D([], [], **style.PUB_R13)] + [Line2D([], [], **LINE[n]) for n in GRIDS]
labels = ['published DVM (BGK)', 'published R26', 'published R13'] + [r'present R26, $%d\times%d$' % (n, n) for n in GRIDS]
fig.legend(handles, labels, loc='outside lower center', ncols=3, frameon=False, handlelength=2.6, columnspacing=1.8, borderaxespad=0.2)
style.save(fig, HERE / 'fig_yang2019_heat_flux_kn001'); plt.close(fig)
print('written', HERE / 'fig_yang2019_heat_flux_kn001.pdf')
