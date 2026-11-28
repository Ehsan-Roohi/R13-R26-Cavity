"""Velocity on the centrelines of the lid-driven cavity of Yang, Tang & Yang (2019).
(a) u_x on the vertical centreline and (b) u_y on the horizontal centreline at Kn = 0.1 (their fig. 7): present R26 on 48 x 48 and 64 x 64
(64 x 64: iterate with largest scaled residual 1.5e-5); (c), (d) the same at Kn = 0.01 (their fig. 5): present R26 on 76 x 76 and 90 x 90.
Published R26 (triangles) and published BGK discrete-velocity solution (line): vector data of the publisher PDF, every point.  The present R26 lines
join the nodal values (bilinear interpolation to the centreline); nothing is smoothed or dropped.  Data access and definitions: NUMBERS_CAVITY.py.

    python -B fig_yang2019_velocity_validation.py   ->  fig_yang2019_velocity_validation.pdf, .png   (this folder)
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
from matplotlib.ticker import MultipleLocator

ROWS = [(0.1, (48, 64)), (0.01, (76, 90))]                    # Knudsen number, (coarser grid, finer grid)
YLAB = {'ux': r'$u_x/(2RT_0)^{1/2}$', 'uy': r'$u_y/(2RT_0)^{1/2}$'}
XLAB = {'ux': r'$y/L_0$ (centred)', 'uy': r'$x/L_0$ (centred)'}
C_COARSE = plt.cm.Blues(0.62)                                 # coarser grid: lighter blue, dashed

style.apply(); NC.scripts_at_7pt(plt.rcParams['axes.labelsize'])
fig, axs = style.panels(2, 2, 4.5)
for row, (kn, grids) in zip(axs, ROWS):
    P = NC.published(kn)
    for ax, q in zip(row, ('ux', 'uy')):
        ax.plot(P['dvm'][q][0], P['dvm'][q][1], color=style.C_KINETIC, lw=1.2, zorder=4, label='published DVM (BGK)')
        S = NC.state(kn, grids[1]); s = NC.nodes(S, q)
        ax.plot(s, NC.profile(S, q, s), color=style.C_PRESENT, lw=1.3, zorder=5, label=r'present R26, $%d\times%d$' % (grids[1], grids[1]))
        S = NC.state(kn, grids[0]); s = NC.nodes(S, q)
        ax.plot(s, NC.profile(S, q, s), color=C_COARSE, lw=1.1, ls=(0, (4, 2)), zorder=6, label=r'present R26, $%d\times%d$' % (grids[0], grids[0]))
        ax.plot(P['r26'][q][0], P['r26'][q][1], zorder=8, label='published R26', **style.PUB_R26)
        ax.set_xlabel(XLAB[q]); ax.set_ylabel(YLAB[q]); ax.set_xlim(-0.55, 0.55); ax.xaxis.set_major_locator(MultipleLocator(0.25))
    h, l = row[0].get_legend_handles_labels(); order = [0, 3, 2, 1]                    # the grids differ between the rows: one legend per row, in the empty part of the left panel
    row[0].legend([h[i] for i in order], [l[i] for i in order], loc='upper left', bbox_to_anchor=(0.0, 0.83), frameon=False, handlelength=2.6, borderaxespad=0.4)
style.finish(axs[0, 0], 'a'); style.finish(axs[0, 1], 'b', loc=(0.04, 0.10)); style.finish(axs[1, 0], 'c'); style.finish(axs[1, 1], 'd', loc=(0.04, 0.10))
style.save(fig, HERE / 'fig_yang2019_velocity_validation'); plt.close(fig)
print('written', HERE / 'fig_yang2019_velocity_validation.pdf')
