"""A-priori test of the gradient closures of the R26 equations in the DSMC of the cavity at Kn = 0.1: (a) psi_xyy, (b) Omega_x, (c) phi_xyyy on the
vertical centreline against the distance from the lid in mean free paths (lambda = Kn L0 = 0.1 L0).
Orange: the moment taken directly from the DSMC (band = half the difference of the two half-samples).  Blue: its gradient closure evaluated from the
DSMC fields (linear parts of the closures of Gu & Emerson 2009; band = the same half-sample scatter):
   psi_ijk = -(27 mu/(7 Y1)) d(R_<ij/rho)/dx_k>,  Omega_i = -(7/3) mu d(Delta/rho)/dx_i - 4 mu d(R_ij/rho)/dx_j,  phi_ijkl = -(4 mu/C1) d(m_<ijk/rho)/dx_l>.
Units rho0 = 1, R T_w = 1, L0 = 1; the DSMC run as sampled (Maxwell molecules, 160 x 160 cells, lid speed 0.2098 (R T_w)^(1/2), five times that of
Yang et al.; pool DSMC_YANG_20261127/fetched_poolB, 57 blocks); no scaling.  Evaluation: NUMBERS_CAVITY.closure_test (the method of
YANG_CLOSURE_ID_20261128/dsmc_closure_vs_wall_distance.py, reproduced to round-off on the first pool).
Drawing: one point per DSMC cell.  With NC.CLOSURE_FIGURE_RUNNING_MEAN_CELLS > 1 the curves (and the half-sample profiles of the bands) get a centred
running mean over that many cells for the cells more than 0.5 mean free paths (0.05 L0) from the lid; the cells nearer the lid are drawn as evaluated.
The band table of NUMBERS_CAVITY uses the per-cell values.

    python -B fig_closure_wall_distance.py   ->  fig_closure_wall_distance.pdf, .png   (this folder)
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

NAMES = [('psi_xyy', r'$10^{3}\,\psi_{xyy}$'), ('Omega_x', r'$10^{3}\,\Omega_x$'), ('phi_xyyy', r'$10^{3}\,\phi_{xyyy}$')]
DMAX = 4.0                                                    # mean free paths

d, C = NC.closure_for_figure(); sel = d <= DMAX
style.apply(); NC.scripts_at_7pt(plt.rcParams['axes.labelsize'])
fig, axs = style.panels(1, 3, 2.25)
for ax, (name, lab), tag in zip(axs, NAMES, 'abc'):
    a, c, ea, ec = (1e3 * C[name][k][sel] for k in ('dsmc', 'closure', 'dsmc_scatter', 'closure_scatter')); x = d[sel]
    ax.axhline(0.0, color='0.55', lw=0.6, zorder=1)
    ax.fill_between(x, c - ec, c + ec, color=style.C_PRESENT, alpha=0.18, lw=0, zorder=2); ax.plot(x, c, color=style.C_PRESENT, lw=1.2, zorder=4)
    ax.fill_between(x, a - ea, a + ea, color=style.C_DSMC, alpha=0.30, lw=0, zorder=3); ax.plot(x, a, color=style.C_DSMC, lw=1.2, zorder=5)
    ax.set_xlim(0.0, DMAX); ax.xaxis.set_major_locator(MultipleLocator(1.0)); ax.set_ylabel(lab, labelpad=1.5)
    style.finish(ax, tag, loc=(0.76, 0.90))
axs[1].set_xlabel(r'distance from the lid / $\lambda$')        # one label for the three panels, under the middle one (the legend goes below it)
handles = [(Patch(facecolor=style.C_DSMC, alpha=0.30, lw=0), Line2D([], [], color=style.C_DSMC, lw=1.2)),
           (Patch(facecolor=style.C_PRESENT, alpha=0.18, lw=0), Line2D([], [], color=style.C_PRESENT, lw=1.2))]
fig.legend(handles, ['DSMC moment', 'gradient closure evaluated from the DSMC fields'], loc='outside lower center', ncols=2, frameon=False, handlelength=2.6, columnspacing=2.0, borderaxespad=0.2)
style.save(fig, HERE / 'fig_closure_wall_distance'); plt.close(fig)
print('written', HERE / 'fig_closure_wall_distance.pdf', '; running mean over', NC.CLOSURE_FIGURE_RUNNING_MEAN_CELLS, 'cells beyond 0.5 mean free paths (0: none)')
