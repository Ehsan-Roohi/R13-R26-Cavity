# -*- coding: utf-8 -*-
"""Figure fig_published_couette: tangential heat flux in plane Couette flow (wall speed 50 m/s, argon, T_w = 273 K) at (a) Kn = 0.1, (b) Kn = 0.5, (c) Kn = 1.

Abscissa  distance from the wall in units of the gap, y/H + 1/2 (y from the mid-plane as in Gu & Emerson 2009); half of the gap is shown, the fields being
          antisymmetric about the mid-plane.
Ordinate  |q_x| / |q_y(wall)|, each data set divided by its own normal heat flux at the wall:
          published R26 (open black triangles): curves q_x and q_y of Gu & Emerson (2009) fig. 3, mean of the two half gaps; the published curve is a
              polyline of 177 to 195 points and is shown at the wall and at the positions of the DSMC markers left out (15 points);
          published DSMC (filled orange circles): circles (q_x) and squares (q_y) of the same figure, mean of the two half gaps, divided by |q_y| at the
              markers next to the wall (0.001 H from it); every second marker is shown, starting with the one next to the wall (14 of 29);
          solid blue: nonlinear solution of the present R26 equations (as printed in Gu & Emerson 2009), q_x and q_y(wall) of the same solution;
          dashed red: nonlinear solution of the same equations with the sign of the term 2RT dm_ijk/dx_k of the R_ij equation reversed.
Nonlinear solutions: independent_check/nl_solutions of YANG_CLOSURE_ID_20261128 (Chebyshev collocation, N = 60, 28, 24), read through NUMBERS_1D.py.

Run:  python -B fig_published_couette.py   ->  fig_published_couette.pdf, .png
"""
import sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import style
import NUMBERS_1D as N1
from matplotlib.lines import Line2D

style.apply()
LINE = dict(A=dict(color=style.C_PRESENT, ls='-'), B=dict(color=style.C_REVERSED, ls='--'))
fig, axs = style.panels(1, 3, 2.42, sharey=True)
eta = np.linspace(-0.5, 0.0, 401); shown = {}
for ax, Kn, label in zip(axs, (0.1, 0.5, 1.0), 'abc'):
    p = N1.couette_published(Kn); ds = N1.couette_dsmc(Kn)
    for ver in 'AB':
        nl = N1.couette_nonlinear(Kn, ver, eta); ax.plot(nl['d'], nl['ratio'], **LINE[ver])
    kd = np.arange(0, len(ds['d']) - 1, 2)                        # DSMC: every second marker, starting with the one next to the wall
    dt = np.r_[0.0, ds['d'][kd + 1]]                              # published curve: at the wall and at the positions of the DSMC markers left out
    ax.plot(ds['d'][kd], ds['ratio'][kd], **style.PUB_DSMC)
    ax.plot(dt, np.interp(dt, p['d'], p['ratio']), **style.PUB_R26)
    ax.set_xlim(-0.02, 0.52); ax.set_xticks([0.0, 0.25, 0.5]); ax.set_xticklabels([r'$0$', r'$0.25$', r'$0.5$']); ax.set_xlabel(r'$y/H+1/2$')
    style.finish(ax, label, loc=(0.80, 0.90)); shown[Kn] = (len(kd), len(ds['d']), len(dt))
axs[0].set_ylim(-0.07, 1.85); axs[0].set_yticks([0.0, 0.5, 1.0, 1.5]); axs[0].set_ylabel(r'$|q_x|\,/\,|q_y(\mathrm{wall})|$')

H = [Line2D([], [], label='published R26', **style.PUB_R26), Line2D([], [], label='published DSMC', **style.PUB_DSMC),
     Line2D([], [], label='present R26', **LINE['A']), Line2D([], [], label='R26 with reversed sign', **LINE['B'])]
fig.legend(handles=H, loc='outside lower center', ncol=4, frameon=False, handlelength=2.6, columnspacing=1.8, borderaxespad=0.2)
style.save(fig, HERE / 'fig_published_couette')
print('wrote', HERE / 'fig_published_couette.pdf', '; markers shown (DSMC shown, DSMC folded, published R26):', shown)
