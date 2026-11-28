# -*- coding: utf-8 -*-
"""Figure fig_published_poiseuille: published R26 and R13 results for plane Poiseuille flow against exact solutions of the linear problem.

(a), (b)  Yang, Tang & Yang, Appl. Sci. 9, 2733 (2019), fig. 1: force-driven flow, velocity profiles at Kn = 0.1 and Kn = 0.5.
(c)       Gu & Emerson, J. Fluid Mech. 636 (2009), fig. 12(b): pressure-driven flow, maximum velocity against Kn.

Markers   published values: open black triangles R26, open green squares R13.
          (a), (b): all markers of the published figure (triangles placed at the centroid of their vertices, squares at the centre of their box);
          (c): points of the published polylines between Kn = 0.1 and 2, thinned from the right end so that neighbouring markers are at least
          0.07 decade apart (11 of 17 points; all points are listed in NUMBERS_1D.md).
Lines     exact solutions of the linear problem: solid blue, present R26 equations (as printed in Gu & Emerson 2009); dashed red, the same equations
          with the sign of the term 2RT dm_ijk/dx_k of the R_ij equation reversed; solid green, R13.

Data and solvers through NUMBERS_1D.py (same folder).   Run:  python -B fig_published_poiseuille.py   ->  fig_published_poiseuille.pdf, .png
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
from matplotlib.ticker import NullFormatter

style.apply()
LINE = dict(A=dict(color=style.C_PRESENT, ls='-'), B=dict(color=style.C_REVERSED, ls='--'), R13=dict(color=style.C_PRESENT_R13, ls='-'))
fig, axs = style.panels(1, 3, 2.62)

# (a), (b): velocity profiles of the force-driven flow
pub, _ = N1.yang_fig1(); yf = np.linspace(-0.5, 0.5, 401)
for ax, Kn, label, ylim in zip(axs[:2], (0.1, 0.5), 'ab', ((0.6, 3.6), (0.95, 1.85))):
    for m in ('R13', 'A', 'B'):
        y, u = N1.poiseuille_exact(Kn, m); ax.plot(yf, 100 * N1.bary(y, u, yf) / N1.S2, **LINE[m])
    ax.plot(pub[Kn]['R13'][0], 100 * pub[Kn]['R13'][1], **style.PUB_R13)
    ax.plot(pub[Kn]['R26'][0], 100 * pub[Kn]['R26'][1], **style.PUB_R26)
    ax.set_xlim(-0.55, 0.55); ax.set_ylim(*ylim); ax.set_xticks([-0.5, -0.25, 0.0, 0.25, 0.5]); ax.set_xticklabels([r'$-0.5$', '', r'$0$', '', r'$0.5$'])
    ax.set_xlabel(r'$y/L_0$'); ax.set_ylabel(r'$10^{2}\,u_x/(2RT_0)^{1/2}$'); style.finish(ax, label, loc=(0.075, 0.90))      # clear of the grid line at the wall

# (c): maximum velocity of the pressure-driven flow
g = N1.gu_fig12()['b']; Kn = g['Kn']; keep, last = [], None
for i in range(len(Kn) - 1, -1, -1):
    if 0.1 <= Kn[i] <= 2.05 and (last is None or np.log10(last / Kn[i]) >= 0.07): keep.append(i); last = Kn[i]
keep = np.array(sorted(keep)); kk = np.geomspace(0.09, 2.4, 80); ax = axs[2]
for m in ('R13', 'A', 'B'):
    ax.plot(kk, [N1.poiseuille_u_over_uo(k, m, 'u_max') for k in kk], **LINE[m])
ax.plot(Kn[keep], g['R13'][keep], **style.PUB_R13); ax.plot(Kn[keep], g['R26'][keep], **style.PUB_R26)
ax.set_xscale('log'); ax.set_xlim(0.1, 2.3); ax.set_ylim(0.7, 1.75); ax.set_xticks([0.1, 0.2, 0.5, 1.0, 2.0]); ax.set_xticklabels(['0.1', '0.2', '0.5', '1', '2']); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r'$Kn$'); ax.set_ylabel(r'$u_{\max}/u_o$'); style.finish(ax, 'c', loc=(0.05, 0.19))                             # empty corner, between two grid lines

# one legend below the row (filled column by column: first row R26, second row R13)
H = [Line2D([], [], label='published R26', **style.PUB_R26), Line2D([], [], label='published R13', **style.PUB_R13),
     Line2D([], [], label='present R26, exact', **LINE['A']), Line2D([], [], label='R13, exact', **LINE['R13']),
     Line2D([], [], label='R26 with reversed sign, exact', **LINE['B'])]
fig.legend(handles=H, loc='outside lower center', ncol=3, frameon=False, handlelength=2.6, columnspacing=2.0, borderaxespad=0.2)
style.save(fig, HERE / 'fig_published_poiseuille')
print('wrote', HERE / 'fig_published_poiseuille.pdf', '; points shown in (c): Kn =', ', '.join('%.3g' % N1.G12_NOMINAL[i] for i in keep))
