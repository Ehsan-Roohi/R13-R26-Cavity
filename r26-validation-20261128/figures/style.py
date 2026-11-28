"""Shared style of the validation-appendix figures (28 Nov 2026).  Same settings as YANG_GRID_20261126/fig_yang_grid_final.py, which drew the two
validation figures already in the manuscript.  Import this module in every figure script of this folder:

    import style; style.apply(); fig, axs = style.panels(nrows, ncols, height)

Rules (owner): printed width 5.3 in; at most three panels per row; lettering 7 pt or more at print size; RGB colours; vector PDF (fonttype 42);
no plot titles; no text inside the axes other than the panel label (a), (b), ...; legends must not cover data (use an empty corner or an empty grid cell);
no bar charts; axis labels and units as in the existing manuscript figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WIDTH = 5.3
RC = {'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 9, 'xtick.labelsize': 8,
      'ytick.labelsize': 8, 'legend.fontsize': 7, 'axes.linewidth': 0.8, 'lines.linewidth': 1.2, 'xtick.direction': 'in', 'ytick.direction': 'in',
      'xtick.top': True, 'ytick.right': True, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'}
GRID = dict(color='#D7DEE8', lw=0.6)

# one meaning per colour and marker in all figures of the appendix
C_PRESENT = '#08306B'      # present R26 (equations as used in the paper): solid dark blue; coarser grids lighter blues, dashed
C_PRESENT_R13 = '#2E7D32'  # exact / present R13: solid green
C_REVERSED = '#C1272D'     # R26 with the sign of the term 2RT dm_ijk/dx_k reversed: dashed red
C_KINETIC = '#555555'      # published kinetic solution (DVM): solid grey line
C_DSMC = '#E07B00'         # DSMC: orange (line with band, or filled circles)
PUB_R26 = dict(ls='none', marker='^', ms=4.0, mfc='white', mec='black', mew=0.8)   # published R26: open black triangles
PUB_R13 = dict(ls='none', marker='s', ms=3.6, mfc='white', mec='#2E7D32', mew=0.8)  # published R13: open green squares
PUB_DSMC = dict(ls='none', marker='o', ms=3.4, mfc='#E07B00', mec='#E07B00', mew=0.6)  # published DSMC: filled orange circles


def apply():
    plt.rcParams.update(RC)


def panels(nrows, ncols, height, **kw):
    assert ncols <= 3
    fig, axs = plt.subplots(nrows, ncols, figsize=(WIDTH, height), constrained_layout=True, **kw)
    return fig, axs


def finish(ax, label, loc=(0.04, 0.90)):
    """background grid and bold panel label, as in the existing figures"""
    ax.grid(True, **GRID); ax.set_axisbelow(True)
    ax.text(loc[0], loc[1], '(%s)' % label, transform=ax.transAxes, fontweight='bold', fontsize=9, va='center')


def save(fig, path_without_suffix):
    fig.savefig(str(path_without_suffix) + '.pdf'); fig.savefig(str(path_without_suffix) + '.png', dpi=300)
