# -*- coding: utf-8 -*-
"""One-dimensional benchmarks of the validation appendix (28 Nov 2026): data functions and the table of numbers.

    python -B NUMBERS_1D.py        writes NUMBERS_1D.json and NUMBERS_1D.md into this folder

fig_published_poiseuille.py and fig_published_couette.py import the data functions of this module, so that the figures and the
table rest on the same data.  The source folder YANG_CLOSURE_ID_20261128 is only read and imported; nothing is written there.

Models
  A    R26 equations as printed in Gu & Emerson, J. Fluid Mech. 636 (2009), which are the equations of the manuscript
  B    the same equations with the sign of the term 2RT dm_ijk/dx_k of the R_ij equation reversed
  R13  regularised 13-moment equations with the wall relations as stated by Gu & Emerson (2009) (without psi, Omega)

Published data (vector artwork of the publisher PDF files, extracted by the scripts of the source folder)
  Yang, Tang & Yang, Appl. Sci. 9, 2733 (2019), fig. 1    force-driven Poiseuille flow, velocity profiles, markers
  Gu & Emerson (2009), fig. 12                             pressure-driven Poiseuille flow, slip and maximum velocity against Kn
  Gu & Emerson (2009), figs 1 and 3                        plane Couette flow, velocity and heat-flux profiles; DSMC markers

Solvers (source folder)
  poiseuille_general.py    exact solution of the linear force-driven Poiseuille problem (Chebyshev collocation), R26 and R13
  couette_general.py       exact solution of the linear Couette problem, R26
  independent_check/       nl1d.py: nonlinear 1-D Chebyshev solver; nl_solutions/: stored nonlinear Couette solutions;
                           r26lin.py: linear Couette solution by exponential modes (second implementation)
"""
import contextlib, io, json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / 'YANG_CLOSURE_ID_20261128'
IC = SRC / 'independent_check'
for _p in (SRC, SRC / 'yang2019_fig1', SRC / 'gu2009_fig3', IC):
    if str(_p) not in sys.path: sys.path.append(str(_p))
with contextlib.redirect_stdout(io.StringIO()):
    import poiseuille_general as PG          # solve, solve_r13, nsf
    import couette_general as CG             # solve
import figdata as FD                         # Gu & Emerson (2009) figs 1, 3, 5: curves from the vector paths, calibration from the tick marks
import extract_fig3 as E3                    # second extraction of fig. 3 (fixed calibration), used as a cross-check
import extract_dsmc as EDS                   # DSMC markers of fig. 3
import nl1d as NL                            # nonlinear solver (interpolation, residual)
import r26lin as RL                          # linear Couette solution by exponential modes

S2 = np.sqrt(2.0)
G_YANG = 0.02                                # Yang et al.: g L0/(2RT0) = 0.01, i.e. g = 0.02 in units RT0/L0
KN_YANG = (0.1, 0.5, 1.0)
KN_COUETTE = (0.1, 0.25, 0.5, 0.75, 1.0)
NRES = {0.1: 60, 0.25: 40, 0.5: 28, 0.75: 24, 1.0: 24}      # Chebyshev degree of the stored nonlinear solutions
R_GAS, T_WALL, U_WALL = 208.0, 273.0, 50.0                  # Gu & Emerson (2009), section 6: argon, R = 208 J/(kg K), T_w = 273 K, u_w = 50 m/s
EPS = U_WALL / np.sqrt(R_GAS * T_WALL)                      # u_w / sqrt(R T_w)
BKW = {'A': dict(b2m=1.0), 'B': dict(b2m=-1.0)}


def bary(yn, v, y):
    """Barycentric interpolation of nodal values on Chebyshev points of the second kind (exact for the collocation polynomial)."""
    n = len(yn) - 1; w = np.ones(n + 1); w[0] = w[-1] = 0.5; w = w * (-1.0) ** np.arange(n + 1)
    y = np.atleast_1d(np.asarray(y, dtype=float)); out = np.empty(y.shape)
    for k, yy in enumerate(y):
        d = yy - yn; j = int(np.argmin(np.abs(d)))
        out[k] = v[j] if abs(d[j]) < 1e-14 else np.sum(w * v / d) / np.sum(w / d)
    return out


def pts(sub):
    return np.array([p for p in sub if isinstance(p, (list, tuple)) and len(p) == 2 and not isinstance(p[0], str)], dtype=float)


def lattice_step(values, lo, hi, n=4001):
    """Step of the coordinate lattice of a vector drawing: the step s in [lo, hi] for which the coordinates are most nearly congruent modulo s
    (largest |mean exp(2 pi i v/s)|, returned as second value; 1 for a perfect lattice).  lo must exceed half the step."""
    v = np.unique(np.round(np.asarray(values, dtype=float), 6)); v = v[::len(v) // 300 + 1]; s = np.linspace(lo, hi, n)
    c = np.abs(np.exp(2j * np.pi * v[:, None] / s[None, :]).mean(axis=0)); j = int(np.argmax(c))
    return float(s[j]), float(c[j])


# ---------------------------------------------------------------------------------------------------------------------------------
# force-driven Poiseuille flow: Yang, Tang & Yang (2019), fig. 1
# ---------------------------------------------------------------------------------------------------------------------------------
def poiseuille_exact(Kn, model, g=G_YANG, n=96):
    """Exact linear solution.  Returns the Chebyshev nodes y/L0 (from +1/2 to -1/2) and u_x in units sqrt(RT0)."""
    r = PG.solve_r13(Kn, g=g, w=0.0, n=n) if model == 'R13' else PG.solve(Kn, g=g, n=n, **BKW[model])
    return r['y'], r['u']


def yang_fig1():
    """Markers of Yang et al. (2019) fig. 1 for Kn = 0.1, 0.5, 1: {Kn: {'R26': (y, u), 'R26_box': (y, u), 'R13': (y, u), 'NSF': (y, u), 'DVM': (y, u)}},
    y = y/L0, u = u_x/sqrt(2RT0).  Triangles (R26) are anchored at the centroid of the vertices ('R26') or at the centre of the bounding box
    ('R26_box', for the sensitivity); squares and circles at the centre of the box.  The legend marker of each panel (not on the grid
    y = -0.5 + 0.02 k) is dropped.  Second return value: calibration records."""
    keep = np.savetxt; np.savetxt = lambda *a, **k: None       # extract_fig1 rewrites its CSV files when imported: suppressed, the source folder stays untouched
    try:
        import extract_fig1 as X
    finally:
        np.savetxt = keep
    out, cal = {}, {}
    vert = np.vstack([X.allpts(p) for p in X.P if X.col(p) in (X.BLUE, X.GREEN, X.ORANGE) and len(X.allpts(p)) in (4, 5, 13)])
    step, coh = lattice_step(vert[:, 1], 0.04, 0.2)
    for name, rec in X.out.items():
        Kn = rec['Kn']
        if Kn not in KN_YANG: continue
        def clean(m, colu):
            k = np.abs(m[:, 0] / 0.02 - np.round(m[:, 0] / 0.02)) < 0.08; return m[k, 0], m[k, colu]
        out[Kn] = dict(R26=clean(rec['R26'], 1), R26_box=clean(rec['R26'], 2), R13=clean(rec['R13'], 2), NSF=clean(rec['NSF'], 2), DVM=(rec['DVM'][:, 0], rec['DVM'][:, 1]))
        ax = np.polyfit(rec['xticks'], [-0.4, -0.2, 0.0, 0.2, 0.4], 1); ay = np.polyfit(rec['yticks'], rec['ylabels'], 1)
        cal[Kn] = dict(panel=name, page_units_per_unit_y=float(1 / ax[0]), page_units_per_unit_u=float(1 / ay[0]),
                       tick_fit_residual_y=float(np.abs(np.polyval(ax, rec['xticks']) - np.array([-0.4, -0.2, 0.0, 0.2, 0.4])).max()),
                       tick_fit_residual_u=float(np.abs(np.polyval(ay, rec['yticks']) - np.array(rec['ylabels'])).max()),
                       lattice_step_page_units=step, lattice_coherence=coh, lattice_step_u=float(step * ay[0]))
    return out, cal


def numbers_yang():
    pub, cal = yang_fig1(); out = dict(calibration={str(k): v for k, v in cal.items()}, axis_check_NSF={}, Kn={})
    for Kn in KN_YANG:
        P = pub[Kn]
        # axis check: NSF circles against the exact Navier-Stokes solution with first-order slip
        yn, un = P['NSF']; ex = PG.nsf(Kn, g=G_YANG, y=yn)[1] / S2; d = ex - un; uc = float(np.interp(0.0, yn, un))
        out['axis_check_NSF'][str(Kn)] = dict(n_markers=int(len(yn)), max_abs_difference=float(np.abs(d).max()), rms_difference=float(np.sqrt(np.mean(d ** 2))), mean_difference_exact_minus_markers=float(d.mean()),
                                              centre_velocity_markers=uc, max_over_centre=float(np.abs(d).max() / uc), rms_over_centre=float(np.sqrt(np.mean(d ** 2)) / uc))
        rec = dict(published={}, exact={}, difference={})
        sol = {m: poiseuille_exact(Kn, m) for m in ('A', 'B', 'R13')}; sol64 = {m: poiseuille_exact(Kn, m, n=64) for m in sol}; sol128 = {m: poiseuille_exact(Kn, m, n=128) for m in sol}
        yf = np.linspace(-0.5, 0.5, 2001)
        for m, (y, u) in sol.items():
            rec['exact'][m] = dict(wall=float(u[0] / S2), centre=float(bary(y, u, [0.0])[0] / S2),
                                   max_profile_change_n64_to_n96=float(np.abs(bary(*sol64[m], yf) - bary(y, u, yf)).max() / S2), max_profile_change_n96_to_n128=float(np.abs(bary(*sol128[m], yf) - bary(y, u, yf)).max() / S2))
        for key, models in (('R26', ('A', 'B')), ('R13', ('R13',))):
            ym, um = P[key]; wallm = np.abs(np.abs(ym) - 0.5) < 2e-3; pc = float(np.interp(0.0, ym, um)); j = int(np.argmin(np.abs(ym))); i2 = int(np.searchsorted(ym, 0.0)); i1 = i2 - 1
            rec['published'][key] = dict(n_markers=int(len(ym)), wall=float(um[wallm].mean()), wall_markers_y=[float(v) for v in ym[wallm]], wall_markers_u=[float(v) for v in um[wallm]],
                                         centre_interpolated=pc, centre_interpolated_between_y=[float(ym[i1]), float(ym[i2])], marker_nearest_centre=dict(y=float(ym[j]), u=float(um[j])))
            for m in models:
                y, u = sol[m]; v = bary(y, u, ym) / S2; dv = v - um; vl = np.interp(ym, y[::-1], u[::-1]) / S2      # vl: linear interpolation between the Chebyshev nodes, as in poiseuille_vs_yang_fig1.py
                e = dict(rms_over_published_centre=float(np.sqrt(np.mean(dv ** 2)) / pc), max_abs_over_published_centre=float(np.abs(dv).max() / pc), mean_exact_minus_published_over_centre=float(dv.mean() / pc),
                         rms_after_removing_the_mean_over_centre=float(dv.std() / pc), rms_source_script_linear_interpolation=float(np.sqrt(np.mean((vl - um) ** 2)) / pc),
                         wall_exact_over_published_minus_1=float(u[0] / S2 / um[wallm].mean() - 1), centre_same_interpolation=float(np.interp(0.0, ym, v)),
                         centre_same_interpolation_over_published_minus_1=float(np.interp(0.0, ym, v) / pc - 1), exact_at_marker_nearest_centre=float(v[j]), at_marker_nearest_centre_over_published_minus_1=float(v[j] / um[j] - 1))
                if key == 'R26':
                    yb, ub = P['R26_box']; e['rms_with_box_centre_anchoring_of_triangles'] = float(np.sqrt(np.mean((bary(y, u, yb) / S2 - ub) ** 2)) / np.interp(0.0, yb, ub))
                    rec['published'][key]['box_centre_minus_centroid_over_centre'] = float(np.mean(ub - um) / pc)
                rec['difference'][m] = e
        out['Kn'][str(Kn)] = rec
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# pressure-driven Poiseuille flow: Gu & Emerson (2009), fig. 12
# ---------------------------------------------------------------------------------------------------------------------------------
G12_MAJOR = np.array([0.06, 0.1, 0.3, 0.6, 1.0, 3.0])                                                      # labelled ticks of the Kn axis
G12_MINOR = np.concatenate([np.linspace(a, b, 6)[1:-1] for a, b in zip(G12_MAJOR[:-1], G12_MAJOR[1:])])   # four equal subdivisions between labelled ticks
G12_PANEL = {'a': dict(xM=6, xm=5, yM=8, ym=7, R26=4, R13=3, NSF1=1, ymaj=(0, 1, 2), key='u_wall', what='u_slip/u_o'),
             'b': dict(xM=20, xm=19, yM=22, ym=21, R26=18, R13=17, NSF1=15, ymaj=(0, 1, 2, 3), key='u_max', what='u_max/u_o')}   # path numbers in p28_paths.json
# Knudsen numbers of the 26 points of each published curve to three figures (0.113 ... 1.128 are quoted in the paper, figs 8 and 11); used as labels and for a sensitivity test only
G12_NOMINAL = np.array([0.05, 0.07, 0.09, 0.113, 0.169, 0.226, 0.338, 0.451, 0.5, 0.677, 0.8, 0.903, 1.0, 1.128, 1.25, 1.35, 1.5, 1.69, 1.85, 2.0, 2.26, 2.5, 3.0, 3.39, 4.0, 4.51])
G12_BANDS = (('Kn < 0.3', 0.0, 0.3), ('0.3 <= Kn <= 1', 0.3, 1.0001), ('1 < Kn <= 2', 1.0001, 2.0001))


def gu_fig12(calibration='all ticks'):
    """Curves of Gu & Emerson (2009) fig. 12 from the vector paths of page 28 (gu2009_fig3/p28_paths.json): (a) slip velocity, (b) maximum velocity,
    in units u_o = zeta sqrt(2RT), against Kn.  Solid line R26, dash-dotted R13, short dashes NSF with first-order slip.
    calibration: 'all ticks' (default): least-squares lines through all tick marks (26 on the logarithmic Kn axis; 11 and 16 on the ordinates);
                 'major ticks': labelled ticks only;  'source script': the tick positions rounded to 0.1 page unit as typed in gu2009_fig12_test.py."""
    d = json.load(open(SRC / 'gu2009_fig3' / 'p28_paths.json')); P = d['paths']; out = {}
    def ticks(i, axis):
        t = []
        for s in P[i]['sub']:
            a = pts(s)
            if len(a) != 2: continue
            if axis == 'x' and abs(a[0, 0] - a[1, 0]) < 1e-6: t.append(a[0, 0])
            if axis == 'y' and abs(a[0, 1] - a[1, 1]) < 1e-6 and abs(a[0, 0] - a[1, 0]) < 10: t.append(a[0, 1])
        return np.array(sorted(t))
    OLD = {'a': ([104.8, 121.2, 156.6, 179.0, 195.5, 231.0], [494.5, 564.9, 635.2]), 'b': ([301.0, 317.5, 352.9, 375.3, 391.7, 427.2], [494.5, 541.4, 588.4, 635.2])}
    for pan, c in G12_PANEL.items():
        xM, xm, yM, ym = ticks(c['xM'], 'x'), ticks(c['xm'], 'x'), ticks(c['yM'], 'y'), ticks(c['ym'], 'y')
        yminor = np.array([v for v in np.round(np.arange(0.2, c['ymaj'][-1], 0.2), 1) if abs(v - round(v)) > 1e-9])
        assert len(xM) == 6 and len(xm) == 20 and len(yM) == len(c['ymaj']) and len(ym) == len(yminor)
        if calibration == 'all ticks': tx, vx, ty, vy = np.concatenate([xM, xm]), np.log10(np.concatenate([G12_MAJOR, np.sort(G12_MINOR)])), np.concatenate([yM, ym]), np.concatenate([c['ymaj'], yminor])
        elif calibration == 'major ticks': tx, vx, ty, vy = xM, np.log10(G12_MAJOR), yM, np.array(c['ymaj'], dtype=float)
        elif calibration == 'source script': tx, vx, ty, vy = np.array(OLD[pan][0]), np.log10(G12_MAJOR), np.array(OLD[pan][1]), np.array(c['ymaj'], dtype=float)
        else: raise ValueError(calibration)
        ax = np.polyfit(tx, vx, 1); ay = np.polyfit(ty, vy, 1); c26, c13, n1 = pts(P[c['R26']]['sub'][0]), pts(P[c['R13']]['sub'][0]), pts(P[c['NSF1']]['sub'][0])
        step, coh = lattice_step(np.concatenate([c26[:, 1], c13[:, 1], n1[:, 1], yM, ym]), 0.06, 0.2)
        out[pan] = dict(what=c['what'], key=c['key'], Kn=10 ** np.polyval(ax, c26[:, 0]), R26=np.polyval(ay, c26[:, 1]), R13=np.polyval(ay, c13[:, 1]),
                        NSF1_Kn=10 ** np.polyval(ax, n1[:, 0]), NSF1=np.polyval(ay, n1[:, 1]),
                        cal=dict(calibration=calibration, n_ticks_Kn=int(len(tx)), n_ticks_ordinate=int(len(ty)), page_units_per_decade=float(1 / ax[0]), page_units_per_unit=float(1 / ay[0]),
                                 tick_fit_rms_page_units_Kn=float(np.sqrt(np.mean((np.polyval(ax, tx) - vx) ** 2)) / ax[0]), tick_fit_max_page_units_Kn=float(np.abs(np.polyval(ax, tx) - vx).max() / ax[0]),
                                 tick_fit_rms_page_units_ordinate=float(np.sqrt(np.mean((np.polyval(ay, ty) - vy) ** 2)) / ay[0]), tick_fit_max_page_units_ordinate=float(np.abs(np.polyval(ay, ty) - vy).max() / ay[0]),
                                 lattice_step_page_units=step, lattice_coherence=coh, lattice_step_ordinate=float(step * ay[0]), lattice_step_relative_Kn=float(10 ** (step * ax[0]) - 1)))
    return out


@lru_cache(maxsize=None)
def _poiseuille_g1(Kn, model, n):
    r = PG.solve_r13(Kn, g=1.0, w=0.0, n=n) if model == 'R13' else PG.solve(Kn, g=1.0, n=n, **BKW[model])
    return dict(u_wall=r['u_wall'] / S2, u_max=r['u_max'] / S2)


def poiseuille_u_over_uo(Kn, model, key, n=96):
    """u_slip/u_o (key 'u_wall') or u_max/u_o (key 'u_max') of the exact linear solution; a pressure gradient p = p_o (1 - zeta x/H) acts in linear theory
    as the body force g = zeta RT/H, so u/u_o = u(g = 1)/sqrt(2) in the units of poiseuille_general.py."""
    return _poiseuille_g1(float(Kn), model, n)[key]


def numbers_gu12():
    out = dict(panels={}, sensitivity={})
    def bands(Kn, pub26, pub13, mod):
        res = {}
        for name, lo, hi in G12_BANDS:
            s = (G12_NOMINAL >= lo) & (G12_NOMINAL < hi); r = dict(n_points=int(s.sum()), Kn_nominal=[float(v) for v in G12_NOMINAL[s]])
            for m, ref in (('A', pub26), ('B', pub26), ('R13', pub13)):
                e = mod[m][s] / ref[s] - 1; r[m] = dict(mean_abs=float(np.mean(np.abs(e))), max_abs=float(np.abs(e).max()), mean_signed=float(e.mean()), min_signed=float(e.min()), max_signed=float(e.max()))
            res[name] = r
        return res
    main = gu_fig12('all ticks')
    for pan, c in main.items():
        Kn = c['Kn']; mod = {m: np.array([poiseuille_u_over_uo(k, m, c['key']) for k in Kn]) for m in ('A', 'B', 'R13')}
        mod64 = {m: np.array([poiseuille_u_over_uo(k, m, c['key'], n=64) for k in Kn]) for m in mod}
        rows = [dict(Kn_digitised=float(Kn[i]), Kn_nominal=float(G12_NOMINAL[i]), published_R26=float(c['R26'][i]), published_R13=float(c['R13'][i]), A=float(mod['A'][i]), B=float(mod['B'][i]), R13=float(mod['R13'][i]),
                     A_over_published_minus_1=float(mod['A'][i] / c['R26'][i] - 1), B_over_published_minus_1=float(mod['B'][i] / c['R26'][i] - 1), R13_over_published_minus_1=float(mod['R13'][i] / c['R13'][i] - 1)) for i in range(len(Kn))]
        rec = dict(quantity=c['what'], calibration=c['cal'], rows=rows, bands=bands(Kn, c['R26'], c['R13'], mod),
                   max_relative_change_n64_to_n96={m: float(np.abs(mod64[m] / mod[m] - 1).max()) for m in mod}, max_abs_Kn_digitised_over_nominal_minus_1=float(np.abs(Kn / G12_NOMINAL - 1).max()))
        # axis check with the NSF curve of the same panel (first-order slip u_slip = A1 lambda du/dy)
        if pan == 'a':
            rec['axis_check_NSF'] = dict(value=float(c['NSF1'].mean()), slip_coefficient_A1=float(c['NSF1'].mean() / (np.sqrt(np.pi) / 4)), note='NSF with first-order slip: u_slip/u_o = A1 sqrt(pi)/4, independent of Kn')
        else:
            A1 = float(main['a']['NSF1'].mean() / (np.sqrt(np.pi) / 4)); e = c['NSF1'] / (np.sqrt(np.pi) / (16 * c['NSF1_Kn']) + A1 * np.sqrt(np.pi) / 4) - 1
            e111 = c['NSF1'] / (np.sqrt(np.pi) / (16 * c['NSF1_Kn']) + 1.11 * np.sqrt(np.pi) / 4) - 1; s = c['NSF1_Kn'] <= 2.01
            rec['axis_check_NSF'] = dict(slip_coefficient_A1_from_panel_a=A1, n_points=int(len(e)), mean_relative_difference=float(e.mean()), max_abs_relative_difference=float(np.abs(e).max()),
                                         max_abs_relative_difference_Kn_le_2=float(np.abs(e[s]).max()), with_A1_1p11=dict(mean_relative_difference=float(e111.mean()), max_abs_relative_difference=float(np.abs(e111).max())),
                                         NSF_min=float(c['NSF1'].min()), NSF_max=float(c['NSF1'].max()),
                                         note='published NSF curve over sqrt(pi)/(16 Kn) + A1 sqrt(pi)/4, minus 1')
        out['panels'][pan] = rec
        # sensitivity: models evaluated at the nominal Knudsen numbers
        modn = {m: np.array([poiseuille_u_over_uo(k, m, c['key']) for k in G12_NOMINAL]) for m in ('A', 'B', 'R13')}
        out['sensitivity'].setdefault('models at the nominal Kn, all-ticks calibration', {})[pan] = bands(G12_NOMINAL, c['R26'], c['R13'], modn)
    for cal in ('major ticks', 'source script'):
        alt = gu_fig12(cal)
        for pan, c in alt.items():
            mod = {m: np.array([poiseuille_u_over_uo(k, m, c['key']) for k in c['Kn']]) for m in ('A', 'B', 'R13')}
            out['sensitivity'].setdefault('calibration: ' + cal, {})[pan] = dict(bands=bands(c['Kn'], c['R26'], c['R13'], mod), max_abs_change_of_published_R26=float(np.abs(c['R26'] - main[pan]['R26']).max()),
                                                                               mean_change_of_published_R26=float(np.mean(c['R26'] - main[pan]['R26'])), max_abs_relative_change_of_Kn=float(np.abs(c['Kn'] / main[pan]['Kn'] - 1).max()))
            if cal == 'source script':   # bands exactly as printed by gu2009_fig12_test.py: 0.05 <= Kn < 0.3, 0.3 <= Kn < 1.01 (digitised Kn)
                K = c['Kn']; r = {}
                for name, lo, hi in (('0.05 <= Kn < 0.3', 0.05, 0.3), ('0.3 <= Kn < 1.01', 0.3, 1.01), ('1.01 <= Kn < 5', 1.01, 5.0)):
                    s = (K >= lo) & (K < hi); r[name] = dict(n_points=int(s.sum()), A=float(np.mean(np.abs(mod['A'][s] / c['R26'][s] - 1))), B=float(np.mean(np.abs(mod['B'][s] / c['R26'][s] - 1))), R13=float(np.mean(np.abs(mod['R13'][s] / c['R13'][s] - 1))))
                out['sensitivity']['calibration: ' + cal][pan]['bands_as_in_source_script'] = r
    stored = json.loads((SRC / 'GU2009_FIG12_TEST.json').read_text()); alt = gu_fig12('source script')
    out['stored_json_reproduced'] = {pan: dict(max_abs_difference_published_R26=float(np.abs(np.array(stored[pan]['published_R26']) - alt[pan]['R26']).max()), max_abs_relative_difference_Kn=float(np.abs(np.array(stored[pan]['Kn']) / alt[pan]['Kn'] - 1).max()),
                                               max_abs_difference_model_A=float(np.abs(np.array(stored[pan]['printed']) - np.array([poiseuille_u_over_uo(k, 'A', alt[pan]['key']) for k in alt[pan]['Kn']])).max())) for pan in 'ab'}
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# plane Couette flow: Gu & Emerson (2009), figs 1 and 3
# ---------------------------------------------------------------------------------------------------------------------------------
ETA = np.linspace(-0.5, 0.0, 201)             # y/H on the lower half gap, wall first; distance from the wall d/H = ETA + 0.5
IDX = dict(rho=0, u=1, th=2, sxx=3, syy=4, sxy=5, qx=6, qy=7, mxxx=8, mxxy=9, mxyy=10, myyy=11, Rxx=12, Ryy=13, Rxy=14, Dl=15)
_F = {}


def _figs():
    if not _F: _F['f1'], _F['i1'] = FD.fig1(); _F['f3'], _F['i3'] = FD.fig3()
    return _F


def couette_published(Kn, model='R26'):
    """Published curves of Gu & Emerson (2009): q_x and q_y of fig. 3 and u of fig. 1 (polylines of up to 200 points), made antisymmetric about the centre plane
    (mean of the two half gaps) and sampled on ETA.  ratio = |q_x(y)| / |q_y(wall)| with both curves of the same model and panel."""
    f = _figs(); cx, cy, cu = f['f3'][Kn][('qx', model)], f['f3'][Kn][('qy', model)], f['f1'][Kn][('u', model)]
    half = lambda c: FD.resample(c, 2 * len(ETA) - 1, 'odd')[1][:len(ETA)]
    qx, qy, u = half(cx), half(cy), half(cu); qyw = abs(qy[0])
    return dict(d=ETA + 0.5, ratio=np.abs(qx) / qyw, qx_wall=float(abs(qx[0])), qy_wall=float(qyw), ratio_wall=float(abs(qx[0]) / qyw), u_gas_over_uw=float(abs(u[0]) / U_WALL),
                ratio_left_wall=float(abs(cx['val'][0] / cy['val'][0])), ratio_right_wall=float(abs(cx['val'][-1] / cy['val'][-1])), n_points_qx=int(cx['n']), n_points_qy=int(cy['n']), n_points_u=int(cu['n']))


def couette_dsmc(Kn):
    """DSMC markers of Gu & Emerson (2009) fig. 3 (58 circles q_x, 58 squares q_y), folded on the half gap: each marker is averaged with its mirror image
    (antisymmetric part).  ratio = |q_x| / |q_y(nearest-wall marker)|; the nearest-wall markers lie at about 0.0015 H (q_x) and 0.0010 H (q_y) from the wall."""
    qx, qy = EDS.out[Kn]['qx'], EDS.out[Kn]['qy']; n = len(qx); assert n == len(qy) and n % 2 == 0
    d = 0.5 - 0.5 * (np.abs(qx[:n // 2, 0]) + np.abs(qx[::-1][:n // 2, 0])); v = 0.5 * (qx[:n // 2, 1] - qx[::-1][:n // 2, 1])
    dy = 0.5 - 0.5 * (abs(qy[0, 0]) + abs(qy[-1, 0])); qyw = 0.5 * (abs(qy[0, 1]) + abs(qy[-1, 1]))
    ext = lambda a: 0.5 * (abs(a[0, 1] + (a[1, 1] - a[0, 1]) * (-0.5 - a[0, 0]) / (a[1, 0] - a[0, 0])) + abs(a[-1, 1] + (a[-2, 1] - a[-1, 1]) * (0.5 - a[-1, 0]) / (a[-2, 0] - a[-1, 0])))
    return dict(d=d, ratio=np.abs(v) / qyw, ratio_wall=float(abs(v[0]) / qyw), d_first_qx=float(d[0]), d_first_qy=float(dy), ratio_left=float(abs(qx[0, 1] / qy[0, 1])), ratio_right=float(abs(qx[-1, 1] / qy[-1, 1])),
                qx_first=float(abs(v[0])), qy_first=float(qyw), ratio_extrapolated_to_wall=float(ext(qx) / ext(qy)), n_markers=int(n))


def nl_load(ver, Kn, N=None, prefix='R26_'):
    N = NRES[Kn] if N is None else N; d = np.load(IC / 'nl_solutions' / ('%s%s_Kn%g_N%d.npz' % (prefix, ver, Kn, N)))
    return dict(y=d['y'], Z=d['Z'], h=float(d['h']), U=float(d['U']), hist=d['hist'], N=N, Kn=Kn, ver=ver)


def nl_profile(s, name, eta):
    """Field of a stored nonlinear solution at eta = y/H (barycentric interpolation); the antisymmetric part is taken (the stored R26 solutions are antisymmetric to round-off)."""
    eta = np.atleast_1d(np.asarray(eta, dtype=float)); z = s['Z'][IDX[name]]
    return 0.5 * (NL.interp_cheb(s['y'], z, eta * 2 * s['h']) - NL.interp_cheb(s['y'], z, -eta * 2 * s['h']))


def couette_nonlinear(Kn, ver, eta=ETA, N=None, prefix='R26_'):
    """Stored nonlinear solution (nl1d.py, u_w = 50 m/s, T_w = 273 K, argon, Sutherland viscosity): ratio = |q_x(y)| / |q_y(wall)| of the same solution."""
    s = nl_load(ver, Kn, N, prefix); qx, qy, u = nl_profile(s, 'qx', eta), nl_profile(s, 'qy', eta), nl_profile(s, 'u', eta)
    qxw, qyw, uw = (float(abs(nl_profile(s, k, [-0.5])[0])) for k in ('qx', 'qy', 'u'))
    return dict(d=np.asarray(eta) + 0.5, ratio=np.abs(qx) / qyw, ratio_wall=qxw / qyw, u_gas_over_uw=uw / s['U'], residual_stored=float(s['hist'][-1]), N=s['N'], solution=s)


def couette_linear(Kn, ver, eta=ETA, n=96):
    """Exact linear solution (couette_general.py).  kappa = |q_x(wall)| / (sigma_xy sqrt(RT)); in linear theory q_y(wall) = sigma_xy u_gas(wall) (energy balance),
    hence |q_x(y)| / |q_y(wall)| = |q_x(y) / (sigma_xy sqrt(RT))| / (u_gas(wall) / sqrt(RT)) with u_gas(wall)/sqrt(RT) = (u_gas/u_w) EPS."""
    r = CG.solve(Kn, n=n, **BKW[ver]); ug = 1.0 - r['u_slip']; prof = np.abs(bary(r['y'], r['q_over_sigma'], -np.asarray(eta)))     # node 0 is the wall y = +1/2; profile is odd in y
    return dict(d=np.asarray(eta) + 0.5, ratio=prof / (ug * EPS), kappa=float(r['kappa']), u_gas_over_uw=float(ug), ratio_wall=float(r['kappa'] / (ug * EPS)), sigma_over_p_uw_sqrtRT=float(r['sigma']))


def numbers_couette():
    out = dict(EPS=float(EPS), Kn={}); f = _figs(); stored = {(r['model'], r['Kn']): r for r in json.loads((IC / 'nl_compare.json').read_text())}
    # lattice of the artwork: every curve of figs 3 and 1 lies on its own lattice (same step, different origins); median over the R26 curves
    st3 = [lattice_step(f['f3'][k][(q, 'R26')]['val'], 0.0022, 0.007) for k in KN_COUETTE for q in ('qx', 'qy')]; st1 = [lattice_step(f['f1'][k][('u', 'R26')]['val'], 0.04, 0.14) for k in KN_COUETTE]
    out['fig3_lattice_step_W_m2'] = float(np.median([s for s, c in st3])); out['fig3_lattice_coherence_min'] = float(min(c for s, c in st3)); out['fig3_page_units_per_W_m2'] = float(f['i3'][0]['scale_units_per_Wm2'])
    out['fig3_lattice_step_page_units'] = out['fig3_lattice_step_W_m2'] * out['fig3_page_units_per_W_m2']
    out['fig1_lattice_step_m_s'] = float(np.median([s for s, c in st1])); out['fig1_lattice_coherence_min'] = float(min(c for s, c in st1)); out['fig1_lattice_step_over_uw'] = out['fig1_lattice_step_m_s'] / U_WALL
    out['fig3_tick_fit_error_W_m2'] = float(max(i['tick_fit_err'] for i in f['i3'])); out['fig1_tick_fit_error_m_s'] = float(max(i['tick_fit_err'] for i in f['i1']))
    for Kn in KN_COUETTE:
        p = couette_published(Kn); ds = couette_dsmc(Kn); rec = dict(published_R26=dict((k, v) for k, v in p.items() if k not in ('d', 'ratio')), published_DSMC=dict((k, v) for k, v in ds.items() if k not in ('d', 'ratio')))
        e3 = E3.out[Kn]; rec['published_R26']['ratio_wall_second_extraction'] = float((abs(e3['qx_R26'][0, 1]) + abs(e3['qx_R26'][-1, 1])) / (abs(e3['qy_R26'][0, 1]) + abs(e3['qy_R26'][-1, 1])))
        rec['published_R26']['ratio_left_wall_second_extraction'] = float(abs(e3['qx_R26'][0, 1] / e3['qy_R26'][0, 1])); rec['published_R26']['ratio_right_wall_second_extraction'] = float(abs(e3['qx_R26'][-1, 1] / e3['qy_R26'][-1, 1]))
        rec['published_R26']['lattice_step_over_qx_wall'] = float(out['fig3_lattice_step_W_m2'] / p['qx_wall']); rec['published_R26']['lattice_step_over_qy_wall'] = float(out['fig3_lattice_step_W_m2'] / p['qy_wall'])
        for ver in 'AB':
            nl = couette_nonlinear(Kn, ver); li = couette_linear(Kn, ver); li64 = couette_linear(Kn, ver, n=64); li128 = couette_linear(Kn, ver, n=128); s = nl['solution']
            mdl = NL.R26(Kn, s['U'], N=s['N'], version=ver); res = float(np.linalg.norm(mdl.residual(s['Z'].ravel())))
            S = RL.Solution(Kn, ver).summary(); st = stored[('R26_' + ver, Kn)]
            rec['nonlinear_' + ver] = dict(ratio_wall=nl['ratio_wall'], over_published_minus_1=nl['ratio_wall'] / p['ratio_wall'] - 1, published_over_model_minus_1=p['ratio_wall'] / nl['ratio_wall'] - 1,
                                           over_DSMC_minus_1=nl['ratio_wall'] / ds['ratio_wall'] - 1, rms_half_gap_over_published_wall=float(np.sqrt(np.mean((nl['ratio'] - p['ratio']) ** 2)) / p['ratio_wall']),
                                           max_abs_half_gap_over_published_wall=float(np.abs(nl['ratio'] - p['ratio']).max() / p['ratio_wall']),
                                           u_gas_over_uw=nl['u_gas_over_uw'], u_gas_over_published_minus_1=nl['u_gas_over_uw'] / p['u_gas_over_uw'] - 1, N=nl['N'], residual_norm_stored=nl['residual_stored'], residual_norm_recomputed=res,
                                           stored_nl_compare=dict(ratio_wall=st['ratio_wall'], ratio_rms=st['ratio_rms'], ugas=st['ugas']))
            rec['linear_' + ver] = dict(kappa=li['kappa'], u_gas_over_uw=li['u_gas_over_uw'], ratio_wall=li['ratio_wall'], over_published_minus_1=li['ratio_wall'] / p['ratio_wall'] - 1,
                                        rms_half_gap_over_published_wall=float(np.sqrt(np.mean((li['ratio'] - p['ratio']) ** 2)) / p['ratio_wall']), nonlinear_over_linear_minus_1=nl['ratio_wall'] / li['ratio_wall'] - 1,
                                        kappa_n64=li64['kappa'], kappa_n128=li128['kappa'], kappa_exponential_modes=float(abs(S['qx_wall_over_sigma'])), u_gas_over_uw_exponential_modes=float(S['ugas_over_uw']))
        rec['published_R26']['over_DSMC_minus_1'] = p['ratio_wall'] / ds['ratio_wall'] - 1
        out['Kn'][str(Kn)] = rec
    # resolution of the nonlinear solutions: stored pairs
    eta = ETA; pairs = {}
    for ver in 'AB':
        for Kn, (n1, n2) in ((0.1, (48, 60)), (1.0, (24, 32))):
            a = couette_nonlinear(Kn, ver, eta, n1, 'extra_res_'); b = couette_nonlinear(Kn, ver, eta, n2, 'extra_res_')
            pairs['%s Kn %g' % (ver, Kn)] = dict(N=[n1, n2], ratio_wall=[a['ratio_wall'], b['ratio_wall']], max_profile_difference=float(np.abs(a['ratio'] - b['ratio']).max()), u_gas_over_uw=[a['u_gas_over_uw'], b['u_gas_over_uw']])
    out['nonlinear_resolution_pairs'] = pairs
    # consistency of the published R26 curves of three figures: q_y(wall) = - sigma_xy u(wall)
    f5 = FD.fig5()[0]; out['published_energy_check'] = {str(Kn): float(couette_published(Kn)['qy_wall'] / abs(f5[Kn]['R26'] * couette_published(Kn)['u_gas_over_uw'] * U_WALL)) for Kn in (0.1, 0.25, 0.5, 1.0)}
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# cross-checks of the solvers
# ---------------------------------------------------------------------------------------------------------------------------------
def check_poiseuille_in_second_implementation(Kns=(0.05, 0.1, 0.5, 1.0, 2.0), g=1.0, n=96):
    """The Poiseuille solutions of poiseuille_general.py inserted in the linear bulk equations and wall relations of the second implementation
    (independent_check/r26lin.py: generic tensor formulation written from the paper for Couette flow), with the body force added to the momentum
    balance only (d sigma_xy/dy = rho g; every other g-term follows from the printed terms in d sigma_ij/dx_k).  m_xxx decouples from u, sigma_xy,
    q_x, m_xyy, R_xy in this flow and is left out, with the wall relation (C4) that fixes it.  Residuals in units of the forcing g mu
    (lengths in mu sqrt(RT)/p) and, for the wall relations (32), (C3), (C5), of the slip velocity."""
    D, x = PG.cheb(n); D = 2.0 * D; out = {}
    for ver in 'AB':
        for Kn in Kns:
            r = PG.solve(Kn, g=g, n=n, **BKW[ver]); mu = r['mu']; F = np.array([r['u'], r['sigma0'] + g * r['y'], r['q'], r['m1'], 0.0 * r['u'], r['R']]); dF = mu * (F @ D.T); d2F = mu * (dF @ D.T); rec = {}
            for name, cf in (('same_version', RL.coefficients(ver)), ('other_version', RL.coefficients('B' if ver == 'A' else 'A'))):
                res = []
                for j in range(n + 1):
                    t = RL.tensors(F[:, j], dF[:, j], d2F[:, j], cf); res.append([t['r_mom'][0] - g * mu, t['r_sig'][0, 1], t['r_q'][0], t['r_m'][0, 1, 1], t['r_R'][0, 1]])
                res = np.abs(np.array(res)) / (g * mu)
                wall = max(float(np.abs(RL.wall_residual(RL.tensors(F[:, j], dF[:, j], d2F[:, j], cf), nrm, 0.0, cf)[[0, 1, 3]]).max() / abs(r['u'][j])) for j, nrm in ((0, -RL.EY), (n, RL.EY)))
                rec[name] = dict(bulk_interior_nodes=float(res[1:-1].max()), bulk_wall_nodes=float(res[[0, -1]].max()), wall_relations=wall, R_xy_equation_interior_nodes=float(res[1:-1, 4].max()))
            out['%s Kn %g' % (ver, Kn)] = rec
    return out


def poiseuille_r13_closed_form(Kn, g, y=None):
    """Linear R13, force-driven Poiseuille flow, closed form derived independently of poiseuille_general.solve_r13 (units rho = p = RT = 1, gap 1, mu = Kn sqrt(2/pi)):
         m_xyy = -(16/15) mu g,  R_xy = -(12/5) mu q',  (2/3) q/mu - (6/5) mu q'' + g = 0   ->   q = -(3/2) mu g + C cosh(k y),  k = sqrt(5)/(3 mu),
         u = u_w + g (1/4 - y^2)/(2 mu) - (2/5)(q - q_w),
       wall relations (32) and (C3) without psi, Omega at y = 1/2, combined:   q_w = (5/24) s g - (5/12) s R_nt - (5/12) m_xyy,   u_w = s g/2 - m_xyy/2 - q_w/5,
       with s = sqrt(pi/2) and R_nt = (12/5) mu k C sinh(k/2).  Returns u_wall, u_centre (and u(y) if y is given), in units sqrt(RT)."""
    mu = Kn * np.sqrt(2 / np.pi); s = np.sqrt(np.pi / 2); k = np.sqrt(5.0) / (3 * mu); m1 = -(16.0 / 15.0) * mu * g
    C = g * (1.5 * mu + (5.0 / 24.0) * s + (4.0 / 9.0) * mu) / (np.cosh(k / 2) + s * mu * k * np.sinh(k / 2)); qw = -1.5 * mu * g + C * np.cosh(k / 2); uw = s * g / 2 - m1 / 2 - qw / 5
    prof = lambda yy: uw + g * (0.25 - np.asarray(yy) ** 2) / (2 * mu) - 0.4 * (-1.5 * mu * g + C * np.cosh(k * np.asarray(yy)) - qw)
    return (float(uw), float(prof(0.0))) if y is None else (float(uw), float(prof(0.0)), prof(y))


def check_r13_closed_form():
    """solve_r13 (Chebyshev collocation) against the closed form above: largest relative difference of the wall and centre velocities, and of the profile."""
    out = {}; e = []
    for Kn in KN_YANG:
        y, u = poiseuille_exact(Kn, 'R13'); uw, uc, up = poiseuille_r13_closed_form(Kn, G_YANG, y); e.append(float(np.abs(u - up).max() / uc))
    out['yang_fig1_max_profile_difference_over_centre'] = max(e)
    e = [max(abs(poiseuille_u_over_uo(Kn, 'R13', 'u_wall') * S2 / poiseuille_r13_closed_form(Kn, 1.0)[0] - 1), abs(poiseuille_u_over_uo(Kn, 'R13', 'u_max') * S2 / poiseuille_r13_closed_form(Kn, 1.0)[1] - 1)) for Kn in G12_NOMINAL]
    out['fig12_max_relative_difference_26_Kn'] = float(max(e))
    return out


def check_nonlinear_wall_speed(Kn=0.5):
    """Stored nonlinear Couette solutions at u_w = 5, 25, 50 m/s against the exact linear solution: kappa = |q_x(wall)| / (sigma_xy sqrt(R T_w))."""
    out = {}
    for ver in 'AB':
        li = couette_linear(Kn, ver)
        for uw in (5, 25, 50):
            d = np.load(IC / 'nl_solutions' / ('extra_%s_Kn%g_uw%d.npz' % (ver, Kn, uw))); Z = d['Z']; kap = float(abs(Z[IDX['qx'], 0]) / abs(Z[IDX['sxy']].mean())); e = kap / li['kappa'] - 1
            out['%s u_w %d m/s' % (ver, uw)] = dict(kappa_nonlinear=kap, kappa_linear=li['kappa'], nonlinear_over_linear_minus_1=e, divided_by_uw_over_50_squared=e / (uw / 50.0) ** 2,
                                                   u_gas_over_uw_nonlinear=float(abs(Z[IDX['u'], 0]) / float(d['U'])), u_gas_over_uw_linear=li['u_gas_over_uw'])
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------------------------------------------------
def pc(x, nd=2):
    return ('%.' + str(nd) + 'f') % (100 * x)


def spc(x, nd=2):
    return ('%+.' + str(nd) + 'f') % (100 * x)


def write_md(N):
    L = []; a = L.append
    a('# Numbers for the one-dimensional benchmarks of the validation appendix'); a('')
    a('Recomputed on 28 November 2026 by `NUMBERS_1D.py` (this folder) from the scripts and vector data of `YANG_CLOSURE_ID_20261128` (read only). Machine-readable copy: `NUMBERS_1D.json`.'); a('')
    a('**Models.** A: R26 equations as printed in Gu & Emerson, J. Fluid Mech. 636 (2009), the equations of the manuscript. B: the same equations with the sign of the term 2RT dm_ijk/dx_k of the R_ij equation reversed. R13: regularised 13-moment equations with the wall relations as stated by Gu & Emerson (without psi, Omega).'); a('')
    # ---- Yang
    Y = N['poiseuille_yang2019_fig1']
    a('## 1. Force-driven Poiseuille flow: Yang, Tang & Yang (2019), fig. 1'); a('')
    a('Velocity u_x/sqrt(2RT_0) against y/L_0; force g L_0/(2RT_0) = 0.01. Published values are the markers of the vector artwork (triangles R26, anchored at the centroid of the vertices; squares R13 and circles NSF, anchored at the centre of the box). Model values are exact solutions of the linear problem (Chebyshev collocation, n = 96), evaluated at the marker positions by barycentric interpolation.'); a('')
    a('**Wall and centre values** (units 10^-2 sqrt(2RT_0)). "Published wall": marker(s) at |y|/L_0 = 0.5. "Published centre": linear interpolation to y = 0 between the two markers next to the centre (no marker lies at y = 0 except for R13 at Kn = 1); the exact values interpolated in the same way are given in brackets and are the ones to compare with it.'); a('')
    a('| Kn | published R26 wall | A wall | B wall | published R26 centre | A centre [same interp.] | B centre [same interp.] | published R13 wall | exact R13 wall | published R13 centre | exact R13 centre [same interp.] |'); a('|---|---|---|---|---|---|---|---|---|---|---|')
    for Kn in KN_YANG:
        r = Y['Kn'][str(Kn)]; p26, p13, e, dd = r['published']['R26'], r['published']['R13'], r['exact'], r['difference']
        a('| %g | %.4f | %.4f | %.4f | %.4f | %.4f [%.4f] | %.4f [%.4f] | %.4f | %.4f | %.4f | %.4f [%.4f] |' % (Kn, 100 * p26['wall'], 100 * e['A']['wall'], 100 * e['B']['wall'], 100 * p26['centre_interpolated'], 100 * e['A']['centre'], 100 * dd['A']['centre_same_interpolation'],
            100 * e['B']['centre'], 100 * dd['B']['centre_same_interpolation'], 100 * p13['wall'], 100 * e['R13']['wall'], 100 * p13['centre_interpolated'], 100 * e['R13']['centre'], 100 * dd['R13']['centre_same_interpolation']))
    a(''); a('**Differences, exact minus published, in per cent of the published centre velocity.** rms over all markers of the profile; in brackets the mean (signed) difference.'); a('')
    a('| Kn | markers R26 / R13 | A rms [mean] | B rms [mean] | R13 rms [mean] | A wall, rel. | B wall, rel. | R13 wall, rel. |'); a('|---|---|---|---|---|---|---|---|')
    for Kn in KN_YANG:
        r = Y['Kn'][str(Kn)]; dd = r['difference']
        a('| %g | %d / %d | %s [%s] | %s [%s] | %s [%s] | %s | %s | %s |' % (Kn, r['published']['R26']['n_markers'], r['published']['R13']['n_markers'], pc(dd['A']['rms_over_published_centre'], 3), spc(dd['A']['mean_exact_minus_published_over_centre'], 3),
            pc(dd['B']['rms_over_published_centre'], 3), spc(dd['B']['mean_exact_minus_published_over_centre'], 3), pc(dd['R13']['rms_over_published_centre'], 3), spc(dd['R13']['mean_exact_minus_published_over_centre'], 3),
            spc(dd['A']['wall_exact_over_published_minus_1']), spc(dd['B']['wall_exact_over_published_minus_1']), spc(dd['R13']['wall_exact_over_published_minus_1'])))
    a(''); a('**Robustness of the R26 comparison** (per cent of the published centre velocity). (i) rms as computed by the source script `poiseuille_vs_yang_fig1.py`, which interpolates linearly between the Chebyshev nodes; (ii) rms after removing the mean difference (does not depend on the anchoring of the triangles); (iii) rms with the triangles anchored at the centre of their box instead of the centroid.'); a('')
    a('| Kn | A (i) | B (i) | R13 (i) | A (ii) | B (ii) | A (iii) | B (iii) |'); a('|---|---|---|---|---|---|---|---|')
    for Kn in KN_YANG:
        dd = Y['Kn'][str(Kn)]['difference']
        a('| %g | %s | %s | %s | %s | %s | %s | %s |' % (Kn, pc(dd['A']['rms_source_script_linear_interpolation'], 3), pc(dd['B']['rms_source_script_linear_interpolation'], 3), pc(dd['R13']['rms_source_script_linear_interpolation'], 3),
            pc(dd['A']['rms_after_removing_the_mean_over_centre'], 3), pc(dd['B']['rms_after_removing_the_mean_over_centre'], 3), pc(dd['A']['rms_with_box_centre_anchoring_of_triangles'], 3), pc(dd['B']['rms_with_box_centre_anchoring_of_triangles'], 3)))
    a(''); a('The triangles are equilateral; the centre of their box lies above the centroid by %s, %s and %s per cent of the centre velocity (Kn = 0.1, 0.5, 1). With the centroid the mean offset of the R26 markers from model A at Kn = 0.1 and 0.5 (second table) is as small as that of the squares and circles from their exact solutions, which have no such ambiguity.' % tuple(
        pc(Y['Kn'][str(k)]['published']['R26']['box_centre_minus_centroid_over_centre'], 3) for k in KN_YANG))
    a(''); a('**Axis check.** Published NSF circles against the exact Navier-Stokes solution with first-order slip (same axes as the R26 and R13 markers):'); a('')
    a('| Kn | markers | max difference / centre velocity | rms difference / centre velocity | mean (exact minus markers) / centre velocity |'); a('|---|---|---|---|---|')
    for Kn in KN_YANG:
        c = Y['axis_check_NSF'][str(Kn)]; a('| %g | %d | %s %% | %s %% | %s %% |' % (Kn, c['n_markers'], pc(c['max_over_centre'], 3), pc(c['rms_over_centre'], 3), spc(c['mean_difference_exact_minus_markers'] / c['centre_velocity_markers'], 3)))
    a(''); a('Resolution of the artwork: the marker coordinates lie on a lattice of %.3f page units, i.e. %s, %s and %s per cent of the centre velocity at Kn = 0.1, 0.5 and 1.' % (Y['calibration']['0.1']['lattice_step_page_units'],
        *[pc(Y['calibration'][str(k)]['lattice_step_u'] / Y['Kn'][str(k)]['published']['R26']['centre_interpolated'], 3) for k in KN_YANG])); a('')
    # ---- Gu fig 12
    G = N['poiseuille_gu2009_fig12']
    a('## 2. Pressure-driven Poiseuille flow: Gu & Emerson (2009), fig. 12'); a('')
    a('Slip velocity u_slip/u_o (panel a) and maximum velocity u_max/u_o (panel b) against Kn; u_o = zeta sqrt(2RT), p = p_o(1 - zeta x/H). The published curves are polylines of 26 points; their Kn and ordinates are read with a calibration through all tick marks of each axis. Model values are exact solutions of the linear problem at the digitised Kn (in linear theory the pressure gradient acts as the body force g = zeta RT/H). "Kn" in the tables is the nominal value to three figures; the digitised values differ from it by at most %s per cent.' % pc(max(G['panels'][p]['max_abs_Kn_digitised_over_nominal_minus_1'] for p in 'ab'))); a('')
    for pan, title in (('b', 'Maximum velocity u_max/u_o (fig. 12b)'), ('a', 'Slip velocity u_slip/u_o (fig. 12a)')):
        a('**%s**' % title); a(''); a('| Kn | published R26 | A | B | A/publ. - 1 | B/publ. - 1 | published R13 | exact R13 | R13/publ. - 1 |'); a('|---|---|---|---|---|---|---|---|---|')
        for r in G['panels'][pan]['rows']:
            if r['Kn_nominal'] > 2.0001: continue
            a('| %g | %.4f | %.4f | %.4f | %s %% | %s %% | %.4f | %.4f | %s %% |' % (r['Kn_nominal'], r['published_R26'], r['A'], r['B'], spc(r['A_over_published_minus_1']), spc(r['B_over_published_minus_1']), r['published_R13'], r['R13'], spc(r['R13_over_published_minus_1'])))
        a(''); a('Mean absolute relative difference [largest] in bands of Kn:'); a(''); a('| band | points | A against published R26 | B against published R26 | exact R13 against published R13 |'); a('|---|---|---|---|---|')
        for name, b in G['panels'][pan]['bands'].items():
            a('| %s | %d | %s %% [%s %%] | %s %% [%s %%] | %s %% [%s %%] |' % (name, b['n_points'], pc(b['A']['mean_abs']), pc(b['A']['max_abs']), pc(b['B']['mean_abs']), pc(b['B']['max_abs']), pc(b['R13']['mean_abs']), pc(b['R13']['max_abs'])))
        a('')
    cb = G['panels']['b']['calibration']; ca = G['panels']['a']['calibration']
    a('**Resolution and calibration.** The coordinates of the artwork lie on a lattice of %.4f page units: %.4f in u_max/u_o, %.4f in u_slip/u_o and %s per cent in Kn. Tick marks: r.m.s. distance from the fitted lines %.3f page units (Kn axis) and %.3f page units (ordinate of panel b), as expected for that lattice.' % (
        cb['lattice_step_page_units'], cb['lattice_step_ordinate'], ca['lattice_step_ordinate'], pc(cb['lattice_step_relative_Kn']), cb['tick_fit_rms_page_units_Kn'], cb['tick_fit_rms_page_units_ordinate'])); a('')
    xa, xb = G['panels']['a']['axis_check_NSF'], G['panels']['b']['axis_check_NSF']
    a('**Axis check.** The published NSF line with first-order slip in panel (a) lies at u_slip/u_o = %.4f, i.e. slip coefficient A1 = %.4f (u_slip/u_o = A1 sqrt(pi)/4). With this A1 the published NSF curve of panel (b) (26 points) follows sqrt(pi)/(16 Kn) + A1 sqrt(pi)/4 with mean relative difference %s per cent and largest %s per cent; with A1 = 1.11: %s and %s per cent. One lattice step is %s to %s per cent of that curve.' % (
        xa['value'], xa['slip_coefficient_A1'], spc(xb['mean_relative_difference'], 3), pc(xb['max_abs_relative_difference'], 3), spc(xb['with_A1_1p11']['mean_relative_difference'], 3), pc(xb['with_A1_1p11']['max_abs_relative_difference'], 3),
        pc(cb['lattice_step_ordinate'] / xb['NSF_max']), pc(cb['lattice_step_ordinate'] / xb['NSF_min']))); a('')
    a('**Sensitivity of the band means of panel (b)** (mean absolute relative difference, per cent; bands Kn < 0.3 / 0.3 to 1 / 1 to 2):'); a(''); a('| variant | A | B | R13 |'); a('|---|---|---|---|')
    def row(name, b): a('| %s | %s | %s | %s |' % (name, ' / '.join(pc(b[k]['A']['mean_abs'], 3) for k in b), ' / '.join(pc(b[k]['B']['mean_abs'], 3) for k in b), ' / '.join(pc(b[k]['R13']['mean_abs'], 3) for k in b)))
    row('all tick marks, digitised Kn (values of the tables above)', G['panels']['b']['bands']); row('all tick marks, models at the nominal Kn', G['sensitivity']['models at the nominal Kn, all-ticks calibration']['b'])
    row('labelled tick marks only', G['sensitivity']['calibration: major ticks']['b']['bands']); row('tick positions rounded to 0.1 page unit (source script)', G['sensitivity']['calibration: source script']['b']['bands'])
    s = G['sensitivity']['calibration: source script']['b']['bands_as_in_source_script']
    a(''); a('With the calibration and the bands of the source script `gu2009_fig12_test.py` (0.05 <= Kn < 0.3, which leaves out the first point at Kn = 0.04994; 0.3 <= Kn < 1.01; 1.01 <= Kn < 5): A %s, B %s, R13 %s per cent. These are the numbers of the earlier summary; the rounded tick positions shift the published u_max/u_o by %+.4f on average.' % (
        ' / '.join(pc(s[k]['A'], 3) for k in s), ' / '.join(pc(s[k]['B'], 3) for k in s), ' / '.join(pc(s[k]['R13'], 3) for k in s), G['sensitivity']['calibration: source script']['b']['mean_change_of_published_R26'])); a('')
    # ---- Couette
    C = N['couette_gu2009_figs1_3']
    a('## 3. Plane Couette flow: Gu & Emerson (2009), figs 1 and 3'); a('')
    a('Wall speed u_w = 50 m/s, T_w = 273 K, argon (R = 208 J/(kg K)), u_w/sqrt(R T_w) = %.6f. Tangential heat flux as the ratio |q_x| / |q_y(wall)|, each source normalised with its own normal heat flux at the wall:' % C['EPS']); a('')
    a('- published R26: curves q_x and q_y of fig. 3 (same panel), mean of the two half gaps (antisymmetric part), wall = end points of the curves;')
    a('- published DSMC: circles (q_x) and squares (q_y) of fig. 3, mean of the two half gaps, both taken at the markers next to the wall (%.4f H and %.4f H from the wall);' % (C['Kn']['0.1']['published_DSMC']['d_first_qx'], C['Kn']['0.1']['published_DSMC']['d_first_qy']))
    a('- nonlinear A, B: stored solutions of the full nonlinear equations (`independent_check/nl1d.py`), q_x and q_y of the same solution at the wall;')
    a('- linear A, B: exact linear solution; kappa = |q_x(wall)| / (sigma_xy sqrt(RT)) and |q_x| / |q_y(wall)| = kappa / [(u_gas/u_w) u_w/sqrt(R T_w)], because q_y(wall) = sigma_xy u_gas(wall) in the linear energy balance.'); a('')
    a('**Wall value of |q_x| / |q_y|**'); a(''); a('| Kn | published R26 | published DSMC | nonlinear A | nonlinear B | linear A | linear B | B/publ. - 1 | A/publ. - 1 | publ./A - 1 | publ. R26/DSMC - 1 |'); a('|---|---|---|---|---|---|---|---|---|---|---|')
    for Kn in KN_COUETTE:
        r = C['Kn'][str(Kn)]
        a('| %g | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %s %% | %s %% | %s %% | %s %% |' % (Kn, r['published_R26']['ratio_wall'], r['published_DSMC']['ratio_wall'], r['nonlinear_A']['ratio_wall'], r['nonlinear_B']['ratio_wall'], r['linear_A']['ratio_wall'], r['linear_B']['ratio_wall'],
            spc(r['nonlinear_B']['over_published_minus_1']), spc(r['nonlinear_A']['over_published_minus_1'], 1), spc(r['nonlinear_A']['published_over_model_minus_1'], 1), spc(r['published_R26']['over_DSMC_minus_1'], 1)))
    a(''); a('The DSMC value is not extrapolated to the wall. Linear extrapolation of q_x and q_y from the two markers next to each wall would give %s at the five Kn.' % ', '.join('%.3f' % C['Kn'][str(k)]['published_DSMC']['ratio_extrapolated_to_wall'] for k in KN_COUETTE))
    a(''); a('**Profile over the half gap, linear kappa and gas velocity at the wall.** rms: root mean square over 201 equally spaced points of the half gap of the difference to the published R26 curve, divided by the published wall value.'); a('')
    a('| Kn | rms nonlinear A | rms nonlinear B | rms linear A | rms linear B | kappa A | kappa B | u_gas/u_w published | nonlinear A | nonlinear B | linear A | linear B |'); a('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for Kn in KN_COUETTE:
        r = C['Kn'][str(Kn)]
        a('| %g | %s %% | %s %% | %s %% | %s %% | %.5f | %.5f | %.4f | %.4f | %.4f | %.4f | %.4f |' % (Kn, pc(r['nonlinear_A']['rms_half_gap_over_published_wall']), pc(r['nonlinear_B']['rms_half_gap_over_published_wall']), pc(r['linear_A']['rms_half_gap_over_published_wall']),
            pc(r['linear_B']['rms_half_gap_over_published_wall']), r['linear_A']['kappa'], r['linear_B']['kappa'], r['published_R26']['u_gas_over_uw'], r['nonlinear_A']['u_gas_over_uw'], r['nonlinear_B']['u_gas_over_uw'], r['linear_A']['u_gas_over_uw'], r['linear_B']['u_gas_over_uw']))
    a(''); a('**Further ratios** (per cent): nonlinear over linear wall value; nonlinear against DSMC; gas velocity (nonlinear) against the published one; largest difference of nonlinear B to the published curve over the half gap (per cent of the published wall value).'); a('')
    a('| Kn | A nonlin./lin. - 1 | B nonlin./lin. - 1 | A/DSMC - 1 | B/DSMC - 1 | u_gas A/publ. - 1 | u_gas B/publ. - 1 | max difference B | published ratio at the left / right wall |'); a('|---|---|---|---|---|---|---|---|---|')
    for Kn in KN_COUETTE:
        r = C['Kn'][str(Kn)]
        a('| %g | %s | %s | %s | %s | %s | %s | %s | %.4f / %.4f |' % (Kn, spc(r['linear_A']['nonlinear_over_linear_minus_1'], 1), spc(r['linear_B']['nonlinear_over_linear_minus_1'], 1), spc(r['nonlinear_A']['over_DSMC_minus_1'], 1), spc(r['nonlinear_B']['over_DSMC_minus_1'], 1),
            spc(r['nonlinear_A']['u_gas_over_published_minus_1']), spc(r['nonlinear_B']['u_gas_over_published_minus_1']), pc(r['nonlinear_B']['max_abs_half_gap_over_published_wall']), r['published_R26']['ratio_left_wall'], r['published_R26']['ratio_right_wall']))
    a(''); a('Resolution of the artwork: the ordinates of each curve of fig. 3 lie on a lattice of %.4f page units = %.5f W/m2, i.e. %s per cent (Kn = 0.1) to %s per cent (Kn = 1) of the published q_x at the wall and %s to %s per cent of q_y at the wall; fig. 1: %.3f m/s = %s per cent of u_w.' % (
        C['fig3_lattice_step_page_units'], C['fig3_lattice_step_W_m2'], pc(C['Kn']['0.1']['published_R26']['lattice_step_over_qx_wall']), pc(C['Kn']['1.0']['published_R26']['lattice_step_over_qx_wall']),
        pc(C['Kn']['0.1']['published_R26']['lattice_step_over_qy_wall']), pc(C['Kn']['1.0']['published_R26']['lattice_step_over_qy_wall']), C['fig1_lattice_step_m_s'], pc(C['fig1_lattice_step_over_uw']))); a('')
    # ---- accuracy
    A = N['numerical_accuracy']
    a('## 4. Numerical accuracy'); a('')
    for line in A['notes']: a('- ' + line)
    a('')
    # ---- comparison with the earlier summary
    a('## 5. Earlier summary numbers against this recomputation'); a('')
    d1, d5, d10 = (Y['Kn'][k]['difference'] for k in ('0.1', '0.5', '1.0'))
    a('- Yang fig. 1. Earlier: R26 markers against A 0.07 and 0.01 per cent (Kn = 0.1, 0.5), against B 0.71 and 2.55 per cent; R13 markers against exact R13 0.04 and 0.21 per cent; Kn = 1: 3.5 and 9.6 per cent. '
      'Reproduced when the exact solution is interpolated linearly between its collocation nodes, as in the source script: A %s, %s; B %s, %s; R13 %s, %s; Kn = 1: A %s, R13 %s. '
      'With exact (barycentric) interpolation: A %s, %s; B %s, %s; R13 %s, %s; Kn = 1: A %s, R13 %s per cent. At Kn = 1 model B (%s per cent) is nearer to the published R26 markers than model A.' % (
          pc(d1['A']['rms_source_script_linear_interpolation'], 3), pc(d5['A']['rms_source_script_linear_interpolation'], 3), pc(d1['B']['rms_source_script_linear_interpolation'], 3), pc(d5['B']['rms_source_script_linear_interpolation'], 3),
          pc(d1['R13']['rms_source_script_linear_interpolation'], 3), pc(d5['R13']['rms_source_script_linear_interpolation'], 3), pc(d10['A']['rms_source_script_linear_interpolation']), pc(d10['R13']['rms_source_script_linear_interpolation']),
          pc(d1['A']['rms_over_published_centre'], 3), pc(d5['A']['rms_over_published_centre'], 3), pc(d1['B']['rms_over_published_centre'], 3), pc(d5['B']['rms_over_published_centre'], 3),
          pc(d1['R13']['rms_over_published_centre'], 3), pc(d5['R13']['rms_over_published_centre'], 3), pc(d10['A']['rms_over_published_centre']), pc(d10['R13']['rms_over_published_centre']), pc(d10['B']['rms_over_published_centre'])))
    bb = G['panels']['b']['bands']; k1, k2, k3 = list(bb)
    a('- Gu & Emerson fig. 12(b). Earlier: published R26 follows B within 0.04 per cent (Kn < 0.3) and 0.17 per cent (0.3 to 1), differs from A by 1.2 to 3.3 per cent; published R13 follows exact R13 within 0.1 to 0.3 per cent. '
      'Reproduced with the tick positions rounded to 0.1 page unit and the bands of the source script (B %s and %s, A %s and %s, R13 %s and %s per cent). With the calibration through all tick marks and all points of each band: B %s and %s per cent (%s for 1 < Kn <= 2), A %s and %s (%s), R13 %s and %s (%s).' % (
          pc(s['0.05 <= Kn < 0.3']['B'], 3), pc(s['0.3 <= Kn < 1.01']['B'], 3), pc(s['0.05 <= Kn < 0.3']['A']), pc(s['0.3 <= Kn < 1.01']['A']), pc(s['0.05 <= Kn < 0.3']['R13']), pc(s['0.3 <= Kn < 1.01']['R13']),
          pc(bb[k1]['B']['mean_abs']), pc(bb[k2]['B']['mean_abs']), pc(bb[k3]['B']['mean_abs']), pc(bb[k1]['A']['mean_abs']), pc(bb[k2]['A']['mean_abs']), pc(bb[k3]['A']['mean_abs']),
          pc(bb[k1]['R13']['mean_abs']), pc(bb[k2]['R13']['mean_abs']), pc(bb[k3]['R13']['mean_abs'])))
    rb = [C['Kn'][str(k)]['nonlinear_B']['over_published_minus_1'] for k in KN_COUETTE]; ra = [C['Kn'][str(k)]['nonlinear_A']['over_published_minus_1'] for k in KN_COUETTE]; rp = [C['Kn'][str(k)]['nonlinear_A']['published_over_model_minus_1'] for k in KN_COUETTE]
    a('- Couette, wall value of |q_x|/|q_y|. Earlier: published R26 reproduced within 0.4 per cent by nonlinear B and 29 to 63 per cent above nonlinear A. Recomputed: B/published - 1 between %s and %s per cent; A is %s to %s per cent below the published value, which means the published value is %s to %s per cent above A.' % (
        spc(min(rb)), spc(max(rb)), pc(-max(ra), 1), pc(-min(ra), 1), pc(min(rp), 1), pc(max(rp), 1)))
    a('')
    (HERE / 'NUMBERS_1D.md').write_text('\n'.join(L), encoding='utf-8')


def accuracy_notes(N):
    Y, G, C = N['poiseuille_yang2019_fig1'], N['poiseuille_gu2009_fig12'], N['couette_gu2009_figs1_3']
    dy = max(max(Y['Kn'][k]['exact'][m]['max_profile_change_n64_to_n96'], Y['Kn'][k]['exact'][m]['max_profile_change_n96_to_n128']) for k in Y['Kn'] for m in ('A', 'B', 'R13'))
    dg = max(G['panels'][p]['max_relative_change_n64_to_n96'][m] for p in 'ab' for m in ('A', 'B', 'R13'))
    dk = max(max(abs(C['Kn'][k]['linear_' + v]['kappa_n64'] / C['Kn'][k]['linear_' + v]['kappa'] - 1), abs(C['Kn'][k]['linear_' + v]['kappa_n128'] / C['Kn'][k]['linear_' + v]['kappa'] - 1)) for k in C['Kn'] for v in 'AB')
    dm = max(abs(C['Kn'][k]['linear_' + v]['kappa_exponential_modes'] / C['Kn'][k]['linear_' + v]['kappa'] - 1) for k in C['Kn'] for v in 'AB')
    du = max(abs(C['Kn'][k]['linear_' + v]['u_gas_over_uw_exponential_modes'] / C['Kn'][k]['linear_' + v]['u_gas_over_uw'] - 1) for k in C['Kn'] for v in 'AB')
    rs = max(C['Kn'][k]['nonlinear_' + v]['residual_norm_recomputed'] for k in C['Kn'] for v in 'AB')
    rr = max(abs(C['Kn'][k]['nonlinear_' + v]['residual_norm_recomputed'] / C['Kn'][k]['nonlinear_' + v]['residual_norm_stored'] - 1) for k in C['Kn'] for v in 'AB')
    pr = C['nonlinear_resolution_pairs']; dp = max(v['max_profile_difference'] for v in pr.values())
    st = max(max(abs(C['Kn'][k]['nonlinear_' + v]['stored_nl_compare']['ratio_wall'] - C['Kn'][k]['nonlinear_' + v]['ratio_wall']), abs(C['Kn'][k]['nonlinear_' + v]['stored_nl_compare']['ratio_rms'] - C['Kn'][k]['nonlinear_' + v]['rms_half_gap_over_published_wall'])) for k in C['Kn'] for v in 'AB')
    e2 = max(abs(C['Kn'][k]['published_R26']['ratio_wall_second_extraction'] / C['Kn'][k]['published_R26']['ratio_wall'] - 1) for k in C['Kn'])
    e1 = max(abs(C['Kn'][k]['published_R26']['ratio_%s_wall_second_extraction' % w] / C['Kn'][k]['published_R26']['ratio_%s_wall' % w] - 1) for k in C['Kn'] for w in ('left', 'right'))
    en = C['published_energy_check']; hb = 0.5 * G['panels']['b']['calibration']['lattice_step_ordinate']; ub = [r['published_R26'] for r in G['panels']['b']['rows'] if r['Kn_nominal'] <= 2.0001]
    h3 = [0.5 * C['Kn'][k]['published_R26']['lattice_step_over_' + q] for k in C['Kn'] for q in ('qx_wall', 'qy_wall')]
    hy = [0.5 * Y['calibration'][k]['lattice_step_u'] / Y['Kn'][k]['published']['R26']['centre_interpolated'] for k in Y['Kn']]
    X1, X2 = N['solver_cross_checks']['poiseuille_in_second_implementation'], N['solver_cross_checks']['nonlinear_wall_speed']
    xb = max(v['same_version']['bulk_interior_nodes'] for v in X1.values()); xw = max(v['same_version']['bulk_wall_nodes'] for v in X1.values()); xr = max(v['same_version']['wall_relations'] for v in X1.values())
    xo = [v['other_version']['R_xy_equation_interior_nodes'] for v in X1.values()]
    ws = {v: [X2['%s u_w %d m/s' % (v, u)]['nonlinear_over_linear_minus_1'] for u in (5, 25, 50)] for v in 'AB'}; wq = {v: [X2['%s u_w %d m/s' % (v, u)]['divided_by_uw_over_50_squared'] for u in (5, 25, 50)] for v in 'AB'}
    wspread = max((max(wq[v]) - min(wq[v])) / np.mean(wq[v]) for v in 'AB')
    notes = [
        'Exact linear Poiseuille solutions (force-driven, Kn = 0.1, 0.5, 1; models A, B, R13): the velocity profile changes by at most %.1e sqrt(2RT_0) between Chebyshev degrees n = 64, 96 and 128 (centre velocity about 0.02 to 0.03), i.e. the values are grid independent to all digits given.' % dy,
        'Exact linear Poiseuille solutions for fig. 12 (26 Knudsen numbers from 0.05 to 4.5): u_slip/u_o and u_max/u_o change by at most %.1e (relative) between n = 64 and n = 96.' % dg,
        'Exact linear Couette solutions: kappa changes by at most %.1e (relative) between n = 64, 96 and 128; a second implementation by exponential modes (independent_check/r26lin.py) gives the same kappa within %.1e and the same u_gas/u_w within %.1e (relative).' % (dk, dm, du),
        'Poiseuille solver against the second implementation: the exact Poiseuille solutions (A and B, Kn = 0.05, 0.1, 0.5, 1, 2), inserted in the linear bulk equations and the wall relations (32), (C3), (C5) of independent_check/r26lin.py (written from the paper for Couette flow) with the body force added to the momentum balance, leave residuals of at most %.0e of the forcing at the interior nodes, %.0e at the wall nodes and %.0e of the slip velocity in the wall relations. With the coefficients of the other model the residual of the R_xy equation is %.1f to %.1f times the forcing, so the test separates A from B.' % (xb, xw, xr, min(xo), max(xo)),
        'Exact R13 Poiseuille solution: a closed form derived here (docstring of poiseuille_r13_closed_form in NUMBERS_1D.py) agrees with the collocation solution of poiseuille_general.solve_r13 within %.0e of the centre velocity over the profile (Kn = 0.1, 0.5, 1) and within %.0e (relative) in u_slip and u_max at the 26 Knudsen numbers of fig. 12.' % (
            N['solver_cross_checks']['r13_closed_form']['yang_fig1_max_profile_difference_over_centre'], N['solver_cross_checks']['r13_closed_form']['fig12_max_relative_difference_26_Kn']),
        'Nonlinear against linear Couette solution: at Kn = 0.5 the stored nonlinear solutions for u_w = 5, 25, 50 m/s give kappa above the exact linear value by %s, %s, %s per cent (A) and %s, %s, %s per cent (B); the excess is proportional to u_w^2 within %s per cent, so the nonlinear solver returns the exact linear solution as u_w tends to zero.' % (
            *[pc(v, 3) for v in ws['A']], *[pc(v, 3) for v in ws['B']], pc(wspread, 2)),
        'Nonlinear Couette solutions (Chebyshev collocation, degree N = 60, 40, 28, 24, 24 for Kn = 0.1, 0.25, 0.5, 0.75, 1): norm of the residual of all equations and wall relations, recomputed here from the stored fields, at most %.1e (the stored norms are reproduced within %.0e relative). Stored pairs of resolutions (N = 48 and 60 at Kn = 0.1; N = 24 and 32 at Kn = 1; A and B): |q_x|/|q_y(wall)| differs by at most %.1e over the half gap.' % (rs, max(rr, 1e-15), dp),
        'The stored comparison independent_check/nl_compare.json (wall ratio and profile rms of nonlinear A, B) is reproduced within %.0e.' % max(st, 1e-15),
        'Published Couette curves: two extractions of fig. 3 with different calibrations (independent_check/figdata.py, tick marks; gu2009_fig3/extract_fig3.py, fixed constants) give the same wall ratio |q_x|/|q_y| within %.1e (relative) once the two walls are averaged; at the single walls they differ by up to %s per cent because of the zero level. Energy balance of the published R26 curves, q_y(wall) of fig. 3 over sigma_xy (fig. 5) times u(wall) (fig. 1): %s at Kn = 0.1, 0.25, 0.5, 1.' % (e2, pc(e1), ', '.join('%.4f' % en[k] for k in en)),
        'Published values carry the resolution of the vector artwork quoted in each section. Half a lattice step is %s to %s per cent of u_max/u_o in fig. 12 (Kn <= 2), %s to %s per cent of the wall heat fluxes in fig. 3 and %s to %s per cent of the centre velocity in Yang fig. 1; differences of that size are not significant.' % (
            pc(hb / max(ub)), pc(hb / min(ub)), pc(min(h3)), pc(max(h3)), pc(min(hy), 3), pc(max(hy), 3))]
    return dict(notes=notes, max_profile_change_yang=dy, max_relative_change_fig12=dg, max_relative_change_kappa=dk, kappa_two_implementations=dm, nonlinear_residual_max=rs, nonlinear_pair_difference_max=dp, stored_nl_compare_difference=st,
                published_wall_ratio_two_extractions=e2, published_single_wall_ratio_two_extractions=e1)


def main():
    N = dict(meta=dict(date='2026-11-28', script='NUMBERS_1D.py', source_folder=str(SRC), units='velocities of Yang fig. 1 in sqrt(2RT_0); fig. 12 in u_o = zeta sqrt(2RT); Couette heat fluxes as |q_x|/|q_y(wall)|; relative differences as fractions (not per cent)',
                       models=dict(A='R26 as printed in Gu & Emerson (2009)', B='R26 with the sign of 2RT dm_ijk/dx_k in the R_ij equation reversed', R13='R13, wall relations without psi, Omega')))
    N['poiseuille_yang2019_fig1'] = numbers_yang(); N['poiseuille_gu2009_fig12'] = numbers_gu12(); N['couette_gu2009_figs1_3'] = numbers_couette()
    N['solver_cross_checks'] = dict(poiseuille_in_second_implementation=check_poiseuille_in_second_implementation(), r13_closed_form=check_r13_closed_form(), nonlinear_wall_speed=check_nonlinear_wall_speed())
    N['numerical_accuracy'] = accuracy_notes(N)
    (HERE / 'NUMBERS_1D.json').write_text(json.dumps(N, indent=1), encoding='utf-8'); write_md(N)
    print('wrote', HERE / 'NUMBERS_1D.json'); print('wrote', HERE / 'NUMBERS_1D.md')
    return N


if __name__ == '__main__':
    main()
