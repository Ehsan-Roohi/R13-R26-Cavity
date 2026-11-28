"""Out-of-sample test: velocity profiles of Yang, Tang & Yang (2019) fig. 1 (force-driven Poiseuille flow, Kn = 0.1, 0.5, 1; NSF, R13, R26, DVM) against exact
linear solutions.  Kn = 0.01 is left out of the scores: there the velocity is 0.23 sqrt(2RT0) and the published curves carry second-order (heating) effects.
Marker anchoring: circles and squares by the centre of the box; triangles by the centroid of the vertices (at Kn = 0.01 this puts the R26 wall value between
R13 and DVM, the box centre would put it above R13).  The NSF circles against the exact NSF solution check the axis calibration.
Scores: r.m.s. difference over the published markers divided by the published centre velocity; wall and centre values."""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H / 'yang2019_fig1')); sys.dont_write_bytecode = True
from extract_fig1 import out as PUB
from poiseuille_general import solve, solve_r13, nsf
S2 = np.sqrt(2.0)
def clean(m, colu):
    """drop the legend marker (not on the grid y = -0.5 + 0.02 k); returns y, u"""
    k = np.abs(m[:, 0] / 0.02 - np.round(m[:, 0] / 0.02)) < 0.08; return m[k, 0], m[k, colu]
def score(y, u, ym, um): v = np.interp(ym, y[::-1], u[::-1]) / S2; return float(np.sqrt(np.mean((v - um) ** 2)) / np.interp(0.0, ym, um)), v
res = {}
print('axis check, NSF circles against the exact NSF solution (first-order slip):')
for p in 'bcd':
    Kn = PUB[p]['Kn']; ym, um = clean(PUB[p]['NSF'], 2); _, un = nsf(Kn, y=ym); print('   Kn %-4g  %d markers, max |difference| %.5f (centre velocity %.5f)' % (Kn, len(ym), float(np.abs(un / S2 - um).max()), float(np.interp(0, ym, um))))
VR26 = [('printed (Gu & Emerson 2009, Maxwell rates)', dict()),
        ('opposite sign of 2RT dm/dx in R_ij', dict(b2m=-1.0)),
        ('Yang as printed: rates m, R = 1; q 2/3; Omega without div R', dict(am=1.0, ar=1.0, om=0.0)),
        ('BGK rates q, m, R = 1', dict(aq=1.0, am=1.0, ar=1.0)),
        ('opposite sign + BGK rates q, m, R', dict(b2m=-1.0, aq=1.0, am=1.0, ar=1.0)),
        ('opposite sign + BGK rates + Omega without div R', dict(b2m=-1.0, aq=1.0, am=1.0, ar=1.0, om=0.0)),
        ('rates q 2/3; m, R = 1; C1 = Y1 = 1', dict(am=1.0, ar=1.0, C1=1.0, Y1=1.0)),
        ('printed, psi and Omega dropped from the wall rows', dict(wpsi=0.0, wom=0.0)),
        ('printed, psi, Omega and phi dropped from the wall rows', dict(wpsi=0.0, wom=0.0, wphi=0.0))]
VR13 = [('R13, wall rows without psi, Omega (as stated in 2009)', dict(w=0.0)), ('R13, wall rows with psi, Omega from the closures', dict(w=1.0)),
        ('R13, BGK rate for q, without psi, Omega', dict(w=0.0, aq=1.0))]
for model, VV, fun, colu in (('R26', VR26, solve, 1), ('R13', VR13, solve_r13, 2)):
    pub = {p: clean(PUB[p][model], colu) for p in 'bcd'}
    print('\npublished %s:  ' % model + '   '.join('Kn %g: wall %.5f centre %.5f (DVM %.5f, %.5f)' % (PUB[p]['Kn'], pub[p][1][0], np.interp(0.0, *pub[p]), PUB[p]['DVM'][0, 1], np.interp(0.0, PUB[p]['DVM'][:, 0], PUB[p]['DVM'][:, 1])) for p in 'bcd'))
    print('%-62s %s' % ('variant', '   '.join('Kn %-4g wall    centre  rms%%' % PUB[p]['Kn'] for p in 'bcd')))
    for name, kw in VV:
        row = []; res[name] = {}
        for p in 'bcd':
            Kn = PUB[p]['Kn']; r = fun(Kn, **kw); e, v = score(r['y'], r['u'], *pub[p])
            res[name][str(Kn)] = dict(u_wall=r['u_wall'] / S2, u_centre=r['u_max'] / S2, rms=e, pub_wall=float(pub[p][1][0]), pub_centre=float(np.interp(0.0, *pub[p])))
            row.append('%.5f %.5f %5.2f' % (r['u_wall'] / S2, r['u_max'] / S2, 100 * e))
        print('%-62s %s' % (name, '          '.join(row)))
(H / 'POISEUILLE_VS_YANG_FIG1.json').write_text(json.dumps(res, indent=1))
