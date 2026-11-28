# -*- coding: utf-8 -*-
"""
Validation of the nonlinear solver nl1d.py:
 (1) small wall speed: must reproduce the exact linear solutions (r26lin.Solution, R13 closed forms)
 (2) exact identities of the nonlinear problem: q_y + sigma_xy u = 0, p + sigma_yy = const, sigma_xy = const
 (3) resolution check (N and N+8)
"""
import sys, time
import numpy as np
import nl1d as NL
import r26lin as L
from r13_control import r13_general

def shear_numbers(mdl, Z):
    """values at the upper wall (node 0), in the normalisation of the linear solver"""
    U = mdl.U
    s = Z[5].mean()
    out = dict(sigma_over_pU=s / U, ugas_over_uw=Z[1, 0] / U, qx_wall_over_sigma=Z[6, 0] / s)
    if mdl.NF == 16:
        out['mxyy_wall_over_sigma'] = Z[10, 0] / s
        out['mxxx_wall_over_sigma'] = Z[8, 0] / s
        out['Rxy_wall_over_sigma'] = Z[14, 0] / s
    return out

if __name__ == "__main__":
    Kn = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 28
    Usmall = 1e-4
    print("== (1) linear limit, U = %g, Kn = %g, N = %d ==" % (Usmall, Kn, N))
    for ver in ('A', 'B'):
        t0 = time.time()
        mdl = NL.R26(Kn, Usmall, N=N, version=ver, law='sutherland')
        Z, hist = NL.solve(mdl)
        nl = shear_numbers(mdl, Z)
        lin = L.Solution(Kn, ver).summary()
        print(" R26 %s: |F| history %s  (%.1f s)" % (ver, " ".join("%.1e" % h for h in hist), time.time() - t0))
        for k in ('sigma_over_pU', 'ugas_over_uw', 'qx_wall_over_sigma', 'mxyy_wall_over_sigma', 'mxxx_wall_over_sigma',
                  'Rxy_wall_over_sigma'):
            print("    %-22s nonlinear code %+.8f   exact linear %+.8f   diff %.1e" % (k, nl[k], lin[k], nl[k] - lin[k]))
        print("    even sector size (should be O(U^2)): max|theta-1| %.2e, max|q_y| %.2e" % (np.abs(Z[2] - 1).max(), np.abs(Z[7]).max()))
    for higher, f in (('none', 0.0), ('psiOmega', 1.0)):
        mdl = NL.R13(Kn, Usmall, N=N, higher=higher)
        Z, hist = NL.solve(mdl)
        nl = shear_numbers(mdl, Z)
        r = r13_general(Kn, f, f)
        pr = r['prof'](np.array([r['h']]))
        lin = dict(sigma_over_pU=r['sigma'], ugas_over_uw=pr['u'][0], qx_wall_over_sigma=pr['q'][0] / r['sigma'])
        print(" R13 (%s): |F| history %s" % (higher, " ".join("%.1e" % h for h in hist)))
        for k in lin:
            print("    %-22s nonlinear code %+.8f   exact linear %+.8f   diff %.1e" % (k, nl[k], lin[k], nl[k] - lin[k]))

    U = 50.0 / np.sqrt(208.0 * 273.0)
    print("\n== (2),(3) full problem U = %.6f, Kn = %g ==" % (U, Kn))
    for ver in ('A', 'B'):
        res = {}
        for NN in (N, N + 8):
            t0 = time.time()
            mdl = NL.R26(Kn, U, N=NN, version=ver)
            Z, hist = NL.solve(mdl)
            res[NN] = (mdl, Z)
            print(" R26 %s N=%d: |F| %s (%.1f s)" % (ver, NN, " ".join("%.1e" % h for h in hist), time.time() - t0))
        mdl, Z = res[N + 8]
        p = Z[0] * Z[2]
        print("    identities: max|q_y + s_xy u| %.2e, range of p + s_yy %.2e, range of s_xy %.2e"
              % (np.abs(Z[7] + Z[5] * Z[1]).max(), np.ptp(p + Z[4]), np.ptp(Z[5])))
        a = shear_numbers(*res[N]); b = shear_numbers(*res[N + 8])
        print("    resolution: " + ", ".join("%s %.6f/%.6f" % (k, a[k], b[k]) for k in a))
        print("    ratio |q_x|/|q_y| at the wall: %.5f ; theta at wall %.5f, at centre %.5f ; symmetry u(+h)+u(-h) = %.1e"
              % (abs(Z[6, 0] / Z[7, 0]), Z[2, 0], NL.interp_cheb(mdl.y, Z[2], 0.0)[0], Z[1, 0] + Z[1, -1]))
