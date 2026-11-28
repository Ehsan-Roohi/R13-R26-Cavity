# -*- coding: utf-8 -*-
"""
Exploration (linear theory): which wall treatment of q_tau would reproduce the PUBLISHED R13 curve?
Linearised R13 bulk:  q'' = (5/9) q, R = -(12/5) q', u = -sigma y - (2/5) q - m_bulk (m_bulk = 0).
Wall treatments tried at the lower wall (n = +y):
  f_ps, f_Om : psi_nnt, Omega_t (from the gradient closures applied to R) kept in (32) and (C3)
  f_m        : a wall value m_nnt taken from the wall relation (C5) (instead of the closure value 0) and used in (32), (C3)
  cu, cR, cs : multipliers of the u_tau, R_nt and sigma_nt terms of (C3)
The published values are divided by the nonlinear/linear factor of the stated R13 model (nl_solutions) before comparison.
"""
import numpy as np
import r26lin as L
import pubdata as P

SQ = L.SQ

def r13_variant(Kn, f_ps=0.0, f_Om=0.0, f_m=0.0, cu=1.0, cR=1.0, cs=1.0, f_phi=0.0, U=1.0):
    h = SQ / (2 * Kn)
    lam = np.sqrt(5.0) / 3.0
    apsi = 72.0 / (35.0 * L.Y1_PAPER)
    def res(v):
        sig, A, mw = v
        y = -h
        q = A * np.sinh(lam * y); dq = A * lam * np.cosh(lam * y)
        R = -(12.0 / 5.0) * dq; dR = -(4.0 / 3.0) * q
        psi = -apsi * dR * f_ps; Om = -4.0 * dR * f_Om
        u = -sig * y - 0.4 * q
        us = u + U
        m = mw * f_m
        r1 = us + SQ * sig + 0.5 * m + 0.2 * q - Om / 280.0 - psi / 36.0
        r2 = (q + (5.0 / 18.0) * SQ * (7 * cs * sig + cR * R) + cu * (5.0 / 3.0) * us + (10.0 / 9.0) * m
              + 5.0 * psi / 81.0 + Om / 56.0)
        r3 = mw + SQ * (sig + R / 7.0) + 0.4 * q + (2.0 / 3.0) * us + psi / 18.0 + Om / 140.0
        return np.array([r1, r2, r3])
    r0 = res(np.zeros(3))
    J = np.array([res(np.eye(3)[j]) - r0 for j in range(3)]).T
    sig, A, mw = np.linalg.solve(J, -r0)
    q_w = A * np.sinh(lam * h)                 # upper wall
    ug = -sig * h - 0.4 * q_w
    return abs(q_w / sig) / (ug * P.EPS), ug

if __name__ == "__main__":
    import nl_compare as C
    # nonlinear/linear factor of the stated R13 model
    fac = {}
    for Kn in P.KNS:
        s = C.load('R13_none', Kn)
        fac[Kn] = abs(s['Z'][6, 0] / s['Z'][7, 0]) / r13_variant(Kn)[0]
    pubr = {Kn: abs(P.published(Kn, 'R13')['r_qx'][0]) for Kn in P.KNS}
    pubu = {Kn: abs(P.published(Kn, 'R13')['u_over_uw'][0]) for Kn in P.KNS}
    print("nonlinear/linear factor of the wall ratio (stated R13):", {k: round(v, 4) for k, v in fac.items()})
    print("published R13 wall ratio / that factor (target for a linear model):", {k: round(pubr[k] / fac[k], 4) for k in P.KNS})
    tests = [("as stated", {}), ("psi, Omega kept", dict(f_ps=1, f_Om=1)), ("psi only", dict(f_ps=1)), ("Omega only", dict(f_Om=1)),
             ("m_nnt wall value from (C5)", dict(f_m=1)), ("m_nnt from (C5) and psi, Omega kept", dict(f_m=1, f_ps=1, f_Om=1)),
             ("u_tau term of (C3) x 1.04", dict(cu=1.04)), ("R_nt term of (C3) x 1.6", dict(cR=1.6)),
             ("R_nt term of (C3) x 2", dict(cR=2.0)), ("sigma term of (C3) x 0.966", dict(cs=0.966))]
    print("\n %-40s " % "wall treatment" + "  ".join("Kn=%-5g" % k for k in P.KNS) + "   (linear wall ratio / target - 1; then u_gas/u_w / published - 1)")
    for name, kw in tests:
        r = [r13_variant(Kn, **kw) for Kn in P.KNS]
        print(" %-40s " % name + "  ".join("%+6.1f%%" % (100 * (r[i][0] / (pubr[Kn] / fac[Kn]) - 1)) for i, Kn in enumerate(P.KNS))
              + "   | " + "  ".join("%+5.2f%%" % (100 * (r[i][1] / pubu[Kn] - 1)) for i, Kn in enumerate(P.KNS)))
