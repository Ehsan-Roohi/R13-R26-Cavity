# -*- coding: utf-8 -*-
"""
Control with the published R13 curves (no sign question exists for R13).
Linearised R13 for plane Couette flow:
     q'' = (5/9) q,   R_xy = -(12/5) q',   m_xyy = 0,   u = -sigma y - (2/5) q
with the wall relations (32) and (C3) in two forms:
   f = 0 : as stated in the paper for R13 ("without the higher-order moments psi_nnt and Omega_t")
   f = 1 : (32), (C3) with psi_nnt, Omega_t evaluated from the R field with the gradient closures
           psi_xyy = -(72/(35 Y1)) R',  Omega_x = -4 R'   (what a code would do if the terms were left switched on)
The published ratio |q_x|/|q_y(wall)| and u_gas(wall)/u_w are compared with both.
"""
import json, os
import numpy as np
import r26lin as L
import figdata as F

SQ = L.SQ
EPS = 50.0 / np.sqrt(208.0 * 273.0)
KNS = [0.1, 0.25, 0.5, 0.75, 1.0]
here = os.path.dirname(os.path.abspath(__file__))

def r13_general(Kn, f_psi=0.0, f_Om=0.0, Y1=L.Y1_PAPER, U=1.0):
    h = SQ / (2 * Kn)
    lam = np.sqrt(5.0) / 3.0
    apsi = 72.0 / (35.0 * Y1)
    # unknowns: sigma, A  (q = A sinh(lam y)); lower wall y = -h, n = +y, wall velocity -U
    def res(v):
        sig, A = v
        y = -h
        q = A * np.sinh(lam * y)
        dq = A * lam * np.cosh(lam * y)
        R = -(12.0 / 5.0) * dq
        dR = -(4.0 / 3.0) * q
        psi = -apsi * dR * f_psi
        Om = -4.0 * dR * f_Om
        u = -sig * y - 0.4 * q
        us = u + U
        r1 = us + SQ * sig + 0.2 * q - Om / 280.0 - psi / 36.0
        r2 = q + (5.0 / 18.0) * SQ * (7 * sig + R) + (5.0 / 3.0) * us + 5.0 * psi / 81.0 + Om / 56.0
        return np.array([r1, r2])
    r0 = res(np.zeros(2))
    J = np.array([res(np.eye(2)[j]) - r0 for j in range(2)]).T
    sig, A = np.linalg.solve(J, -r0)
    def prof(y):
        y = np.asarray(y, dtype=float)
        q = A * np.sinh(lam * y)
        return dict(q=q, u=-sig * y - 0.4 * q)
    return dict(sigma=sig, A=A, h=h, prof=prof)

if __name__ == "__main__":
    f3, _ = F.fig3()
    f1, _ = F.fig1()
    f5, _ = F.fig5()
    out = []
    print("R13 control: published vs linearised R13 with wall relations (32),(C3)")
    print("  Kn   published: ratio  u_gas/u_w | as stated (no psi, Omega): ratio (rel)  u_gas/u_w (rel) | with psi, Omega from R: ratio (rel) u_gas/u_w (rel)")
    for Kn in KNS:
        qx = f3[Kn][("qx", "R13")]["val"]; qy = f3[Kn][("qy", "R13")]["val"]
        u = f1[Kn][("u", "R13")]["val"]
        pub_ratio = 0.5 * (abs(qx[0]) + abs(qx[-1])) / (0.5 * (abs(qy[0]) + abs(qy[-1])))
        pub_u = 0.5 * (abs(u[0]) + abs(u[-1])) / 50.0
        row = dict(Kn=Kn, pub_ratio=pub_ratio, pub_ugas=pub_u)
        txt = "  %.2f   %.4f   %.4f   |" % (Kn, pub_ratio, pub_u)
        for name, fp, fo in (("as_stated", 0.0, 0.0), ("with_psi_Omega", 1.0, 1.0)):
            r = r13_general(Kn, fp, fo)
            pr = r["prof"](np.array([r["h"]]))
            ug = pr["u"][0]
            ratio = abs(pr["q"][0] / r["sigma"]) / (ug * EPS)
            row[name] = dict(ratio=ratio, ugas=ug, sigma=r["sigma"], rel_ratio=ratio / pub_ratio - 1, rel_u=ug / pub_u - 1)
            txt += "  %.4f (%+5.1f%%)  %.4f (%+5.2f%%)  |" % (ratio, 100 * (ratio / pub_ratio - 1), ug, 100 * (ug / pub_u - 1))
        out.append(row)
        print(txt)
    # shear stress: published sigma_R13 * const should be Kn-independent
    print("\n  implied p u_w/sqrt(RT) [Pa] = published sigma_xy(R13) / model sigma:")
    for Kn in (0.1, 0.25, 0.5, 1.0):
        s_pub = f5[Kn]["R13"]
        a = r13_general(Kn, 0, 0)["sigma"]; b = r13_general(Kn, 1, 1)["sigma"]
        print("   Kn=%.2f  as stated %.5f   with psi, Omega %.5f" % (Kn, s_pub / a, s_pub / b))
    with open(os.path.join(here, "r13_control.json"), "w") as fh:
        json.dump(out, fh, indent=1)
