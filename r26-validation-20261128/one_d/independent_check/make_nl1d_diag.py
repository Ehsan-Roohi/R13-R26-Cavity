# -*- coding: utf-8 -*-
"""
Generates nl1d_diag.py = nl1d.py with multipliers SW[...] (default 1) on individual NONLINEAR terms,
used only to see which nonlinear terms the higher moments m_xyy, m_xxy are sensitive to.
The validated solver nl1d.py itself is left untouched; with all switches = 1 both give the same result.
"""
import os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "nl1d.py"), encoding="utf-8").read()

def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old)
    return s.replace(old, new)

s = src
s = rep(s, "SUTH = 144.0 / 273.0\n",
        "SUTH = 144.0 / 273.0\n"
        "SW = dict(phiR_sdu=1.0, phiR_mds=1.0, phiR_Rdu=1.0, phiR_ss=1.0, psiR=1.0, OmR=1.0, M_sig=1.0, M_q=1.0, M_m=1.0,\n"
        "          Q_qdu=1.0, Q_mdu=1.0, Q_sdT=1.0, RR_ss=1.0, RR_q=1.0, RR_sdu=1.0, RR_mdT=1.0, RR_phidu=1.0, RR_Rdu=1.0, RR_Ddu=1.0,\n"
        "          Sig_sdu=1.0, aleph=1.0, BC_Tw=1.0, BC_pa=1.0, BC_u2=1.0)\n")
s = rep(s, "    phi = (phi - b4(12.0 / C1 * mu / rho) * bstf4(Ta) + b4(4.0 * mu / (C1 * p * rho)) * bstf4(Tb)\n"
           "           - b4(12.0 / 7.0 * mu / (C1 * p)) * bstf4(Tc) - b4(C2 / C1 / rho) * bstf4(Td))\n",
        "    phi = (phi - SW['phiR_sdu'] * b4(12.0 / C1 * mu / rho) * bstf4(Ta) + SW['phiR_mds'] * b4(4.0 * mu / (C1 * p * rho)) * bstf4(Tb)\n"
        "           - SW['phiR_Rdu'] * b4(12.0 / 7.0 * mu / (C1 * p)) * bstf4(Tc) - SW['phiR_ss'] * b4(C2 / C1 / rho) * bstf4(Td))\n")
s = rep(s, "    psi = (psi - b3(27.0 / 7.0 * mu / (Y1 * p)) * bstf3(T1)", "    psi = psi + SW['psiR'] * (0.0 - b3(27.0 / 7.0 * mu / (Y1 * p)) * bstf3(T1)")
s = rep(s, "    Om = (Om - b1(4.0 * mu) * d_R_rho[:, :, 1]\n          - b1(56.0 / 5.0 * mu / rho)",
        "    Om = Om - b1(4.0 * mu) * d_R_rho[:, :, 1]\n    Om = Om + SW['OmR'] * (0.0\n          - b1(56.0 / 5.0 * mu / rho)")
s = rep(s, "    Sig = -0.8 * bstf2(grad(t['dq'])) - 2.0 * bstf2(np.einsum('bki,bjk->bij', sig, dug))",
        "    Sig = -0.8 * bstf2(grad(t['dq'])) - SW['Sig_sdu'] * 2.0 * bstf2(np.einsum('bki,bjk->bij', sig, dug))")
s = rep(s, "    Q = (-3.5 * np.einsum('bik,bk->bi', sig, dthg) - b1(th) * divsig",
        "    Q = (-SW['Q_sdT'] * 3.5 * np.einsum('bik,bk->bi', sig, dthg) - b1(th) * divsig")
s = rep(s, "         - 0.4 * (3.5 * np.einsum('bk,bik->bi', q, dug)", "         - SW['Q_qdu'] * 0.4 * (3.5 * np.einsum('bk,bik->bi', q, dug)")
s = rep(s, "         - b1(t['dDl'] / 6.0) * EY - np.einsum('bijk,bjk->bi', m, dug))",
        "         - b1(t['dDl'] / 6.0) * EY - SW['Q_mdu'] * np.einsum('bijk,bjk->bi', m, dug))")
s = rep(s, "        M = (3.0 * bstf3(np.einsum('bij,bk->bijk', sig, divsig)) / b3(rho)\n"
           "             - 2.4 * bstf3(np.einsum('bi,bjk->bijk', q, dug))\n"
           "             - 3.0 * bstf3(np.einsum('blij,bkl->bijk', m, dug))\n",
        "        M = (SW['M_sig'] * 3.0 * bstf3(np.einsum('bij,bk->bijk', sig, divsig)) / b3(rho)\n"
        "             - SW['M_q'] * 2.4 * bstf3(np.einsum('bi,bjk->bijk', q, dug))\n"
        "             - SW['M_m'] * 3.0 * bstf3(np.einsum('blij,bkl->bijk', m, dug))\n")
s = rep(s, "        RR = (-b2(2.0 / 3.0 * p / mu / rho) * bstf2(np.einsum('bki,bjk->bij', sig, sig))\n"
           "              - 5.6 * bstf2(np.einsum('bi,bj->bij', q, dthg))\n"
           "              + 5.6 * bstf2(np.einsum('bi,bj->bij', q, divsig)) / b2(rho)\n",
        "        RR = (-SW['RR_ss'] * b2(2.0 / 3.0 * p / mu / rho) * bstf2(np.einsum('bki,bjk->bij', sig, sig))\n"
        "              - SW['RR_q'] * 5.6 * bstf2(np.einsum('bi,bj->bij', q, dthg))\n"
        "              + SW['RR_q'] * 5.6 * bstf2(np.einsum('bi,bj->bij', q, divsig)) / b2(rho)\n")
s = rep(s, "              - b2(4.0 * th) * (bstf2(A1) + bstf2(A2) - 2.0 / 3.0 * sig * b2(t['divu']))\n",
        "              - SW['RR_sdu'] * b2(4.0 * th) * (bstf2(A1) + bstf2(A2) - 2.0 / 3.0 * sig * b2(t['divu']))\n")
s = rep(s, "              - 9.0 * np.einsum('bijk,bk->bij', m, dthg)\n              - 2.0 * np.einsum('bijkl,bkl->bij', phi, dug)\n",
        "              - SW['RR_mdT'] * 9.0 * np.einsum('bijk,bk->bij', m, dthg)\n"
        "              - SW['RR_phidu'] * 2.0 * np.einsum('bijkl,bkl->bij', phi, dug)\n")
s = rep(s, "              - (6.0 / 7.0 * C6 + 0.8 * bstf2(B1) + 2.0 * bstf2(B2))\n              - b2(14.0 / 15.0 * Dl) * bstf2(dug)\n",
        "              - SW['RR_Rdu'] * (6.0 / 7.0 * C6 + 0.8 * bstf2(B1) + 2.0 * bstf2(B2))\n"
        "              - SW['RR_Ddu'] * b2(14.0 / 15.0 * Dl) * bstf2(dug)\n")
s = rep(s, "        r_D = dOm[:, 1] + 2.0 / 3.0 * p / mu * Dl + 8.0 * p * d_q_rho[:, 1] - aleph\n",
        "        r_D = dOm[:, 1] + 2.0 / 3.0 * p / mu * Dl + 8.0 * p * d_q_rho[:, 1] - SW['aleph'] * aleph\n")
# wall relations: optional removal of the nonlinear factors
s = rep(s, "    sq = np.sqrt(th)\n    Tw = 1.0 / th\n    ut = t['u'][ib, 0] - uw\n    uh = ut / sq\n"
           "    pa = p + s_nn / 2.0 - (30.0 * R_nn + 7.0 * Dl) / (840.0 * th) - f_nnnn / (24.0 * th)\n",
        "    sq = np.sqrt(th)\n    Tw = 1.0 + SW['BC_Tw'] * (1.0 / th - 1.0)\n    ut = t['u'][ib, 0] - uw\n    uh = SW['BC_u2'] * ut / sq\n"
        "    pa = p + SW['BC_pa'] * (s_nn / 2.0 - (30.0 * R_nn + 7.0 * Dl) / (840.0 * th) - f_nnnn / (24.0 * th))\n")
s = s.replace('"""\nIndependent solver for the FULL', '"""\n[GENERATED by make_nl1d_diag.py from nl1d.py: diagnostic copy with term switches SW]\nIndependent solver for the FULL', 1)
open(os.path.join(here, "nl1d_diag.py"), "w", encoding="utf-8").write(s)
print("written nl1d_diag.py")
