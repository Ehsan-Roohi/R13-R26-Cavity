# -*- coding: utf-8 -*-
"""
Extra runs of the nonlinear R26 solver:
 (1) resolution checks (other N),
 (2) sensitivity of the version-B result to modelling choices that the paper does not fix:
     viscosity law (Sutherland as in the paper / mu ~ T), and the normalisation of the gas amount
     (mean density fixed / pressure at the centre fixed),
 (3) dependence on the wall speed (size of the nonlinear terms): u_w = 5, 25, 50 m/s for versions A and B at Kn = 0.5.
"""
import os, time, json
import numpy as np
import nl1d as NL

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "nl_solutions")
U = 50.0 / np.sqrt(208.0 * 273.0)

def numbers(mdl, Z):
    s = Z[5].mean()
    return dict(wall_ratio=float(abs(Z[6, 0] / Z[7, 0])), ugas=float(Z[1, 0] / mdl.U), mxyy_ratio=float(abs(Z[10, 0] / Z[7, 0])),
                mxxy_ratio=float(abs(Z[9, 0] / Z[7, 0])), sigma=float(s), qx_over_sigma=float(Z[6, 0] / s),
                p_centre=float((Z[0] * Z[2])[mdl.N // 2]), th_wall=float(Z[2, 0]))

def run(tag, **kw):
    t0 = time.time()
    mdl = NL.R26(**kw)
    Z, hist = NL.solve(mdl)
    r = numbers(mdl, Z)
    r.update(tag=tag, final_residual=float(hist[-1]), iterations=len(hist) - 1)
    np.savez(os.path.join(out, "extra_%s.npz" % tag), y=mdl.y, Z=Z, hist=np.array(hist), h=mdl.h, U=mdl.U)
    print("%-34s |F| %.1e  wall ratio %.5f  u_gas/u_w %.5f  m_xyy/q_y %.5f  m_xxy/q_y %.5f  sigma %.6f  p(centre) %.5f  (%.0f s)"
          % (tag, hist[-1], r['wall_ratio'], r['ugas'], r['mxyy_ratio'], r['mxxy_ratio'], r['sigma'], r['p_centre'], time.time() - t0),
          flush=True)
    return r

if __name__ == "__main__":
    rows = []
    print("(1) resolution")
    for ver in ('B', 'A'):
        rows.append(run("res_%s_Kn1_N24" % ver, Kn=1.0, U=U, N=24, version=ver))
        rows.append(run("res_%s_Kn1_N32" % ver, Kn=1.0, U=U, N=32, version=ver))
        rows.append(run("res_%s_Kn0.1_N48" % ver, Kn=0.1, U=U, N=48, version=ver))
        rows.append(run("res_%s_Kn0.1_N60" % ver, Kn=0.1, U=U, N=60, version=ver))
    print("(2) sensitivity of version B")
    for Kn, N in ((0.5, 28), (1.0, 24)):
        rows.append(run("B_Kn%g_sutherland_mass" % Kn, Kn=Kn, U=U, N=N, version='B'))
        rows.append(run("B_Kn%g_maxwell_mass" % Kn, Kn=Kn, U=U, N=N, version='B', law='maxwell'))
        rows.append(run("B_Kn%g_sutherland_pcentre" % Kn, Kn=Kn, U=U, N=N, version='B', constraint='pcentre'))
    print("(3) wall-speed dependence at Kn = 0.5")
    for ver in ('B', 'A'):
        for uw in (5.0, 25.0, 50.0):
            rows.append(run("%s_Kn0.5_uw%g" % (ver, uw), Kn=0.5, U=uw / np.sqrt(208.0 * 273.0), N=28, version=ver))
    with open(os.path.join(here, "nl_extra.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    print("done", flush=True)
