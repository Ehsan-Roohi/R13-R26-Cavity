# -*- coding: utf-8 -*-
"""
Production runs of the nonlinear solver (nl1d.py) at the conditions of the paper:
u_w = 50 m/s, T_w = 273 K, argon (R = 208 J/kg/K, Sutherland viscosity), alpha = 1,
Kn = 0.1, 0.25, 0.5, 0.75, 1.0.
Models: R26 version A (as printed), R26 version B (opposite sign of 2 RT d_k m_ijk in (20)),
R13 with the wall relations as stated ('none') and with psi, Omega kept ('psiOmega', 'all').
Solutions are stored in nl_solutions/*.npz.
usage: python nl_run.py [model ...]     (default: all)
"""
import os, sys, time, json
import numpy as np
import nl1d as NL

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "nl_solutions")
os.makedirs(out, exist_ok=True)
U = 50.0 / np.sqrt(208.0 * 273.0)
NRES = {0.1: 60, 0.25: 40, 0.5: 28, 0.75: 24, 1.0: 24}
KNS = [0.5, 0.75, 1.0, 0.25, 0.1]
models = sys.argv[1:] if len(sys.argv) > 1 else ['R26_B', 'R26_A', 'R13_none', 'R13_psiOmega']

def make(model, Kn, N, Uw=U):
    if model.startswith('R26'):
        return NL.R26(Kn, Uw, N=N, version=model[-1])
    return NL.R13(Kn, Uw, N=N, higher=model.split('_')[1])

def run(model, Kn, N, Uw=U, tag=""):
    fn = os.path.join(out, "%s_Kn%g_N%d%s.npz" % (model, Kn, N, tag))
    if os.path.exists(fn):
        return fn
    t0 = time.time()
    mdl = make(model, Kn, N, Uw)
    Z, hist = NL.solve(mdl)
    np.savez(fn, y=mdl.y, Z=Z, hist=np.array(hist), Kn=Kn, U=Uw, N=N, h=mdl.h, names=np.array(mdl.names))
    print("%-13s Kn=%.2f N=%d  iterations %d  final |F| %.2e  wall ratio |qx/qy| %.5f  u_gas/u_w %.5f  (%.0f s)"
          % (model, Kn, N, len(hist) - 1, hist[-1], abs(Z[6, 0] / Z[7, 0]), Z[1, 0] / Uw, time.time() - t0), flush=True)
    return fn

if __name__ == "__main__":
    for model in models:
        for Kn in KNS:
            run(model, Kn, NRES[Kn])
    # (resolution checks and sensitivity runs are in nl_extra.py)
    print("done", flush=True)
