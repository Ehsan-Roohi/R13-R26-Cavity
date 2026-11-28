# -*- coding: utf-8 -*-
"""
Item 2.  Exact solution of the linearised R26 plane-Couette problem, versions
A (as printed) and B (opposite sign of 2 RT d_k m_ijk in the R_ij equation),
with three independent routes:
  (1) generic tensor formulation + exponential modes (r26lin.Solution)
  (2) hand-reduced closed form (r26lin.closed_form_R26)
  (3) second-order finite differences with grid refinement (r26lin.fd_R26)
"""
import json, os
import numpy as np
import r26lin as L

here = os.path.dirname(os.path.abspath(__file__))
KNS = [0.1, 0.25, 0.5, 0.75, 1.0]
print("STF projector self-test (max error):  %.2e" % L.selftest_stf())

# trace-free gradient factors actually used (for the record)
t = L.tensors(np.zeros(6), np.array([0, 1.0, 0, 0, 0, 0]), np.zeros(6), L.coefficients('A'))
print("d_<y sigma_xy> factors: (xyy) %.6f  (xxx) %.6f" % (L.stf3(L.outer_e(t['dsig']))[0, 1, 1],
                                                          L.stf3(L.outer_e(t['dsig']))[0, 0, 0]))
g = L.stf4(L.outer_e(L.T_m(1.0, 0.0)))
print("d_<y m_xyy> factors : (xyyy) %.6f = 15/28 ? %.6f ; (xxxy) %.6f = -3/14 ? %.6f"
      % (g[0, 1, 1, 1], 15 / 28, g[0, 0, 0, 1], -3 / 14))
g = L.stf4(L.outer_e(L.T_m(0.0, 1.0)))
print("d_<y m_xxx> factors : (xyyy) %.6f ; (xxxy) %.6f = 1/4" % (g[0, 1, 1, 1], g[0, 0, 0, 1]))

results = {}
for ver in ('A', 'B'):
    cf = L.coefficients(ver)
    lams, deg, low = L.decay_rates(cf)
    pos = np.sort(lams[lams.real > 0].real)
    print("\n=== version %s ===  det P(lambda): degree %d, lowest power %d" % (ver, deg, low))
    print("   roots lambda (units p/(mu sqrt(RT))):", np.array2string(np.sort_complex(lams), precision=6))
    s = +1.0 if ver == 'A' else -1.0
    cfm = L.closed_form_R26(0.5, s)
    print("   closed-form quartic roots: %.8f %.8f ; own rate of m_xxx sqrt(3 C1/2) = %.8f"
          % (cfm['lam'][0], cfm['lam'][1], np.sqrt(1.5 * L.C1_PAPER)))
    results[ver] = dict(decay_rates=pos.tolist(), rows=[])
    for Kn in KNS:
        S = L.Solution(Kn, ver)
        sm = S.summary()
        res_bulk = S.max_bulk_residual()
        # closed form
        cfm = L.closed_form_R26(Kn, s)
        pr = cfm['prof'](np.array([cfm['h']]))
        cf_sum = dict(sigma=cfm['sigma'], q=pr['q'][0] / cfm['sigma'], u=pr['u'][0], m=pr['m'][0] / cfm['sigma'])
        d_cf = max(abs(cf_sum['sigma'] - sm['sigma_over_pU']), abs(cf_sum['q'] - sm['qx_wall_over_sigma']),
                   abs(cf_sum['u'] - sm['ugas_over_uw']), abs(cf_sum['m'] - sm['mxyy_wall_over_sigma']))
        # finite differences, grid refinement
        fd = {}
        for N in (200, 400, 800, 1600):
            f = L.fd_R26(Kn, N, s)
            fd[N] = np.array([f['sigma'], f['q_wall'] / f['sigma'], f['u_wall'], f['m_wall'] / f['sigma']])
        ex = np.array([sm['sigma_over_pU'], sm['qx_wall_over_sigma'], sm['ugas_over_uw'], sm['mxyy_wall_over_sigma']])
        err = {N: np.abs(fd[N] - ex).max() for N in fd}
        rich = (4 * fd[1600] - fd[800]) / 3.0
        order = np.log2(err[400] / err[800])
        row = dict(sm)
        row.update(bulk_residual=res_bulk, bc_residual=S.bc_res, min_sv=float(S.svmin.max()),
                   imag=S.imag_max, c0=float(abs(S.z[0])), closed_form_diff=d_cf,
                   fd_err={str(N): float(err[N]) for N in err}, fd_order=float(order),
                   fd_richardson_err=float(np.abs(rich - ex).max()))
        results[ver]['rows'].append(row)
        print("Kn=%.2f  sigma/(pU/sqrt(RT))=%+.6f  u_gas(wall)/u_w=%.6f  qx(wall)/(sigma sqrt(RT))=%+.6f  "
              "mxyy(wall)/(sigma sqrt(RT))=%+.6f" % (Kn, sm['sigma_over_pU'], sm['ugas_over_uw'],
                                                      sm['qx_wall_over_sigma'], sm['mxyy_wall_over_sigma']))
        print("         checks: bulk residual (all tensor components) %.1e, wall residual %.1e, null-vector sv %.1e, "
              "imag %.1e, |c0| %.1e" % (res_bulk, S.bc_res, S.svmin.max(), S.imag_max, abs(S.z[0])))
        print("         closed form - generic: %.1e ;  FD error N=200/400/800/1600: %.1e %.1e %.1e %.1e (order %.2f), "
              "Richardson %.1e" % (d_cf, err[200], err[400], err[800], err[1600], order, np.abs(rich - ex).max()))

# R13 and NSF for reference
print("\n=== linearised R13 (wall relations (32), (C3) without psi, Omega), and NSF with first-order slip ===")
results['R13'] = dict(decay_rates=[np.sqrt(5) / 3], rows=[])
results['NSF'] = dict(rows=[])
for Kn in KNS:
    r = L.closed_form_R13(Kn)
    pr = r['prof'](np.array([r['h']]))
    n = L.nsf_linear(Kn)
    row = dict(Kn=Kn, sigma_over_pU=r['sigma'], ugas_over_uw=pr['u'][0], qx_wall_over_sigma=pr['q'][0] / r['sigma'],
               mxyy_wall_over_sigma=0.0)
    results['R13']['rows'].append(row)
    results['NSF']['rows'].append(dict(Kn=Kn, sigma_over_pU=n['sigma'], ugas_over_uw=n['ugas']))
    print("Kn=%.2f  R13: sigma=%+.6f u_gas/u_w=%.6f qx/sigma=%+.6f   NSF: sigma=%+.6f u_gas/u_w=%.6f"
          % (Kn, r['sigma'], pr['u'][0], pr['q'][0] / r['sigma'], n['sigma'], n['ugas']))

with open(os.path.join(here, "item2_linear_couette.json"), "w") as fh:
    json.dump(results, fh, indent=1)
print("\nwritten item2_linear_couette.json")
