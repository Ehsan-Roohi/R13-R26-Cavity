# -*- coding: utf-8 -*-
"""
Item 4 (part).  Alternative single-coefficient explanations, tested with the LINEAR solver.
Every linear coefficient of the shear sector (bulk equations, gradient closures, wall
relations (32), (C3), (C5)) is, one at a time, (a) sign-reversed and (b) set to zero,
starting from the equations as printed (version A).  For each variant the misfit to the
published R26 curves is computed at the five Knudsen numbers:
   E_q : r.m.s. over the half gap of  q_x/|q_y(wall)|  (model - published) / published wall value
   E_m : the same for m_xyy/|q_y(wall)|
   E_u : | u_gas(wall)/u_w (model) / published - 1 |
Linear theory has its own systematic error against the published (nonlinear) results;
the full nonlinear comparison is in nl_compare.py.  The scan shows whether any other single change
comes as close as the sign change of the term 2 RT d_k m_ijk (version B).
"""
import json, os
import numpy as np
import r26lin as L
import pubdata as P

here = os.path.dirname(os.path.abspath(__file__))
KNS = P.KNS
pub = {Kn: P.published(Kn, 'R26') for Kn in KNS}

def misfit(cf):
    try:
        modes = L.compute_modes(cf)
    except Exception as e:
        return None
    lams = modes[0]
    if len(lams) != 6:
        return None
    Eq, Em, Eu = [], [], []
    for Kn in KNS:
        try:
            S = L.Solution(Kn, cf=cf, modes=modes)
        except Exception:
            return None
        y = P.ETA * 2 * S.h
        X, _, _ = S.fields(y)
        if S.imag_max > 1e-8 or not np.all(np.isfinite(X)):
            return None
        sig = X[0, 1]
        ug = -X[0, 0]                      # gas speed at the lower wall (u < 0 there), in units of u_w
        if abs(ug) < 1e-12 or abs(sig) < 1e-12:
            return None
        # ratios to |q_y(wall)| = |sigma| u_gas  (velocities in sqrt(RT) -> factor EPS)
        rq = X[:, 2] / (abs(sig) * ug * P.EPS)
        rm = X[:, 3] / (abs(sig) * ug * P.EPS)
        p = pub[Kn]
        Eq.append(np.sqrt(np.mean((rq - p['r_qx']) ** 2)) / abs(p['r_qx'][0]))
        Em.append(np.sqrt(np.mean((rm - p['r_mxyy']) ** 2)) / abs(p['r_mxyy'][0]))
        Eu.append(abs(ug / abs(p['u_over_uw'][0]) - 1.0))
    return dict(Eq=Eq, Em=Em, Eu=Eu, rates=sorted(float(abs(l.real)) for l in lams if l.real > 0),
                osc=float(max(abs(l.imag) for l in lams)))

base = L.coefficients('A')
variants = [("A (as printed)", dict(base))]
skip = {'sig_relax', 'sig_m', 'm_phi', 'R_psi', 'q_relax', 'm_relax', 'R_relax'}
for k in base:
    if k in skip:
        continue
    for tag, f in (("sign reversed", -1.0), ("set to zero", 0.0)):
        cf = dict(base); cf[k] = f * base[k]
        variants.append(("%s %s" % (k, tag), cf))
# a few combined, physically motivated variants
cf = dict(base)
for k in ('b32_Om', 'b32_psi', 'c3_psi', 'c3_Om', 'c5_psi', 'c5_Om', 'c5_phi', 'c4_Om', 'c4_psit', 'c4_psin', 'c4_phi'):
    cf[k] = 0.0
variants.append(("wall relations without phi, psi, Omega", cf))
cf = dict(base); cf['psi_R'] = base['psi_R'] * L.Y1_PAPER / L.C1_PAPER; cf['phi_m'] = base['phi_m'] * L.C1_PAPER / L.Y1_PAPER
variants.append(("C1 and Y1 interchanged", cf))
for k, fac in (('R_m', 0.5), ('R_m', 2.0), ('R_q', 0.5), ('R_Om', 2.0), ('m_R', 2.0), ('Om_R', 0.5), ('Om_R', 2.0),
               ('psi_R', 0.5), ('psi_R', 2.0), ('phi_m', 0.5), ('phi_m', 2.0)):
    cf = dict(base); cf[k] = fac * base[k]
    variants.append(("%s times %g" % (k, fac), cf))

rows = []
for name, cf in variants:
    m = misfit(cf)
    if m is None:
        rows.append(dict(name=name, ok=False))
        continue
    score = float(np.mean(m['Eq']) + np.mean(m['Em']) + np.mean(m['Eu']))
    rows.append(dict(name=name, ok=True, score=score, **m))
rows_ok = sorted([r for r in rows if r['ok']], key=lambda r: r['score'])
print("variant (single change from the printed equations)            mean E_q   max E_q   mean E_m   mean E_u   decay rates")
for r in rows_ok:
    print("  %-52s  %6.1f%%  %6.1f%%  %6.1f%%  %6.2f%%   %s%s"
          % (r['name'], 100 * np.mean(r['Eq']), 100 * np.max(r['Eq']), 100 * np.mean(r['Em']), 100 * np.mean(r['Eu']),
             " ".join("%.3f" % x for x in r['rates']), "  (oscillatory)" if r['osc'] > 1e-6 else ""))
bad = [r['name'] for r in rows if not r['ok']]
print("variants without a regular solution (not six exponential modes / singular):", bad)
with open(os.path.join(here, "item4_variants.json"), "w") as fh:
    json.dump(rows, fh, indent=1)
