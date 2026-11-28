# -*- coding: utf-8 -*-
"""
Diagnostic: sensitivity of the version-B nonlinear solution to individual nonlinear terms
(each switched off in turn) at one Knudsen number.  Purpose: to see which nonlinear terms could be
responsible for the remaining differences from the published curves in m_xyy (model 1-5 % low) and
m_xxy (model 5 % high), while q_x agrees to a few tenths of a per cent.
usage: python nl_diag_terms.py [Kn] [N]
"""
import sys, json, os, time
import numpy as np
import nl1d_diag as ND
import pubdata as P

here = os.path.dirname(os.path.abspath(__file__))
Kn = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
N = int(sys.argv[2]) if len(sys.argv) > 2 else 24
U = 50.0 / np.sqrt(208.0 * 273.0)
pub = P.published(Kn, 'R26')
target = dict(ratio=abs(pub['r_qx'][0]), ugas=abs(pub['u_over_uw'][0]), mxyy=abs(pub['r_mxyy'][0]), mxxy=abs(pub['r_mxxy'][0]))

def numbers(Z, mdl):
    return dict(ratio=abs(Z[6, 0] / Z[7, 0]), ugas=Z[1, 0] / mdl.U, mxyy=abs(Z[10, 0] / Z[7, 0]), mxxy=abs(Z[9, 0] / Z[7, 0]))

def fmt(r):
    return "  ".join("%s %.4f (%+5.2f%%)" % (k, r[k], 100 * (r[k] / target[k] - 1)) for k in ('ratio', 'ugas', 'mxyy', 'mxxy'))

mdl = ND.R26(Kn, U, N=N, version='B')
Z0, hist = ND.solve(mdl)
base = numbers(Z0, mdl)
print("published (Kn=%g):            %s" % (Kn, "  ".join("%s %.4f" % (k, target[k]) for k in ('ratio', 'ugas', 'mxyy', 'mxxy'))))
print("%-22s |F| %.0e  %s" % ("all terms (version B)", hist[-1], fmt(base)), flush=True)
rows = [dict(switch='none', **base)]
for key in list(ND.SW.keys()):
    ND.SW[key] = 0.0
    t0 = time.time()
    try:
        Z, hist = ND.solve(mdl, Z0=Z0.copy())
        r = numbers(Z, mdl)
        print("%-22s |F| %.0e  %s   (%.0f s)" % ("without " + key, hist[-1], fmt(r), time.time() - t0), flush=True)
        rows.append(dict(switch=key, **r))
    except Exception as e:
        print("without %s: failed (%s)" % (key, e), flush=True)
    ND.SW[key] = 1.0
with open(os.path.join(here, "nl_diag_terms_Kn%g.json" % Kn), "w") as fh:
    json.dump(dict(target=target, rows=rows), fh, indent=1)
print("done", flush=True)
