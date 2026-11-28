"""How specific is the agreement?  Mean relative rms difference between the published R26 Couette profiles (q_x, m_xyy; five Knudsen numbers) and exact solutions of the
linear boundary-value problem with one coefficient of the printed model changed (switches of PAPERS_AUDIT_20261127/code_audit/couette_linear_variants.py)."""
import io, contextlib, itertools, json, sys
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import test_sign_variant as T
V, PUB, MX, uw = T.V, T.PUB, T.MX, T.uw
dd = np.linspace(0.0, 0.45, 46)
def score(**kw):
    eq, em, kap = [], [], []
    for Kn in (0.1, 0.25, 0.5, 0.75, 1.0):
        c = PUB[Kn]; qx, qy = c['qx_R26'], c['qy_R26']; qyw = abs(qy[-1, 1]); pq = np.interp(.5 - dd, qx[:, 0], -qx[:, 1]) / qyw; m = MX[Kn]; pm = np.interp(.5 - dd, m[:, 0], -m[:, 1]) / qyw
        s = V.solve(Kn, uw, **kw); ug = abs(s['u'][0]); y = s['y']; fq = np.interp(.5 - dd, y[::-1], (s['q'] / s['sigma'])[::-1]) / ug; fm = np.interp(.5 - dd, y[::-1], (s['m1'] / s['sigma'])[::-1]) / ug
        eq.append(np.sqrt(np.mean((fq - pq) ** 2)) / pq[0]); em.append(np.sqrt(np.mean((fm - pm) ** 2)) / pm[0]); kap.append(float(s['q'][0] / s['sigma']))
    return float(np.mean(eq)), float(np.mean(em)), kap
rows = []
for f2m in (1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0):
    for fw in (1.0, 0.5, 0.0):
        rows.append(('2RT dm term x %+.1f, wall psi/Omega x %.1f' % (f2m, fw), dict(f2m=f2m, fw=fw)))
for name, kw in (('Omega closure x0 (no div R)', dict(fOm=0.0)), ('Omega closure x(-1)', dict(fOm=-1.0)), ('psi closure x0', dict(fpsi=0.0)), ('(28/5) dq term x0', dict(fRq=0.0)), ('(28/5) dq term x(-1)', dict(fRq=-1.0)),
                 ('R_nt dropped from wall rows', dict(fRnt=0.0)), ('phi dropped from wall rows', dict(fwall_phi=0.0)), ('Omega x0 and wall psi/Omega x0', dict(fOm=0.0, fw=0.0)),
                 ('(28/5) dq x0, wall psi/Om x0', dict(fRq=0.0, fw=0.0))):
    rows.append((name, kw))
out = []
print('%-46s %8s %8s   kappa at Kn = 0.1, 0.25, 0.5, 0.75, 1' % ('variant', 'q_x', 'm_xyy'))
for name, kw in rows:
    a, b, k = score(**kw); out.append(dict(variant=name, switches=kw, mean_rel_rms_qx=a, mean_rel_rms_mxyy=b, kappa=k)); print('%-46s %8.3f %8.3f   %s' % (name, a, b, ' '.join('%.3f' % v for v in k)))
json.dump(out, open('SCAN_VARIANTS_PUBLISHED.json', 'w'), indent=1)
