"""The linear shear sector has only TWO Knudsen-layer modes that carry q_x, R_xy and m_xyy (k mu = 0.510 and 1.265); the third rate (1.774) belongs to m_xxx alone
(the coefficient a13 that would couple m_xxx into the m_xyy equation is zero).  So the published q_x(y) and m_xyy(y) of Gu & Emerson (2009), if they solve the printed
linear bulk equations, are fixed by two numbers.  Test: fit two amplitudes to q_x, to m_xyy and to both; then check the wall relations (32), (C3), (C5)."""
import io, contextlib, json, sys
import numpy as np
sys.path.insert(0, 'gu2009_fig3')
with contextlib.redirect_stdout(io.StringIO()):
    import inverse_joint as J
from extract_fig3 import out as PUB
import couette_general as cg
from inverse_rows import mode_vectors
np.set_printoptions(precision=4, suppress=True, linewidth=200)
SP = cg.SP; C1, Y1, c1, a11 = cg.C1M, cg.Y1M, cg.c1, cg.a11
Kn = 0.1; mu, mv = mode_vectors(Kn); mv = mv[:2]; print('modes k mu:', [round(m['k'] * mu, 4) for m in mv], ' m_xyy/q_x per mode:', [round(m['C'], 4) for m in mv], ' R_xy/q_x at the wall:', [round(m['B'] / np.tanh(m['k'] / 2), 4) for m in mv])
Bq = J.Bq[:, :2]; Bm = J.Bm[:, :2]; sq, sm = J.sq, J.sm
def state(amp):
    s = dict(q=0.0, R=0.0, dR=0.0, m1=0.0, dm1=0.0)
    for A, m in zip(amp, mv):
        k = m['k']; ct = 1 / np.tanh(k / 2); s['q'] += A; s['R'] += A * m['B'] * ct; s['dR'] += A * m['B'] * k; s['m1'] += A * m['C']; s['dm1'] += A * m['C'] * k * ct
    kpsi = -(27 * mu / (7 * Y1)); s['psi1'] = kpsi * c1 * s['dR']; s['Om'] = -4 * mu * s['dR']; s['phi1'] = -(4 * mu / C1) * a11 * s['dm1']; return s
def rows(s, sigma, du, f=1.0):
    ny = -1.0; s_nt, R_nt, pn = ny * sigma, ny * s['R'], ny * s['phi1']; q, m1, ps1, Om = s['q'], s['m1'], f * s['psi1'], f * s['Om']
    return dict(slip=du - (-SP * s_nt - (5 * m1 + 2 * q) / 10 + (9 * Om + 70 * ps1) / 2520), C3=q - (-(5 / 18) * SP * (7 * s_nt + R_nt) - (5 / 3) * du - 10 * m1 / 9 - 5 * ps1 / 81 - Om / 56),
                C5=m1 - (-SP * (s_nt + R_nt / 7 + pn / 3) - .4 * q - 2 / 3 * du - ps1 / 18 - Om / 140))
ug = (623.55 - 556.69) / (39.03 / 25.0) / 50.0
for name, A, b in (('q_x only', Bq[sq], J.q[sq]), ('m_xyy only', Bm[sm], J.m[sm]), ('both', np.vstack((Bq[sq], Bm[sm])), np.concatenate((J.q[sq], J.m[sm])))):
    amp = np.linalg.lstsq(A, b, rcond=None)[0]; rq = np.sqrt(np.mean((Bq[sq] @ amp - J.q[sq]) ** 2)); rm = np.sqrt(np.mean((Bm[sm] @ amp - J.m[sm]) ** 2))
    s1 = state(amp); sig = -ug / (1 / (2 * mu) - s1['m1'] - .4 * s1['q']); s = {k: v * abs(sig) for k, v in s1.items()}; du = ug - 1.0
    print('\nfit to %-10s amplitudes %s: q_x(wall) %.4f (published %.4f)  m_xyy(wall) %.4f (published %.4f)  rms misfit q_x %.4f  m_xyy %.4f' % (name, amp, -s1['q'], -J.q[-1], -s1['m1'], -J.m[-1], rq, rm))
    print('   R_xy(wall)/sigma %.4f  mu R\'/sigma %.4f  psi %.4f  Omega %.4f   sigma %.5f' % (-s1['R'], -s1['dR'] * mu, -s1['psi1'], -s1['Om'], abs(sig)))
    for f in (1.0, 0.0): print('   residual/|sigma| of (32), (C3), (C5) with psi, Omega x %g:' % f, {k: round(float(v / abs(sig)), 4) for k, v in rows(s, sig, du, f).items()})
e = cg.solve(Kn); ampe = np.linalg.lstsq(np.column_stack([np.sinh(m['k'] * e['y']) / np.sinh(m['k'] / 2) for m in mv]), e['q_over_sigma'], rcond=None)[0]; print('\nexact printed BVP: amplitudes', ampe, ' kappa %.4f' % e['kappa'])
