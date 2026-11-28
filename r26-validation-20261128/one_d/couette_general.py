"""Linear plane Couette flow for the R26 shear sector with every model constant adjustable (owner 2026-11-28: find which closure /
wall formula gives the near-wall tangential heat flux published by Yang, Tang & Yang 2019 and Gu & Emerson 2009).
Same Chebyshev system as PAPERS_AUDIT_20261127/code_audit/couette_linear_r26.py (verified there against the pointwise printed
equations of Gu & Emerson 2009); added switches:
  aq, am, ar   relaxation rates of q_i, m_ijk, R_ij in units p/mu  (Maxwell molecules 2/3, 3/2, 7/6; BGK 1, 1, 1)
  C1, Y1       constants of the phi and psi gradient closures      (Maxwell 2.097, 1.698; BGK 1, 1)
  om           factor on Omega_i = -4 mu d_j R_ij                  (Yang eq. (A1) prints no such term: om = 0)
  wpsi, wom, wphi   factors on psi, Omega, phi in the four wall rows (32), (C3), (C4), (C5)
Units rho = p = RT = 1, gap 1, mu = Kn sqrt(2/pi).  Returns q_x(wall)/sigma_xy (in units sqrt(RT)) and the profile."""
import contextlib, io, sys
from pathlib import Path
import numpy as np
CA = Path(__file__).resolve().parent.parent / 'PAPERS_AUDIT_20261127' / 'code_audit'
sys.dont_write_bytecode = True; sys.path.insert(0, str(CA))
with contextlib.redirect_stdout(io.StringIO()):
    import couette_linear_r26 as ex
C1M, Y1M, c1, c3, a11, a13, a31, a33, cheb = ex.C1, ex.Y1, ex.c1, ex.c3, ex.a11, ex.a13, ex.a31, ex.a33, ex.cheb
SP = np.sqrt(np.pi / 2)


def solve(Kn, aq=2 / 3, am=1.5, ar=7 / 6, C1=C1M, Y1=Y1M, om=1.0, wpsi=1.0, wom=1.0, wphi=1.0, uw=1.0, n=96, rows_override=None, b2m=1.0):
    mu = Kn * np.sqrt(2 / np.pi); D, x = cheb(n); y = .5 * x; D = 2 * D; D2 = D @ D; M = n + 1; nun = 3 * M + 2; I = np.eye(M)
    im1, im3, iR, isg, iu0 = slice(0, M), slice(M, 2 * M), slice(2 * M, 3 * M), 3 * M, 3 * M + 1
    kpsi = -(27 * mu / (7 * Y1)); kq = mu / (2 * aq)            # q = -kq R'
    E1 = np.zeros((M, nun)); E1[:, im1] = -(4 * mu / C1) * a11 * D2 + am / mu * I; E1[:, im3] = -(4 * mu / C1) * a13 * D2; E1[:, iR] = 3 / 7 * c1 * D
    E3 = np.zeros((M, nun)); E3[:, im1] = -(4 * mu / C1) * a31 * D2; E3[:, im3] = -(4 * mu / C1) * a33 * D2 + am / mu * I; E3[:, iR] = 3 / 7 * c3 * D
    ER = np.zeros((M, nun)); ER[:, iR] = (kpsi * c1 - 14 / 5 * kq - om * 4 * mu / 5) * D2 + ar / mu * I; ER[:, im1] = 2 * b2m * D   # b2m: factor on the term 2RT dm_ijk/dx_k of the R_ij equation (printed 1)
    rows = [E1[1:-1], E3[1:-1], ER[1:-1]]; rhs = [np.zeros(3 * (M - 2))]
    for j, ny, uwall in ((0, -1.0, uw), (n, 1.0, -uw)):
        def val(sl): v = np.zeros(nun); v[sl.start + j] = 1; return v
        def der(sl): v = np.zeros(nun); v[sl] = D[j]; return v
        m1, m3, Rv, dR = val(im1), val(im3), val(iR), der(iR); sg = np.zeros(nun); sg[isg] = 1; u0 = np.zeros(nun); u0[iu0] = 1
        q = -kq * dR; u = u0 - sg * y[j] / mu - m1 - .4 * q
        ps1 = wpsi * kpsi * c1 * dR; ps3 = wpsi * kpsi * c3 * dR; Om = -wom * 4 * mu * om * dR
        p1 = -wphi * (4 * mu / C1) * (a11 * der(im1) + a13 * der(im3)); p3 = -wphi * (4 * mu / C1) * (a31 * der(im1) + a33 * der(im3))
        s_nt, R_nt, pn, pt = ny * sg, ny * Rv, ny * p1, ny * p3
        w = dict(slip=(u - (-SP * s_nt - (5 * m1 + 2 * q) / 10 + (9 * Om + 70 * ps1) / 2520), uwall),
                 c3=(q - (-(5 / 18) * SP * (7 * s_nt + R_nt) - (5 / 3) * u - 10 * m1 / 9 - 5 * ps1 / 81 - Om / 56), 5 / 3 * uwall),
                 c4=(m3 - (-SP * (3 * s_nt + 3 * R_nt / 7 + pt) - 3 * u - 1.5 * m1 - 1.8 * q - 9 * Om / 280 - (2 * ps3 + 3 * ps1) / 36), 3 * uwall),
                 c5=(m1 - (-SP * (s_nt + R_nt / 7 + pn / 3) - .4 * q - 2 / 3 * u - ps1 / 18 - Om / 140), 2 / 3 * uwall))
        if rows_override is not None:
            w = rows_override(w, dict(m1=m1, m3=m3, R=Rv, dR=dR, dm1=der(im1), dm3=der(im3), q=q, u=u, sg=sg, ny=ny, uwall=uwall, mu=mu, nun=nun))
        rows.append(np.array([w[k][0] for k in ('slip', 'c3', 'c4', 'c5')])); rhs.append(np.array([w[k][1] for k in ('slip', 'c3', 'c4', 'c5')]))
    s = np.linalg.solve(np.vstack(rows), np.concatenate(rhs)); R = s[iR]; q = -kq * (D @ R); sg = s[isg]; m1 = s[im1]; u = s[iu0] - sg * y / mu - m1 - .4 * q
    d = .5 - y                                                # distance from the upper wall
    return dict(kappa=float(abs(q[0] / sg)), q_over_sigma=q / sg, d=d, y=y, sigma=float(sg), R_wall=float(R[0] / sg), m1_wall=float(m1[0] / sg), m3_wall=float(s[im3][0] / sg),
                psi_wall=float(kpsi * c1 * (D @ R)[0] / sg), Om_wall=float(-4 * mu * om * (D @ R)[0] / sg), u_slip=float((uw - u[0]) / uw), mu=mu)


def modes(Kn, aq=2 / 3, am=1.5, ar=7 / 6, C1=C1M, Y1=Y1M, om=1.0):
    """decay rates k (units 1/(mu sqrt(RT)/p)) of the half-space modes exp(-k y/mu): det of the 3x3 symbol"""
    mu = 1.0; kpsi = -(27 * mu / (7 * Y1)); kq = mu / (2 * aq); out = []
    # symbol with d/dy -> s:  [ -(4/C1) a11 s^2 + am, -(4/C1) a13 s^2, (3/7) c1 s ; -(4/C1) a31 s^2, -(4/C1) a33 s^2 + am, (3/7) c3 s ; 2 s, 0, (kpsi c1 - 14/5 kq - om 4/5) s^2 + ar ]
    f = lambda s: np.linalg.det(np.array([[-(4 / C1) * a11 * s * s + am, -(4 / C1) * a13 * s * s, 3 / 7 * c1 * s], [-(4 / C1) * a31 * s * s, -(4 / C1) * a33 * s * s + am, 3 / 7 * c3 * s],
                                          [2 * s, 0.0, (kpsi * c1 - 14 / 5 * kq - om * 4 / 5) * s * s + ar]]))
    # det is a cubic in z = s^2: sample and fit
    z = np.array([0.0, 1.0, 2.0, 3.0]); co = np.polyfit(z, [f(np.sqrt(t)) for t in z], 3); r = np.roots(co)
    return sorted(float(np.sqrt(t.real)) for t in r if abs(t.imag) < 1e-9 and t.real > 0)


if __name__ == '__main__':
    cases = [('Gu & Emerson 2009 as printed (Maxwell)', {}),
             ('Omega without div R (Yang A1)', dict(om=0.0)),
             ('BGK rates for m, R only (q rate 2/3)', dict(am=1.0, ar=1.0)),
             ('Yang as printed: A1 + BGK rates m, R; q rate 2/3; C1, Y1 Maxwell', dict(om=0.0, am=1.0, ar=1.0)),
             ('BGK rates q, m, R; C1, Y1 Maxwell', dict(aq=1.0, am=1.0, ar=1.0)),
             ('full BGK: rates 1, C1 = Y1 = 1, Omega with div R', dict(aq=1.0, am=1.0, ar=1.0, C1=1.0, Y1=1.0)),
             ('full BGK: rates 1, C1 = Y1 = 1, Omega without div R (A1)', dict(aq=1.0, am=1.0, ar=1.0, C1=1.0, Y1=1.0, om=0.0)),
             ('Yang printed rates (q 2/3; m, R 1), C1 = Y1 = 1, A1', dict(am=1.0, ar=1.0, C1=1.0, Y1=1.0, om=0.0)),
             ('Yang printed rates (q 2/3; m, R 1), C1 = Y1 = 1, Omega with div R', dict(am=1.0, ar=1.0, C1=1.0, Y1=1.0))]
    for kn in (0.1,):
        print('Kn = %g: |q_x(wall)/(sigma_xy sqrt(RT))|, R_xy/sigma, m_xyy/sigma, psi_xyy/sigma, Omega_x/sigma at the wall; decay rates' % kn)
        for name, kw in cases:
            r = solve(kn, **kw); r2 = solve(kn, n=64, **kw)
            mk = {k: v for k, v in kw.items() if k in ('aq', 'am', 'ar', 'C1', 'Y1', 'om')}
            prof = ' '.join('%.3f' % np.interp(dd, r['d'], np.abs(r['q_over_sigma'])) for dd in (0.01, 0.02, 0.05, 0.1, 0.2))
            print('  %-66s %.5f (%.5f)  R %+.3f m1 %+.3f psi %+.3f Om %+.3f  modes %s  |q/s| at d=.01,.02,.05,.1,.2: %s' % (
                name, r['kappa'], r2['kappa'], r['R_wall'], r['m1_wall'], r['psi_wall'], r['Om_wall'], ['%.3f' % k for k in modes(kn, **mk)], prof))
