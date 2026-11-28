"""Linear force-driven plane Poiseuille flow for the R26 shear sector, exact (Chebyshev) solution with every model constant adjustable.
Same unknowns, closures and wall rows as couette_general.py; differences:
   momentum:        sigma_xy = sigma_0 + g y                      (d sigma_xy/dy = rho g)
   sigma equation:  u = u_0 - sigma_0 y/mu - g y^2/(2 mu) - m_xyy - (2/5) q_x
   q equation:      q_x = -(mu/(2 aq)) (R_xy' + 2 g)
   m equations:     source 3 RT d sigma_<ij/dx_k> = 3 c1 g (xyy), 3 c3 g (xxx)
Units rho = p = RT = 1, gap 1, mu = Kn sqrt(2/pi); walls at rest.  Yang, Tang & Yang (2019) fig. 1: g L0/(2RT0) = 0.01, i.e. g = 0.02 here, velocity in units sqrt(2RT0).
Switches as in couette_general.py: aq, am, ar (relaxation rates in p/mu), C1, Y1, om (factor on -4 mu d_j R_ij in Omega), wpsi, wom, wphi (wall rows),
b2m (factor on the term 2RT dm_ijk/dx_k of the R_ij equation; printed 1)."""
import contextlib, io, sys
from pathlib import Path
import numpy as np
CA = Path(__file__).resolve().parent.parent / 'PAPERS_AUDIT_20261127' / 'code_audit'
sys.dont_write_bytecode = True; sys.path.insert(0, str(CA))
with contextlib.redirect_stdout(io.StringIO()):
    import couette_linear_r26 as ex
C1M, Y1M, c1, c3, a11, a13, a31, a33, cheb = ex.C1, ex.Y1, ex.c1, ex.c3, ex.a11, ex.a13, ex.a31, ex.a33, ex.cheb
SP = np.sqrt(np.pi / 2)


def solve(Kn, g=0.02, aq=2 / 3, am=1.5, ar=7 / 6, C1=C1M, Y1=Y1M, om=1.0, wpsi=1.0, wom=1.0, wphi=1.0, n=96, b2m=1.0, wallcell=False):
    mu = Kn * np.sqrt(2 / np.pi); D, x = cheb(n); y = .5 * x; D = 2 * D; D2 = D @ D; M = n + 1; nun = 3 * M + 3; I = np.eye(M)
    im1, im3, iR, isg, iu0, ic = slice(0, M), slice(M, 2 * M), slice(2 * M, 3 * M), 3 * M, 3 * M + 1, 3 * M + 2
    kpsi = -(27 * mu / (7 * Y1)); kq = mu / (2 * aq)
    E1 = np.zeros((M, nun)); E1[:, im1] = -(4 * mu / C1) * a11 * D2 + am / mu * I; E1[:, im3] = -(4 * mu / C1) * a13 * D2; E1[:, iR] = 3 / 7 * c1 * D; E1[:, ic] = 3 * c1 * g
    E3 = np.zeros((M, nun)); E3[:, im1] = -(4 * mu / C1) * a31 * D2; E3[:, im3] = -(4 * mu / C1) * a33 * D2 + am / mu * I; E3[:, iR] = 3 / 7 * c3 * D; E3[:, ic] = 3 * c3 * g
    ER = np.zeros((M, nun)); ER[:, iR] = (kpsi * c1 - 14 / 5 * kq - om * 4 * mu / 5) * D2 + ar / mu * I; ER[:, im1] = 2 * b2m * D
    one = np.zeros(nun); one[ic] = 1.0
    rows = [E1[1:-1], E3[1:-1], ER[1:-1]]; rhs = [np.zeros(3 * (M - 2))]
    for j, ny in ((0, -1.0), (n, 1.0)):
        def val(sl): v = np.zeros(nun); v[sl.start + j] = 1; return v
        def der(sl): v = np.zeros(nun); v[sl] = D[j]; return v
        m1, m3, Rv, dR = val(im1), val(im3), val(iR), der(iR); sg = np.zeros(nun); sg[isg] = 1; u0 = np.zeros(nun); u0[iu0] = 1
        sgw = sg + g * y[j] * one                                  # sigma_xy at the wall
        q = -kq * dR - 2 * kq * g * one; u = u0 - sg * y[j] / mu - g * y[j] ** 2 / (2 * mu) * one - m1 - .4 * q
        ps1 = wpsi * kpsi * c1 * dR; ps3 = wpsi * kpsi * c3 * dR; Om = -wom * 4 * mu * om * dR
        p1 = -wphi * (4 * mu / C1) * (a11 * der(im1) + a13 * der(im3)); p3 = -wphi * (4 * mu / C1) * (a31 * der(im1) + a33 * der(im3))
        s_nt, R_nt, pn, pt = ny * sgw, ny * Rv, ny * p1, ny * p3
        if wallcell:
            # continuum limit of the finite-volume wall-cell treatment (effective_bvp.py): wall-face values q_w, u_w; wall rows without psi, Omega
            qw = q + (5 / 14) * ps1 + (1 / 14) * Om; uw_ = u - .4 * (qw - q)
            w = [uw_ - (-SP * s_nt - (5 * m1 + 2 * qw) / 10),
                 qw - (-(5 / 18) * SP * (7 * s_nt + R_nt) - (5 / 3) * uw_ - 10 * m1 / 9),
                 m3 - (-SP * (3 * s_nt + 3 * R_nt / 7 + pt) - 3 * uw_ - 1.5 * m1 - 1.8 * qw),
                 m1 - (-SP * (s_nt + R_nt / 7 + pn / 3) - .4 * qw - 2 / 3 * uw_)]
        else:
            w = [u - (-SP * s_nt - (5 * m1 + 2 * q) / 10 + (9 * Om + 70 * ps1) / 2520),
                 q - (-(5 / 18) * SP * (7 * s_nt + R_nt) - (5 / 3) * u - 10 * m1 / 9 - 5 * ps1 / 81 - Om / 56),
                 m3 - (-SP * (3 * s_nt + 3 * R_nt / 7 + pt) - 3 * u - 1.5 * m1 - 1.8 * q - 9 * Om / 280 - (2 * ps3 + 3 * ps1) / 36),
                 m1 - (-SP * (s_nt + R_nt / 7 + pn / 3) - .4 * q - 2 / 3 * u - ps1 / 18 - Om / 140)]
        rows.append(np.array(w)); rhs.append(np.zeros(4))
    rows.append(one[None, :]); rhs.append(np.ones(1))
    s = np.linalg.solve(np.vstack(rows), np.concatenate(rhs)); R = s[iR]; dRv = D @ R; q = -kq * dRv - 2 * kq * g; m1 = s[im1]
    u = s[iu0] - s[isg] * y / mu - g * y ** 2 / (2 * mu) - m1 - .4 * q
    qface = q[0] + (5 / 14) * (wpsi * kpsi * c1 * dRv[0]) + (1 / 14) * (-wom * 4 * mu * om * dRv[0]); uface = u[0] - .4 * (qface - q[0])   # wall-face values of the wall-cell treatment
    return dict(y=y, u=u, q=q, m1=m1, R=R, sigma0=float(s[isg]), u_wall=float(u[0]), u_max=float(u[np.argmin(np.abs(y))]), mu=mu, u_face=float(uface), q_face=float(qface), q_wall=float(q[0]))


def nsf(Kn, g=0.02, y=None):
    """Navier-Stokes with first-order slip u_s = sqrt(pi/2) sigma_w (diffuse wall), for reference."""
    mu = Kn * np.sqrt(2 / np.pi); y = np.linspace(-.5, .5, 101) if y is None else y
    return y, g * (0.25 - y ** 2) / (2 * mu) + SP * g / 2


if __name__ == '__main__':
    S2 = np.sqrt(2.0)
    for Kn in (0.01, 0.1, 0.5, 1.0):
        r = solve(Kn); r2 = solve(Kn, n=64)
        print('Kn %-5g printed R26: u_wall %.5f  u_max %.5f (n=64: %.5f %.5f)  sigma0 %.1e  symmetry %.1e   [u/sqrt(2RT0)]' % (
            Kn, r['u_wall'] / S2, r['u_max'] / S2, r2['u_wall'] / S2, r2['u_max'] / S2, r['sigma0'], float(np.abs(r['u'] - r['u'][::-1]).max())))


def solve_r13(Kn, g=0.02, aq=2 / 3, Y1=Y1M, w=0.0, n=96, f=1.0):
    """Linear R13 for the same flow: m_xyy = -2 mu c1 g, R_xy = -(12/5) mu q', q-equation (aq/mu) q + R'/2 + g = 0; wall rows (32) and (C3).
    w = 0: without psi_nnt, Omega_t (as stated for R13 in Gu & Emerson 2009); w = 1: psi_nnt, Omega_t kept and taken from the closures (25), (26) with the R13 R_ij."""
    mu = Kn * np.sqrt(2 / np.pi); D, x = cheb(n); y = .5 * x; D = 2 * D; D2 = D @ D; M = n + 1; nun = M + 3; I = np.eye(M); iq, isg, iu0, ic = slice(0, M), M, M + 1, M + 2
    kpsi = -(27 * mu / (7 * Y1)); m1c = -2 * mu * c1 * g
    E = np.zeros((M, nun)); E[:, iq] = aq / mu * I - (6 / 5) * mu * D2; E[:, ic] = g
    one = np.zeros(nun); one[ic] = 1.0; rows = [E[1:-1]]; rhs = [np.zeros(M - 2)]
    for j, ny in ((0, -1.0), (n, 1.0)):
        q = np.zeros(nun); q[j] = 1; dq = np.zeros(nun); dq[iq] = D[j]; d2q = np.zeros(nun); d2q[iq] = D2[j]; sg = np.zeros(nun); sg[isg] = 1; u0 = np.zeros(nun); u0[iu0] = 1
        Rv = -(12 / 5) * mu * dq; dR = -(12 / 5) * mu * d2q; m1 = m1c * one; sgw = sg + g * y[j] * one
        u = u0 - sg * y[j] / mu - g * y[j] ** 2 / (2 * mu) * one - m1 - .4 * q; ps1 = w * kpsi * c1 * dR; Om = -w * 4 * mu * dR; s_nt, R_nt = ny * sgw, ny * Rv
        rows.append(np.array([u - (-SP * s_nt - (5 * m1 + 2 * q) / 10 + (9 * Om + 70 * ps1) / 2520),
                              q - (-(5 / 18) * SP * (7 * s_nt + R_nt) - (5 / 3) * (u + (1 - f) * q / 5) - 10 * m1 / 9 - 5 * ps1 / 81 - Om / 56)])); rhs.append(np.zeros(2))   # f = 0: slip velocity in (C3) without its q_tau term
    rows.append(one[None, :]); rhs.append(np.ones(1))
    s = np.linalg.solve(np.vstack(rows), np.concatenate(rhs)); q = s[iq]; u = s[iu0] - s[isg] * y / mu - g * y ** 2 / (2 * mu) - m1c - .4 * q
    return dict(y=y, u=u, q=q, u_wall=float(u[0]), u_max=float(u[np.argmin(np.abs(y))]), mu=mu)
