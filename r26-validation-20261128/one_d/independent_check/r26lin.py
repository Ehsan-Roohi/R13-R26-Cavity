# -*- coding: utf-8 -*-
"""
Independent solver for the LINEARISED regularised 26-moment (R26) equations of
Gu & Emerson, J. Fluid Mech. 636 (2009) 177, for steady plane Couette flow
(shear sector), written from the equations printed in the paper only.

Units: p = rho = RT = mu = 1, so lengths are in  l = mu sqrt(RT)/p,
velocities in sqrt(RT), stresses in p, q and m in p sqrt(RT), R in p RT,
psi and Omega in p RT sqrt(RT).   Kn = lambda/H,  lambda = sqrt(pi/2) l.

Walls at y = -h and y = +h (h = H/2) moving with -U and +U in x.

Linear parts used (paper equation numbers):
  (3)   d_j sigma_ij = 0
  (7,9) d_k m_ijk = -sigma_ij - 2 d_<i u_j> - 4/5 d_<i q_j>
  (8,10) 1/2 d_j R_ij = -2/3 q_i - d_k sigma_ik
  (16,19) d_l phi_ijkl = -3/2 m_ijk - 3 d_<k sigma_ij> - 3/7 d_<k R_ij>
  (17,20) d_k psi_ijk = -7/6 R_ij - 28/5 d_<i q_j> - (R_m) d_k m_ijk - 2/5 d_<i Omega_j>
          R_m = +2 : exactly as printed (version A);  R_m = -2 : opposite sign (version B)
  (23)-(27) phi_ijkl = -(4/C1) d_<l m_ijk>,  psi_ijk = -(27/(7 Y1)) d_<k R_ij>,
            Omega_i = -4 d_j R_ij   (the Delta-gradient part vanishes here)
  wall: (32), (C3), (C4), (C5) with alpha = 1, linearised (p_alpha -> p, T_w/T -> 1).

All tensor contractions (trace-free symmetric parts of gradients, wall
components) are done numerically on full 3x3x... tensors; nothing is taken
from other scripts.
"""
import numpy as np
from itertools import permutations

SQ = np.sqrt(np.pi / 2.0)
I3 = np.eye(3)
EY = np.array([0.0, 1.0, 0.0])
EX = np.array([1.0, 0.0, 0.0])
C1_PAPER, Y1_PAPER = 2.097, 1.698

# ------------------------------------------------------------------ tensor tools
def sym(T):
    n = T.ndim
    ps = list(permutations(range(n)))
    return sum(np.transpose(T, p) for p in ps) / len(ps)

def stf2(T):
    S = sym(T)
    return S - np.trace(S) * I3 / 3.0

def stf3(T):
    S = sym(T)
    t = np.einsum('ikk->i', S)
    return S - (np.einsum('i,jk->ijk', t, I3) + np.einsum('j,ik->ijk', t, I3)
                + np.einsum('k,ij->ijk', t, I3)) / 5.0

def stf4(T):
    S = sym(T)
    t2 = np.einsum('ijkk->ij', S)
    t0 = np.trace(t2)
    A = (np.einsum('ij,kl->ijkl', t2, I3) + np.einsum('ik,jl->ijkl', t2, I3)
         + np.einsum('il,jk->ijkl', t2, I3) + np.einsum('jk,il->ijkl', t2, I3)
         + np.einsum('jl,ik->ijkl', t2, I3) + np.einsum('kl,ij->ijkl', t2, I3)) / 7.0
    D = (np.einsum('ij,kl->ijkl', I3, I3) + np.einsum('ik,jl->ijkl', I3, I3)
         + np.einsum('il,jk->ijkl', I3, I3))
    return S - A + t0 * D / 35.0

def selftest_stf(seed=0):
    rng = np.random.default_rng(seed)
    T2, T3, T4 = rng.normal(size=(3, 3)), rng.normal(size=(3, 3, 3)), rng.normal(size=(3, 3, 3, 3))
    e = 0.0
    S = stf2(T2); e = max(e, abs(np.trace(S)), np.abs(stf2(S) - S).max())
    S = stf3(T3); e = max(e, np.abs(np.einsum('ikk->i', S)).max(), np.abs(stf3(S) - S).max())
    S = stf4(T4); e = max(e, np.abs(np.einsum('ijkk->ij', S)).max(), np.abs(stf4(S) - S).max())
    return e

# shear-sector fields: X = [u_x, sigma_xy, q_x, m_xyy, m_xxx, R_xy]
NF = 6
def T_vec(a):
    return np.array([a, 0.0, 0.0]) if not np.iscomplexobj(a) else np.array([a, 0.0, 0.0], dtype=complex)

def T_sym2(a):
    S = np.zeros((3, 3), dtype=np.result_type(a, float))
    S[0, 1] = S[1, 0] = a
    return S

def T_m(m1, m2):
    M = np.zeros((3, 3, 3), dtype=np.result_type(m1, m2, float))
    for p in set(permutations((0, 1, 1))):
        M[p] = m1
    M[0, 0, 0] = m2
    for p in set(permutations((0, 2, 2))):
        M[p] = -(m1 + m2)
    return M

def outer_e(T):
    """gradient tensor: (d_k T)_{...k} = T' e_k  for fields depending on y only"""
    return np.multiply.outer(T, EY)

# ------------------------------------------------------------------ coefficients
def coefficients(version='A', C1=C1_PAPER, Y1=Y1_PAPER):
    cf = dict(
        sig_relax=1.0, sig_u=2.0, sig_q=4.0 / 5.0, sig_m=1.0,
        q_relax=2.0 / 3.0, q_R=0.5, q_sig=1.0,
        m_relax=1.5, m_sig=3.0, m_R=3.0 / 7.0, m_phi=1.0,
        R_relax=7.0 / 6.0, R_q=28.0 / 5.0, R_m=2.0, R_Om=2.0 / 5.0, R_psi=1.0,
        phi_m=4.0 / C1, psi_R=27.0 / (7.0 * Y1), Om_R=4.0,
        # wall relation (32):  u_tau = -b32_sig SQ sigma_nt - b32_m m_nnt - b32_q q_t + b32_Om Om_t + b32_psi psi_nnt
        b32_sig=1.0, b32_m=0.5, b32_q=0.2, b32_Om=9.0 / 2520.0, b32_psi=70.0 / 2520.0,
        # (C3): q_t = -c3_sig SQ sigma_nt - c3_R SQ R_nt - c3_u u_tau - c3_m m_nnt - c3_psi psi_nnt - c3_Om Om_t
        c3_sig=35.0 / 18.0, c3_R=5.0 / 18.0, c3_u=5.0 / 3.0, c3_m=10.0 / 9.0, c3_psi=5.0 / 81.0, c3_Om=1.0 / 56.0,
        # (C4): m_ttt = -SQ (c4_sig sigma_nt + c4_R R_nt + c4_phi phi_nttt) - c4_u u_tau - c4_m m_nnt - c4_q q_t
        #               - c4_Om Om_t - c4_psit psi_ttt - c4_psin psi_nnt
        c4_sig=3.0, c4_R=3.0 / 7.0, c4_phi=1.0, c4_u=3.0, c4_m=1.5, c4_q=1.8, c4_Om=9.0 / 280.0,
        c4_psit=2.0 / 36.0, c4_psin=3.0 / 36.0,
        # (C5): m_nnt = -SQ (c5_sig sigma_nt + c5_R R_nt + c5_phi phi_nnnt) - c5_q q_t - c5_u u_tau - c5_psi psi_nnt - c5_Om Om_t
        c5_sig=1.0, c5_R=1.0 / 7.0, c5_phi=1.0 / 3.0, c5_q=0.4, c5_u=2.0 / 3.0, c5_psi=1.0 / 18.0, c5_Om=1.0 / 140.0,
    )
    if version == 'B':
        cf['R_m'] = -2.0
    elif version != 'A':
        raise ValueError(version)
    return cf

# ------------------------------------------------------------------ tensor evaluation
def tensors(X, dX, d2X, cf):
    """all tensors of the shear sector and the residual tensors of the bulk equations"""
    u, s, q, m1, m2, R = X
    du, ds, dq, dm1, dm2, dR = dX
    d2u, d2s, d2q, d2m1, d2m2, d2R = d2X
    t = {}
    t['u'], t['du'] = T_vec(u), T_vec(du)
    t['sig'], t['dsig'] = T_sym2(s), T_sym2(ds)
    t['q'], t['dq'] = T_vec(q), T_vec(dq)
    t['m'], t['dm'], t['d2m'] = T_m(m1, m2), T_m(dm1, dm2), T_m(d2m1, d2m2)
    t['R'], t['dR'], t['d2R'] = T_sym2(R), T_sym2(dR), T_sym2(d2R)
    # closures (23)-(27), linear parts, and their y-derivatives
    t['phi'] = -cf['phi_m'] * stf4(outer_e(t['dm']))
    t['dphi'] = -cf['phi_m'] * stf4(outer_e(t['d2m']))
    t['psi'] = -cf['psi_R'] * stf3(outer_e(t['dR']))
    t['dpsi'] = -cf['psi_R'] * stf3(outer_e(t['d2R']))
    t['Om'] = -cf['Om_R'] * (t['dR'] @ EY)
    t['dOm'] = -cf['Om_R'] * (t['d2R'] @ EY)
    # residuals, written as (left-hand side) - (right-hand side) of the printed equations
    t['r_mom'] = t['dsig'] @ EY
    t['r_sig'] = (cf['sig_m'] * (t['dm'] @ EY) + cf['sig_relax'] * t['sig']
                  + cf['sig_u'] * stf2(outer_e(t['du'])) + cf['sig_q'] * stf2(outer_e(t['dq'])))
    t['r_q'] = cf['q_R'] * (t['dR'] @ EY) + cf['q_relax'] * t['q'] + cf['q_sig'] * (t['dsig'] @ EY)
    t['r_m'] = (cf['m_phi'] * (t['dphi'] @ EY) + cf['m_relax'] * t['m']
                + cf['m_sig'] * stf3(outer_e(t['dsig'])) + cf['m_R'] * stf3(outer_e(t['dR'])))
    t['r_R'] = (cf['R_psi'] * (t['dpsi'] @ EY) + cf['R_relax'] * t['R']
                + cf['R_q'] * stf2(outer_e(t['dq'])) + cf['R_m'] * (t['dm'] @ EY)
                + cf['R_Om'] * stf2(outer_e(t['dOm'])))
    return t

def residual_vector(t):
    return np.array([t['r_mom'][0], t['r_sig'][0, 1], t['r_q'][0], t['r_m'][0, 1, 1],
                     t['r_m'][0, 0, 0], t['r_R'][0, 1]])

def residual_all_components(t):
    return max(np.abs(t[k]).max() for k in ('r_mom', 'r_sig', 'r_q', 'r_m', 'r_R'))

def mode_matrix(lam, cf):
    P = np.zeros((NF, NF), dtype=complex)
    for j in range(NF):
        X = np.zeros(NF, dtype=complex); X[j] = 1.0
        P[:, j] = residual_vector(tensors(X, lam * X, lam * lam * X, cf))
    return P

def wall_components(t, n):
    tau = EX
    w = {}
    w['sig_nt'] = n @ t['sig'] @ tau
    w['q_t'] = t['q'] @ tau
    w['m_nnt'] = np.einsum('ijk,i,j,k->', t['m'], n, n, tau)
    w['m_ttt'] = np.einsum('ijk,i,j,k->', t['m'], tau, tau, tau)
    w['R_nt'] = n @ t['R'] @ tau
    w['phi_nnnt'] = np.einsum('ijkl,i,j,k,l->', t['phi'], n, n, n, tau)
    w['phi_nttt'] = np.einsum('ijkl,i,j,k,l->', t['phi'], n, tau, tau, tau)
    w['psi_nnt'] = np.einsum('ijk,i,j,k->', t['psi'], n, n, tau)
    w['psi_ttt'] = np.einsum('ijk,i,j,k->', t['psi'], tau, tau, tau)
    w['Om_t'] = t['Om'] @ tau
    return w

def wall_residual(t, n, uwall, cf, hom=1.0):
    """residuals of (32), (C3), (C4), (C5); n = unit normal pointing into the gas"""
    w = wall_components(t, n)
    us = t['u'][0] - uwall            # slip velocity in the frame of the wall
    r32 = (us + cf['b32_sig'] * SQ * w['sig_nt'] + cf['b32_m'] * w['m_nnt'] + cf['b32_q'] * w['q_t']
           - cf['b32_Om'] * w['Om_t'] - cf['b32_psi'] * w['psi_nnt'])
    rC3 = (w['q_t'] + cf['c3_sig'] * SQ * w['sig_nt'] + cf['c3_R'] * SQ * w['R_nt'] + cf['c3_u'] * us
           + cf['c3_m'] * w['m_nnt'] + cf['c3_psi'] * w['psi_nnt'] + cf['c3_Om'] * w['Om_t'])
    rC4 = (w['m_ttt'] + SQ * (cf['c4_sig'] * w['sig_nt'] + cf['c4_R'] * w['R_nt'] + cf['c4_phi'] * w['phi_nttt'])
           + cf['c4_u'] * us + cf['c4_m'] * w['m_nnt'] + cf['c4_q'] * w['q_t'] + cf['c4_Om'] * w['Om_t']
           + cf['c4_psit'] * w['psi_ttt'] + cf['c4_psin'] * w['psi_nnt'])
    rC5 = (w['m_nnt'] + SQ * (cf['c5_sig'] * w['sig_nt'] + cf['c5_R'] * w['R_nt'] + cf['c5_phi'] * w['phi_nnnt'])
           + cf['c5_q'] * w['q_t'] + cf['c5_u'] * us + cf['c5_psi'] * w['psi_nnt'] + cf['c5_Om'] * w['Om_t'])
    return np.array([r32, rC3, rC4, rC5])

# ------------------------------------------------------------------ characteristic roots
def characteristic_polynomial(cf, nsamp=32, rad=1.3):
    """coefficients c_k of det P(lam) = sum_k c_k lam^k from samples on a circle"""
    w = np.exp(2j * np.pi * np.arange(nsamp) / nsamp)
    vals = np.array([np.linalg.det(mode_matrix(rad * wj, cf)) for wj in w])
    c = np.fft.fft(vals) / nsamp
    c = c / rad ** np.arange(nsamp)
    return c

def decay_rates(cf, tol=1e-9):
    """non-zero roots lam of det P(lam) = 0 (they come in +- pairs); returns them and the residual sv"""
    c = characteristic_polynomial(cf)
    scale = np.abs(c).max()
    deg = max(k for k in range(len(c)) if abs(c[k]) > 1e-10 * scale)
    low = min(k for k in range(len(c)) if abs(c[k]) > 1e-10 * scale)
    roots = np.roots(c[low:deg + 1][::-1])
    out = []
    for r in roots:
        # polish with a few Newton steps on det
        lam = r
        for _ in range(30):
            f = np.linalg.det(mode_matrix(lam, cf))
            d = 1e-6 * max(1.0, abs(lam))
            fp = (np.linalg.det(mode_matrix(lam + d, cf)) - np.linalg.det(mode_matrix(lam - d, cf))) / (2 * d)
            if fp == 0:
                break
            step = f / fp
            lam = lam - step
            if abs(step) < 1e-15 * max(1.0, abs(lam)):
                break
        out.append(lam)
    out = np.array(out)
    return out, deg, low

def compute_modes(cf):
    """exponential modes of the bulk operator: (lambda_k, null vectors, relative smallest singular value, multiplicity of 0)"""
    lams, deg, low = decay_rates(cf)
    vs, svmin = [], []
    for lam in lams:
        Uu, S, Vh = np.linalg.svd(mode_matrix(lam, cf))
        vs.append(Vh[-1].conj())
        svmin.append(S[-1] / S[0])
    return lams, np.array(vs), np.array(svmin), low

class Solution:
    """general solution: X(y) = c0 v0 + c1 (v0 y + v1) + sum_k a_k v_k exp(lam_k (y - yref_k))"""
    def __init__(self, Kn, version='A', cf=None, U=1.0, check=True, modes=None):
        self.Kn = Kn
        self.cf = coefficients(version) if cf is None else cf
        self.h = SQ / (2.0 * Kn)
        self.U = U
        cf = self.cf
        if modes is None:
            modes = compute_modes(cf)
        lams, vs, svmin, low = modes
        self.lams_all = lams
        self.nzero = low
        self.vs = vs
        self.svmin = svmin
        # bulk (Couette) solution: X = v0 y + v1 with P0 v1 + P1 v0 = 0
        P0 = mode_matrix(0.0, cf).real
        dl = 1e-3
        P1 = ((mode_matrix(dl, cf) - mode_matrix(-dl, cf)) / (2 * dl)).real
        v0 = np.zeros(NF); v0[0] = 1.0
        v1 = np.linalg.lstsq(P0, -P1 @ v0, rcond=None)[0]
        v1[0] = 0.0
        self.v0, self.v1 = v0, v1
        self.bulk_res = np.abs(P0 @ v1 + P1 @ v0).max()
        self.yref = np.where(lams.real > 0, self.h, -self.h)
        nm = len(lams)
        nunk = 2 + nm
        B = np.zeros((8, nunk), dtype=complex)
        g = np.zeros(8, dtype=complex)
        walls = [(-self.h, EY, -U), (self.h, -EY, U)]
        def bc_res(z, with_wall):
            r = []
            for (yw, n, uw) in walls:
                X, dX, d2X = self._eval_raw(z, yw)
                r.append(wall_residual(tensors(X, dX, d2X, cf), n, uw if with_wall else 0.0, cf))
            return np.concatenate(r)
        zero = np.zeros(nunk, dtype=complex)
        g = bc_res(zero, True)
        for j in range(nunk):
            z = zero.copy(); z[j] = 1.0
            B[:, j] = bc_res(z, False)
        if nunk == 8:
            self.z = np.linalg.solve(B, -g)
        else:
            self.z = np.linalg.lstsq(B, -g, rcond=None)[0]
        self.bc_res = np.abs(bc_res(self.z, True)).max()
        self.cond = np.linalg.cond(B)

    def _eval_raw(self, z, y):
        c0, c1 = z[0], z[1]
        a = z[2:]
        ex = np.exp(self.lams_all * (y - self.yref))
        X = c0 * self.v0 + c1 * (self.v0 * y + self.v1) + (a * ex) @ self.vs
        dX = c1 * self.v0 + (a * ex * self.lams_all) @ self.vs
        d2X = (a * ex * self.lams_all ** 2) @ self.vs
        return X, dX, d2X

    def fields(self, y):
        """returns real arrays X, dX, d2X at the points y (shape (len(y), 6))"""
        y = np.atleast_1d(np.asarray(y, dtype=float))
        out = [np.array(v) for v in zip(*[self._eval_raw(self.z, yy) for yy in y])]
        self.imag_max = max(np.abs(o.imag).max() for o in out)
        return [o.real for o in out]

    def max_bulk_residual(self, npts=41):
        ys = np.linspace(-self.h, self.h, npts)
        X, dX, d2X = self.fields(ys)
        return max(residual_all_components(tensors(X[i], dX[i], d2X[i], self.cf)) for i in range(npts))

    def summary(self):
        """dimensionless numbers at the upper wall y = +h (wall velocity +U)"""
        X, dX, d2X = self.fields([self.h])
        u, s, q, m1, m2, R = X[0]
        return dict(Kn=self.Kn, sigma_over_pU=s / self.U, ugas_over_uw=u / self.U,
                    qx_wall_over_sigma=q / s, mxyy_wall_over_sigma=m1 / s, mxxx_wall_over_sigma=m2 / s,
                    Rxy_wall_over_sigma=R / s)

# ------------------------------------------------------------------ closed form (hand reduction), cross-check
def closed_form_R26(Kn, s=+1.0, C1=C1_PAPER, Y1=Y1_PAPER, U=1.0):
    """
    Hand-reduced system (m = m_xyy, R = R_xy, q = q_x, sigma = sigma_xy; ' = d/dy):
        q = -(3/4) R',   u = -sigma y - m - (2/5) q
        (15/(7 C1)) m'' = (3/2) m + (8/35) R'
        [72/(35 Y1) + 29/10] R'' = (7/6) R + 2 s m'        (s = +1: A, s = -1: B)
    odd/even ansatz  m = sum M_k sinh(l_k y),  R = sum A_k cosh(l_k y).
    Wall relations at the lower wall (n = +y), slip = u(-h) + U.
    """
    h = SQ / (2 * Kn)
    aphi = 15.0 / (7.0 * C1)
    apsi = 72.0 / (35.0 * Y1)
    kap = apsi + 29.0 / 10.0
    a = 1.5 / aphi
    b = (8.0 / 35.0) / aphi
    # kap l^4 - (7/6 + a kap + 2 s b) l^2 + 7 a / 6 = 0
    B_ = 7.0 / 6.0 + a * kap + 2 * s * b
    disc = B_ * B_ - 4 * kap * 7.0 * a / 6.0
    l2 = np.array([(B_ - np.sqrt(disc)) / (2 * kap), (B_ + np.sqrt(disc)) / (2 * kap)])
    l = np.sqrt(l2)
    # unknowns: sigma, A_1, A_2 ; M_k = b l_k A_k / (l_k^2 - a)
    def wall_vals(sig, A):
        y = -h
        M = b * l * A / (l2 - a)
        m = np.sum(M * np.sinh(l * y)); dm = np.sum(M * l * np.cosh(l * y))
        R = np.sum(A * np.cosh(l * y)); dR = np.sum(A * l * np.sinh(l * y))
        q = -0.75 * dR
        u = -sig * y - m - 0.4 * q
        phi = -aphi * dm; psi = -apsi * dR; Om = -4.0 * dR
        return u, m, R, q, phi, psi, Om
    def res(v):
        sig, A = v[0], v[1:]
        u, m, R, q, phi, psi, Om = wall_vals(sig, A)
        us = u + U
        r1 = us + SQ * sig + 0.5 * m + 0.2 * q - Om / 280.0 - psi / 36.0
        r2 = q + (5.0 / 18.0) * SQ * (7 * sig + R) + (5.0 / 3.0) * us + (10.0 / 9.0) * m + 5.0 * psi / 81.0 + Om / 56.0
        r3 = m + SQ * (sig + R / 7.0 + phi / 3.0) + 0.4 * q + (2.0 / 3.0) * us + psi / 18.0 + Om / 140.0
        return np.array([r1, r2, r3])
    r0 = res(np.zeros(3))
    J = np.array([res(np.eye(3)[j]) - r0 for j in range(3)]).T
    v = np.linalg.solve(J, -r0)
    sig, A = v[0], v[1:]
    M = b * l * A / (l2 - a)
    def prof(y):
        y = np.asarray(y, dtype=float)[..., None]
        m = np.sum(M * np.sinh(l * y), axis=-1)
        R = np.sum(A * np.cosh(l * y), axis=-1)
        q = -0.75 * np.sum(A * l * np.sinh(l * y), axis=-1)
        u = -sig * y[..., 0] - m - 0.4 * q
        return dict(u=u, q=q, m=m, R=R)
    return dict(sigma=sig, lam=l, A=A, M=M, h=h, prof=prof)

def closed_form_R13(Kn, U=1.0):
    """
    Linearised R13 (paper eqs (7)-(15) with wall relations (32), (C3) without psi, Omega):
        R_xy = -(12/5) q',  m_xyy = 0,  q'' = (5/9) q,  u = -sigma y - (2/5) q
    """
    h = SQ / (2 * Kn)
    lam = np.sqrt(5.0) / 3.0
    # lower wall, q_w = q(-h):  q_w/sigma = -(5/12) SQ / (1 + SQ lam coth(lam h))
    qw_over_sig = -(5.0 / 12.0) * SQ / (1.0 + SQ * lam / np.tanh(lam * h))
    # (32): sigma h - (2/5) q_w + U = -SQ sigma - q_w/5
    sig = -U / (h + SQ - 0.2 * qw_over_sig)
    A = -qw_over_sig * sig / np.sinh(lam * h)     # q = A sinh(lam y)
    def prof(y):
        y = np.asarray(y, dtype=float)
        q = A * np.sinh(lam * y)
        return dict(u=-sig * y - 0.4 * q, q=q, m=0 * y, R=-(12.0 / 5.0) * A * lam * np.cosh(lam * y))
    return dict(sigma=sig, lam=np.array([lam]), A=A, h=h, prof=prof)

def nsf_linear(Kn, U=1.0, slip=1.0):
    """Navier-Stokes with first-order slip  u_slip = slip * sqrt(pi/2) |sigma|  (Maxwell: slip = 1)"""
    h = SQ / (2 * Kn)
    sig = -U / (h + slip * SQ)
    return dict(sigma=sig, h=h, ugas=-sig * h)

# ------------------------------------------------------------------ finite differences (grid check)
def fd_R26(Kn, N, s=+1.0, C1=C1_PAPER, Y1=Y1_PAPER, U=1.0):
    """
    second-order finite differences for the hand-reduced equations on N intervals,
    no symmetry assumed; unknowns m_j, R_j (j = 0..N), sigma, c0  with u = c0 - sigma y - m - (2/5) q
    """
    h = SQ / (2 * Kn)
    y = np.linspace(-h, h, N + 1)
    dy = y[1] - y[0]
    aphi = 15.0 / (7.0 * C1)
    apsi = 72.0 / (35.0 * Y1)
    kap = apsi + 29.0 / 10.0
    n = 2 * (N + 1) + 2
    im = lambda j: j
    iR = lambda j: N + 1 + j
    isig, ic0 = 2 * (N + 1), 2 * (N + 1) + 1
    Amat = np.zeros((n, n)); rhs = np.zeros(n)
    row = 0
    for j in range(1, N):
        # -aphi m'' + 3/2 m + 8/35 R' = 0
        Amat[row, im(j - 1)] += -aphi / dy ** 2; Amat[row, im(j)] += 2 * aphi / dy ** 2 + 1.5
        Amat[row, im(j + 1)] += -aphi / dy ** 2
        Amat[row, iR(j + 1)] += (8.0 / 35.0) / (2 * dy); Amat[row, iR(j - 1)] += -(8.0 / 35.0) / (2 * dy)
        row += 1
        # kap R'' - 7/6 R - 2 s m' = 0
        Amat[row, iR(j - 1)] += kap / dy ** 2; Amat[row, iR(j)] += -2 * kap / dy ** 2 - 7.0 / 6.0
        Amat[row, iR(j + 1)] += kap / dy ** 2
        Amat[row, im(j + 1)] += -2 * s / (2 * dy); Amat[row, im(j - 1)] += 2 * s / (2 * dy)
        row += 1
    def d1(jw, sgn):
        """one-sided 2nd-order first derivative at wall node; returns list of (offset, weight)"""
        if sgn > 0:     # lower wall, forward
            return [(jw, -1.5 / dy), (jw + 1, 2.0 / dy), (jw + 2, -0.5 / dy)]
        return [(jw, 1.5 / dy), (jw - 1, -2.0 / dy), (jw - 2, 0.5 / dy)]
    for (jw, sgn, uw) in [(0, +1, -U), (N, -1, +U)]:
        yw = y[jw]
        dR = d1(jw, sgn); dm = d1(jw, sgn)
        # linear functionals as dict index->coef
        def add(dst, src, fac):
            for k, v in src.items():
                dst[k] = dst.get(k, 0.0) + fac * v
        m_f = {im(jw): 1.0}; R_f = {iR(jw): 1.0}; sig_f = {isig: 1.0}
        dR_f = {iR(k): w for k, w in dR}; dm_f = {im(k): w for k, w in dm}
        q_f = {}; add(q_f, dR_f, -0.75)
        psi_f = {}; add(psi_f, dR_f, -apsi)
        Om_f = {}; add(Om_f, dR_f, -4.0)
        phi_f = {}; add(phi_f, dm_f, -aphi)
        us_f = {ic0: 1.0}; add(us_f, sig_f, -yw); add(us_f, m_f, -1.0); add(us_f, q_f, -0.4)
        # normal components: sigma_nt = sgn*sigma, R_nt = sgn*R, phi_nnnt = sgn*phi_xyyy
        r1 = {}; add(r1, us_f, 1.0); add(r1, sig_f, SQ * sgn); add(r1, m_f, 0.5); add(r1, q_f, 0.2)
        add(r1, Om_f, -1.0 / 280.0); add(r1, psi_f, -1.0 / 36.0)
        r2 = {}; add(r2, q_f, 1.0); add(r2, sig_f, (35.0 / 18.0) * SQ * sgn); add(r2, R_f, (5.0 / 18.0) * SQ * sgn)
        add(r2, us_f, 5.0 / 3.0); add(r2, m_f, 10.0 / 9.0); add(r2, psi_f, 5.0 / 81.0); add(r2, Om_f, 1.0 / 56.0)
        r3 = {}; add(r3, m_f, 1.0); add(r3, sig_f, SQ * sgn); add(r3, R_f, SQ * sgn / 7.0); add(r3, phi_f, SQ * sgn / 3.0)
        add(r3, q_f, 0.4); add(r3, us_f, 2.0 / 3.0); add(r3, psi_f, 1.0 / 18.0); add(r3, Om_f, 1.0 / 140.0)
        for r, cu in ((r1, 1.0), (r2, 5.0 / 3.0), (r3, 2.0 / 3.0)):
            for k, v in r.items():
                Amat[row, k] += v
            rhs[row] = cu * uw          # slip = u - uw
            row += 1
    assert row == n
    sol = np.linalg.solve(Amat, rhs)
    m = sol[:N + 1]; R = sol[N + 1:2 * (N + 1)]; sig = sol[isig]; c0 = sol[ic0]
    dRw = sum(w * R[k] for k, w in d1(N, -1))
    qw = -0.75 * dRw
    uw_gas = c0 - sig * h - m[N] - 0.4 * qw
    return dict(sigma=sig, c0=c0, q_wall=qw, m_wall=m[N], u_wall=uw_gas, y=y, m=m, R=R)
