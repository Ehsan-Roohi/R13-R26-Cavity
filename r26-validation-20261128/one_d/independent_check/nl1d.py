# -*- coding: utf-8 -*-
"""
Independent solver for the FULL (nonlinear) steady plane-Couette problem of the
regularised 26-moment equations exactly as printed in Gu & Emerson, JFM 636 (2009):
balance laws (3), (4), (7)-(10), (16)-(21), closures (23)-(26), wall relations
(32)-(34), (C1)-(C8) with alpha = 1, Sutherland viscosity (64).
Also the R13 system (7)-(14) with the wall relations (32)-(34), (C1)-(C3).

Purpose: size of the nonlinear terms at u_w = 50 m/s, which the linear analysis misses.

Formulation
-----------
All fields depend on y only, u = (u(y), 0, 0).  Every term is evaluated on full
3x3x... tensors with generic trace-free symmetric projectors, so no component
formula is typed by hand.  Discretisation: Chebyshev collocation on [-h, h];
all 16 balance laws at all nodes + 20 wall relations + the mass constraint,
solved as a (consistent) nonlinear least-squares problem by Gauss-Newton with a
finite-difference Jacobian.  The final residual norm is reported: it must be at
round-off/truncation level, otherwise the set of conditions would be inconsistent.

Units: rho0 = mean density = 1, R T_w = 1, mu(T_w) = 1  ->  p0 = 1,
length l0 = mu0 sqrt(R T_w)/p0,  Kn = sqrt(pi/2) l0 / H.
Field order: rho, u, theta(=T/T_w), s_xx, s_yy, s_xy, q_x, q_y,
             m_xxx, m_xxy, m_xyy, m_yyy, R_xx, R_yy, R_xy, Delta
"""
import numpy as np
from itertools import permutations

SQ = np.sqrt(np.pi / 2.0)
I3 = np.eye(3)
EX = np.array([1.0, 0.0, 0.0])
EY = np.array([0.0, 1.0, 0.0])
DD = (np.einsum('ij,kl->ijkl', I3, I3) + np.einsum('ik,jl->ijkl', I3, I3) + np.einsum('il,jk->ijkl', I3, I3))
C1, C2, Y1, Y2, Y3 = 2.097, 0.291, 1.698, 1.203, 0.854
SUTH = 144.0 / 273.0

# ------------------------------------------------------------------ numerics
def cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2.0, np.ones(N - 1), 2.0]) * (-1.0) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D = D - np.diag(D.sum(axis=1))
    return D, x

def clencurt(N):
    theta = np.pi * np.arange(N + 1) / N
    w = np.zeros(N + 1)
    ii = np.arange(1, N)
    v = np.ones(N - 1)
    if N % 2 == 0:
        w[0] = w[N] = 1.0 / (N ** 2 - 1)
        for k in range(1, N // 2):
            v -= 2 * np.cos(2 * k * theta[ii]) / (4 * k ** 2 - 1)
        v -= np.cos(N * theta[ii]) / (N ** 2 - 1)
    else:
        w[0] = w[N] = 1.0 / N ** 2
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2 * np.cos(2 * k * theta[ii]) / (4 * k ** 2 - 1)
    w[ii] = 2.0 * v / N
    return w

# ------------------------------------------------------------------ batched tensor tools (batch axis 0)
def bsym(T):
    n = T.ndim - 1
    ps = list(permutations(range(n)))
    return sum(np.transpose(T, (0,) + tuple(1 + i for i in p)) for p in ps) / len(ps)

def bstf2(T):
    S = bsym(T)
    return S - np.einsum('bii->b', S)[:, None, None] * I3 / 3.0

def bstf3(T):
    S = bsym(T)
    t = np.einsum('bikk->bi', S)
    return S - (np.einsum('bi,jk->bijk', t, I3) + np.einsum('bj,ik->bijk', t, I3)
                + np.einsum('bk,ij->bijk', t, I3)) / 5.0

def bstf4(T):
    S = bsym(T)
    t2 = np.einsum('bijkk->bij', S)
    t0 = np.einsum('bii->b', t2)
    A = (np.einsum('bij,kl->bijkl', t2, I3) + np.einsum('bik,jl->bijkl', t2, I3)
         + np.einsum('bil,jk->bijkl', t2, I3) + np.einsum('bjk,il->bijkl', t2, I3)
         + np.einsum('bjl,ik->bijkl', t2, I3) + np.einsum('bkl,ij->bijkl', t2, I3)) / 7.0
    return S - A + t0[:, None, None, None, None] * DD / 35.0

def grad(dT):
    """gradient tensor, derivative index last: (d_k T)_{...k} = T' e_k"""
    return dT[..., None] * EY

def vec(ax, ay):
    return np.stack([ax, ay, np.zeros_like(ax)], axis=1)

def sym2(axx, ayy, axy):
    S = np.zeros(axx.shape + (3, 3), dtype=axx.dtype)
    S[:, 0, 0] = axx; S[:, 1, 1] = ayy; S[:, 2, 2] = -(axx + ayy)
    S[:, 0, 1] = axy; S[:, 1, 0] = axy
    return S

_P3 = {k: sorted(set(permutations(k))) for k in [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1), (0, 2, 2), (1, 2, 2)]}
def sym3(mxxx, mxxy, mxyy, myyy):
    M = np.zeros(mxxx.shape + (3, 3, 3), dtype=mxxx.dtype)
    vals = {(0, 0, 0): mxxx, (0, 0, 1): mxxy, (0, 1, 1): mxyy, (1, 1, 1): myyy,
            (0, 2, 2): -(mxxx + mxyy), (1, 2, 2): -(mxxy + myyy)}
    for k, v in vals.items():
        for p in _P3[k]:
            M[(slice(None),) + p] = v
    return M

def viscosity(th, law):
    if law == 'sutherland':
        return th ** 1.5 * (1.0 + SUTH) / (th + SUTH)
    if law == 'maxwell':
        return th
    if law == 'constant':
        return np.ones_like(th)
    raise ValueError(law)

# ------------------------------------------------------------------ common nonlinear pieces
def base_tensors(F, dF, law):
    """F, dF: arrays (nfields, B) of the 8 lowest fields rho,u,th,sxx,syy,sxy,qx,qy and their y-derivatives"""
    t = {}
    rho, u, th, sxx, syy, sxy, qx, qy = F[:8]
    drho, du, dth, dsxx, dsyy, dsxy, dqx, dqy = dF[:8]
    t['rho'], t['drho'], t['th'], t['dth'] = rho, drho, th, dth
    t['p'] = rho * th
    t['dp'] = drho * th + rho * dth
    t['mu'] = viscosity(th, law)
    t['u'] = vec(u, np.zeros_like(u))
    t['dug'] = grad(vec(du, np.zeros_like(du)))          # d u_i / d x_k
    t['sig'] = sym2(sxx, syy, sxy)
    t['dsig'] = sym2(dsxx, dsyy, dsxy)
    t['q'] = vec(qx, qy)
    t['dq'] = vec(dqx, dqy)
    t['dthg'] = dth[:, None] * EY
    t['dpg'] = t['dp'][:, None] * EY
    t['divsig'] = t['dsig'][:, :, 1]                      # d sigma_ik / d x_k
    t['divq'] = t['dq'][:, 1]
    t['sdu'] = np.einsum('bkl,bkl->b', t['sig'], t['dug'])   # sigma_kl d u_k / d x_l
    t['divu'] = np.einsum('bii->b', t['dug'])
    return t

def b1(a):
    return a[:, None]
def b2(a):
    return a[:, None, None]
def b3(a):
    return a[:, None, None, None]
def b4(a):
    return a[:, None, None, None, None]

def closures_26(t):
    """phi, psi, Omega of (23)-(26); needs m, dm, R, dR, Dl, dDl in t (tensors and their y-derivatives)"""
    rho, p, mu, th = t['rho'], t['p'], t['mu'], t['th']
    sig, q, m, R, Dl = t['sig'], t['q'], t['m'], t['R'], t['Dl']
    dug, dthg, divsig = t['dug'], t['dthg'], t['divsig']
    # ---- phi
    d_m_rho = t['dm'] / b3(rho) - m * b3(t['drho'] / rho ** 2)
    phi = -b4(4.0 * mu / C1) * bstf4(grad(d_m_rho))
    Ta = np.einsum('bij,bkl->bijkl', sig, dug)
    Tb = np.einsum('bijk,bl->bijkl', m, divsig)
    Tc = np.einsum('bij,bkl->bijkl', R, dug)
    Td = np.einsum('bij,bkl->bijkl', sig, sig)
    phi = (phi - b4(12.0 / C1 * mu / rho) * bstf4(Ta) + b4(4.0 * mu / (C1 * p * rho)) * bstf4(Tb)
           - b4(12.0 / 7.0 * mu / (C1 * p)) * bstf4(Tc) - b4(C2 / C1 / rho) * bstf4(Td))
    # ---- psi
    d_R_rho = t['dR'] / b2(rho) - R * b2(t['drho'] / rho ** 2)
    psi = -b3(27.0 * mu / (7.0 * Y1)) * bstf3(grad(d_R_rho))
    T1 = np.einsum('bij,bk->bijk', R + 7.0 * b2(th) * sig, dthg)
    T2 = np.einsum('bi,bjk->bijk', q, dug)
    T3 = np.einsum('bij,bk->bijk', R, divsig)
    T4 = np.einsum('bmij,bmk->bijk', m, dug)
    T5 = np.einsum('bijk,bmn->bijkmn', m, dug)
    E = sum(bstf4(T5[..., n])[..., n] for n in range(3))
    T6 = np.einsum('bli,bjkl->bijk', sig, m)
    T7 = np.einsum('bi,bjk->bijk', q, sig)
    psi = (psi - b3(27.0 / 7.0 * mu / (Y1 * p)) * bstf3(T1) - b3(108.0 / (5.0 * Y1) * mu / rho) * bstf3(T2)
           + b3(27.0 * mu / (7.0 * Y1) / (p * rho)) * bstf3(T3)
           + b3(6.0 * mu / (Y1 * p) / rho * (t['divq'] + t['sdu'])) * m
           - b3(mu / (Y1 * rho)) * (54.0 / 7.0 * bstf3(T4) + 8.0 * E - 6.0 * m * b3(t['divu']))
           - b3(1.0 / rho) * (Y2 / Y1 * bstf3(T6) + Y3 / Y1 * bstf3(T7)))
    # ---- Omega
    d_D_rho = t['dDl'] / rho - Dl * t['drho'] / rho ** 2
    Om = -b1(7.0 * mu / 3.0 * d_D_rho) * EY
    Om = (Om - b1(4.0 * mu) * d_R_rho[:, :, 1]
          - b1(56.0 / 5.0 * mu / rho) * (np.einsum('bj,bij->bi', q, dug) + np.einsum('bj,bji->bi', q, dug))
          - b1(8.0 * mu / rho) * np.einsum('bijk,bjk->bi', m, dug)
          - b1(14.0 * mu / p) * np.einsum('bij,bj->bi', 2.0 * b2(th) * sig + R, dthg)
          + b1(56.0 / 3.0 * mu / p / rho * (t['divq'] + t['sdu'])) * q
          + b1(4.0 * mu / p / rho) * np.einsum('bij,bj->bi', R, divsig)
          + b1(7.0 / 3.0 * mu / p * Dl) * (divsig / b1(rho) - 2.0 * dthg)
          - b1(2.0 / 15.0 / rho) * (5.0 * np.einsum('bijk,bjk->bi', m, sig) + 14.0 * np.einsum('bj,bij->bi', q, sig)))
    return phi, psi, Om

def closures_13(t):
    """m, R, Delta of the R13 closure (12)-(14)"""
    rho, p, mu, th = t['rho'], t['p'], t['mu'], t['th']
    sig, q, dug, dthg = t['sig'], t['q'], t['dug'], t['dthg']
    d_s_rho = t['dsig'] / b2(rho) - sig * b2(t['drho'] / rho ** 2)
    d_q_rho = t['dq'] / b1(rho) - q * b1(t['drho'] / rho ** 2)
    m = -b3(2.0 * mu) * bstf3(grad(d_s_rho)) - b3(8.0 * mu / (5.0 * p)) * bstf3(np.einsum('bi,bjk->bijk', q, dug))
    A = np.einsum('bki,bjk->bij', sig, dug)      # sigma_ki d u_j / d x_k
    Bt = np.einsum('bki,bkj->bij', sig, dug)     # sigma_ki d u_k / d x_j
    R = (-b2(24.0 / 5.0 * mu) * bstf2(grad(d_q_rho)) - b2(24.0 / 5.0 * mu / p) * bstf2(np.einsum('bi,bj->bij', q, dthg))
         - b2(24.0 / 7.0 * mu / rho) * (bstf2(A) + bstf2(Bt) - 2.0 / 3.0 * sig * b2(t['divu']))
         - b2(4.0 / 7.0 / rho) * bstf2(np.einsum('bki,bjk->bij', sig, sig)))
    Dl = (-12.0 * mu * d_q_rho[:, 1] - 20.0 * mu / p * np.einsum('bk,bk->b', q, dthg)
          - 12.0 * mu / rho * np.einsum('bij,bij->b', sig, dug) - np.einsum('bij,bij->b', sig, sig) / rho)
    return m, R, Dl

def sigma_q_residuals(t):
    """residuals of momentum (x, y), energy, (7) and (8); needs m, dm, R, dR, dDl"""
    rho, p, mu, th = t['rho'], t['p'], t['mu'], t['th']
    sig, q, m, dug, dthg, divsig = t['sig'], t['q'], t['m'], t['dug'], t['dthg'], t['divsig']
    r_momx = t['dsig'][:, 0, 1]
    r_momy = t['dsig'][:, 1, 1] + t['dp']
    r_en = t['divq'] + t['sdu'] + p * t['divu']
    Sig = -0.8 * bstf2(grad(t['dq'])) - 2.0 * bstf2(np.einsum('bki,bjk->bij', sig, dug))
    r_sig = t['dm'][:, :, :, 1] + b2(p / mu) * sig + b2(2.0 * p) * bstf2(dug) - Sig
    Q = (-3.5 * np.einsum('bik,bk->bi', sig, dthg) - b1(th) * divsig
         + np.einsum('bij,bj->bi', sig, t['dpg'] + divsig) / b1(rho)
         - 0.4 * (3.5 * np.einsum('bk,bik->bi', q, dug) + np.einsum('bk,bki->bi', q, dug) + q * b1(t['divu']))
         - b1(t['dDl'] / 6.0) * EY - np.einsum('bijk,bjk->bi', m, dug))
    r_q = 0.5 * t['dR'][:, :, 1] + b1(2.0 / 3.0 * p / mu) * q + b1(2.5 * p) * dthg - Q
    return r_momx, r_momy, r_en, r_sig, r_q

def wall_relations(t, phi, psi, Om, ib, n, uw, shear_only=False):
    """residuals of (32),(33),(C1)-(C8) at node ib; n = unit normal into the gas; wall temperature = 1"""
    tau = EX
    c = lambda T, *v: np.einsum(T_sub[len(v)], T, *v)
    T_sub = {1: 'i,i->', 2: 'ij,i,j->', 3: 'ijk,i,j,k->', 4: 'ijkl,i,j,k,l->'}
    sig, q, m, R = t['sig'][ib], t['q'][ib], t['m'][ib], t['R'][ib]
    ph, ps, om = phi[ib], psi[ib], Om[ib]
    th, p, Dl = t['th'][ib], t['p'][ib], t['Dl'][ib]
    s_nn, s_tt, s_nt = c(sig, n, n), c(sig, tau, tau), c(sig, n, tau)
    q_n, q_t = c(q, n), c(q, tau)
    m_nnn, m_nnt, m_ntt, m_ttt = c(m, n, n, n), c(m, n, n, tau), c(m, n, tau, tau), c(m, tau, tau, tau)
    R_nn, R_tt, R_nt = c(R, n, n), c(R, tau, tau), c(R, n, tau)
    f_nnnn, f_nntt, f_tttt = c(ph, n, n, n, n), c(ph, n, n, tau, tau), c(ph, tau, tau, tau, tau)
    f_nttt, f_nnnt = c(ph, n, tau, tau, tau), c(ph, n, n, n, tau)
    p_nnn, p_nnt, p_ntt, p_ttt = c(ps, n, n, n), c(ps, n, n, tau), c(ps, n, tau, tau), c(ps, tau, tau, tau)
    O_n, O_t = c(om, n), c(om, tau)
    sq = np.sqrt(th)
    Tw = 1.0 / th
    ut = t['u'][ib, 0] - uw
    uh = ut / sq
    pa = p + s_nn / 2.0 - (30.0 * R_nn + 7.0 * Dl) / (840.0 * th) - f_nnnn / (24.0 * th)
    r32 = ut + SQ * sq * s_nt / pa + (5.0 * m_nnt + 2.0 * q_t) / (10.0 * pa) - (9.0 * O_t + 70.0 * p_nnt) / (2520.0 * pa * th)
    rC3 = (q_t + 5.0 / 18.0 * SQ * sq * (7.0 * s_nt + R_nt / th) + 5.0 * uh * pa * sq * (uh ** 2 + 6.0 * Tw) / 18.0
           + 10.0 * m_nnt / 9.0 + 5.0 * p_nnt / (81.0 * th) + O_t / (56.0 * th))
    rC4 = (m_ttt + SQ * sq * (3.0 * s_nt + 3.0 * R_nt / (7.0 * th) + f_nttt / th) + pa * uh * sq * (uh ** 2 + 3.0 * Tw)
           + 1.5 * m_nnt + 1.8 * q_t + 9.0 * O_t / (280.0 * th) + (2.0 * p_ttt + 3.0 * p_nnt) / (36.0 * th))
    rC5 = (m_nnt + SQ * sq * (s_nt + R_nt / (7.0 * th) + f_nnnt / (3.0 * th)) + 0.4 * q_t + 2.0 * Tw * uh * pa * sq / 3.0
           + p_nnt / (18.0 * th) + O_t / (140.0 * th))
    if shear_only:
        return np.array([r32, rC3, rC4, rC5])
    r33 = ((th - 1.0) + SQ * sq * q_n / (2.0 * pa) + th * s_nn / (4.0 * pa) - ut ** 2 / 4.0
           + (75.0 * R_nn + 28.0 * Dl) / (840.0 * pa) - f_nnnn / (24.0 * pa))
    rC1 = (s_tt + SQ * sq * (5.0 * m_ntt + 2.0 * q_n) / (5.0 * th) - pa * (uh ** 2 + Tw - 1.0)
           + (R_tt + R_nn) / (14.0 * th) + Dl / (30.0 * th) + f_nntt / (2.0 * th))
    rC2 = (s_nn + SQ * sq * (5.0 * m_nnn + 6.0 * q_n) / (10.0 * th) - pa * (Tw - 1.0)
           + R_nn / (7.0 * th) + Dl / (30.0 * th) + f_nnnn / (6.0 * th))
    rC6 = (R_tt + SQ * sq * (28.0 * q_n / 15.0 + 14.0 * m_ntt / 3.0 + O_n / (15.0 * th) + 14.0 * p_ntt / (27.0 * th))
           - 7.0 * pa * th * (uh ** 4 + 6.0 * Tw * uh ** 2 + 3.0 * Tw ** 2 - 3.0) / 9.0
           + 14.0 * th * s_tt / 3.0 + R_nn / 3.0 + 14.0 * Dl / 45.0 + 7.0 * (f_tttt + 3.0 * f_nntt) / 9.0)
    rC7 = (R_nn + SQ * sq * (21.0 * q_n / 8.0 + 35.0 * m_nnn / 16.0 + 35.0 * p_nnn / (144.0 * th) + 3.0 * O_n / (32.0 * th))
           - 7.0 * pa * th * (Tw ** 2 - 1.0) / 4.0 + 3.5 * th * s_nn + 7.0 * Dl / 30.0 + 7.0 * f_nnnn / 6.0)
    rC8 = (Dl + 35.0 / 4.0 * SQ * sq * (q_n + O_n / (28.0 * th))
           + 1.25 * pa * th * (6.0 - 6.0 * Tw ** 2 - uh ** 4 / 4.0 - 3.0 * uh ** 2 * Tw)
           + 3.75 * th * s_nn + 15.0 / 8.0 * R_nn - 35.0 / 48.0 * f_nnnn)
    return np.array([r32, r33, rC1, rC2, rC3, rC4, rC5, rC6, rC7, rC8])

# ------------------------------------------------------------------ R26
class R26:
    NF = 16
    names = ['rho', 'u', 'th', 'sxx', 'syy', 'sxy', 'qx', 'qy', 'mxxx', 'mxxy', 'mxyy', 'myyy', 'Rxx', 'Ryy', 'Rxy', 'Dl']
    def __init__(self, Kn, U, N=40, version='A', law='sutherland', bc_weight=10.0, constraint='mass'):
        """constraint = 'mass': mean density = 1 (default);  'pcentre': pressure at the channel centre = 1"""
        self.Kn, self.U, self.N, self.law = Kn, U, N, law
        self.Rm = {'A': 2.0, 'B': -2.0}[version]
        self.version = version
        self.constraint = constraint
        self.h = SQ / (2.0 * Kn)
        D, x = cheb(N)
        self.y = self.h * x                 # node 0: upper wall (+h), node N: lower wall (-h)
        self.D = D / self.h
        self.w = clencurt(N)
        self.bcw = bc_weight

    def initial(self):
        Z = np.zeros((self.NF, self.N + 1))
        Z[0] = 1.0; Z[2] = 1.0
        Z[1] = self.U * self.y / self.h * 0.7
        return Z

    def evaluate(self, Z):
        D = self.D
        dZ = Z @ D.T
        t = base_tensors(Z, dZ, self.law)
        t['m'] = sym3(Z[8], Z[9], Z[10], Z[11]); t['dm'] = sym3(dZ[8], dZ[9], dZ[10], dZ[11])
        t['R'] = sym2(Z[12], Z[13], Z[14]); t['dR'] = sym2(dZ[12], dZ[13], dZ[14])
        t['Dl'] = Z[15]; t['dDl'] = dZ[15]
        phi, psi, Om = closures_26(t)
        dphi = np.einsum('ab,b...->a...', D, phi)
        dpsi = np.einsum('ab,b...->a...', D, psi)
        dOm = np.einsum('ab,b...->a...', D, Om)
        return t, phi, psi, Om, dphi, dpsi, dOm

    def residual(self, zflat):
        Z = zflat.reshape(self.NF, self.N + 1)
        t, phi, psi, Om, dphi, dpsi, dOm = self.evaluate(Z)
        rho, p, mu, th = t['rho'], t['p'], t['mu'], t['th']
        sig, q, m, R, Dl = t['sig'], t['q'], t['m'], t['R'], t['Dl']
        dug, dthg, divsig = t['dug'], t['dthg'], t['divsig']
        r_momx, r_momy, r_en, r_sig, r_q = sigma_q_residuals(t)
        # (16), (19)
        d_s_rho = t['dsig'] / b2(rho) - sig * b2(t['drho'] / rho ** 2)
        M = (3.0 * bstf3(np.einsum('bij,bk->bijk', sig, divsig)) / b3(rho)
             - 2.4 * bstf3(np.einsum('bi,bjk->bijk', q, dug))
             - 3.0 * bstf3(np.einsum('blij,bkl->bijk', m, dug))
             - 3.0 / 7.0 * bstf3(grad(t['dR'])))
        r_m = dphi[..., 1] + b3(1.5 * p / mu) * m + b3(3.0 * p) * bstf3(grad(d_s_rho)) - M
        # (17), (20)
        d_q_rho = t['dq'] / b1(rho) - q * b1(t['drho'] / rho ** 2)
        A1 = np.einsum('bki,bkj->bij', sig, dug)        # sigma_ki d u_k / d x_j
        A2 = np.einsum('bki,bjk->bij', sig, dug)        # sigma_ki d u_j / d x_k
        TR = np.einsum('bij,bkl->bijkl', R, dug)
        C6 = sum(bstf3(TR[..., l])[..., l] for l in range(3))   # R_<ij d u_k>/d x_k
        B1 = np.einsum('bki,bkj->bij', R, dug)          # R_ki d u_k / d x_j
        B2 = np.einsum('bki,bjk->bij', R, dug)          # R_ki d u_j / d x_k
        RR = (-b2(2.0 / 3.0 * p / mu / rho) * bstf2(np.einsum('bki,bjk->bij', sig, sig))
              - 5.6 * bstf2(np.einsum('bi,bj->bij', q, dthg))
              + 5.6 * bstf2(np.einsum('bi,bj->bij', q, divsig)) / b2(rho)
              + b2(14.0 / 3.0 / rho * (t['divq'] + t['sdu'])) * sig
              - b2(4.0 * th) * (bstf2(A1) + bstf2(A2) - 2.0 / 3.0 * sig * b2(t['divu']))
              - self.Rm * b2(th) * t['dm'][:, :, :, 1]
              - 9.0 * np.einsum('bijk,bk->bij', m, dthg)
              - 2.0 * np.einsum('bijkl,bkl->bij', phi, dug)
              + 2.0 * np.einsum('bijk,bk->bij', m, t['dpg'] + divsig) / b2(rho)
              - (6.0 / 7.0 * C6 + 0.8 * bstf2(B1) + 2.0 * bstf2(B2))
              - b2(14.0 / 15.0 * Dl) * bstf2(dug)
              - 0.4 * bstf2(grad(dOm)))
        r_R = dpsi[..., 1] + b2(7.0 / 6.0 * p / mu) * R + b2(5.6 * p) * bstf2(grad(d_q_rho)) - RR
        # (18), (21)
        aleph = (-2.0 / 3.0 * p / mu * np.einsum('bij,bij->b', sig, sig) / rho
                 - 4.0 * np.einsum('bij,bij->b', 2.0 * b2(th) * sig + R, dug)
                 + 8.0 * np.einsum('bi,bi->b', q, divsig) / rho - 20.0 * np.einsum('bi,bi->b', q, dthg)
                 - 4.0 / 3.0 * Dl * t['divu'])
        r_D = dOm[:, 1] + 2.0 / 3.0 * p / mu * Dl + 8.0 * p * d_q_rho[:, 1] - aleph
        bulk = np.concatenate([r_momx, r_momy, r_en, r_sig[:, 0, 0], r_sig[:, 1, 1], r_sig[:, 0, 1],
                               r_q[:, 0], r_q[:, 1], r_m[:, 0, 0, 0], r_m[:, 0, 0, 1], r_m[:, 0, 1, 1], r_m[:, 1, 1, 1],
                               r_R[:, 0, 0], r_R[:, 1, 1], r_R[:, 0, 1], r_D])
        bc_up = wall_relations(t, phi, psi, Om, 0, -EY, self.U)
        bc_lo = wall_relations(t, phi, psi, Om, self.N, EY, -self.U)
        if self.constraint == 'mass':
            mass = np.array([np.dot(self.w, rho) / 2.0 - 1.0])
        else:
            mass = np.array([p[self.N // 2] - 1.0])
        return np.concatenate([bulk, self.bcw * bc_up, self.bcw * bc_lo, self.bcw * mass])

# ------------------------------------------------------------------ R13
class R13:
    NF = 8
    names = ['rho', 'u', 'th', 'sxx', 'syy', 'sxy', 'qx', 'qy']
    def __init__(self, Kn, U, N=40, law='sutherland', higher='none', bc_weight=10.0):
        """higher = 'none': wall relations without phi, psi, Omega (as stated in the paper for R13)
           higher = 'psiOmega': psi, Omega from the closures (23),(25),(26) applied to the R13 fields, phi = 0
           higher = 'all': phi, psi, Omega all from the closures (23)-(26)"""
        self.Kn, self.U, self.N, self.law, self.higher = Kn, U, N, law, higher
        self.h = SQ / (2.0 * Kn)
        D, x = cheb(N)
        self.y = self.h * x
        self.D = D / self.h
        self.w = clencurt(N)
        self.bcw = bc_weight

    def initial(self):
        Z = np.zeros((self.NF, self.N + 1))
        Z[0] = 1.0; Z[2] = 1.0
        Z[1] = self.U * self.y / self.h * 0.7
        return Z

    def evaluate(self, Z):
        D = self.D
        dZ = Z @ D.T
        t = base_tensors(Z, dZ, self.law)
        m, R, Dl = closures_13(t)
        t['m'], t['R'], t['Dl'] = m, R, Dl
        t['dm'] = np.einsum('ab,b...->a...', D, m)
        t['dR'] = np.einsum('ab,b...->a...', D, R)
        t['dDl'] = D @ Dl
        return t

    def higher_moments(self, t):
        B = t['rho'].shape[0]
        phi = np.zeros((B, 3, 3, 3, 3)); psi = np.zeros((B, 3, 3, 3)); Om = np.zeros((B, 3))
        if self.higher != 'none':
            f, ps, om = closures_26(t)
            psi, Om = ps, om
            if self.higher == 'all':
                phi = f
        return phi, psi, Om

    def residual(self, zflat):
        Z = zflat.reshape(self.NF, self.N + 1)
        t = self.evaluate(Z)
        r_momx, r_momy, r_en, r_sig, r_q = sigma_q_residuals(t)
        bulk = np.concatenate([r_momx, r_momy, r_en, r_sig[:, 0, 0], r_sig[:, 1, 1], r_sig[:, 0, 1], r_q[:, 0], r_q[:, 1]])
        phi, psi, Om = self.higher_moments(t)
        sel = [0, 1, 2, 3, 4]       # (32), (33), (C1), (C2), (C3)
        bc_up = wall_relations(t, phi, psi, Om, 0, -EY, self.U)[sel]
        bc_lo = wall_relations(t, phi, psi, Om, self.N, EY, -self.U)[sel]
        mass = np.array([np.dot(self.w, t['rho']) / 2.0 - 1.0])
        return np.concatenate([bulk, self.bcw * bc_up, self.bcw * bc_lo, self.bcw * mass])

# ------------------------------------------------------------------ Gauss-Newton
def fd_jacobian(fun, z, f0, eps=1e-7):
    J = np.empty((f0.size, z.size))
    for j in range(z.size):
        zz = z.copy()
        zz[j] += eps
        J[:, j] = (fun(zz) - f0) / eps
    return J

def solve(model, Z0=None, tol=1e-11, maxit=30, verbose=False):
    z = (model.initial() if Z0 is None else Z0).ravel().copy()
    f = model.residual(z)
    hist = [np.linalg.norm(f)]
    J = None
    for it in range(maxit):
        J = fd_jacobian(model.residual, z, f)
        dz = np.linalg.lstsq(J, -f, rcond=None)[0]
        lam = 1.0
        while True:
            zn = z + lam * dz
            fn = model.residual(zn)
            if np.all(np.isfinite(fn)) and (np.linalg.norm(fn) < hist[-1] or lam < 1e-3):
                break
            lam *= 0.5
        z, f = zn, fn
        hist.append(np.linalg.norm(f))
        if verbose:
            print("   it %d  |F| = %.3e  step %.2e  lam %.3f" % (it + 1, hist[-1], np.linalg.norm(lam * dz), lam))
        if np.linalg.norm(lam * dz) < tol * max(1.0, np.linalg.norm(z)) or hist[-1] < 1e-13:
            break
        if len(hist) > 3 and abs(hist[-1] - hist[-2]) < 1e-3 * hist[-1] and np.linalg.norm(lam * dz) < 1e-9:
            break
    return z.reshape(model.NF, model.N + 1), hist

def interp_cheb(y_nodes, values, y):
    """barycentric interpolation of nodal values (Chebyshev points of the 2nd kind) at points y"""
    N = len(y_nodes) - 1
    wts = np.ones(N + 1); wts[0] = 0.5; wts[N] = 0.5
    wts = wts * (-1.0) ** np.arange(N + 1)
    y = np.atleast_1d(y).astype(float)
    out = np.empty(y.shape)
    for k, yy in enumerate(y):
        d = yy - y_nodes
        j = np.argmin(np.abs(d))
        if abs(d[j]) < 1e-13:
            out[k] = values[j]
        else:
            out[k] = np.sum(wts * values / d) / np.sum(wts / d)
    return out
