# -*- coding: utf-8 -*-
"""
Item 1.  Linearised balance laws of the 26-moment set, derived from the
definitions of the moments printed in Gu & Emerson (2009), eqs (11) and (22),
with exact rational arithmetic (no floating point, no external analysis code).

Method
------
Linearise the Boltzmann equation about a uniform rest state (rho0 = 1,
RT0 = theta0 = 1, u = 0):  f = f0 (1 + phi),  d_t phi + c_k d_k phi = L phi.
Every moment of the paper is, to first order, E[W phi] with a polynomial
weight W(c) (E = average over the Gaussian f0).  The weight follows from the
printed definition G = int g(C; RT) f dc with C = c - u:
        W = g(c; 1) - sum_l E[d g/d c_l] c_l - E[d g/d theta] (c^2/3 - 1)
(the last two terms come from the shift of the peculiar velocity and of the
local temperature; they are computed, not assumed).
The balance law of the moment is then
        d_t E[W phi] + d_k E[W c_k phi] = E[W L phi],
so the gradient terms are obtained by expanding the polynomial W c_k in the
weights of the other moments.  The expansion coefficients are found by exact
least squares in the Gaussian inner product and the remainder polynomial is
required to vanish identically.

The same machinery is applied to sigma_ij, q_i, m_ijk, Delta (controls: these
must reproduce the linear terms of eqs (7)-(10), (16), (18), (19) of the paper)
and to R_ij (the equation in question, eqs (17), (20)).
"""
from fractions import Fraction as F
from itertools import product
import json, os

# ----------------------------------------------------------------- polynomials
class Poly(dict):
    """polynomial in (c1,c2,c3); keys = exponent triples, values = Fraction"""
    def clean(self):
        for k in [k for k, v in self.items() if v == 0]:
            del self[k]
        return self
    def __add__(self, o):
        r = Poly(self)
        for k, v in o.items():
            r[k] = r.get(k, F(0)) + v
        return r.clean()
    def __sub__(self, o):
        r = Poly(self)
        for k, v in o.items():
            r[k] = r.get(k, F(0)) - v
        return r.clean()
    def __mul__(self, o):
        if isinstance(o, Poly):
            r = Poly()
            for k1, v1 in self.items():
                for k2, v2 in o.items():
                    k = (k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2])
                    r[k] = r.get(k, F(0)) + v1 * v2
            return r.clean()
        return Poly({k: v * F(o) for k, v in self.items()}).clean()
    __rmul__ = __mul__
    def diff(self, l):
        r = Poly()
        for k, v in self.items():
            if k[l] > 0:
                kk = list(k); kk[l] -= 1
                r[tuple(kk)] = r.get(tuple(kk), F(0)) + v * k[l]
        return r.clean()
    def is_zero(self):
        return len(self.clean()) == 0

def dfact(n):           # (n)!! with (-1)!! = 1
    r = 1
    while n > 1:
        r *= n; n -= 2
    return r

def E(p):
    """Gaussian average, unit variance per component"""
    s = F(0)
    for (a, b, c), v in p.items():
        if a % 2 or b % 2 or c % 2:
            continue
        s += v * dfact(a - 1) * dfact(b - 1) * dfact(c - 1)
    return s

ONE = Poly({(0, 0, 0): F(1)})
C = [Poly({(1, 0, 0): F(1)}), Poly({(0, 1, 0): F(1)}), Poly({(0, 0, 1): F(1)})]
C2 = C[0] * C[0] + C[1] * C[1] + C[2] * C[2]
d = lambda i, j: F(1) if i == j else F(0)
I3 = range(3)

# trace-free symmetric products of the velocity (definitions, checked below)
S2 = {(i, j): C[i] * C[j] - C2 * (d(i, j) / 3) for i, j in product(I3, I3)}
S3 = {(i, j, k): C[i] * C[j] * C[k]
      - C2 * F(1, 5) * (C[i] * d(j, k) + C[j] * d(i, k) + C[k] * d(i, j))
      for i, j, k in product(I3, I3, I3)}
S4 = {}
for i, j, k, l in product(I3, I3, I3, I3):
    S4[(i, j, k, l)] = (C[i] * C[j] * C[k] * C[l]
        - C2 * F(1, 7) * (C[i] * C[j] * d(k, l) + C[i] * C[k] * d(j, l) + C[i] * C[l] * d(j, k)
                          + C[j] * C[k] * d(i, l) + C[j] * C[l] * d(i, k) + C[k] * C[l] * d(i, j))
        + C2 * C2 * F(1, 35) * (d(i, j) * d(k, l) + d(i, k) * d(j, l) + d(i, l) * d(j, k)))

def check_tracefree():
    ok = True
    for i in I3:
        ok &= (S3[(i, 0, 0)] + S3[(i, 1, 1)] + S3[(i, 2, 2)]).is_zero()
        for j in I3:
            ok &= (S4[(i, j, 0, 0)] + S4[(i, j, 1, 1)] + S4[(i, j, 2, 2)]).is_zero()
    ok &= (S2[(0, 0)] + S2[(1, 1)] + S2[(2, 2)]).is_zero()
    return ok

# ----------------------------------------------------------- linearised weights
W_theta = C2 * F(1, 3) - ONE          # weight of d(RT)   (rho0 = theta0 = 1)
W_p = C2 * F(1, 3)                    # weight of dp

def linearise(g, dg_dtheta=None):
    """weight of the first-order part of  int g(C;theta) f dc"""
    W = Poly(g)
    for l in I3:
        W = W - C[l] * E(g.diff(l))
    if dg_dtheta is not None:
        W = W + W_theta * E(dg_dtheta)
    return W

Wsig = {ix: linearise(S2[ix]) for ix in S2}                                  # sigma_ij = rho_<ij>
Wq = {(i,): linearise(C2 * C[i] * F(1, 2)) for i in I3}                      # q_i = rho_rri / 2
Wm = {ix: linearise(S3[ix]) for ix in S3}                                    # m_ijk = rho_<ijk>
# R_ij = rho_<ij>rr - 7 RT sigma_ij                                          (eq. 11)
WR = {ix: linearise(C2 * S2[ix] - 7 * S2[ix], dg_dtheta=-7 * S2[ix]) for ix in S2}
# Delta = rho_rrss - 15 p RT                                                 (eq. 11)
WDelta = {(): (C2 * C2) - (W_p + W_theta) * 15}
Wphi = {ix: linearise(S4[ix]) for ix in S4}                                  # phi_ijkl = rho_<ijkl>
# psi_ijk = rho_rr<ijk> - 9 RT m_ijk                                         (eq. 22)
Wpsi = {ix: linearise(C2 * S3[ix] - 9 * S3[ix], dg_dtheta=-9 * S3[ix]) for ix in S3}
# Omega_i = rho_rrssi - 28 RT q_i                                            (eq. 22)
WOm = {(i,): linearise(C2 * C2 * C[i] - 14 * (C2 * C[i]), dg_dtheta=-14 * (C2 * C[i])) for i in I3}
Wu = {(i,): C[i] for i in I3}
Wth = {(): W_theta}
Wrho = {(): ONE}

# -------------------------------------------- tensor structures built from weights
def stf2_vec_delta(V):
    """T_ijk = V_<i delta_j>k  : weight of d_<i V_j> after contraction with d_k"""
    return {(i, j, k): (V[(i,)] * d(j, k) + V[(j,)] * d(i, k)) * F(1, 2) - V[(k,)] * (d(i, j) / 3)
            for i, j, k in product(I3, I3, I3)}

def stf3_t2_delta(S):
    """T_ijkl = S_<ij delta_k>l for a symmetric trace-free S (weight of d_<k S_ij>)"""
    T = {}
    for i, j, k, l in product(I3, I3, I3, I3):
        sym = (S[(i, j)] * d(k, l) + S[(i, k)] * d(j, l) + S[(j, k)] * d(i, l)) * F(1, 3)
        tr = (S[(i, l)] * d(j, k) + S[(j, l)] * d(i, k) + S[(k, l)] * d(i, j)) * F(2, 15)
        T[(i, j, k, l)] = sym - tr
    return T

def scal_delta(s):
    return {(i, k): s[()] * d(i, k) for i, k in product(I3, I3)}

def flux(W):
    """weights of the flux tensor: F_{A k} = W_A c_k"""
    return {ix + (k,): W[ix] * C[k] for ix in W for k in I3}

def decompose(Fl, cands):
    """exact least squares  Fl = sum_n alpha_n T_n ; returns alpha and remainder flag"""
    names = list(cands)
    n = len(names)
    G = [[sum(E(cands[a][ix] * cands[b][ix]) for ix in Fl) for b in names] for a in names]
    b = [sum(E(Fl[ix] * cands[a][ix]) for ix in Fl) for a in names]
    # Gaussian elimination with fractions
    M = [G[r][:] + [b[r]] for r in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [x - fac * y for x, y in zip(M[r], M[col])]
    alpha = {names[r]: M[r][n] for r in range(n)}
    rem_zero = True
    for ix in Fl:
        rem = Poly(Fl[ix])
        for a in names:
            rem = rem - cands[a][ix] * alpha[a]
        rem_zero &= rem.is_zero()
    return alpha, rem_zero

def fr(x):
    return str(x)

out = {}
print("trace-free products S2,S3,S4 verified:", check_tracefree())

# orthogonality of the weights to the collision invariants (they vanish on any local Maxwellian)
inv = [ONE, C[0], C[1], C[2], C2]
allW = dict(sigma=Wsig, q=Wq, m=Wm, R=WR, Delta=WDelta, phi=Wphi, psi=Wpsi, Omega=WOm)
ok = all(E(W[ix] * v) == 0 for W in allW.values() for ix in W for v in inv)
print("all non-conserved weights orthogonal to 1, c_i, c^2:", ok)
print("example weights:  q_x ->", dict(Wq[(0,)]), "\n                  Omega_x ->", dict(WOm[(0,)]))

# ---- control 1: sigma_ij balance  (paper eqs 7, 9:  d_k m_ijk + 4/5 d_<i q_j> + 2 p d_<i u_j>)
a, z = decompose(flux(Wsig), dict(m=Wm, q=stf2_vec_delta(Wq), u=stf2_vec_delta(Wu)))
print("\nsigma_ij :  flux = %s m_ijk + %s q_<i d_j>k + %s p u_<i d_j>k      remainder zero: %s"
      % (fr(a['m']), fr(a['q']), fr(a['u']), z))
out['sigma'] = {k: str(v) for k, v in a.items()}; out['sigma']['exact'] = z

# ---- control 2: q_i balance (paper eqs 8, 10: 1/2 d_j R_ij + 1/6 d_i Delta + RT d_k sigma_ik + 5/2 p d_i RT)
a, z = decompose(flux(Wq), dict(R=WR, Delta=scal_delta(WDelta), sigma=Wsig, theta=scal_delta(Wth),
                                rho=scal_delta(Wrho)))
print("q_i      :  flux = %s R_ik + %s Delta d_ik + %s RT sigma_ik + %s p dRT d_ik + %s drho d_ik   remainder zero: %s"
      % (fr(a['R']), fr(a['Delta']), fr(a['sigma']), fr(a['theta']), fr(a['rho']), z))
out['q'] = {k: str(v) for k, v in a.items()}; out['q']['exact'] = z

# ---- control 3: m_ijk balance (paper eqs 16, 19: d_l phi_ijkl + 3/7 d_<k R_ij> + 3 RT d_<k sigma_ij>)
a, z = decompose(flux(Wm), dict(phi=Wphi, R=stf3_t2_delta(WR), sigma=stf3_t2_delta(Wsig)))
print("m_ijk    :  flux = %s phi_ijkl + %s R_<ij d_k>l + %s RT sigma_<ij d_k>l      remainder zero: %s"
      % (fr(a['phi']), fr(a['R']), fr(a['sigma']), z))
out['m'] = {k: str(v) for k, v in a.items()}; out['m']['exact'] = z

# ---- control 4: Delta balance (paper eq 18: d_i Omega_i + 8 RT d_i q_i)
a, z = decompose(flux(WDelta), dict(Omega=WOm, q=Wq, u=Wu))
print("Delta    :  flux = %s Omega_i + %s RT q_i + %s p RT u_i      remainder zero: %s"
      % (fr(a['Omega']), fr(a['q']), fr(a['u']), z))
out['Delta'] = {k: str(v) for k, v in a.items()}; out['Delta']['exact'] = z

# ---- the equation in question: R_ij balance
a, z = decompose(flux(WR), dict(psi=Wpsi, m=Wm, Omega=stf2_vec_delta(WOm), q=stf2_vec_delta(Wq),
                                u=stf2_vec_delta(Wu)))
print("\nR_ij     :  flux = %s psi_ijk + (%s) RT m_ijk + %s Omega_<i d_j>k + %s RT q_<i d_j>k + %s p RT u_<i d_j>k"
      "      remainder zero: %s" % (fr(a['psi']), fr(a['m']), fr(a['Omega']), fr(a['q']), fr(a['u']), z))
out['R'] = {k: str(v) for k, v in a.items()}; out['R']['exact'] = z
print("  => d_t R_ij + d_k psi_ijk = -(%s) RT d_k m_ijk - (%s) RT d_<i q_j> - (%s) d_<i Omega_j> - (7/6)(p/mu) R_ij"
      % (fr(a['m']), fr(a['q']), fr(a['Omega'])))

# the same result by the two-step route asked for: balance of the full moment rho_<ij>rr,
# minus 7 RT times the sigma_ij balance
full = {ix: linearise(C2 * S2[ix]) for ix in S2}             # weight of rho_<ij>rr
fullpsi = {ix: linearise(C2 * S3[ix]) for ix in S3}          # weight of rho_rr<ijk>
fullOm = {(i,): linearise(C2 * C2 * C[i]) for i in I3}       # weight of rho_rrssi (with -35 p RT u_i)
a2, z2 = decompose(flux(full), dict(rho_rr_ijk=fullpsi, rho_rrss_i=stf2_vec_delta(fullOm),
                                    u=stf2_vec_delta(Wu)))
print("\ntwo-step route")
print("  full moment rho_<ij>rr : flux = %s rho_rr<ijk> + %s rho_rrss<i d_j>k + %s p RT u_<i d_j>k   remainder zero: %s"
      % (fr(a2['rho_rr_ijk']), fr(a2['rho_rrss_i']), fr(a2['u']), z2))
print("  insert rho_rr<ijk> = psi_ijk + 9 RT m_ijk, rho_rrssi = Omega_i + 28 RT q_i (eq. 22), R_ij = rho_<ij>rr - 7 RT sigma_ij (eq. 11)")
s = out['sigma']
cm = 9 * a2['rho_rr_ijk'] - 7 * F(s['m'])
cq = 28 * a2['rho_rrss_i'] - 7 * F(s['q'])
cu = a2['u'] - 7 * F(s['u'])          # 14 p RT d_<i u_j> of rho_<ij>rr against 7 RT * 2 p d_<i u_j> of sigma_ij
print("  coefficient of RT d_k m_ijk   : 9*%s - 7*%s = %s   (left-hand side)" % (fr(a2['rho_rr_ijk']), s['m'], fr(cm)))
print("  coefficient of RT d_<i q_j>   : 28*%s - 7*%s = %s" % (fr(a2['rho_rrss_i']), s['q'], fr(cq)))
print("  coefficient of d_<i Omega_j>  : %s" % fr(a2['rho_rrss_i']))
print("  coefficient of p RT d_<i u_j> : %s - 7*%s = %s" % (fr(a2['u']), s['u'], fr(cu)))
out['two_step'] = dict(coef_m=str(cm), coef_q=str(cq), coef_Omega=str(a2['rho_rrss_i']), coef_u=str(cu), exact=z2)

# does the identity survive with the opposite sign of the m term?  (it must not)
bad = flux(WR)
remB = False
for ix in bad:
    rem = (bad[ix] - Wpsi[ix] + 2 * Wm[ix] - stf2_vec_delta(WOm)[ix] * F(2, 5)
           - stf2_vec_delta(Wq)[ix] * F(28, 5))
    if not rem.is_zero():
        remB = True
print("\nidentity with the opposite sign (flux = psi - 2 RT m + ...) violated:", remB)
out['opposite_sign_violates_identity'] = remB

# ---- further controls from appendix A (flux terms of phi, psi, Omega that involve the 26 moments)
def stf4_t3_delta(M):
    """T_ijklm = M_<ijk delta_l>m for symmetric trace-free M (weight of d_<l M_ijk>)"""
    T = {}
    for i, j, k, l, m in product(I3, I3, I3, I3, I3):
        sym = (M[(i, j, k)] * d(l, m) + M[(i, j, l)] * d(k, m) + M[(i, k, l)] * d(j, m) + M[(j, k, l)] * d(i, m)) * F(1, 4)
        tr = (M[(k, l, m)] * d(i, j) + M[(j, l, m)] * d(i, k) + M[(j, k, m)] * d(i, l)
              + M[(i, l, m)] * d(j, k) + M[(i, k, m)] * d(j, l) + M[(i, j, m)] * d(k, l)) * F(1, 14)
        T[(i, j, k, l, m)] = sym - tr
    return T

S5proj = None
# Omega_i: (A3) prints 7/3 RT d_i Delta + 4 RT d_j R_ij
FOm = flux(WOm)
# candidates: Delta d_ik, R_ik ; remainder contains sixth-order weights, so use projections only
def proj(Fl, T):
    return sum(E(Fl[ix] * T[ix]) for ix in Fl) / sum(E(T[ix] * T[ix]) for ix in Fl)
print("\nappendix-A controls (projection of the flux on the 26 moments)")
print("  Omega_i : coefficient of RT Delta d_ik = %s (paper 7/3),  of RT R_ik = %s (paper 4)"
      % (fr(proj(FOm, scal_delta(WDelta))), fr(proj(FOm, WR))))
Fpsi = flux(Wpsi)
print("  psi_ijk : coefficient of RT R_<ij d_k>l = %s (paper 27/7),  of RT^2 sigma_<ij d_k>l = %s (paper: absent)"
      % (fr(proj(Fpsi, stf3_t2_delta(WR))), fr(proj(Fpsi, stf3_t2_delta(Wsig)))))
Fphi = flux(Wphi)
T5m = stf4_t3_delta(Wm); T5p = stf4_t3_delta(Wpsi)
print("  phi_ijkl: coefficient of RT m_<ijk d_l>m = %s (paper 4),  of psi_<ijk d_l>m = %s (paper 4/9)"
      % (fr(proj(Fphi, T5m)), fr(proj(Fphi, T5p))))
out['appendixA'] = dict(Omega_Delta=str(proj(FOm, scal_delta(WDelta))), Omega_R=str(proj(FOm, WR)),
                        psi_R=str(proj(Fpsi, stf3_t2_delta(WR))), psi_sigma=str(proj(Fpsi, stf3_t2_delta(Wsig))),
                        phi_m=str(proj(Fphi, T5m)), phi_psi=str(proj(Fphi, T5p)))

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "item1_derivation.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print("\nwritten item1_derivation.json")
