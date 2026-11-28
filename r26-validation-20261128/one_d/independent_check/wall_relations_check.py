# -*- coding: utf-8 -*-
"""
Check of the printed wall relations (32), (33), (C1)-(C8) of Gu & Emerson (2009),
linearised, alpha = 1, against Maxwell's diffuse wall applied to the fifth-order
distribution function (28)-(29) of the paper.

For every polynomial Psi(c) that is odd in c_n the wall condition (31) reads, to first order,
        E_>[ Psi (phi_gas - phi_wall) ] = 0 ,
E_> = average over the half space c_n > 0 of the unit Gaussian,
phi_gas  = eq. (29) (rho = p = RT = 1),
phi_wall = rho_w' + theta_w' (c^2/2 - 3/2) - V c_tau     (wall Maxwellian seen from the gas, V = slip velocity).
Each printed relation, linearised, must be a linear combination of these kinetic relations.
Axes: 0 = n (normal into the gas), 1 = tau, 2 = z.
"""
import numpy as np
from itertools import product, permutations
from math import factorial

SQ = np.sqrt(np.pi / 2.0)
VARS = ['rho_w', 'th_w', 'V', 's_nn', 's_tt', 's_nt', 'q_n', 'q_t', 'm_nnn', 'm_nnt', 'm_ntt', 'm_ttt',
        'R_nn', 'R_tt', 'R_nt', 'Dl', 'f_nnnn', 'f_nnnt', 'f_nntt', 'f_nttt', 'f_tttt',
        'p_nnn', 'p_nnt', 'p_ntt', 'p_ttt', 'O_n', 'O_t']
IX = {v: i for i, v in enumerate(VARS)}

# ---- polynomials in (c_n, c_t, c_z) as dict {(a,b,c): coeff}
def padd(p, q, f=1.0):
    r = dict(p)
    for k, v in q.items():
        r[k] = r.get(k, 0.0) + f * v
    return r
def pmul(p, q):
    r = {}
    for k1, v1 in p.items():
        for k2, v2 in q.items():
            k = (k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2])
            r[k] = r.get(k, 0.0) + v1 * v2
    return r
def pscale(p, f):
    return {k: v * f for k, v in p.items()}
ONE = {(0, 0, 0): 1.0}
CV = [{(1, 0, 0): 1.0}, {(0, 1, 0): 1.0}, {(0, 0, 1): 1.0}]
C2 = padd(padd(pmul(CV[0], CV[0]), pmul(CV[1], CV[1])), pmul(CV[2], CV[2]))
C4 = pmul(C2, C2)

def dfact(n):
    r = 1
    while n > 1:
        r *= n; n -= 2
    return r
def full1(a):          # E[c^a], unit Gaussian
    return 0.0 if a % 2 else float(dfact(a - 1))
def half1(a):          # (1/sqrt(2 pi)) int_0^inf c^a exp(-c^2/2) dc
    if a % 2 == 0:
        return 0.5 * dfact(a - 1)
    k = (a - 1) // 2
    return 2.0 ** k * factorial(k) / np.sqrt(2.0 * np.pi)
def Ehalf(p):
    return sum(v * half1(a) * full1(b) * full1(c) for (a, b, c), v in p.items())

# ---- tensors with the symmetry of the plane problem (no odd powers of z), trace-free
def t_vec(n, t):
    return {(0,): n, (1,): t, (2,): 0.0}
def t_sym2(nn, tt, nt):
    T = {k: 0.0 for k in product(range(3), repeat=2)}
    T[(0, 0)] = nn; T[(1, 1)] = tt; T[(2, 2)] = -(nn + tt); T[(0, 1)] = T[(1, 0)] = nt
    return T
def t_sym3(nnn, nnt, ntt, ttt):
    T = {k: 0.0 for k in product(range(3), repeat=3)}
    vals = {(0, 0, 0): nnn, (0, 0, 1): nnt, (0, 1, 1): ntt, (1, 1, 1): ttt,
            (0, 2, 2): -(nnn + ntt), (1, 2, 2): -(nnt + ttt)}
    for k, v in vals.items():
        for p in set(permutations(k)):
            T[p] = v
    return T
def t_sym4(nnnn, nnnt, nntt, nttt, tttt):
    T = {k: 0.0 for k in product(range(3), repeat=4)}
    nnzz = -(nnnn + nntt); ntzz = -(nnnt + nttt); ttzz = -(nntt + tttt); zzzz = -(nnzz + ttzz)
    vals = {(0, 0, 0, 0): nnnn, (0, 0, 0, 1): nnnt, (0, 0, 1, 1): nntt, (0, 1, 1, 1): nttt, (1, 1, 1, 1): tttt,
            (0, 0, 2, 2): nnzz, (0, 1, 2, 2): ntzz, (1, 1, 2, 2): ttzz, (2, 2, 2, 2): zzzz}
    for k, v in vals.items():
        for p in set(permutations(k)):
            T[p] = v
    return T
def contract(T):
    """polynomial T_{i..} c_i c_j ..."""
    r = {}
    for idx, v in T.items():
        if v == 0.0:
            continue
        e = [0, 0, 0]
        for i in idx:
            e[i] += 1
        r[tuple(e)] = r.get(tuple(e), 0.0) + v
    return r

def phi_gas(x):
    """eq. (29) with p = RT = 1 for the wall state x (dict of the variables)"""
    g = lambda k: x.get(k, 0.0)
    sig = contract(t_sym2(g('s_nn'), g('s_tt'), g('s_nt')))
    q = contract(t_vec(g('q_n'), g('q_t')))
    m = contract(t_sym3(g('m_nnn'), g('m_nnt'), g('m_ntt'), g('m_ttt')))
    R = contract(t_sym2(g('R_nn'), g('R_tt'), g('R_nt')))
    f = contract(t_sym4(g('f_nnnn'), g('f_nnnt'), g('f_nntt'), g('f_nttt'), g('f_tttt')))
    ps = contract(t_sym3(g('p_nnn'), g('p_nnt'), g('p_ntt'), g('p_ttt')))
    Om = contract(t_vec(g('O_n'), g('O_t')))
    ph = pscale(sig, 0.5)
    ph = padd(ph, pmul(q, padd(pscale(C2, 0.2), ONE, -1.0)))
    ph = padd(ph, pscale(m, 1.0 / 6.0))
    ph = padd(ph, pmul(R, padd(pscale(C2, 1.0 / 7.0), ONE, -1.0)), 0.25)
    ph = padd(ph, padd(padd(pscale(C4, 1.0 / 15.0), pscale(C2, -2.0 / 3.0)), ONE), g('Dl') / 8.0)
    ph = padd(ph, pscale(f, 1.0 / 24.0))
    ph = padd(ph, pmul(ps, padd(pscale(C2, 1.0 / 9.0), ONE, -1.0)), 1.0 / 12.0)
    ph = padd(ph, pmul(Om, padd(padd(pscale(C4, 1.0 / 7.0), pscale(C2, -2.0)), pscale(ONE, 5.0))), 1.0 / 40.0)
    return ph
def phi_wall(x):
    g = lambda k: x.get(k, 0.0)
    ph = pscale(ONE, g('rho_w'))
    ph = padd(ph, padd(pscale(C2, 0.5), pscale(ONE, -1.5)), g('th_w'))
    ph = padd(ph, CV[1], -g('V'))
    return ph

def kinetic_row(Psi):
    row = np.zeros(len(VARS))
    for v in VARS:
        x = {v: 1.0}
        d = padd(phi_gas(x), phi_wall(x), -1.0)
        row[IX[v]] = Ehalf(pmul(Psi, d))
    return row

def mono(a, b, c):
    return {(a, b, c): 1.0}

# all weights odd in c_n, even in c_z, degree <= 5
shear_w = [mono(1, 1, 0), mono(3, 1, 0), mono(1, 3, 0), mono(1, 1, 2)]
even_w = [mono(1, 0, 0), mono(3, 0, 0), mono(1, 2, 0), mono(1, 0, 2), mono(5, 0, 0), mono(3, 2, 0), mono(3, 0, 2),
          mono(1, 4, 0), mono(1, 2, 2), mono(1, 0, 4)]
K = np.array([kinetic_row(w) for w in shear_w + even_w])
# the paper's own list: c_n, c_t c_n, c^2 c_n, c_t^2 c_n, c_n^3, c^2 c_t c_n, c_t^3 c_n, c_t c_n^3, c_t^2 c_n^3, c_t^4 c_n, c_n^5, c^4 c_n
paper_w = [mono(1, 0, 0), mono(1, 1, 0), pmul(C2, mono(1, 0, 0)), mono(1, 2, 0), mono(3, 0, 0), pmul(C2, mono(1, 1, 0)),
           mono(1, 3, 0), mono(3, 1, 0), mono(3, 2, 0), mono(1, 4, 0), mono(5, 0, 0), pmul(C4, mono(1, 0, 0))]
KP = np.array([kinetic_row(w) for w in paper_w])

def printed(name):
    r = np.zeros(len(VARS))
    def a(k, v):
        r[IX[k]] += v
    if name == '32':      # V = -SQ s_nt - (5 m_nnt + 2 q_t)/10 + (9 O_t + 70 p_nnt)/2520
        a('V', 1); a('s_nt', SQ); a('m_nnt', 0.5); a('q_t', 0.2); a('O_t', -9 / 2520); a('p_nnt', -70 / 2520)
    elif name == '33':    # theta - theta_w = -SQ q_n/2 - s_nn/4 - (75 R_nn + 28 Dl)/840 + f_nnnn/24   (theta = 1)
        a('th_w', -1); a('q_n', SQ / 2); a('s_nn', 0.25); a('R_nn', 75 / 840); a('Dl', 28 / 840); a('f_nnnn', -1 / 24)
    elif name == 'C1':    # s_tt = -SQ (5 m_ntt + 2 q_n)/5 + th_w' - (R_tt + R_nn)/14 - Dl/30 - f_nntt/2
        a('s_tt', 1); a('m_ntt', SQ); a('q_n', 0.4 * SQ); a('th_w', -1); a('R_tt', 1 / 14); a('R_nn', 1 / 14)
        a('Dl', 1 / 30); a('f_nntt', 0.5)
    elif name == 'C2':
        a('s_nn', 1); a('m_nnn', 0.5 * SQ); a('q_n', 0.6 * SQ); a('th_w', -1); a('R_nn', 1 / 7); a('Dl', 1 / 30); a('f_nnnn', 1 / 6)
    elif name == 'C3':
        a('q_t', 1); a('s_nt', 35 / 18 * SQ); a('R_nt', 5 / 18 * SQ); a('V', 5 / 3); a('m_nnt', 10 / 9)
        a('p_nnt', 5 / 81); a('O_t', 1 / 56)
    elif name == 'C4':
        a('m_ttt', 1); a('s_nt', 3 * SQ); a('R_nt', 3 / 7 * SQ); a('f_nttt', SQ); a('V', 3); a('m_nnt', 1.5); a('q_t', 1.8)
        a('O_t', 9 / 280); a('p_ttt', 2 / 36); a('p_nnt', 3 / 36)
    elif name == 'C5':
        a('m_nnt', 1); a('s_nt', SQ); a('R_nt', SQ / 7); a('f_nnnt', SQ / 3); a('q_t', 0.4); a('V', 2 / 3)
        a('p_nnt', 1 / 18); a('O_t', 1 / 140)
    elif name == 'C6':    # 7 (3 Tw^2 - 3)/9 -> (14/3) th_w'
        a('R_tt', 1); a('q_n', 28 / 15 * SQ); a('m_ntt', 14 / 3 * SQ); a('O_n', SQ / 15); a('p_ntt', 14 / 27 * SQ)
        a('th_w', -14 / 3); a('s_tt', 14 / 3); a('R_nn', 1 / 3); a('Dl', 14 / 45); a('f_tttt', 7 / 9); a('f_nntt', 21 / 9)
    elif name == 'C7':    # 7 (Tw^2 - 1)/4 -> (7/2) th_w'
        a('R_nn', 1); a('q_n', 21 / 8 * SQ); a('m_nnn', 35 / 16 * SQ); a('p_nnn', 35 / 144 * SQ); a('O_n', 3 / 32 * SQ)
        a('th_w', -3.5); a('s_nn', 3.5); a('Dl', 7 / 30); a('f_nnnn', 7 / 6)
    elif name == 'C8':    # -(5/4)(6 - 6 Tw^2) -> +15 th_w'
        a('Dl', 1); a('q_n', 35 / 4 * SQ); a('O_n', 35 / 4 / 28 * SQ); a('th_w', -15); a('s_nn', 15 / 4); a('R_nn', 15 / 8)
        a('f_nnnn', -35 / 48)
    return r

if __name__ == "__main__":
    print("rank of the kinetic relations: all odd-in-c_n weights up to degree 5: %d of %d ; paper's 12 weights: %d"
          % (np.linalg.matrix_rank(K, tol=1e-10), K.shape[0], np.linalg.matrix_rank(KP, tol=1e-10)))
    print("printed relation (linearised)   distance from span{all weights}   distance from span{paper's weights}   (relative)")
    allok = True
    for name in ['32', '33', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8']:
        r = printed(name)
        out = []
        for M in (K, KP):
            coef = np.linalg.lstsq(M.T, r, rcond=None)[0]
            out.append(np.linalg.norm(M.T @ coef - r) / np.linalg.norm(r))
        allok &= out[1] < 1e-10
        print("   (%s)%s   %.2e   %.2e" % (name, " " * (4 - len(name)), out[0], out[1]))
    print("all ten printed relations are exact consequences of the diffuse wall with f^(5):", allok)
    # sensitivity of the test: a wrong sign of one coefficient must be detected
    r = printed('C3'); r[IX['p_nnt']] *= -1
    coef = np.linalg.lstsq(KP.T, r, rcond=None)[0]
    print("test of the test: (C3) with the sign of the psi_nnt term reversed -> distance %.2e"
          % (np.linalg.norm(KP.T @ coef - r) / np.linalg.norm(r)))
