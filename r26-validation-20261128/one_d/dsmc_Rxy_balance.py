"""Which sign of the term 2RT dm_ijk/dx_k does the R_ij balance have in DSMC?  (Independent of any closure: psi_ijk and Omega_i are taken from the DSMC moments.)
Data: DSMC of the Yang et al. cavity case of this project (Maxwell molecules, Kn = 0.1, lid speed 5 x 10 m/s), 56 lab-frame moments up to fifth order on 160 x 160 cells.
For Maxwell molecules the production of R_ij is exactly -(7/6)(p/mu) R_ij - (2/3)(p/mu) sigma_k<i sigma_j>k / rho, so the steady linear balance of R_xy on the vertical centreline reads
   (7/6)(p/mu) R_xy + d_k psi_xyk + (14/5) theta (d_y q_x + d_x q_y) + (1/5)(d_y Omega_x + d_x Omega_y) + s 2 theta d_k m_xyk = (terms of second order in the lid speed),
with s = +1 for the printed equation (eq. 20 of Gu & Emerson 2009: -2RT dm_ijk/dx_k on the right-hand side) and s = -1 for the opposite sign.
Units rho0 = 1, R T_w = 1, cavity side 1, mu = Kn sqrt(2/pi) theta (Maxwell molecules).  Strip of 8 cells about the vertical centreline; y-derivatives by central differences of the
strip averages smoothed over 3 cells, x-derivatives from the two neighbouring strips."""
import itertools, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; P = H.parent; sys.path.insert(0, str(P / 'QPARTS_FIG_20261127'))
import lab56_fields as LF
DS = P / 'DSMC_YANG_20261127' / 'fetched'; lab = np.load(DS / 'KN010_LAB56_ALL.npy').astype(float); lab = lab / np.mean(lab[0])
r, u, C = LF.central(lab, maxdeg=5); ex = LF.ex; I3 = np.eye(3); sh = r.shape
C2 = np.empty(sh + (3, 3)); C3 = np.empty(sh + (3, 3, 3)); B = np.empty(sh + (3, 3)); A = np.empty(sh + (3, 3, 3))
for i, j in itertools.product(range(3), repeat=2):
    C2[..., i, j] = C[ex((i, j))]; B[..., i, j] = sum(C[ex((i, j, k, k))] for k in range(3))
for i, j, k in itertools.product(range(3), repeat=3):
    C3[..., i, j, k] = C[ex((i, j, k))]; A[..., i, j, k] = sum(C[ex((i, j, k, l, l))] for l in range(3))
theta = np.trace(C2, axis1=-2, axis2=-1) / (3 * r); sigma = C2 - (r * theta)[..., None, None] * I3; q = .5 * np.einsum('...ikk->...i', C3)
m = C3 - .4 * (np.einsum('...i,jk->...ijk', q, I3) + np.einsum('...j,ik->...ijk', q, I3) + np.einsum('...k,ij->...ijk', q, I3))
trB = np.trace(B, axis1=-2, axis2=-1); R = B - (trB / 3)[..., None, None] * I3 - 7 * theta[..., None, None] * sigma
A1 = np.einsum('...ikk->...i', A)                                           # rho <C_i C^4>
Atf = A - .2 * (np.einsum('...i,jk->...ijk', A1, I3) + np.einsum('...j,ik->...ijk', A1, I3) + np.einsum('...k,ij->...ijk', A1, I3))
psi = Atf - 9 * theta[..., None, None, None] * m; Om = A1 - 28 * theta[..., None] * q
Kn = 0.1; mu = Kn * np.sqrt(2 / np.pi) * theta; h = 1.0 / 160; X, Y = 0, 1                   # arrays are [iy, ix]; vector components (x, y, z)
def col(a, lo=76, hi=84): return a[:, lo:hi].mean(axis=1)
def smooth(v): w = np.convolve(v, np.ones(3) / 3, mode='same'); w[0], w[-1] = v[0], v[-1]; return w
def dy(a): return np.gradient(smooth(col(a)), h)
def dx(a): return (col(a, 84, 92) - col(a, 68, 76)) / (16 * h)
T = dict(relax=(7 / 6) * col(r * theta / mu * R[..., X, Y]),
         psi=dy(psi[..., X, Y, Y]) + dx(psi[..., X, X, Y]),
         q=(14 / 5) * col(theta) * (dy(q[..., X]) + dx(q[..., Y])),
         Omega=.2 * (dy(Om[..., X]) + dx(Om[..., Y])),
         m=2 * col(theta) * (dy(m[..., X, Y, Y]) + dx(m[..., X, X, Y])))
y = (np.arange(160) + .5) / 160; base = T['relax'] + T['psi'] + T['q'] + T['Omega']; res_p = base + T['m']; res_m = base - T['m']
out = {}
print('R_xy balance on the vertical centreline (lid at y = 1); all terms x 1e3')
print('%-22s %10s %10s %10s %10s %10s | %12s %12s' % ('region', 'relax', 'd psi', 'dq', 'd Omega', '2 theta dm', 'sum printed', 'sum opposite'))
for name, sl in (('0.90 < y < 0.99 (lid)', (y > 0.90) & (y < 0.99)), ('0.80 < y < 0.90', (y > 0.80) & (y < 0.90)), ('0.30 < y < 0.80', (y > 0.30) & (y < 0.80)), ('0.01 < y < 0.10 (floor)', (y > 0.01) & (y < 0.10))):
    rms = lambda v: float(np.sqrt(np.mean(v[sl] ** 2))); mean = lambda v: float(np.mean(v[sl]))
    out[name] = dict(mean={k: mean(v) for k, v in T.items()}, rms_printed=rms(res_p), rms_opposite=rms(res_m), rms_m_term=rms(T['m']))
    print('%-22s %10.3f %10.3f %10.3f %10.3f %10.3f | rms %8.3f rms %8.3f' % (name, *(1e3 * mean(T[k]) for k in ('relax', 'psi', 'q', 'Omega', 'm')), 1e3 * rms(res_p), 1e3 * rms(res_m)))
(H / 'DSMC_RXY_BALANCE.json').write_text(json.dumps(out, indent=1))
k = np.where((y > 0.9))[0]
print('profiles near the lid (x1e3):  y, relax, d psi, dq, d Omega, 2 theta dm, sum printed, sum opposite')
for i in k[::2]: print('  %.4f %9.3f %9.3f %9.3f %9.3f %9.3f | %9.3f %9.3f' % (y[i], *(1e3 * T[kk][i] for kk in ('relax', 'psi', 'q', 'Omega', 'm')), 1e3 * res_p[i], 1e3 * res_m[i]))
