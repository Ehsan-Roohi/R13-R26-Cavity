"""At what distance from the wall do the gradient closures of the R26 and R13 equations hold in DSMC?
Data: DSMC of the Yang et al. cavity case of this project (Maxwell molecules, Kn = 0.1), 56 lab-frame moments up to fifth order on 160 x 160 cells.
On the vertical centreline below the lid the moments of the shear sector taken directly from DSMC are compared with their gradient closures evaluated from the
DSMC fields (linear parts of eqs (24)-(26) of Gu & Emerson 2009 and of the R13 closures):
   R26:  phi_ijkl = -(4 mu/C1) d(m_<ijk/rho)/dx_l>,   psi_ijk = -(27 mu/(7 Y1)) d(R_<ij/rho)/dx_k>,   Omega_i = -(7/3) mu d(Delta/rho)/dx_i - 4 mu d(R_ij/rho)/dx_j
   R13:  m_ijk = -2 mu d(sigma_<ij/rho)/dx_k>,   R_ij = -(24/5) mu d(q_<i/rho)/dx_j>
Units rho0 = 1, R T_w = 1, cavity side 1, mu = Kn sqrt(2/pi) theta, mean free path = Kn.  Strip of 8 cells about the centreline; y-derivatives by central differences of
the strip averages smoothed over 3 cells, x-derivatives from the two neighbouring strips.  The two independent halves of the sample give the scatter.
Output: DSMC_CLOSURE_VS_WALL_DISTANCE.json, fig_closure_vs_wall_distance.(pdf|png)."""
import itertools, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; P = H.parent
sys.path.insert(0, str(P / 'QPARTS_FIG_20261127')); sys.path.insert(0, str(P / 'YANG_SENS_20261127' / 'VAB' / 'source')); sys.dont_write_bytecode = True
import lab56_fields as LF
from r26_tensor_closures import stf2_project, stf3_project, stf4_project
DS = P / 'DSMC_YANG_20261127' / 'fetched'; pool = json.loads((DS / 'POOL2.json').read_text())['KN010']; nall, nev = pool['blocks_all'], pool['blocks_even']
raw_all = np.load(DS / 'KN010_LAB56_ALL.npy').astype(float); raw_ev = np.load(DS / 'KN010_LAB56_EVEN.npy').astype(float)
ratio = raw_ev[0].mean() / raw_all[0].mean()                                   # 1 if the files hold block means, nev/nall if they hold sums
raw_odd = (nall * raw_all - nev * raw_ev) / (nall - nev) if abs(ratio - 1) < 0.05 else raw_all - raw_ev
Kn, C1, Y1 = 0.1, 2.097, 1.698; h = 1.0 / 160; I3 = np.eye(3); ex = LF.ex; X, Y = 0, 1

def col(a, lo=76, hi=84): return a[:, lo:hi].mean(axis=1)
def smooth(v):
    w = v.copy(); w[1:-1] = (v[:-2] + v[1:-1] + v[2:]) / 3; return w
def grad(a):
    """(160, 3, ...) with the derivative index first; d/dz = 0."""
    gy = np.gradient(smooth(col(a)), h, axis=0); gx = (col(a, 84, 92) - col(a, 68, 76)) / (16 * h); return np.stack([gx, gy, np.zeros_like(gx)], axis=1)

def evaluate(lab):
    lab = lab / np.mean(lab[0]); r, u, C = LF.central(lab, maxdeg=5); sh = r.shape
    C2 = np.empty(sh + (3, 3)); C3 = np.empty(sh + (3, 3, 3)); C4 = np.empty(sh + (3, 3, 3, 3)); B = np.empty(sh + (3, 3)); A = np.empty(sh + (3, 3, 3))
    for i, j in itertools.product(range(3), repeat=2):
        C2[..., i, j] = C[ex((i, j))]; B[..., i, j] = sum(C[ex((i, j, k, k))] for k in range(3))
    for i, j, k in itertools.product(range(3), repeat=3):
        C3[..., i, j, k] = C[ex((i, j, k))]; A[..., i, j, k] = sum(C[ex((i, j, k, l, l))] for l in range(3))
    for i, j, k, l in itertools.product(range(3), repeat=4): C4[..., i, j, k, l] = C[ex((i, j, k, l))]
    theta = np.trace(C2, axis1=-2, axis2=-1) / (3 * r); sigma = C2 - (r * theta)[..., None, None] * I3; q = .5 * np.einsum('...ikk->...i', C3)
    m = C3 - .4 * (np.einsum('...i,jk->...ijk', q, I3) + np.einsum('...j,ik->...ijk', q, I3) + np.einsum('...k,ij->...ijk', q, I3))
    trB = np.trace(B, axis1=-2, axis2=-1); R = B - (trB / 3)[..., None, None] * I3 - 7 * theta[..., None, None] * sigma; Delta = trB - 15 * r * theta ** 2
    A1 = np.einsum('...ikk->...i', A); Atf = A - .2 * (np.einsum('...i,jk->...ijk', A1, I3) + np.einsum('...j,ik->...ijk', A1, I3) + np.einsum('...k,ij->...ijk', A1, I3))
    psi = Atf - 9 * theta[..., None, None, None] * m; Om = A1 - 28 * theta[..., None] * q; phi = stf4_project(C4)
    mu = col(Kn * np.sqrt(2 / np.pi) * theta)
    gR = grad(R / r[..., None, None]); gm = grad(m / r[..., None, None, None]); gD = grad(Delta / r); gs = grad(sigma / r[..., None, None]); gq = grad(q / r[..., None])
    psi_c = -(27 / (7 * Y1)) * mu[:, None, None, None] * stf3_project(np.einsum('ydij->yijd', gR))
    Om_c = -(7 / 3) * mu[:, None] * gD - 4 * mu[:, None] * np.einsum('yjij->yi', gR)
    phi_c = -(4 / C1) * mu[:, None, None, None, None] * stf4_project(np.einsum('ydijk->yijkd', gm))
    m_c = -2 * mu[:, None, None, None] * stf3_project(np.einsum('ydij->yijd', gs))
    R_c = -(24 / 5) * mu[:, None, None] * stf2_project(np.einsum('ydi->yid', gq))
    return {'psi_xyy': (col(psi[..., X, Y, Y]), psi_c[:, X, Y, Y]), 'Omega_x': (col(Om[..., X]), Om_c[:, X]), 'phi_xyyy': (col(phi[..., X, Y, Y, Y]), phi_c[:, X, Y, Y, Y]),
            'm_xyy (R13)': (col(m[..., X, Y, Y]), m_c[:, X, Y, Y]), 'R_xy (R13)': (col(R[..., X, Y]), R_c[:, X, Y]),
            'q_x': (col(q[..., X]), None), 'sigma_xy': (col(sigma[..., X, Y]), None)}

E = {k: evaluate(v) for k, v in (('all', raw_all), ('even', raw_ev), ('odd', raw_odd))}
y = (np.arange(160) + .5) / 160; d = (1.0 - y) / Kn                           # distance from the lid in mean free paths
NAMES = ['psi_xyy', 'Omega_x', 'phi_xyyy', 'm_xyy (R13)', 'R_xy (R13)']
out = dict(distance_mfp=d.tolist(), half_sample_ratio=float(ratio))
print('file ratio rho(even)/rho(all) = %.4f ; halves: %d and %d blocks' % (ratio, nev, nall - nev))
print('q_x at the cell next to the lid: all %.5e, even %.5e, odd %.5e' % tuple(E[k]['q_x'][0][-1] for k in ('all', 'even', 'odd')))
BANDS = [(0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0)]
print('\nmean over bands of the distance from the lid (in mean free paths); values x 1e3; scatter = half difference of the two half-samples')
for n in NAMES:
    a, c = E['all'][n]; se = .5 * np.abs(E['even'][n][0] - E['odd'][n][0]); sc = .5 * np.abs(E['even'][n][1] - E['odd'][n][1])
    out[n] = dict(dsmc=a.tolist(), closure=c.tolist(), dsmc_scatter=se.tolist(), closure_scatter=sc.tolist(), bands=[])
    print('\n%-14s %12s %12s %12s %10s %10s' % (n, 'DSMC', 'closure', 'closure/DSMC', 'scat DSMC', 'scat clos'))
    for lo, hi in BANDS:
        s = (d >= lo) & (d < hi); A_, C_ = a[s].mean(), c[s].mean()
        e1 = .5 * abs(E['even'][n][0][s].mean() - E['odd'][n][0][s].mean()); e2 = .5 * abs(E['even'][n][1][s].mean() - E['odd'][n][1][s].mean())
        out[n]['bands'].append(dict(lo=lo, hi=hi, dsmc=float(A_), closure=float(C_), ratio=float(C_ / A_), dsmc_scatter=float(e1), closure_scatter=float(e2)))
        print('  %4.2f-%4.2f    %12.4f %12.4f %12.3f %10.4f %10.4f' % (lo, hi, 1e3 * A_, 1e3 * C_, C_ / A_, 1e3 * e1, 1e3 * e2))
(H / 'DSMC_CLOSURE_VS_WALL_DISTANCE.json').write_text(json.dumps(out))

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
LAB = {'psi_xyy': r'$\psi_{xyy}$', 'Omega_x': r'$\Omega_x$', 'phi_xyyy': r'$\phi_{xyyy}$', 'm_xyy (R13)': r'$m_{xyy}$', 'R_xy (R13)': r'$R_{xy}$'}
fig, axs = plt.subplots(2, 3, figsize=(5.3, 3.5)); axs = axs.ravel(); sel = d <= 4.0
for ax, n, tag in zip(axs, NAMES, 'abcde'):
    a, c = np.array(out[n]['dsmc']), np.array(out[n]['closure']); se, sc = np.array(out[n]['dsmc_scatter']), np.array(out[n]['closure_scatter'])
    ax.fill_between(d[sel], 1e3 * (a - se)[sel], 1e3 * (a + se)[sel], color='0.75', lw=0)
    ax.plot(d[sel], 1e3 * a[sel], color='k', lw=1.0, label='DSMC moment')
    ax.plot(d[sel], 1e3 * c[sel], color='#c1272d', lw=1.0, ls='--', label='gradient closure from DSMC fields')
    ax.axhline(0, color='0.6', lw=0.4); ax.set_xlim(0, 4); ax.set_xlabel(r'distance from the lid / $\lambda$'); ax.set_ylabel(r'$10^{3}\,$' + LAB[n])
    ax.text(0.04, 0.9, '(%s)' % tag, transform=ax.transAxes); ax.tick_params(width=0.5, length=2.5)
axs[5].axis('off'); hh, ll = axs[0].get_legend_handles_labels(); axs[5].legend(hh, ll, loc='center', frameon=False, fontsize=7)
fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.6); fig.savefig(H / 'fig_closure_vs_wall_distance.pdf'); fig.savefig(H / 'fig_closure_vs_wall_distance.png', dpi=250)
print('\nwrote', H / 'fig_closure_vs_wall_distance.pdf')
