"""Out-of-sample test on Gu & Emerson (2009) figure 12 (pressure-driven Poiseuille flow: slip velocity and maximum velocity against Kn; u_o = zeta sqrt(2RT),
p = p_o (1 - zeta x/H)), vector data of the publisher PDF (gu2009_fig3/p28_paths.json).
In linear theory the pressure gradient acts as the body force g = zeta RT/H, so u/u_o = u(g = 1)/sqrt(2) in the units of poiseuille_general.py.
Axes read from the tick marks: Kn logarithmic with major ticks 0.06, 0.1, 0.3, 0.6, 1, 3; panel (a) 0, 1, 2; panel (b) 0, 1, 2, 3.
Compared: exact linear R26 as printed, R26 with the opposite sign of 2RT dm_ijk/dx_k in the R_ij equation; R13 with wall rows as stated and with psi, Omega kept."""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.dont_write_bytecode = True
from poiseuille_general import solve, solve_r13
d = json.load(open(H / 'gu2009_fig3' / 'p28_paths.json')); P = d['paths']
def pts(sub): return np.array([p for p in sub if isinstance(p, (list, tuple)) and len(p) == 2 and not isinstance(p[0], str)], float)
def curve(i): return pts(P[i]['sub'][0])
XT = {'a': [104.8, 121.2, 156.6, 179.0, 195.5, 231.0], 'b': [301.0, 317.5, 352.9, 375.3, 391.7, 427.2]}; KT = np.log10([0.06, 0.1, 0.3, 0.6, 1.0, 3.0])
YT = {'a': ([494.5, 564.9, 635.2], [0, 1, 2]), 'b': ([494.5, 541.4, 588.4, 635.2], [0, 1, 2, 3])}
IDX = {'a': dict(R26=4, R13=3), 'b': dict(R26=18, R13=17)}
S2 = np.sqrt(2.0); out = {}
for pan, what, key in (('a', 'slip velocity u_slip/u_o', 'u_wall'), ('b', 'maximum velocity u_max/u_o', 'u_max')):
    ax = np.polyfit(XT[pan], KT, 1); ay = np.polyfit(*YT[pan], 1)
    print('\n(%s) %s; axis fit residuals: Kn %.4f (log10), value %.4f' % (pan, what, float(np.abs(np.polyval(ax, XT[pan]) - KT).max()), float(np.abs(np.polyval(ay, YT[pan][0]) - YT[pan][1]).max())))
    c26 = curve(IDX[pan]['R26']); c13 = curve(IDX[pan]['R13']); Kn = 10 ** np.polyval(ax, c26[:, 0]); v26 = np.polyval(ay, c26[:, 1]); v13 = np.polyval(ay, c13[:, 1])
    A = np.array([solve(k, g=1.0)[key] for k in Kn]) / S2; B = np.array([solve(k, g=1.0, b2m=-1.0)[key] for k in Kn]) / S2
    R0 = np.array([solve_r13(k, g=1.0, w=0.0)[key] for k in Kn]) / S2; R1 = np.array([solve_r13(k, g=1.0, w=1.0)[key] for k in Kn]) / S2
    out[pan] = dict(Kn=Kn.tolist(), published_R26=v26.tolist(), printed=A.tolist(), opposite=B.tolist(), published_R13=v13.tolist(), R13_stated=R0.tolist(), R13_psiOmega=R1.tolist())
    print('    Kn      published R26   printed   opposite sign | published R13   R13 as stated   R13 with psi, Omega')
    for i in range(0, len(Kn), 2): print('   %6.3f   %9.4f   %9.4f   %9.4f   | %9.4f   %9.4f   %9.4f' % (Kn[i], v26[i], A[i], B[i], v13[i], R0[i], R1[i]))
    for lo, hi in ((0.05, 0.3), (0.3, 1.01), (1.01, 5.0)):
        s = (Kn >= lo) & (Kn < hi)
        if s.any(): print('    Kn %.2f-%.2f (%2d points): mean |rel. difference| R26 printed %.2f%%, opposite sign %.2f%%;  R13 as stated %.2f%%, with psi, Omega %.2f%%' % (
            lo, hi, int(s.sum()), 100 * float(np.mean(np.abs(A[s] / v26[s] - 1))), 100 * float(np.mean(np.abs(B[s] / v26[s] - 1))), 100 * float(np.mean(np.abs(R0[s] / v13[s] - 1))), 100 * float(np.mean(np.abs(R1[s] / v13[s] - 1)))))
(H / 'GU2009_FIG12_TEST.json').write_text(json.dumps(out, indent=1))
