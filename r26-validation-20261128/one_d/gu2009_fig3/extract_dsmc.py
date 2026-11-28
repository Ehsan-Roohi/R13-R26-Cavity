"""DSMC markers of Gu & Emerson (2009) fig. 3 (circles q_x, squares q_y) from the vector paths of the publisher PDF; same calibration as extract_fig3.py."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; d = json.load(open(H / 'p20_paths.json'))
PAN = {0.1: (0, 96.01, 563.21), 0.25: ((22, 26), 216.30, 563.21), 0.5: ((40, 44), 336.60, 563.21), 0.75: ((58, 62), 155.80, 379.85), 1.0: (76, 277.14, 379.85)}
out = {}
for Kn, (ks, x0, y0) in PAN.items():
    C = {'qx': [], 'qy': []}
    for k in (ks if isinstance(ks, tuple) else (ks,)):
        for s in d['paths'][k]['sub']:
            A = np.array([q for q in s if isinstance(q, (list, tuple)) and len(q) == 2 and all(isinstance(v, (int, float)) for v in q)])
            if A.ndim != 2 or len(A) < 4: continue
            w, h = np.ptp(A[:, 0]), np.ptp(A[:, 1]); c = [(A[:, 0].min() + A[:, 0].max()) / 2, (A[:, 1].min() + A[:, 1].max()) / 2]
            if len(A) >= 12 and 1.9 < w < 2.2: C['qx'].append(c)
            elif len(A) in (4, 5, 6) and 1.6 < w < 1.9 and 1.6 < h < 1.9: C['qy'].append(c)
    out[Kn] = {}
    for name, c in C.items():
        c = np.array(sorted(c)); out[Kn][name] = np.column_stack(((c[:, 0] - x0) / 98.67 - .5, (c[:, 1] - y0) / 30.2525))
if __name__ == '__main__':
    for Kn, c in out.items():
        qx, qy = c['qx'], c['qy']; print('Kn %g: %d circles, %d squares; q_x at walls %.3f %.3f; q_y at walls %.3f %.3f; |q_x/q_y| at the right wall %.3f' % (Kn, len(qx), len(qy), qx[0, 1], qx[-1, 1], qy[0, 1], qy[-1, 1], abs(qx[-1, 1] / qy[-1, 1])))
        np.savetxt(H / ('gu2009_fig3_DSMC_Kn%g_qx.csv' % Kn), qx, delimiter=',', header='y/H, q_x (W/m2), DSMC markers', comments='# ')
        np.savetxt(H / ('gu2009_fig3_DSMC_Kn%g_qy.csv' % Kn), qy, delimiter=',', header='y/H, q_y (W/m2), DSMC markers', comments='# ')
