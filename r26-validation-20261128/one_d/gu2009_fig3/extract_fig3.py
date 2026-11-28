"""Gu & Emerson (2009) figure 3 (Couette flow, heat fluxes), vector curves of the publisher PDF (page 196): R26 (solid), R13 (dash-dot), NSF (dashed).
Calibration from the axis ticks: x page 96.01..194.68 (and the same width in the other panels) = y/H -0.5..0.5; 30.2525 page units per W/m2, zero at the middle major tick."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; d = json.load(open(H / 'p20_paths.json'))
def pts(k):
    out = []
    for s in d['paths'][k]['sub']:
        for p in s:
            if isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p): out.append(p)
    return np.array(out)
PAN = {0.1: dict(x0=96.01, y0=563.21, qx=dict(R26=1, R13=2), qy=dict(R26=4, R13=5, NSF=6)),
       0.25: dict(x0=216.30, y0=563.21, qx=dict(R26=23, R13=24), qy=dict(R26=27, R13=28, NSF=29)),
       0.5: dict(x0=336.60, y0=563.21, qx=dict(R26=41, R13=42), qy=dict(R26=45, R13=46, NSF=47)),
       0.75: dict(x0=155.80, y0=379.85, qx=dict(R26=59, R13=60), qy=dict(R26=63, R13=64, NSF=65)),
       1.0: dict(x0=277.14, y0=379.85, qx=dict(R26=77, R13=78), qy=dict(R26=80, R13=81, NSF=82))}
SX, SY = 98.67, 30.2525; out = {}
for Kn, P in PAN.items():
    out[Kn] = {}
    for comp in ('qx', 'qy'):
        for model, k in P[comp].items():
            A = pts(k); y = (A[:, 0] - P['x0']) / SX - 0.5; q = (A[:, 1] - P['y0']) / SY; o = np.argsort(y); out[Kn][comp + '_' + model] = np.column_stack((y[o], q[o]))
if __name__ == '__main__':
    np.set_printoptions(precision=4, suppress=True, linewidth=220)
    SRT = np.sqrt(208.13 * 273.0); rec = {}
    for Kn, c in out.items():
        print('Kn = %g' % Kn)
        for model in ('R26', 'R13'):
            qx, qy = c['qx_' + model], c['qy_' + model]
            print('  %s: points qx %d qy %d;  right wall: qx %.4f  qy %.4f  ratio |qx/qy| %.4f ;  left wall: qx %.4f qy %.4f ratio %.4f' % (model, len(qx), len(qy), qx[-1, 1], qy[-1, 1], abs(qx[-1, 1] / qy[-1, 1]), qx[0, 1], qy[0, 1], abs(qx[0, 1] / qy[0, 1])))
            print('      last 8 points (distance from the right wall, qx/|qy_wall|):', ' '.join('(%.4f, %.3f)' % (0.5 - a, -b / abs(qy[-1, 1])) for a, b in qx[-8:][::-1]))
            rec['%g_%s' % (Kn, model)] = dict(qx_wall=float(abs(qx[-1, 1])), qy_wall=float(abs(qy[-1, 1])), ratio=float(abs(qx[-1, 1] / qy[-1, 1])))
        np.savetxt(H / ('gu2009_fig3_Kn%g.csv' % Kn), np.column_stack([np.interp(np.linspace(-.5, .5, 401), c[k][:, 0], c[k][:, 1]) for k in sorted(c)]), delimiter=',', header='y/H=linspace(-0.5,0.5,401); columns: ' + ' '.join(sorted(c)), comments='# ')
    (H / 'gu2009_fig3_wall_values.json').write_text(json.dumps(rec, indent=1))
