"""Vector data of Yang, Tang & Yang, Appl. Sci. 9, 2733 (2019), figure 1 (force-driven Poiseuille flow, velocity u_x/sqrt(2RT0) against y/L0;
(a) Kn = 0.01, (b) 0.1, (c) 0.5, (d) 1): DVM = black 51-point polyline, NSF = orange circles, R13 = green squares, R26 = blue triangles.
Input: p07_paths.json (dump_paths.py on page 7 of the publisher PDF).  Axes from the major tick marks (3.7 pt) and the decoded tick labels.
Output: fig1_<panel>_<model>.csv (y/L0, u_x/sqrt(2RT0)) and `out` when imported."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
d = json.load(open(H / 'p07_paths.json')); P = [p for p in d['paths'] if p['form'].endswith('Im4')]; T = [t for t in d['texts'] if t['form'].endswith('Im4')]
DEC = {'\x10': '-', '\x11': '.', '\x13': '0', '\x14': '1', '\x15': '2', '\x16': '3', '\x17': '4', '\x18': '5', '\x19': '6', '\x1a': '7', '\x1b': '8', '\x1c': '9'}
def pts(sub): return np.array([p for p in sub if isinstance(p, (list, tuple)) and len(p) == 2 and not isinstance(p[0], str)], float)
def allpts(p):
    a = [pts(s) for s in p['sub']]; a = [x for x in a if len(x)]; return np.vstack(a) if a else np.zeros((0, 2))
def col(p): return tuple(round(c, 2) for c in (p['stroke'] or ()))
PAN = {'a': (120, 290, 600, 760, 0.01), 'b': (315, 490, 600, 760, 0.1), 'c': (120, 290, 430, 580, 0.5), 'd': (315, 490, 430, 580, 1.0)}
ORANGE, GREEN, BLUE, BLACK = (1.0, 0.5, 0.0), (0.0, 0.82, 0.0), (0.18, 0.18, 1.0), (0.0,)
out = {}
for name, (x0, x1, y0, y1, Kn) in PAN.items():
    inside = []
    for p in P:
        a = allpts(p)
        if len(a) and x0 <= a[:, 0].mean() <= x1 and y0 <= a[:, 1].mean() <= y1: inside.append((p, a))
    dvm = [a for p, a in inside if col(p) == BLACK and len(a) == 51][0]
    # axis box = long black segments; major ticks = black two-point segments of length about 3.7
    xt = sorted(a[:, 0].mean() for p, a in inside if col(p) == BLACK and len(a) == 2 and abs(np.ptp(a[:, 1]) - 3.7) < 0.25 and np.ptp(a[:, 0]) < 0.05)
    yt = sorted(a[:, 1].mean() for p, a in inside if col(p) == BLACK and len(a) == 2 and abs(np.ptp(a[:, 0]) - 3.7) < 0.25 and np.ptp(a[:, 1]) < 0.05)
    xt = sorted(set(round(v, 2) for v in xt)); yt = sorted(set(round(v, 2) for v in yt))
    # tick labels: decoded numbers left of the panel (y axis) in increasing height
    lab = []
    for t in T:
        s = ''.join(DEC.get(ch, '?') for ch in t['s'])
        if '?' in s or not s: continue
        if x0 - 25 <= t['x'] <= x0 and y0 <= t['y'] <= y1: lab.append((t['y'], float(s)))
    lab.sort(); yv = [v for _, v in lab]
    assert len(xt) == 5, (name, xt)
    assert len(yt) == len(yv), (name, yt, yv)
    ax = np.polyfit(xt, [-0.4, -0.2, 0.0, 0.2, 0.4], 1); ay = np.polyfit(yt, yv, 1)
    fx = lambda v: np.polyval(ax, v); fy = lambda v: np.polyval(ay, v)
    rec = dict(Kn=Kn, xticks=xt, yticks=yt, ylabels=yv, DVM=np.column_stack([fx(dvm[:, 0]), fy(dvm[:, 1])]))
    for key, c, npt in (('NSF', ORANGE, 13), ('R13', GREEN, 5), ('R26', BLUE, 4)):
        m = []
        for p, a in inside:
            if col(p) != c or len(a) != npt: continue
            w, h = np.ptp(a[:, 0]), np.ptp(a[:, 1])
            if not (3.0 < w < 5.2 and 3.0 < h < 5.2): continue
            if key == 'R26':
                v = np.unique(np.round(a, 3), axis=0); cen = v.mean(axis=0); box = .5 * (a.min(axis=0) + a.max(axis=0)); m.append((cen[0], cen[1], box[1]))
            else:
                box = .5 * (a.min(axis=0) + a.max(axis=0)); m.append((box[0], box[1], box[1]))
        m = np.array(sorted(m)); rec[key] = np.column_stack([fx(m[:, 0]), fy(m[:, 1]), fy(m[:, 2])])     # y/L0, u (vertex centroid for triangles), u (box centre)
    out[name] = rec
    for key in ('DVM', 'NSF', 'R13', 'R26'): np.savetxt(H / ('fig1_%s_%s.csv' % (name, key)), rec[key], delimiter=',', fmt='%.6f')
if __name__ == '__main__':
    for name, rec in out.items():
        print('panel (%s) Kn = %g: x ticks %s ; y ticks %s -> %s' % (name, rec['Kn'], rec['xticks'], rec['yticks'], rec['ylabels']))
        dv = rec['DVM']; print('   DVM: %d points, y %.4f..%.4f, u wall %.5f / %.5f, u max %.5f' % (len(dv), dv[:, 0].min(), dv[:, 0].max(), dv[0, 1], dv[-1, 1], dv[:, 1].max()))
        for key in ('NSF', 'R13', 'R26'):
            m = rec[key]; ud = np.interp(m[:, 0], dv[:, 0], dv[:, 1])
            print('   %s: %d markers, y %.4f..%.4f; u - u_DVM: centroid mean %+.5f, box mean %+.5f; list %s' % (key, len(m), m[:, 0].min(), m[:, 0].max(), float(np.mean(m[:, 1] - ud)), float(np.mean(m[:, 2] - ud)),
                  ' '.join('(%.3f, %.4f)' % (a, b) for a, b, _ in m[:60])))
