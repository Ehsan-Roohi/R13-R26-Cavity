import json
import numpy as np
from collections import Counter
d = json.load(open('p07_paths.json')); P = [p for p in d['paths'] if p['form'].endswith('Im4')]
def pts(sub): return np.array([p for p in sub if isinstance(p, (list, tuple)) and len(p) == 2 and not isinstance(p[0], str)], float)
def col(p): return tuple(round(c, 3) for c in (p['stroke'] or ()))
PAN = {'a': (120, 290, 600, 760), 'b': (315, 490, 600, 760), 'c': (120, 290, 430, 580), 'd': (315, 490, 430, 580)}
for name, (x0, x1, y0, y1) in PAN.items():
    print('panel', name)
    cnt = Counter()
    for p in P:
        a = np.vstack([pts(s) for s in p['sub'] if len(pts(s))]) if any(len(pts(s)) for s in p['sub']) else None
        if a is None: continue
        cx, cy = a[:, 0].mean(), a[:, 1].mean()
        if not (x0 <= cx <= x1 and y0 <= cy <= y1): continue
        w, h = np.ptp(a[:, 0]), np.ptp(a[:, 1])
        cnt[(col(p), p['op'], tuple(len(s) for s in p['sub']), round(w, 1), round(h, 1), str(p['dash']))] += 1
    for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])[:22]: print('   ', v, k)
