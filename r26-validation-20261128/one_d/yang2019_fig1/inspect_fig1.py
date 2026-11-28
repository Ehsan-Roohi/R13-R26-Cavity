import json, sys
import numpy as np
d = json.load(open('p07_paths.json')); P = d['paths']; T = d['texts']
print('mediabox', d['mediabox'])
def pts(sub): return np.array([p for p in sub if isinstance(p, (list, tuple)) and len(p) == 2 and not isinstance(p[0], str)], float)
# long black polylines
for p in P:
    n = max(len(s) for s in p['sub'])
    if n >= 40:
        a = pts(p['sub'][0]); print('poly', p['stroke'], round(p['lw'], 3), len(a), 'x %.2f..%.2f y %.2f..%.2f' % (a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()))
# texts of the figure form
tt = [t for t in T if t['form'].endswith('Im4')]
print(len(tt), 'texts in the figure')
for t in tt[:400]:
    s = t['s'].strip()
    if s: print('%.2f %.2f %r' % (t['x'], t['y'], s))
