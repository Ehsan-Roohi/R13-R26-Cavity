# -*- coding: utf-8 -*-
"""List the vector paths of a page (data file written by the caller) to identify axes, ticks and curves."""
import json, sys, collections
import numpy as np

fn = sys.argv[1]
d = json.load(open(fn))
print({k: d[k] for k in d if k not in ("paths", "texts")})
P = d['paths']
print("number of paths:", len(P))
print("keys of a path:", list(P[0].keys()))
cnt = collections.Counter()
for p in P:
    cnt[(p['op'], tuple(p['stroke']) if p['stroke'] else None, tuple(p['fill']) if p['fill'] else None,
         p['lw'], tuple(p['dash']) if p['dash'] else (), p.get('form', ''))] += 1
for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]):
    print(v, k)
print()
for i, p in enumerate(P):
    sub = [[pt for pt in s if isinstance(pt, list)] for s in p['sub']]
    npts = sum(len(s) for s in sub)
    if npts == 0:
        continue
    allp = np.array([pt for s in sub for pt in s])
    bb = (allp[:, 0].min(), allp[:, 0].max(), allp[:, 1].min(), allp[:, 1].max())
    lens = [len(s) for s in sub]
    print("%3d op=%s lw=%.3f dash=%s nsub=%d npts=%d lens(first)=%s bbox x[%.2f,%.2f] y[%.2f,%.2f]"
          % (i, p['op'], p['lw'], p['dash'], len(sub), npts, lens[:6], bb[0], bb[1], bb[2], bb[3]))
if len(sys.argv) > 2:
    print()
    for t in d.get('texts', []):
        print("text x=%.2f y=%.2f %r" % (t['x'], t['y'], t['s']))
