# -*- coding: utf-8 -*-
"""
Published curves of Gu & Emerson (2009), figures 1, 3, 5, 6, from my own extraction (figdata.py),
antisymmetrised and resampled on the lower half gap  eta = y/H in [-0.5, 0].
Pressure-independent ratios are formed with the published wall value of q_y of the same model.
"""
import numpy as np
import figdata as F

KNS = [0.1, 0.25, 0.5, 0.75, 1.0]
NH = 201
ETA = np.linspace(-0.5, 0.0, NH)
UW = 50.0
SQRT_RT = np.sqrt(208.0 * 273.0)
EPS = UW / SQRT_RT

_cache = {}
def _all():
    if not _cache:
        _cache['f1'] = F.fig1()[0]; _cache['f3'] = F.fig3()[0]; _cache['f5'] = F.fig5()[0]; _cache['f6'] = F.fig6()[0]
    return _cache

def _half(c):
    eta, v = F.resample(c, 2 * NH - 1, 'odd')
    return v[:NH]

def published(Kn, model='R26'):
    """dict of arrays on ETA (lower half gap, wall first): qx, qy, u [and mxyy, mxxy], in SI units, plus ratios"""
    d = _all()
    out = dict(eta=ETA)
    out['qx'] = _half(d['f3'][Kn][('qx', model)])
    out['qy'] = _half(d['f3'][Kn][('qy', model)])
    out['u'] = _half(d['f1'][Kn][('u', model)])
    f6 = d['f6'][Kn]
    if ('mxyy', model) in f6:
        out['mxyy'] = _half(f6[('mxyy', model)])
    if ('mxxy', model) in f6:
        out['mxxy'] = _half(f6[('mxxy', model)])
    qyw = abs(out['qy'][0])
    out['qy_wall'] = qyw
    out['r_qx'] = out['qx'] / qyw
    out['r_qy'] = out['qy'] / qyw
    if 'mxyy' in out:
        out['r_mxyy'] = out['mxyy'] / qyw
    if 'mxxy' in out:
        out['r_mxxy'] = out['mxxy'] / qyw
    out['u_over_uw'] = out['u'] / UW
    if Kn in d['f5']:
        out['sigma_xy'] = d['f5'][Kn][model]
    return out

if __name__ == "__main__":
    for Kn in KNS:
        for mdl in ('R26', 'R13'):
            p = published(Kn, mdl)
            print("Kn=%.2f %s wall: qx %.4f qy %.4f u %.3f  r_qx %.4f  %s %s  sigma %s; check q_y(wall)/(sigma u(wall)) = %s"
                  % (Kn, mdl, p['qx'][0], p['qy'][0], p['u'][0], p['r_qx'][0],
                     ("mxyy %.4f" % p['mxyy'][0]) if 'mxyy' in p else "",
                     ("mxxy %.4f" % p['mxxy'][0]) if 'mxxy' in p else "",
                     ("%.6f" % p['sigma_xy']) if 'sigma_xy' in p else "-",
                     ("%.4f" % (p['qy'][0] / (-p['sigma_xy'] * p['u'][0]))) if 'sigma_xy' in p else "-"))
