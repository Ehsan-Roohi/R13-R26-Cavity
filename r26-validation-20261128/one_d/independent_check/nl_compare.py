# -*- coding: utf-8 -*-
"""
Comparison of the NONLINEAR solutions (nl_solutions/*.npz, from nl_run.py) with the published
curves of figures 1, 3, 5, 6 of Gu & Emerson (2009), and size of the nonlinear terms
(nonlinear versus linear solution of the same equations).
"""
import json, os, glob
import numpy as np
import nl1d as NL
import r26lin as L
import pubdata as P
from r13_control import r13_general

here = os.path.dirname(os.path.abspath(__file__))
sol_dir = os.path.join(here, "nl_solutions")
NRES = {0.1: 60, 0.25: 40, 0.5: 28, 0.75: 24, 1.0: 24}
IDX = dict(rho=0, u=1, th=2, sxx=3, syy=4, sxy=5, qx=6, qy=7, mxxx=8, mxxy=9, mxyy=10, myyy=11, Rxx=12, Ryy=13, Rxy=14, Dl=15)

def load(model, Kn, N=None):
    N = NRES[Kn] if N is None else N
    fn = os.path.join(sol_dir, "%s_Kn%g_N%d.npz" % (model, Kn, N))
    if not os.path.exists(fn):
        return None
    d = np.load(fn)
    return dict(y=d['y'], Z=d['Z'], h=float(d['h']), U=float(d['U']), hist=d['hist'])

ODD = {'u', 'qx', 'qy', 'mxyy', 'mxxy', 'mxxx', 'myyy'}
def profile(s, name, eta):
    """model profile at eta = y/H; the fields that are odd in y are antisymmetrised
    (no effect for R26, where the computed solutions are symmetric to round-off; it removes the
    weakly determined asymmetric component of the nonlinear R13 solutions at Kn >= 0.75)"""
    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    v = NL.interp_cheb(s['y'], s['Z'][IDX[name]], eta * 2 * s['h'])
    if name in ODD:
        v = 0.5 * (v - NL.interp_cheb(s['y'], s['Z'][IDX[name]], -eta * 2 * s['h']))
    return v

def rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

def compare(model, pubmodel, Kn):
    s = load(model, Kn)
    if s is None:
        return None
    p = P.published(Kn, pubmodel)
    eta = P.ETA
    qx, qy, u = profile(s, 'qx', eta), profile(s, 'qy', eta), profile(s, 'u', eta)
    qyw = abs(qy[0])
    r = dict(model=model, Kn=Kn, final_residual=float(s['hist'][-1]))
    r['ratio_wall'] = float(qx[0] / qyw); r['pub_ratio_wall'] = float(p['r_qx'][0])
    r['ratio_rel'] = r['ratio_wall'] / r['pub_ratio_wall'] - 1
    r['ratio_rms'] = rms(qx / qyw, p['r_qx']) / abs(p['r_qx'][0])
    r['ugas'] = float(-u[0] / s['U']); r['pub_ugas'] = float(-p['u_over_uw'][0])
    r['ugas_rel'] = r['ugas'] / r['pub_ugas'] - 1
    r['u_rms'] = rms(u / s['U'], p['u_over_uw'])
    if model.startswith('R26'):
        mxyy, mxxy = profile(s, 'mxyy', eta), profile(s, 'mxxy', eta)
        if 'r_mxyy' in p:
            r['mxyy_wall'] = float(mxyy[0] / qyw); r['pub_mxyy_wall'] = float(p['r_mxyy'][0])
            r['mxyy_rel'] = r['mxyy_wall'] / r['pub_mxyy_wall'] - 1
            r['mxyy_rms'] = rms(mxyy / qyw, p['r_mxyy']) / abs(p['r_mxyy'][0])
        if 'r_mxxy' in p:
            r['mxxy_wall'] = float(mxxy[0] / qyw); r['pub_mxxy_wall'] = float(p['r_mxxy'][0])
            r['mxxy_rel'] = r['mxxy_wall'] / r['pub_mxxy_wall'] - 1
            r['mxxy_rms'] = rms(mxxy / qyw, p['r_mxxy']) / abs(p['r_mxxy'][0])
    # implied reference pressure p0 [Pa] (model in units p0, p0 sqrt(R T_w))
    sig = float(np.mean(s['Z'][IDX['sxy']]))
    r['sigma_model'] = sig
    r['p0_from_qy'] = float(p['qy_wall'] / (qyw * P.SQRT_RT))
    if 'sigma_xy' in p:
        r['p0_from_sigma'] = float(p['sigma_xy'] / sig)
    r['theta_wall'] = float(s['Z'][IDX['th'], -1]); r['theta_centre'] = float(profile(s, 'th', np.array([0.0]))[0])
    return r

def linear_numbers(model, Kn):
    """wall ratio and u_gas/u_w of the linear solution of the same equations"""
    if model.startswith('R26'):
        S = L.Solution(Kn, model[-1]).summary()
        return abs(S['qx_wall_over_sigma']) / (S['ugas_over_uw'] * P.EPS), S['ugas_over_uw'], abs(S['mxyy_wall_over_sigma']) / (S['ugas_over_uw'] * P.EPS)
    f = 0.0 if model.endswith('none') else 1.0
    r = r13_general(Kn, f, f)
    pr = r['prof'](np.array([r['h']]))
    return abs(pr['q'][0] / r['sigma']) / (pr['u'][0] * P.EPS), pr['u'][0], 0.0

if __name__ == "__main__":
    allrows = []
    for model, pubmodel in (('R26_A', 'R26'), ('R26_B', 'R26'), ('R13_none', 'R13'), ('R13_psiOmega', 'R13')):
        rows = [compare(model, pubmodel, Kn) for Kn in P.KNS]
        rows = [r for r in rows if r is not None]
        if not rows:
            continue
        print("\n=== nonlinear %s  against the published %s curves ===" % (model, pubmodel))
        print("  Kn    |qx/qy| wall: model  publ.   diff    profile rms |  u_gas/u_w: model  publ.   diff   profile rms"
              + ("  |  m_xyy/qy wall: model publ. diff  rms  |  m_xxy/qy wall: model publ. diff  rms" if model.startswith('R26') else ""))
        for r in rows:
            txt = ("  %.2f   %.4f  %.4f  %+6.2f%%   %5.2f%%   |   %.4f  %.4f  %+5.2f%%   %.4f"
                   % (r['Kn'], r['ratio_wall'], r['pub_ratio_wall'], 100 * r['ratio_rel'], 100 * r['ratio_rms'],
                      r['ugas'], r['pub_ugas'], 100 * r['ugas_rel'], r['u_rms']))
            if 'mxyy_wall' in r:
                txt += "  |  %.4f %.4f %+5.2f%% %5.2f%%" % (r['mxyy_wall'], r['pub_mxyy_wall'], 100 * r['mxyy_rel'], 100 * r['mxyy_rms'])
            if 'mxxy_wall' in r:
                txt += "  |  %.4f %.4f %+5.2f%% %5.2f%%" % (r['mxxy_wall'], r['pub_mxxy_wall'], 100 * r['mxxy_rel'], 100 * r['mxxy_rms'])
            print(txt)
        print("  implied reference pressure p0 [Pa]: " + "; ".join(
            "Kn %.2f: q_y %.4f%s" % (r['Kn'], r['p0_from_qy'], (", sigma %.4f" % r['p0_from_sigma']) if 'p0_from_sigma' in r else "")
            for r in rows))
        print("  nonlinear versus linear solution of the same equations (size of the nonlinear terms):")
        for r in rows:
            lr, lu, lm = linear_numbers(model, r['Kn'])
            r['linear_ratio_wall'] = lr; r['linear_ugas'] = lu
            print("     Kn %.2f: wall ratio %.4f (linear %.4f, %+5.1f%%)   u_gas/u_w %.4f (linear %.4f, %+5.2f%%)   T_gas(wall)/T_w %.4f  T(centre)/T_w %.4f"
                  % (r['Kn'], r['ratio_wall'], lr, 100 * (r['ratio_wall'] / lr - 1), r['ugas'], lu, 100 * (r['ugas'] / lu - 1),
                     r['theta_wall'], r['theta_centre']))
        allrows += rows
    # symmetry of the stored solutions (upper-wall versus lower-wall value of |q_x/q_y|)
    print("\nsymmetry of the computed solutions: |q_x/q_y| at the upper / lower wall")
    for model in ('R26_A', 'R26_B', 'R13_none', 'R13_psiOmega'):
        txt = []
        for Kn in P.KNS:
            s = load(model, Kn)
            if s is not None:
                Z = s['Z']
                txt.append("Kn %.2f: %.5f / %.5f (|F| %.0e)" % (Kn, abs(Z[6, 0] / Z[7, 0]), abs(Z[6, -1] / Z[7, -1]), s['hist'][-1]))
        print("   %-13s %s" % (model, "; ".join(txt)))
    with open(os.path.join(here, "nl_compare.json"), "w") as fh:
        json.dump(allrows, fh, indent=1)
    print("written nl_compare.json")
