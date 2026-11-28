# -*- coding: utf-8 -*-
"""
Independent re-derivation of the published curves of Gu & Emerson (2009) from the
raw vector paths (page coordinates) stored by the caller in gu2009_fig3/pNN_paths.json.
Only the raw paths are used; the calibration (axis frame, tick marks) is derived here.

Figures: 1 (velocity, page 18), 3 (q_x, q_y, page 20), 5 (sigma_xy, page 22),
6 (m_xxy, m_xyy, page 23).

Each model curve of figures 1, 3 and 6 is a polyline of (up to) 200 points equally
spaced from wall to wall (first point on the left wall, last on the right wall).
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "gu2009_fig3")
KN_PANELS = [0.1, 0.25, 0.5, 0.75, 1.0]

def load(page):
    with open(os.path.join(SRC, "p%d_paths.json" % page), encoding="utf-8") as fh:
        d = json.load(fh)
    paths = []
    for p in d["paths"]:
        subs = [np.array([pt for pt in s if isinstance(pt, list)], dtype=float) for s in p["sub"]]
        subs = [s for s in subs if len(s)]
        paths.append(dict(op=p["op"], lw=p["lw"], dash=list(p["dash"]), sub=subs))
    return paths

def frames(paths):
    """axis frames = stroked rectangles given as a 4-point subpath"""
    out = []
    for i, p in enumerate(paths):
        for s in p["sub"]:
            if len(s) == 4 and p["op"] == "S":
                xs, ys = np.unique(np.round(s[:, 0], 3)), np.unique(np.round(s[:, 1], 3))
                if len(xs) == 2 and len(ys) == 2 and xs[1] - xs[0] > 30 and ys[1] - ys[0] > 30:
                    out.append(dict(x0=xs[0], x1=xs[1], y0=ys[0], y1=ys[1], path=i))
    # reading order: top row first (larger page y), then left to right
    out.sort(key=lambda f: (-round(f["y1"] / 50.0), f["x0"]))
    return out

def yticks(paths, fr):
    """horizontal tick marks attached to the left axis of a frame: list of (y, length)"""
    t = []
    for p in paths:
        for s in p["sub"]:
            if len(s) == 2 and abs(s[0, 1] - s[1, 1]) < 1e-6:
                xr = max(s[0, 0], s[1, 0]); xl = min(s[0, 0], s[1, 0])
                if abs(xr - fr["x0"]) < 0.02 and 0.5 < xr - xl < 8 and fr["y0"] - 0.1 <= s[0, 1] <= fr["y1"] + 0.1:
                    t.append((s[0, 1], xr - xl))
    return sorted(set((round(a, 3), round(b, 3)) for a, b in t))

def calib_y(ticks, values, minlen):
    """least-squares map page-y -> value from the ticks at least minlen long"""
    ys = np.array([y for y, l in ticks if l >= minlen])
    if len(ys) != len(values):
        raise RuntimeError("tick count %d != %d" % (len(ys), len(values)))
    A = np.vstack([ys, np.ones_like(ys)]).T
    (a, b), res, *_ = np.linalg.lstsq(A, np.array(values, dtype=float), rcond=None)
    fit_err = np.abs(A @ np.array([a, b]) - np.array(values)).max()
    return a, b, fit_err

def style(p):
    if len(p["dash"]) == 0:
        return "solid"
    if len(p["dash"]) == 4 and p["dash"][0] > 3.0:
        return "dashdot"
    return "dashed"

def curves_in(paths, fr, minpts=20):
    """long thick polylines inside a frame spanning the whole width"""
    out = []
    w = fr["x1"] - fr["x0"]
    for i, p in enumerate(paths):
        if p["lw"] < 0.45 or p["op"] != "S":
            continue
        for s in p["sub"]:
            if len(s) < minpts:
                continue
            if s[:, 0].min() < fr["x0"] - 0.5 or s[:, 0].max() > fr["x1"] + 0.5:
                continue
            if s[:, 1].min() < fr["y0"] - 0.5 or s[:, 1].max() > fr["y1"] + 0.5:
                continue
            if s[:, 0].max() - s[:, 0].min() < 0.9 * w:
                continue
            out.append(dict(path=i, style=style(p), pts=s))
    return out

def to_data(c, fr, a, b):
    """x -> y/H using the curve's own end points as the walls; value from the tick calibration"""
    s = c["pts"]
    x = s[:, 0]
    eta_frame = (x - fr["x0"]) / (fr["x1"] - fr["x0"]) - 0.5
    eta_curve = (x - x[0]) / (x[-1] - x[0]) - 0.5
    return dict(eta=eta_curve, eta_frame=eta_frame, val=a * s[:, 1] + b, n=len(s), path=c["path"], style=c["style"])

MODEL = dict(solid="R26", dashdot="R13", dashed="NSF")

def fig3():
    """q_x and q_y (W/m2); returns {Kn: {('qx'|'qy', model): curve}} and calibration info"""
    paths = load(20)
    out, info = {}, []
    for Kn, fr in zip(KN_PANELS, frames(paths)):
        tk = yticks(paths, fr)
        a, b, err = calib_y(tk, np.arange(-2.5, 2.51, 0.5), 2.4)
        info.append(dict(Kn=Kn, frame=fr, scale_units_per_Wm2=1.0 / a, zero_at=-b / a, tick_fit_err=err))
        d = {}
        for c in curves_in(paths, fr):
            cd = to_data(c, fr, a, b)
            # q_x is positive at the lower wall (left end), q_y negative
            kind = "qx" if cd["val"][0] > 0 else "qy"
            d[(kind, MODEL[c["style"]])] = cd
        out[Kn] = d
    return out, info

def fig6():
    """m_xyy and m_xxy (W/m2) for R26 (solid lines)"""
    paths = load(23)
    out, info = {}, []
    for Kn, fr in zip(KN_PANELS, frames(paths)):
        tk = yticks(paths, fr)
        a, b, err = calib_y(tk, [-4, -2, 0, 2, 4], 3.0)
        info.append(dict(Kn=Kn, frame=fr, scale_units_per_Wm2=1.0 / a, zero_at=-b / a, tick_fit_err=err))
        d = {}
        for c in curves_in(paths, fr, minpts=100):
            cd = to_data(c, fr, a, b)
            kind = "mxyy" if cd["val"][0] > 0 else "mxxy"
            key = (kind, MODEL[c["style"]])
            if key in d:
                key = (kind + "_b", MODEL[c["style"]])
            d[key] = cd
        out[Kn] = d
    return out, info

def fig1():
    """velocity u_x (m/s)"""
    paths = load(18)
    out, info = {}, []
    for Kn, fr in zip(KN_PANELS, frames(paths)):
        tk = yticks(paths, fr)
        a, b, err = calib_y(tk, [-50, -25, 0, 25, 50], 3.0)
        info.append(dict(Kn=Kn, frame=fr, scale_units_per_ms=1.0 / a, zero_at=-b / a, tick_fit_err=err))
        d = {}
        for c in curves_in(paths, fr, minpts=100):
            cd = to_data(c, fr, a, b)
            d[("u", MODEL[c["style"]])] = cd
        out[Kn] = d
    return out, info

def fig5():
    """sigma_xy (Pa): horizontal lines for Kn = 0.1, 0.25, 0.5, 1.0"""
    paths = load(22)
    fr = frames(paths)[0]
    tk = yticks(paths, fr)
    a, b, err = calib_y(tk, [-0.06, -0.05, -0.04, -0.03, -0.02, -0.01, 0.0], 4.0)
    lines = []
    for i, p in enumerate(paths):
        if p["lw"] < 0.45:
            continue
        for s in p["sub"]:
            if len(s) == 2 and abs(s[0, 1] - s[1, 1]) < 1e-6 and abs(s[0, 0] - fr["x0"]) < 0.5 and abs(s[1, 0] - fr["x1"]) < 0.5:
                lines.append((s[0, 1], MODEL[style(p)], i))
    # group by Kn: the four groups are separated in page-y; smallest |sigma| (largest page y) = Kn 0.1
    lines.sort(key=lambda t: -t[0])
    out = {}
    for Kn, grp in zip([0.1, 0.25, 0.5, 1.0], [lines[0:3], lines[3:6], lines[6:9], lines[9:12]]):
        out[Kn] = {m: a * y + b for (y, m, i) in grp}
    info = dict(frame=fr, scale_units_per_Pa=1.0 / a, zero_at=-b / a, tick_fit_err=err, nlines=len(lines),
                quantum_Pa=abs(a) * 0.1042)
    return out, info

def resample(c, n=401, sym=None):
    """interpolate a curve to n equally spaced points on [-0.5, 0.5]; sym = 'odd' antisymmetrises"""
    eta = np.linspace(-0.5, 0.5, n)
    v = np.interp(eta, c["eta"], c["val"])
    if sym == "odd":
        v = 0.5 * (v - v[::-1])
    elif sym == "even":
        v = 0.5 * (v + v[::-1])
    return eta, v

if __name__ == "__main__":
    f3, i3 = fig3()
    print("FIGURE 3 calibration (derived from the tick marks of each panel)")
    for i in i3:
        fr = i["frame"]
        print("  Kn=%.2f frame x[%.3f, %.3f] y[%.3f, %.3f]  %.4f page units per W/m2, zero at %.3f, tick fit error %.4f W/m2"
              % (i["Kn"], fr["x0"], fr["x1"], fr["y0"], fr["y1"], i["scale_units_per_Wm2"], i["zero_at"], i["tick_fit_err"]))
    for Kn in KN_PANELS:
        print("  Kn=%.2f curves:" % Kn, sorted((k, v["n"], round(float(v["val"][0]), 4), round(float(v["val"][-1]), 4),
                                               round(float(v["eta_frame"][-1]), 5)) for k, v in f3[Kn].items()))
    f6, i6 = fig6()
    print("FIGURE 6")
    for i in i6:
        print("  Kn=%.2f %.4f page units per W/m2, zero at %.3f, tick fit error %.4f" % (i["Kn"], i["scale_units_per_Wm2"], i["zero_at"], i["tick_fit_err"]))
    for Kn in KN_PANELS:
        print("  Kn=%.2f curves:" % Kn, sorted((k, v["n"], round(float(v["val"][0]), 4), round(float(v["val"][-1]), 4)) for k, v in f6[Kn].items()))
    f1, i1 = fig1()
    print("FIGURE 1")
    for i in i1:
        print("  Kn=%.2f %.4f page units per m/s, zero at %.3f, tick fit error %.4f" % (i["Kn"], i["scale_units_per_ms"], i["zero_at"], i["tick_fit_err"]))
    for Kn in KN_PANELS:
        print("  Kn=%.2f curves:" % Kn, sorted((k, v["n"], round(float(v["val"][0]), 3), round(float(v["val"][-1]), 3)) for k, v in f1[Kn].items()))
    f5, i5 = fig5()
    print("FIGURE 5", {k: (round(v, 4) if not isinstance(v, dict) else v) for k, v in i5.items() if k != "frame"})
    for Kn in f5:
        print("  Kn=%.2f" % Kn, {m: round(v, 6) for m, v in f5[Kn].items()})
