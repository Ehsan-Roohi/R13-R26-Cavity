# -*- coding: utf-8 -*-
"""
Item 3.  Comparison of the LINEAR solutions A and B with the published R26 curves of
figure 3 of Gu & Emerson (2009), through the dimensionless ratio
        r(y) = |q_x(y)| / |q_y(wall)|            (q_y = -sigma_xy u_x exactly)
        model:  r(y) = [q_x(y)/(sigma_xy sqrt(RT))] * sqrt(RT_w) / u_gas(wall)
Two sources for the published curves are used and compared:
  (i)  the caller's CSV files gu2009_fig3/gu2009_fig3_Kn*.csv
  (ii) my own re-extraction from the raw vector paths (figdata.py)
The same comparison is made for the published R13 curves against the linearised R13
equations (control: no sign question exists there).
"""
import json, os
import numpy as np
import r26lin as L
import figdata as F

here = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(os.path.dirname(here), "gu2009_fig3")
EPS = 50.0 / np.sqrt(208.0 * 273.0)       # u_w / sqrt(R T_w)
KNS = [0.1, 0.25, 0.5, 0.75, 1.0]
print("u_w/sqrt(R T_w) = %.6f   (sqrt(R T_w) = %.3f m/s)" % (EPS, np.sqrt(208.0 * 273.0)))

def csv_curves(Kn):
    fn = os.path.join(src, "gu2009_fig3_Kn%s.csv" % (("%g" % Kn)))
    a = np.loadtxt(fn, delimiter=",", comments="#")
    eta = np.linspace(-0.5, 0.5, a.shape[0])
    cols = ["qx_R13", "qx_R26", "qy_NSF", "qy_R13", "qy_R26"]
    return eta, {c: a[:, i] for i, c in enumerate(cols)}

def odd(v):
    return 0.5 * (v - v[::-1])

def model_ratio(Kn, eta, which):
    """linear-model ratio profile r(eta) on the given eta grid (eta = y/H)"""
    if which in ("A", "B"):
        S = L.Solution(Kn, which)
        y = eta * 2 * S.h
        X, _, _ = S.fields(y)
        q_over_sig = X[:, 2] / X[:, 1]
        ug = S.summary()["ugas_over_uw"]
    else:
        r = L.closed_form_R13(Kn)
        pr = r["prof"](eta * 2 * r["h"])
        q_over_sig = pr["q"] / r["sigma"]
        ug = r["prof"](np.array([r["h"]]))["u"][0]
    return np.abs(q_over_sig) / (ug * EPS), ug

rows = []
f3, info3 = F.fig3()
print("\npublished wall values of the ratio |q_x|/|q_y| (wall):   CSV (caller) vs my re-extraction of the raw paths")
for Kn in KNS:
    eta, c = csv_curves(Kn)
    out = dict(Kn=Kn)
    for mdl in ("R26", "R13"):
        qx = odd(c["qx_" + mdl]); qy = odd(c["qy_" + mdl])
        # my extraction, antisymmetrised, on the same grid
        e2, qx2 = F.resample(f3[Kn][("qx", mdl)], 401, "odd")
        e2, qy2 = F.resample(f3[Kn][("qy", mdl)], 401, "odd")
        raw_qx = f3[Kn][("qx", mdl)]["val"]; raw_qy = f3[Kn][("qy", mdl)]["val"]
        out[mdl] = dict(csv_qx_wall=float(abs(qx[0])), csv_qy_wall=float(abs(qy[0])),
                        csv_ratio=float(abs(qx[0] / qy[0])),
                        own_qx_wall=float(0.5 * (abs(raw_qx[0]) + abs(raw_qx[-1]))),
                        own_qy_wall=float(0.5 * (abs(raw_qy[0]) + abs(raw_qy[-1]))))
        out[mdl]["own_ratio"] = out[mdl]["own_qx_wall"] / out[mdl]["own_qy_wall"]
        out[mdl]["max_profile_diff_csv_vs_own"] = float(np.abs(np.abs(qx) - np.abs(qx2)).max())
        # energy-conservation consistency of the two R26/R13 q_y end points
        out[mdl]["_qx"] = np.abs(qx2); out[mdl]["_qy_wall"] = abs(qy2[0])
        out[mdl]["_eta"] = e2
    print("  Kn=%.2f  R26: qx %.4f/%.4f  qy %.4f/%.4f  ratio %.4f/%.4f   |  R13: qx %.4f/%.4f qy %.4f/%.4f ratio %.4f/%.4f"
          % (Kn, out["R26"]["csv_qx_wall"], out["R26"]["own_qx_wall"], out["R26"]["csv_qy_wall"], out["R26"]["own_qy_wall"],
             out["R26"]["csv_ratio"], out["R26"]["own_ratio"],
             out["R13"]["csv_qx_wall"], out["R13"]["own_qx_wall"], out["R13"]["csv_qy_wall"], out["R13"]["own_qy_wall"],
             out["R13"]["csv_ratio"], out["R13"]["own_ratio"]))
    rows.append(out)

print("\nratio profile over the half gap  -0.5 <= y/H <= 0 :  wall value and r.m.s. difference / published wall value")
print("  Kn    published(R26)   A: wall  (A/pub-1)   rms      B: wall  (B/pub-1)   rms     |  published(R13)  linear R13: wall (R13/pub-1) rms")
table = []
for out in rows:
    Kn = out["Kn"]
    eta = out["R26"]["_eta"]
    half = eta <= 1e-12
    r_pub = out["R26"]["_qx"] / out["R26"]["_qy_wall"]
    res = dict(Kn=Kn, pub_wall=float(r_pub[0]))
    for v in ("A", "B"):
        r_mod, ug = model_ratio(Kn, eta, v)
        rms = np.sqrt(np.mean((r_mod[half] - r_pub[half]) ** 2)) / r_pub[0]
        res[v] = dict(wall=float(r_mod[0]), rel_wall=float(r_mod[0] / r_pub[0] - 1), rms=float(rms), ugas=float(ug))
    r_pub13 = out["R13"]["_qx"] / out["R13"]["_qy_wall"]
    r_mod, ug = model_ratio(Kn, eta, "R13")
    res["R13"] = dict(pub_wall=float(r_pub13[0]), wall=float(r_mod[0]), rel_wall=float(r_mod[0] / r_pub13[0] - 1),
                      rms=float(np.sqrt(np.mean((r_mod[half] - r_pub13[half]) ** 2)) / r_pub13[0]))
    table.append(res)
    print("  %.2f   %.4f          %.4f  %+6.1f%%  %6.1f%%     %.4f  %+6.1f%%  %6.1f%%    |  %.4f          %.4f  %+6.1f%%  %6.1f%%"
          % (Kn, res["pub_wall"], res["A"]["wall"], 100 * res["A"]["rel_wall"], 100 * res["A"]["rms"],
             res["B"]["wall"], 100 * res["B"]["rel_wall"], 100 * res["B"]["rms"],
             res["R13"]["pub_wall"], res["R13"]["wall"], 100 * res["R13"]["rel_wall"], 100 * res["R13"]["rms"]))

# the same with the caller's CSV as the published source (no re-extraction)
print("\nsame comparison with the caller's CSV as the only source of the published curves")
table_csv = []
for Kn in KNS:
    eta, c = csv_curves(Kn)
    half = eta <= 1e-12
    r_pub = np.abs(odd(c["qx_R26"])) / abs(odd(c["qy_R26"])[0])
    res = dict(Kn=Kn, pub_wall=float(r_pub[0]))
    for v in ("A", "B"):
        r_mod, ug = model_ratio(Kn, eta, v)
        res[v] = dict(wall=float(r_mod[0]), rel_wall=float(r_mod[0] / r_pub[0] - 1),
                      rms=float(np.sqrt(np.mean((r_mod[half] - r_pub[half]) ** 2)) / r_pub[0]))
    table_csv.append(res)
    print("  Kn=%.2f pub %.4f | A %.4f (%+.1f%%) rms %.1f%% | B %.4f (%+.1f%%) rms %.1f%%"
          % (Kn, res["pub_wall"], res["A"]["wall"], 100 * res["A"]["rel_wall"], 100 * res["A"]["rms"],
             res["B"]["wall"], 100 * res["B"]["rel_wall"], 100 * res["B"]["rms"]))

# calibration facts
print("\ncalibration derived here from the tick marks:")
for i in info3:
    print("  Kn=%.2f  %.4f page units per W/m2, zero at page y = %.3f (caller: ticks 502.65..623.66 for -2..2 -> %.4f, zero 563.21)"
          % (i["Kn"], i["scale_units_per_Wm2"], i["zero_at"], (623.66 - 502.65) / 4.0))

with open(os.path.join(here, "item3_ratio_comparison.json"), "w") as fh:
    json.dump(dict(eps=EPS, own_extraction=table, caller_csv=table_csv,
                   wall_values=[{k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")} if isinstance(v, dict) else v)
                                 for k, v in r.items()} for r in rows]), fh, indent=1)
print("written item3_ratio_comparison.json")
