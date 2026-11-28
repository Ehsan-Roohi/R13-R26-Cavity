# Numbers for the one-dimensional benchmarks of the validation appendix

Recomputed on 28 November 2026 by `NUMBERS_1D.py` (this folder) from the scripts and vector data of `YANG_CLOSURE_ID_20261128` (read only). Machine-readable copy: `NUMBERS_1D.json`.

**Models.** A: R26 equations as printed in Gu & Emerson, J. Fluid Mech. 636 (2009), the equations of the manuscript. B: the same equations with the sign of the term 2RT dm_ijk/dx_k of the R_ij equation reversed. R13: regularised 13-moment equations with the wall relations as stated by Gu & Emerson (without psi, Omega).

## 1. Force-driven Poiseuille flow: Yang, Tang & Yang (2019), fig. 1

Velocity u_x/sqrt(2RT_0) against y/L_0; force g L_0/(2RT_0) = 0.01. Published values are the markers of the vector artwork (triangles R26, anchored at the centroid of the vertices; squares R13 and circles NSF, anchored at the centre of the box). Model values are exact solutions of the linear problem (Chebyshev collocation, n = 96), evaluated at the marker positions by barycentric interpolation.

**Wall and centre values** (units 10^-2 sqrt(2RT_0)). "Published wall": marker(s) at |y|/L_0 = 0.5. "Published centre": linear interpolation to y = 0 between the two markers next to the centre (no marker lies at y = 0 except for R13 at Kn = 1); the exact values interpolated in the same way are given in brackets and are the ones to compare with it.

| Kn | published R26 wall | A wall | B wall | published R26 centre | A centre [same interp.] | B centre [same interp.] | published R13 wall | exact R13 wall | published R13 centre | exact R13 centre [same interp.] |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.8422 | 0.8436 | 0.8350 | 3.3314 | 3.3397 [3.3288] | 3.3626 [3.3518] | 0.9187 | 0.9194 | 3.2450 | 3.2544 [3.2437] |
| 0.5 | 1.0288 | 1.0286 | 1.0244 | 1.7141 | 1.7174 [1.7143] | 1.7841 [1.7806] | 1.1802 | 1.1823 | 1.7373 | 1.7366 [1.7331] |
| 1 | 1.1995 | 1.1927 | 1.1917 | 1.6651 | 1.5831 [1.5807] | 1.6328 [1.6301] | 1.2989 | 1.4622 | 1.6074 | 1.7566 [1.7566] |

**Differences, exact minus published, in per cent of the published centre velocity.** rms over all markers of the profile; in brackets the mean (signed) difference.

| Kn | markers R26 / R13 | A rms [mean] | B rms [mean] | R13 rms [mean] | A wall, rel. | B wall, rel. | R13 wall, rel. |
|---|---|---|---|---|---|---|---|
| 0.1 | 23 / 20 | 0.068 [-0.026] | 0.720 [+0.641] | 0.036 [-0.025] | +0.17 | -0.86 | +0.08 |
| 0.5 | 19 / 18 | 0.008 [+0.004] | 2.554 [+2.205] | 0.201 [-0.163] | -0.02 | -0.42 | +0.17 |
| 1 | 18 / 15 | 3.492 [-3.122] | 1.586 [-1.489] | 9.573 [+9.568] | -0.57 | -0.65 | +12.57 |

**Robustness of the R26 comparison** (per cent of the published centre velocity). (i) rms as computed by the source script `poiseuille_vs_yang_fig1.py`, which interpolates linearly between the Chebyshev nodes; (ii) rms after removing the mean difference (does not depend on the anchoring of the triangles); (iii) rms with the triangles anchored at the centre of their box instead of the centroid.

| Kn | A (i) | B (i) | R13 (i) | A (ii) | B (ii) | A (iii) | B (iii) |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.074 | 0.711 | 0.044 | 0.062 | 0.329 | 0.391 | 0.430 |
| 0.5 | 0.007 | 2.548 | 0.206 | 0.007 | 1.289 | 0.262 | 2.322 |
| 1 | 3.496 | 1.590 | 9.571 | 1.563 | 0.548 | 3.694 | 1.804 |

The triangles are equilateral; the centre of their box lies above the centroid by 0.361, 0.266 and 0.234 per cent of the centre velocity (Kn = 0.1, 0.5, 1). With the centroid the mean offset of the R26 markers from model A at Kn = 0.1 and 0.5 (second table) is as small as that of the squares and circles from their exact solutions, which have no such ambiguity.

**Axis check.** Published NSF circles against the exact Navier-Stokes solution with first-order slip (same axes as the R26 and R13 markers):

| Kn | markers | max difference / centre velocity | rms difference / centre velocity | mean (exact minus markers) / centre velocity |
|---|---|---|---|---|
| 0.1 | 20 | 0.063 % | 0.022 % | -0.010 % |
| 0.5 | 16 | 0.087 % | 0.072 % | -0.071 % |
| 1 | 12 | 0.093 % | 0.083 % | -0.082 % |

Resolution of the artwork: the marker coordinates lie on a lattice of 0.060 page units, i.e. 0.033, 0.025 and 0.022 per cent of the centre velocity at Kn = 0.1, 0.5 and 1.

## 2. Pressure-driven Poiseuille flow: Gu & Emerson (2009), fig. 12

Slip velocity u_slip/u_o (panel a) and maximum velocity u_max/u_o (panel b) against Kn; u_o = zeta sqrt(2RT), p = p_o(1 - zeta x/H). The published curves are polylines of 26 points; their Kn and ordinates are read with a calibration through all tick marks of each axis. Model values are exact solutions of the linear problem at the digitised Kn (in linear theory the pressure gradient acts as the body force g = zeta RT/H). "Kn" in the tables is the nominal value to three figures; the digitised values differ from it by at most 0.20 per cent.

**Maximum velocity u_max/u_o (fig. 12b)**

| Kn | published R26 | A | B | A/publ. - 1 | B/publ. - 1 | published R13 | exact R13 | R13/publ. - 1 |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 2.7573 | 2.7511 | 2.7581 | -0.22 % | +0.03 % | 2.7036 | 2.7095 | +0.22 % |
| 0.07 | 2.1371 | 2.1299 | 2.1380 | -0.34 % | +0.04 % | 2.0812 | 2.0870 | +0.27 % |
| 0.09 | 1.7980 | 1.7877 | 1.7979 | -0.57 % | -0.00 % | 1.7401 | 1.7447 | +0.27 % |
| 0.113 | 1.5623 | 1.5502 | 1.5635 | -0.77 % | +0.08 % | 1.5044 | 1.5083 | +0.26 % |
| 0.169 | 1.2646 | 1.2447 | 1.2661 | -1.58 % | +0.12 % | 1.2025 | 1.2079 | +0.44 % |
| 0.226 | 1.1198 | 1.0927 | 1.1204 | -2.42 % | +0.05 % | 1.0599 | 1.0627 | +0.26 % |
| 0.338 | 0.9813 | 0.9481 | 0.9813 | -3.39 % | +0.00 % | 0.9317 | 0.9333 | +0.17 % |
| 0.451 | 0.9110 | 0.8783 | 0.9121 | -3.59 % | +0.11 % | 0.8800 | 0.8803 | +0.03 % |
| 0.5 | 0.8904 | 0.8590 | 0.8923 | -3.53 % | +0.22 % | 0.8676 | 0.8684 | +0.09 % |
| 0.677 | 0.8449 | 0.8163 | 0.8467 | -3.38 % | +0.22 % | 0.8532 | 0.8533 | +0.01 % |
| 0.8 | 0.8263 | 0.8015 | 0.8297 | -2.99 % | +0.42 % | 0.8594 | 0.8578 | -0.19 % |
| 0.903 | 0.8180 | 0.7948 | 0.8212 | -2.84 % | +0.39 % | 0.8676 | 0.8667 | -0.10 % |
| 1 | 0.8139 | 0.7916 | 0.8164 | -2.74 % | +0.31 % | 0.8800 | 0.8783 | -0.20 % |
| 1.128 | 0.8097 | 0.7907 | 0.8138 | -2.35 % | +0.50 % | 0.8986 | 0.8967 | -0.21 % |
| 1.25 | 0.8097 | 0.7926 | 0.8141 | -2.11 % | +0.54 % | 0.9193 | 0.9167 | -0.28 % |
| 1.35 | 0.8118 | 0.7957 | 0.8160 | -1.98 % | +0.52 % | 0.9379 | 0.9348 | -0.33 % |
| 1.5 | 0.8159 | 0.8022 | 0.8210 | -1.68 % | +0.63 % | 0.9668 | 0.9633 | -0.37 % |
| 1.69 | 0.8263 | 0.8131 | 0.8303 | -1.59 % | +0.48 % | 1.0061 | 1.0020 | -0.41 % |
| 1.85 | 0.8345 | 0.8238 | 0.8398 | -1.28 % | +0.63 % | 1.0392 | 1.0357 | -0.34 % |
| 2 | 0.8449 | 0.8349 | 0.8499 | -1.18 % | +0.60 % | 1.0723 | 1.0683 | -0.37 % |

Mean absolute relative difference [largest] in bands of Kn:

| band | points | A against published R26 | B against published R26 | exact R13 against published R13 |
|---|---|---|---|---|
| Kn < 0.3 | 6 | 0.98 % [2.42 %] | 0.05 % [0.12 %] | 0.29 % [0.44 %] |
| 0.3 <= Kn <= 1 | 7 | 3.21 % [3.59 %] | 0.24 % [0.42 %] | 0.11 % [0.20 %] |
| 1 < Kn <= 2 | 7 | 1.74 % [2.35 %] | 0.56 % [0.63 %] | 0.33 % [0.41 %] |

**Slip velocity u_slip/u_o (fig. 12a)**

| Kn | published R26 | A | B | A/publ. - 1 | B/publ. - 1 | published R13 | exact R13 | R13/publ. - 1 |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.4047 | 0.4076 | 0.4038 | +0.72 % | -0.22 % | 0.4475 | 0.4418 | -1.26 % |
| 0.07 | 0.4102 | 0.4133 | 0.4093 | +0.75 % | -0.23 % | 0.4543 | 0.4490 | -1.18 % |
| 0.09 | 0.4158 | 0.4190 | 0.4148 | +0.78 % | -0.24 % | 0.4612 | 0.4561 | -1.11 % |
| 0.113 | 0.4226 | 0.4254 | 0.4210 | +0.65 % | -0.39 % | 0.4695 | 0.4642 | -1.12 % |
| 0.169 | 0.4378 | 0.4406 | 0.4360 | +0.63 % | -0.41 % | 0.4902 | 0.4841 | -1.25 % |
| 0.226 | 0.4530 | 0.4552 | 0.4508 | +0.49 % | -0.47 % | 0.5109 | 0.5039 | -1.36 % |
| 0.338 | 0.4792 | 0.4813 | 0.4779 | +0.44 % | -0.26 % | 0.5481 | 0.5410 | -1.28 % |
| 0.451 | 0.5026 | 0.5048 | 0.5023 | +0.44 % | -0.04 % | 0.5839 | 0.5763 | -1.30 % |
| 0.5 | 0.5122 | 0.5142 | 0.5121 | +0.38 % | -0.03 % | 0.5977 | 0.5909 | -1.13 % |
| 0.677 | 0.5439 | 0.5458 | 0.5445 | +0.34 % | +0.12 % | 0.6501 | 0.6422 | -1.21 % |
| 0.8 | 0.5646 | 0.5660 | 0.5651 | +0.25 % | +0.10 % | 0.6845 | 0.6768 | -1.12 % |
| 0.903 | 0.5798 | 0.5818 | 0.5812 | +0.35 % | +0.24 % | 0.7121 | 0.7048 | -1.02 % |
| 1 | 0.5949 | 0.5963 | 0.5958 | +0.23 % | +0.15 % | 0.7383 | 0.7310 | -0.99 % |
| 1.128 | 0.6128 | 0.6147 | 0.6143 | +0.30 % | +0.24 % | 0.7728 | 0.7651 | -0.99 % |
| 1.25 | 0.6308 | 0.6316 | 0.6313 | +0.13 % | +0.09 % | 0.8059 | 0.7972 | -1.08 % |
| 1.35 | 0.6446 | 0.6454 | 0.6452 | +0.14 % | +0.10 % | 0.8320 | 0.8238 | -0.99 % |
| 1.5 | 0.6638 | 0.6654 | 0.6652 | +0.23 % | +0.21 % | 0.8706 | 0.8628 | -0.90 % |
| 1.69 | 0.6900 | 0.6903 | 0.6902 | +0.04 % | +0.03 % | 0.9203 | 0.9124 | -0.85 % |
| 1.85 | 0.7093 | 0.7107 | 0.7106 | +0.19 % | +0.18 % | 0.9616 | 0.9535 | -0.84 % |
| 2 | 0.7286 | 0.7296 | 0.7296 | +0.14 % | +0.13 % | 1.0002 | 0.9921 | -0.81 % |

Mean absolute relative difference [largest] in bands of Kn:

| band | points | A against published R26 | B against published R26 | exact R13 against published R13 |
|---|---|---|---|---|
| Kn < 0.3 | 6 | 0.67 % [0.78 %] | 0.33 % [0.47 %] | 1.21 % [1.36 %] |
| 0.3 <= Kn <= 1 | 7 | 0.35 % [0.44 %] | 0.13 % [0.26 %] | 1.15 % [1.30 %] |
| 1 < Kn <= 2 | 7 | 0.17 % [0.30 %] | 0.14 % [0.24 %] | 0.92 % [1.08 %] |

**Resolution and calibration.** The coordinates of the artwork lie on a lattice of 0.0969 page units: 0.0021 in u_max/u_o, 0.0014 in u_slip/u_o and 0.30 per cent in Kn. Tick marks: r.m.s. distance from the fitted lines 0.025 page units (Kn axis) and 0.029 page units (ordinate of panel b), as expected for that lattice.

**Axis check.** The published NSF line with first-order slip in panel (a) lies at u_slip/u_o = 0.4916, i.e. slip coefficient A1 = 1.1093 (u_slip/u_o = A1 sqrt(pi)/4). With this A1 the published NSF curve of panel (b) (26 points) follows sqrt(pi)/(16 Kn) + A1 sqrt(pi)/4 with mean relative difference +0.072 per cent and largest 0.213 per cent; with A1 = 1.11: +0.029 and 0.169 per cent. One lattice step is 0.08 to 0.40 per cent of that curve.

**Sensitivity of the band means of panel (b)** (mean absolute relative difference, per cent; bands Kn < 0.3 / 0.3 to 1 / 1 to 2):

| variant | A | B | R13 |
|---|---|---|---|
| all tick marks, digitised Kn (values of the tables above) | 0.983 / 3.209 / 1.739 | 0.052 / 0.239 / 0.556 | 0.287 / 0.113 / 0.331 |
| all tick marks, models at the nominal Kn | 1.047 / 3.218 / 1.745 | 0.032 / 0.233 / 0.551 | 0.222 / 0.107 / 0.342 |
| labelled tick marks only | 1.030 / 3.243 / 1.778 | 0.036 / 0.212 / 0.517 | 0.239 / 0.116 / 0.369 |
| tick positions rounded to 0.1 page unit (source script) | 0.988 / 3.291 / 1.834 | 0.046 / 0.171 / 0.459 | 0.279 / 0.140 / 0.401 |

With the calibration and the bands of the source script `gu2009_fig12_test.py` (0.05 <= Kn < 0.3, which leaves out the first point at Kn = 0.04994; 0.3 <= Kn < 1.01; 1.01 <= Kn < 5): A 1.147 / 3.291 / 2.264, B 0.044 / 0.171 / 1.782, R13 0.284 / 0.140 / 0.333 per cent. These are the numbers of the earlier summary; the rounded tick positions shift the published u_max/u_o by +0.0006 on average.

## 3. Plane Couette flow: Gu & Emerson (2009), figs 1 and 3

Wall speed u_w = 50 m/s, T_w = 273 K, argon (R = 208 J/(kg K)), u_w/sqrt(R T_w) = 0.209825. Tangential heat flux as the ratio |q_x| / |q_y(wall)|, each source normalised with its own normal heat flux at the wall:

- published R26: curves q_x and q_y of fig. 3 (same panel), mean of the two half gaps (antisymmetric part), wall = end points of the curves;
- published DSMC: circles (q_x) and squares (q_y) of fig. 3, mean of the two half gaps, both taken at the markers next to the wall (0.0015 H and 0.0010 H from the wall);
- nonlinear A, B: stored solutions of the full nonlinear equations (`independent_check/nl1d.py`), q_x and q_y of the same solution at the wall;
- linear A, B: exact linear solution; kappa = |q_x(wall)| / (sigma_xy sqrt(RT)) and |q_x| / |q_y(wall)| = kappa / [(u_gas/u_w) u_w/sqrt(R T_w)], because q_y(wall) = sigma_xy u_gas(wall) in the linear energy balance.

**Wall value of |q_x| / |q_y|**

| Kn | published R26 | published DSMC | nonlinear A | nonlinear B | linear A | linear B | B/publ. - 1 | A/publ. - 1 | publ./A - 1 | publ. R26/DSMC - 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 1.0697 | 1.2493 | 0.7553 | 1.0702 | 0.6882 | 1.0039 | +0.04 % | -29.4 % | +41.6 % | -14.4 % |
| 0.25 | 1.2773 | 1.4426 | 0.8400 | 1.2824 | 0.7245 | 1.1694 | +0.40 % | -34.2 % | +52.1 % | -11.5 % |
| 0.5 | 1.4609 | 1.6030 | 0.7533 | 1.4622 | 0.5969 | 1.3183 | +0.09 % | -48.4 % | +93.9 % | -8.9 % |
| 0.75 | 1.5510 | 1.6631 | 0.6573 | 1.5499 | 0.4751 | 1.3905 | -0.07 % | -57.6 % | +136.0 % | -6.7 % |
| 1 | 1.6012 | 1.6979 | 0.5900 | 1.5987 | 0.3891 | 1.4281 | -0.16 % | -63.2 % | +171.4 % | -5.7 % |

The DSMC value is not extrapolated to the wall. Linear extrapolation of q_x and q_y from the two markers next to each wall would give 1.277, 1.457, 1.614, 1.671, 1.706 at the five Kn.

**Profile over the half gap, linear kappa and gas velocity at the wall.** rms: root mean square over 201 equally spaced points of the half gap of the difference to the published R26 curve, divided by the published wall value.

| Kn | rms nonlinear A | rms nonlinear B | rms linear A | rms linear B | kappa A | kappa B | u_gas/u_w published | nonlinear A | nonlinear B | linear A | linear B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 11.80 % | 0.19 % | 9.64 % | 3.92 % | 0.12346 | 0.18042 | 0.8572 | 0.8553 | 0.8568 | 0.8550 | 0.8565 |
| 0.25 | 9.98 % | 0.39 % | 12.94 % | 4.87 % | 0.10860 | 0.17640 | 0.7198 | 0.7150 | 0.7195 | 0.7144 | 0.7189 |
| 0.5 | 21.49 % | 0.21 % | 27.57 % | 5.42 % | 0.07157 | 0.16096 | 0.5841 | 0.5723 | 0.5823 | 0.5714 | 0.5819 |
| 0.75 | 29.75 % | 0.08 % | 36.50 % | 5.78 % | 0.04786 | 0.14425 | 0.4975 | 0.4811 | 0.4945 | 0.4801 | 0.4944 |
| 1 | 34.32 % | 0.07 % | 41.55 % | 6.08 % | 0.03389 | 0.12924 | 0.4353 | 0.4162 | 0.4313 | 0.4151 | 0.4313 |

**Further ratios** (per cent): nonlinear over linear wall value; nonlinear against DSMC; gas velocity (nonlinear) against the published one; largest difference of nonlinear B to the published curve over the half gap (per cent of the published wall value).

| Kn | A nonlin./lin. - 1 | B nonlin./lin. - 1 | A/DSMC - 1 | B/DSMC - 1 | u_gas A/publ. - 1 | u_gas B/publ. - 1 | max difference B | published ratio at the left / right wall |
|---|---|---|---|---|---|---|---|---|
| 0.1 | +9.8 | +6.6 | -39.5 | -14.3 | -0.22 | -0.04 | 0.51 | 1.0688 / 1.0707 |
| 0.25 | +15.9 | +9.7 | -41.8 | -11.1 | -0.66 | -0.04 | 0.64 | 1.2784 / 1.2762 |
| 0.5 | +26.2 | +10.9 | -53.0 | -8.8 | -2.01 | -0.30 | 0.35 | 1.4602 / 1.4617 |
| 0.75 | +38.4 | +11.5 | -60.5 | -6.8 | -3.29 | -0.59 | 0.16 | 1.5502 / 1.5519 |
| 1 | +51.6 | +11.9 | -65.3 | -5.8 | -4.40 | -0.93 | 0.21 | 1.6003 / 1.6021 |

Resolution of the artwork: the ordinates of each curve of fig. 3 lie on a lattice of 0.1042 page units = 0.00344 W/m2, i.e. 0.52 per cent (Kn = 0.1) to 0.18 per cent (Kn = 1) of the published q_x at the wall and 0.56 to 0.29 per cent of q_y at the wall; fig. 1: 0.069 m/s = 0.14 per cent of u_w.

## 4. Numerical accuracy

- Exact linear Poiseuille solutions (force-driven, Kn = 0.1, 0.5, 1; models A, B, R13): the velocity profile changes by at most 8.1e-11 sqrt(2RT_0) between Chebyshev degrees n = 64, 96 and 128 (centre velocity about 0.02 to 0.03), i.e. the values are grid independent to all digits given.
- Exact linear Poiseuille solutions for fig. 12 (26 Knudsen numbers from 0.05 to 4.5): u_slip/u_o and u_max/u_o change by at most 3.1e-08 (relative) between n = 64 and n = 96.
- Exact linear Couette solutions: kappa changes by at most 2.7e-07 (relative) between n = 64, 96 and 128; a second implementation by exponential modes (independent_check/r26lin.py) gives the same kappa within 1.5e-07 and the same u_gas/u_w within 4.7e-09 (relative).
- Poiseuille solver against the second implementation: the exact Poiseuille solutions (A and B, Kn = 0.05, 0.1, 0.5, 1, 2), inserted in the linear bulk equations and the wall relations (32), (C3), (C5) of independent_check/r26lin.py (written from the paper for Couette flow) with the body force added to the momentum balance, leave residuals of at most 6e-08 of the forcing at the interior nodes, 3e-07 at the wall nodes and 2e-08 of the slip velocity in the wall relations. With the coefficients of the other model the residual of the R_xy equation is 1.2 to 15.8 times the forcing, so the test separates A from B.
- Exact R13 Poiseuille solution: a closed form derived here (docstring of poiseuille_r13_closed_form in NUMBERS_1D.py) agrees with the collocation solution of poiseuille_general.solve_r13 within 2e-14 of the centre velocity over the profile (Kn = 0.1, 0.5, 1) and within 2e-12 (relative) in u_slip and u_max at the 26 Knudsen numbers of fig. 12.
- Nonlinear against linear Couette solution: at Kn = 0.5 the stored nonlinear solutions for u_w = 5, 25, 50 m/s give kappa above the exact linear value by 0.264, 6.602, 26.404 per cent (A) and 0.110, 2.751, 10.993 per cent (B); the excess is proportional to u_w^2 within 0.11 per cent, so the nonlinear solver returns the exact linear solution as u_w tends to zero.
- Nonlinear Couette solutions (Chebyshev collocation, degree N = 60, 40, 28, 24, 24 for Kn = 0.1, 0.25, 0.5, 0.75, 1): norm of the residual of all equations and wall relations, recomputed here from the stored fields, at most 2.3e-11 (the stored norms are reproduced within 1e-15 relative). Stored pairs of resolutions (N = 48 and 60 at Kn = 0.1; N = 24 and 32 at Kn = 1; A and B): |q_x|/|q_y(wall)| differs by at most 6.1e-13 over the half gap.
- The stored comparison independent_check/nl_compare.json (wall ratio and profile rms of nonlinear A, B) is reproduced within 1e-15.
- Published Couette curves: two extractions of fig. 3 with different calibrations (independent_check/figdata.py, tick marks; gu2009_fig3/extract_fig3.py, fixed constants) give the same wall ratio |q_x|/|q_y| within 2.4e-15 (relative) once the two walls are averaged; at the single walls they differ by up to 0.20 per cent because of the zero level. Energy balance of the published R26 curves, q_y(wall) of fig. 3 over sigma_xy (fig. 5) times u(wall) (fig. 1): 0.9989, 1.0010, 0.9993, 1.0000 at Kn = 0.1, 0.25, 0.5, 1.
- Published values carry the resolution of the vector artwork quoted in each section. Half a lattice step is 0.04 to 0.13 per cent of u_max/u_o in fig. 12 (Kn <= 2), 0.09 to 0.28 per cent of the wall heat fluxes in fig. 3 and 0.011 to 0.017 per cent of the centre velocity in Yang fig. 1; differences of that size are not significant.

## 5. Earlier summary numbers against this recomputation

- Yang fig. 1. Earlier: R26 markers against A 0.07 and 0.01 per cent (Kn = 0.1, 0.5), against B 0.71 and 2.55 per cent; R13 markers against exact R13 0.04 and 0.21 per cent; Kn = 1: 3.5 and 9.6 per cent. Reproduced when the exact solution is interpolated linearly between its collocation nodes, as in the source script: A 0.074, 0.007; B 0.711, 2.548; R13 0.044, 0.206; Kn = 1: A 3.50, R13 9.57. With exact (barycentric) interpolation: A 0.068, 0.008; B 0.720, 2.554; R13 0.036, 0.201; Kn = 1: A 3.49, R13 9.57 per cent. At Kn = 1 model B (1.59 per cent) is nearer to the published R26 markers than model A.
- Gu & Emerson fig. 12(b). Earlier: published R26 follows B within 0.04 per cent (Kn < 0.3) and 0.17 per cent (0.3 to 1), differs from A by 1.2 to 3.3 per cent; published R13 follows exact R13 within 0.1 to 0.3 per cent. Reproduced with the tick positions rounded to 0.1 page unit and the bands of the source script (B 0.044 and 0.171, A 1.15 and 3.29, R13 0.28 and 0.14 per cent). With the calibration through all tick marks and all points of each band: B 0.05 and 0.24 per cent (0.56 for 1 < Kn <= 2), A 0.98 and 3.21 (1.74), R13 0.29 and 0.11 (0.33).
- Couette, wall value of |q_x|/|q_y|. Earlier: published R26 reproduced within 0.4 per cent by nonlinear B and 29 to 63 per cent above nonlinear A. Recomputed: B/published - 1 between -0.16 and +0.40 per cent; A is 29.4 to 63.2 per cent below the published value, which means the published value is 41.6 to 171.4 per cent above A.
