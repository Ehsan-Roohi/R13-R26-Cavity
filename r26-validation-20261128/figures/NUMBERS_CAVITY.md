# Cavity validation: numbers

Written by `NUMBERS_CAVITY.py`; every number is recomputed from the stored data. Lid-driven cavity of Yang, Tang & Yang, Appl. Sci. 9, 2733 (2019): Kn = 0.1 (their fig. 7) and Kn = 0.01 (their fig. 5).

Units: u/(2RT0)^(1/2); q/[rho0 (2RT0)^(3/2)], heat fluxes listed x 1e4; coordinates centred, -0.5 ... 0.5, lid at +0.5.

Definitions

```
(the same as YANG_GRID_20261126/fig_yang_grid_final.py unless stated):
  profile        bilinear interpolation of the nodal R26 state on the vertical (u_x, q_x) or horizontal (u_y, q_y) centreline;
  relative L2    ||a - b|| / ||b|| over a set of points.  Present against published R26: the published marker coordinates.  Present against
                 published DVM: the vertices of the published DVM line (all vertices; the digitised coordinate of a wall vertex may exceed 0.5 by
                 up to 3e-4 and is then evaluated at the wall).  Published R26 or R13 against published DVM: the marker coordinates, DVM line
                 interpolated linearly, norm of the DVM values in the denominator;
  grid change    max |P_fine - P_coarse| on 401 equidistant points divided by (max - min) of the finest-grid profile;
  near a wall    points with |coordinate| > 0.4, i.e. within 0.1 L0 of one of the two walls that the centreline meets;
  DSMC           160 x 160 cells, Maxwell molecules, lid speed 5 x that of Yang et al.; mean over the 8 cells (0.05 L0) about the centreline;
                 u_x, q_x on the vertical centreline as sampled, u_y, q_y on the horizontal centreline antisymmetrised in x; all divided by 5
                 (linear scaling to the lid speed of Yang et al.); scatter = half the difference of the two independent half-samples.
                 Pool used: DSMC_YANG_20261127/fetched_poolB (block counts read from its POOL2.json); the first pool (fetched, 18 blocks) is
                 read only to check this module against the numbers stored by the prototype scripts and to list what changed.
  numbers        every number (L2 differences, nearest-cell values, scatter, band table) uses the per-cell DSMC values.  Only the DSMC line of
                 the heat-flux figure is drawn with a running mean along the centreline (FIGURE_RUNNING_MEAN_CELLS cells, applied to the cells
                 more than FIGURE_KEEP = 0.05 L0 from both walls; the cells nearer a wall are drawn as they are).
```

## Kn = 0.1

### Published curves next to the walls (heat flux x 1e4)

The four published markers nearest each wall. "DVM at marker" is the published DVM line interpolated at the marker coordinate; "DVM vertex" is the vertex of the DVM line at the same node (node 0 = wall). One step of the PDF coordinate lattice is 0.0039 (q_x x 1e4), 0.0017 (q_y x 1e4) and about 4.2e-04 in the coordinate.

| wall | model | node | coordinate | marker | DVM at marker | difference % | DVM vertex | difference % |
|---|---|---|---|---|---|---|---|---|
| lid (q_x) | R26 | 0 | +0.500007 | -6.5813 | -6.4015 | +2.8 | -6.4015 | +2.8 |
| lid (q_x) | R26 | 1 | +0.492951 | -4.6869 | -4.6002 | +1.9 | -4.6002 | +1.9 |
| lid (q_x) | R26 | 2 | +0.485896 | -3.3735 | -3.3347 | +1.2 | -3.3347 | +1.2 |
| lid (q_x) | R26 | 3 | +0.478426 | -2.3914 | -2.3991 | -0.3 | -2.3991 | -0.3 |
| lid (q_x) | R13 | 0 | +0.500007 | -6.5587 | -6.4015 | +2.5 | -6.4015 | +2.5 |
| lid (q_x) | R13 | 1 | +0.492951 | -4.8176 | -4.6002 | +4.7 | -4.6002 | +4.7 |
| lid (q_x) | R13 | 2 | +0.485896 | -3.5987 | -3.3347 | +7.9 | -3.3347 | +7.9 |
| lid (q_x) | R13 | 4 | +0.471163 | -2.0284 | -1.6454 | +23.3 | -1.6616 | +22.1 |
| floor (q_x) | R26 | 0 | -0.499785 | -0.0855 | -0.2097 | -59.2 | -0.2097 | -59.2 |
| floor (q_x) | R26 | 8 | -0.440022 | +0.5434 | +0.6405 | -15.2 | +0.6405 | -15.2 |
| floor (q_x) | R26 | 15 | -0.370713 | +0.9316 | +0.8492 | +9.7 | +0.8501 | +9.6 |
| floor (q_x) | R26 | 23 | -0.292274 | +1.1606 | +0.9898 | +17.3 | +0.9898 | +17.3 |
| floor (q_x) | R13 | 0 | -0.499785 | -0.1864 | -0.2097 | -11.1 | -0.2097 | -11.1 |
| floor (q_x) | R13 | 6 | -0.455793 | +0.5939 | +0.5473 | +8.5 | +0.5473 | +8.5 |
| floor (q_x) | R13 | 14 | -0.379636 | +0.8889 | +0.8311 | +7.0 | +0.8307 | +7.0 |
| floor (q_x) | R13 | 23 | -0.292274 | +0.9782 | +0.9898 | -1.2 | +0.9898 | -1.2 |
| left (q_y) | R26 | 0 | -0.499852 | +0.3798 | +0.6698 | -43.3 | +0.6698 | -43.3 |
| left (q_y) | R26 | 1 | -0.492817 | -0.0953 | +0.1033 | -192.2 | +0.1110 | -185.8 |
| left (q_y) | R26 | 2 | -0.485782 | -0.4500 | -0.2805 | +60.4 | -0.2805 | +60.4 |
| left (q_y) | R26 | 4 | -0.471007 | -0.7913 | -0.7874 | +0.5 | -0.7874 | +0.5 |
| left (q_y) | R13 | 0 | -0.499711 | +0.6899 | +0.6698 | +3.0 | +0.6698 | +3.0 |
| left (q_y) | R13 | 1 | -0.492958 | +0.1537 | +0.1110 | +38.4 | +0.1110 | +38.4 |
| left (q_y) | R13 | 2 | -0.485782 | -0.2453 | -0.2805 | -12.5 | -0.2805 | -12.5 |
| left (q_y) | R13 | 3 | -0.478394 | -0.5398 | -0.5570 | -3.1 | -0.5649 | -4.4 |
| right (q_y) | R26 | 0 | +0.500148 | -0.4784 | -0.7513 | -36.3 | -0.7623 | -37.2 |
| right (q_y) | R26 | 1 | +0.493112 | -0.0250 | -0.1968 | -87.3 | -0.1968 | -87.3 |
| right (q_y) | R26 | 2 | +0.485936 | +0.3302 | +0.1980 | +66.7 | +0.1980 | +66.7 |
| right (q_y) | R26 | 5 | +0.463564 | +0.7546 | +0.8873 | -15.0 | +0.8873 | -15.0 |
| right (q_y) | R13 | 0 | +0.500077 | -0.7790 | -0.7457 | +4.5 | -0.7623 | +2.2 |
| right (q_y) | R13 | 1 | +0.493112 | -0.2403 | -0.1968 | +22.1 | -0.1968 | +22.1 |
| right (q_y) | R13 | 2 | +0.485936 | +0.1629 | +0.1980 | -17.7 | +0.1980 | -17.7 |
| right (q_y) | R13 | 3 | +0.478760 | +0.4607 | +0.4841 | -4.8 | +0.4841 | -4.8 |

### Wall values (heat flux x 1e4)

| curve | q_x lid | q_x floor | q_y left | q_y right |
|---|---|---|---|---|
| published DVM (wall vertex) | -6.4015 | -0.2097 | +0.6698 | -0.7623 |
| published R26 (wall marker) | -6.5813 | -0.0855 | +0.3798 | -0.4784 |
| published R13 (wall marker) | -6.5587 | -0.1864 | +0.6899 | -0.7790 |
| present R26, 25 x 25 | -0.5483 | +0.6701 | -1.5241 | +1.3959 |
| present R26, 34 x 34 | -0.4950 | +0.6818 | -1.5674 | +1.4376 |
| present R26, 48 x 48 | -0.4769 | +0.7050 | -1.5898 | +1.4575 |
| present R26, 64 x 64 | -0.4651 | +0.7236 | -1.6164 | +1.4802 |
| present DSMC, nearest cell (|coordinate| = 0.496875) | -5.8812 ± 0.0095 | -0.0710 ± 0.0319 | +0.4280 ± 0.0159 | -0.4280 ± 0.0159 |
| published DVM line at the DSMC cell centre | -5.6019 | -0.1088 | +0.4352 | -0.4934 |
| present R26, 64 x 64, at the DSMC cell centre | -0.4107 | +0.7456 | -1.6450 | +1.5094 |
| present R26 (64 x 64) / published DVM | 0.073 | -3.451 | -2.413 | -1.942 |
| diagnostic: present R26 extrapolated to zero wall-cell size, straight line through the two finest grids | -0.4325 | +0.7749 | -1.6898 | +1.5431 |
| diagnostic: the same with the parabola through the three finest grids | -0.4270 | +0.7948 | -1.7418 | +1.5863 |

Size of the wall cell of the present grids: 25 x 25: 0.01233, 34 x 34: 0.00867, 48 x 48: 0.00592, 64 x 64: 0.00435.

### Relative L2 differences

| quantity | reference | 25 x 25 | 34 x 34 | 48 x 48 | 64 x 64 |
|---|---|---|---|---|---|
| ux | published R26 (19 markers) | 0.0391 | 0.0366 | 0.0367 | 0.0368 |
| ux | published DVM (98 vertices) | 0.0248 | 0.0229 | 0.0230 | 0.0231 |
| ux | published DVM at the R26 marker coordinates | 0.0294 | 0.0286 | 0.0286 | 0.0287 |
| uy | published R26 (21 markers) | 0.0618 | 0.0581 | 0.0566 | 0.0562 |
| uy | published DVM (99 vertices) | 0.0193 | 0.0179 | 0.0174 | 0.0174 |
| uy | published DVM at the R26 marker coordinates | 0.0258 | 0.0251 | 0.0248 | 0.0249 |
| qx | published R26 (21 markers) | 0.7085 | 0.7074 | 0.7041 | 0.7018 |
| qx | published DVM (90 vertices) | 0.5502 | 0.5295 | 0.5153 | 0.5082 |
| qx | published DVM at the R26 marker coordinates | 0.7564 | 0.7521 | 0.7468 | 0.7435 |
| qy | published R26 (27 markers) | 0.8046 | 0.8084 | 0.8050 | 0.8057 |
| qy | published DVM (97 vertices) | 0.5550 | 0.5405 | 0.5270 | 0.5209 |
| qy | published DVM at the R26 marker coordinates | 0.9225 | 0.9256 | 0.9222 | 0.9232 |

| quantity | published R26 against DVM | published R13 against DVM |
|---|---|---|
| ux | 0.0359 | 0.0489 |
| uy | 0.0691 | 0.0458 |
| qx | 0.0927 | 0.0940 |
| qy | 0.1262 | 0.0607 |

### Change between successive grids

Largest change on 401 points as a fraction of the finest-grid range; in brackets the relative L2 change.

| quantity | 25->34 | 34->48 | 48->64 |
|---|---|---|---|
| ux | 0.0039 (0.0055) | 0.0016 (0.0022) | 0.0009 (0.0011) |
| uy | 0.0040 (0.0045) | 0.0024 (0.0028) | 0.0012 (0.0013) |
| qx | 0.0336 (0.0364) | 0.0226 (0.0236) | 0.0115 (0.0117) |
| qy | 0.0183 (0.0277) | 0.0135 (0.0204) | 0.0072 (0.0109) |
| wall value lid, relative change | -0.0974 | -0.0364 | -0.0248 |
| wall value floor, relative change | +0.0175 | +0.0341 | +0.0264 |
| wall value left, relative change | +0.0284 | +0.0143 | +0.0167 |
| wall value right, relative change | +0.0299 | +0.0138 | +0.0156 |

### Where the heat-flux difference from the published R26 lies

Share of the squared difference at the published marker coordinates that lies within 0.1 L0 of a wall, and the relative L2 difference over the remaining points.

| quantity | grid | markers (near wall) | share near the walls | relative L2, all | relative L2, interior | relative L2, near wall |
|---|---|---|---|---|---|---|
| ux | 48 x 48 | 19 (7) | 0.818 | 0.0367 | 0.0433 | 0.0355 |
| ux | 64 x 64 | 19 (7) | 0.816 | 0.0368 | 0.0437 | 0.0357 |
| uy | 48 x 48 | 21 (6) | 0.554 | 0.0566 | 0.0470 | 0.0711 |
| uy | 64 x 64 | 21 (6) | 0.563 | 0.0562 | 0.0461 | 0.0711 |
| qx | 48 x 48 | 21 (9) | 0.978 | 0.7041 | 0.1527 | 0.9512 |
| qx | 64 x 64 | 21 (9) | 0.981 | 0.7018 | 0.1409 | 0.9496 |
| qy | 48 x 48 | 27 (12) | 0.970 | 0.8050 | 0.1651 | 1.4641 |
| qy | 64 x 64 | 27 (12) | 0.974 | 0.8057 | 0.1533 | 1.4686 |

### Heat flux: relative L2 difference of the present R26 with the points next to the walls left out

Present R26 against the published R26 markers, the published DVM line (at its own vertices) and the present DSMC (at its cell centres); a point is left out when its distance from the nearest wall on the centreline is not larger than the stated value.

| quantity | reference | points left out | points kept (of) | 48 x 48 | 64 x 64 |
|---|---|---|---|---|---|
| qx | published R26 | none | 21 (21) | 0.7041 | 0.7018 |
| qx | published R26 | within 0.05 L0 of a wall | 15 (21) | 0.2132 | 0.2016 |
| qx | published R26 | within 0.1 L0 of a wall | 12 (21) | 0.1527 | 0.1409 |
| qx | published DVM | none | 90 (90) | 0.5153 | 0.5082 |
| qx | published DVM | within 0.05 L0 of a wall | 76 (90) | 0.2989 | 0.2846 |
| qx | published DVM | within 0.1 L0 of a wall | 65 (90) | 0.2915 | 0.2777 |
| qx | present DSMC | none | 160 (160) | 0.2701 | 0.2720 |
| qx | present DSMC | within 0.05 L0 of a wall | 144 (160) | 0.1064 | 0.1136 |
| qx | present DSMC | within 0.1 L0 of a wall | 128 (160) | 0.1010 | 0.1091 |
| qy | published R26 | none | 27 (27) | 0.8050 | 0.8057 |
| qy | published R26 | within 0.05 L0 of a wall | 19 (27) | 0.2780 | 0.2644 |
| qy | published R26 | within 0.1 L0 of a wall | 15 (27) | 0.1651 | 0.1533 |
| qy | published DVM | none | 97 (97) | 0.5270 | 0.5209 |
| qy | published DVM | within 0.05 L0 of a wall | 83 (97) | 0.2855 | 0.2715 |
| qy | published DVM | within 0.1 L0 of a wall | 71 (97) | 0.2556 | 0.2429 |
| qy | present DSMC | none | 160 (160) | 0.2794 | 0.2806 |
| qy | present DSMC | within 0.05 L0 of a wall | 144 (160) | 0.1191 | 0.1215 |
| qy | present DSMC | within 0.1 L0 of a wall | 128 (160) | 0.1126 | 0.1180 |

### Published R26 and R13 markers against the published DVM line

| quantity | model | all markers: points, relative L2 | more than 0.05 L0 from a wall: points, relative L2 |
|---|---|---|---|
| ux | R26 | 19, 0.0359 | 15, 0.0233 |
| ux | R13 | 19, 0.0489 | 15, 0.0515 |
| uy | R26 | 21, 0.0691 | 17, 0.0441 |
| uy | R13 | 20, 0.0458 | 17, 0.0475 |
| qx | R26 | 21, 0.0927 | 15, 0.1358 |
| qx | R13 | 20, 0.0940 | 13, 0.1062 |
| qy | R26 | 27, 0.1262 | 19, 0.0802 |
| qy | R13 | 29, 0.0607 | 19, 0.0619 |

### Present R26 against present DSMC (relative L2 on the DSMC cell centres)

DSMC (pool `DSMC_YANG_20261127/fetched_poolB`): 160 x 160 cells, 57 blocks from 12 runs (1140000 samples per cell; half-samples of 25 and 32 blocks), lid speed 0.2098 (R T_w)^(1/2) = 5 x Yang et al., profiles divided by 5.

Drawing of the DSMC line in `fig_yang2019_heat_flux_check` only (all numbers of this file use the per-cell values): centred running mean over 7 cells (0.0437 L0) along the centreline for the 144 cells more than 0.05 L0 from both walls, the 16 cells nearer a wall unchanged; the band is half the difference of the two half-sample profiles processed in the same way. R.m.s. half-sample scatter over the centreline (x 1e4), per cell -> as drawn: q_x 0.0486 -> 0.0297, q_y 0.0265 -> 0.0128 (over the smoothed cells only: q_x 0.0489 -> 0.0273, q_y 0.0275 -> 0.0125); the running mean changes the profile by at most 0.1696 (q_x) and 0.0929 (q_y), r.m.s. 0.0363 and 0.0294.

| quantity | region | 25 x 25 | 34 x 34 | 48 x 48 | 64 x 64 | published DVM | published R26 | DSMC scatter rms/rms |
|---|---|---|---|---|---|---|---|---|
| ux | whole centreline (160 cells) | 0.0258 | 0.0233 | 0.0237 | 0.0240 | 0.0052 | 0.0340 | 0.0013 |
| ux | more than 0.1 L0 from the walls (128 cells) | 0.0318 | 0.0267 | 0.0279 | 0.0285 | 0.0078 | 0.0199 | |
| uy | whole centreline (160 cells) | 0.0156 | 0.0184 | 0.0199 | 0.0206 | 0.0218 | 0.0736 | 0.0016 |
| uy | more than 0.1 L0 from the walls (128 cells) | 0.0104 | 0.0137 | 0.0161 | 0.0173 | 0.0219 | 0.0660 | |
| qx | whole centreline (160 cells) | 0.2629 | 0.2663 | 0.2701 | 0.2720 | 0.2815 | 0.1833 | 0.0168 |
| qx | more than 0.1 L0 from the walls (128 cells) | 0.0762 | 0.0861 | 0.1010 | 0.1091 | 0.2923 | 0.2009 | |
| qy | whole centreline (160 cells) | 0.2742 | 0.2784 | 0.2794 | 0.2806 | 0.2442 | 0.2181 | 0.0173 |
| qy | more than 0.1 L0 from the walls (128 cells) | 0.0973 | 0.1043 | 0.1126 | 0.1180 | 0.2577 | 0.2105 | |

### DSMC pools: first pool (18 blocks, 360000 samples per cell) and pool used (57 blocks, 1140000 samples per cell)

| number | first pool | pool used |
|---|---|---|
| nearest cell, lid (q_x at +0.496875), x 1e4 | -6.0009 ± 0.0233 | -5.8812 ± 0.0095 |
| nearest cell, floor (q_x at -0.496875), x 1e4 | -0.0297 ± 0.0461 | -0.0710 ± 0.0319 |
| nearest cell, left (q_y at -0.496875), x 1e4 | +0.4432 ± 0.0910 | +0.4280 ± 0.0159 |
| nearest cell, right (q_y at +0.496875), x 1e4 | -0.4432 ± 0.0910 | -0.4280 ± 0.0159 |
| relative L2, present R26 48 x 48 against DSMC, ux, whole centreline | 0.0240 | 0.0237 |
| relative L2, present R26 64 x 64 against DSMC, ux, whole centreline | 0.0242 | 0.0240 |
| relative L2, present R26 48 x 48 against DSMC, ux, more than 0.1 L0 from the walls | 0.0285 | 0.0279 |
| relative L2, present R26 64 x 64 against DSMC, ux, more than 0.1 L0 from the walls | 0.0290 | 0.0285 |
| relative L2, published DVM against DSMC, ux | 0.0054 | 0.0052 |
| relative L2, published R26 against DSMC, ux | 0.0334 | 0.0340 |
| DSMC half-sample scatter, r.m.s. over r.m.s. of the profile, ux | 0.0021 | 0.0013 |
| relative L2, present R26 48 x 48 against DSMC, uy, whole centreline | 0.0210 | 0.0199 |
| relative L2, present R26 64 x 64 against DSMC, uy, whole centreline | 0.0218 | 0.0206 |
| relative L2, present R26 48 x 48 against DSMC, uy, more than 0.1 L0 from the walls | 0.0176 | 0.0161 |
| relative L2, present R26 64 x 64 against DSMC, uy, more than 0.1 L0 from the walls | 0.0188 | 0.0173 |
| relative L2, published DVM against DSMC, uy | 0.0229 | 0.0218 |
| relative L2, published R26 against DSMC, uy | 0.0750 | 0.0736 |
| DSMC half-sample scatter, r.m.s. over r.m.s. of the profile, uy | 0.0025 | 0.0016 |
| relative L2, present R26 48 x 48 against DSMC, qx, whole centreline | 0.2755 | 0.2701 |
| relative L2, present R26 64 x 64 against DSMC, qx, whole centreline | 0.2774 | 0.2720 |
| relative L2, present R26 48 x 48 against DSMC, qx, more than 0.1 L0 from the walls | 0.1056 | 0.1010 |
| relative L2, present R26 64 x 64 against DSMC, qx, more than 0.1 L0 from the walls | 0.1134 | 0.1091 |
| relative L2, published DVM against DSMC, qx | 0.2847 | 0.2815 |
| relative L2, published R26 against DSMC, qx | 0.1803 | 0.1833 |
| DSMC half-sample scatter, r.m.s. over r.m.s. of the profile, qx | 0.0303 | 0.0168 |
| relative L2, present R26 48 x 48 against DSMC, qy, whole centreline | 0.2836 | 0.2794 |
| relative L2, present R26 64 x 64 against DSMC, qy, whole centreline | 0.2848 | 0.2806 |
| relative L2, present R26 48 x 48 against DSMC, qy, more than 0.1 L0 from the walls | 0.1187 | 0.1126 |
| relative L2, present R26 64 x 64 against DSMC, qy, more than 0.1 L0 from the walls | 0.1235 | 0.1180 |
| relative L2, published DVM against DSMC, qy | 0.2462 | 0.2442 |
| relative L2, published R26 against DSMC, qy | 0.2252 | 0.2181 |
| DSMC half-sample scatter, r.m.s. over r.m.s. of the profile, qy | 0.0386 | 0.0173 |

### Marker file of 27 November

The values 0.590 (q_x) and 0.723 (q_y) quoted for 64 x 64 were computed with the earlier marker file, which lacks the markers listed below; with all markers the values are those of the table above.

| quantity | markers then / now | missing then at | relative L2 with the earlier markers, 25 x 25, 34 x 34, 48 x 48, 64 x 64 |
|---|---|---|---|
| ux | 19 / 19 | none | 0.0391, 0.0365, 0.0366, 0.0368 |
| uy | 21 / 21 | none | 0.0618, 0.0581, 0.0566, 0.0562 |
| qx | 19 / 21 | -0.4998, +0.5000 | 0.6083, 0.6019, 0.5947, 0.5897 |
| qy | 26 / 27 | -0.4999 | 0.7298, 0.7303, 0.7246, 0.7230 |

## Kn = 0.01

### Published curves next to the walls (heat flux x 1e4)

The four published markers nearest each wall. "DVM at marker" is the published DVM line interpolated at the marker coordinate; "DVM vertex" is the vertex of the DVM line at the same node (node 0 = wall). One step of the PDF coordinate lattice is 0.0007 (q_x x 1e4), 0.0003 (q_y x 1e4) and about 4.0e-04 in the coordinate.

| wall | model | node | coordinate | marker | DVM at marker | difference % | DVM vertex | difference % |
|---|---|---|---|---|---|---|---|---|
| lid (q_x) | R26 | 0 | +0.500000 | -1.4287 | -1.4284 | +0.0 | -1.4284 | +0.0 |
| lid (q_x) | R26 | 1 | +0.493049 | -0.6782 | -0.6784 | -0.0 | -0.6784 | -0.0 |
| lid (q_x) | R26 | 3 | +0.478424 | -0.1425 | -0.1132 | +25.9 | -0.1165 | +22.4 |
| lid (q_x) | R26 | 6 | +0.455691 | +0.0382 | +0.0517 | -26.2 | +0.0517 | -26.2 |
| lid (q_x) | R13 | 0 | +0.500000 | -1.6368 | -1.4284 | +14.6 | -1.4284 | +14.6 |
| lid (q_x) | R13 | 1 | +0.493049 | -0.7577 | -0.6784 | +11.7 | -0.6784 | +11.7 |
| lid (q_x) | R13 | 2 | +0.485882 | -0.3215 | -0.3048 | +5.5 | -0.2935 | +9.5 |
| lid (q_x) | R13 | 3 | +0.478497 | -0.1043 | -0.1140 | -8.5 | -0.1165 | -10.4 |
| floor (q_x) | R26 | 0 | -0.500000 | -0.0408 | -0.1519 | -73.2 | -0.1519 | -73.2 |
| floor (q_x) | R26 | 9 | -0.431798 | +0.0259 | +0.0251 | +2.9 | +0.0251 | +2.9 |
| floor (q_x) | R26 | 16 | -0.351868 | +0.0197 | +0.0222 | -11.1 | +0.0222 | -11.1 |
| floor (q_x) | R26 | 17 | -0.271503 | +0.0175 | +0.0222 | -21.1 | +0.0222 | -21.1 |
| floor (q_x) | R13 | 0 | -0.500000 | -0.1803 | -0.1519 | +18.7 | -0.1519 | +18.7 |
| floor (q_x) | R13 | 2 | -0.485665 | -0.0165 | -0.0147 | +12.5 | -0.0147 | +12.5 |
| floor (q_x) | R13 | 10 | -0.414857 | +0.0366 | +0.0244 | +49.9 | +0.0244 | +49.9 |
| floor (q_x) | R13 | 16 | -0.332320 | +0.0358 | +0.0222 | +61.5 | +0.0222 | +61.5 |
| left (q_y) | R26 | 0 | -0.500113 | +0.3872 | +0.3873 | -0.0 | +0.3873 | -0.0 |
| left (q_y) | R26 | 1 | -0.493070 | +0.1571 | +0.1614 | -2.6 | +0.1571 | +0.0 |
| left (q_y) | R26 | 2 | -0.486027 | +0.0291 | +0.0374 | -22.2 | +0.0384 | -24.2 |
| left (q_y) | R26 | 5 | -0.463703 | -0.0456 | -0.0598 | -23.8 | -0.0597 | -23.6 |
| left (q_y) | R13 | 1 | -0.493137 | +0.1810 | +0.1635 | +10.7 | +0.1571 | +15.2 |
| left (q_y) | R13 | 2 | -0.485961 | +0.0424 | +0.0370 | +14.6 | +0.0384 | +10.3 |
| left (q_y) | R13 | 3 | -0.478785 | -0.0275 | -0.0152 | +80.8 | -0.0167 | +65.1 |
| left (q_y) | R13 | 6 | -0.456063 | -0.0918 | -0.0684 | +34.3 | -0.0686 | +33.9 |
| right (q_y) | R26 | 0 | +0.500086 | -0.4004 | -0.4006 | -0.1 | -0.4006 | -0.1 |
| right (q_y) | R26 | 1 | +0.493176 | -0.1680 | -0.1659 | +1.3 | -0.1680 | +0.0 |
| right (q_y) | R26 | 4 | +0.471251 | +0.0243 | +0.0359 | -32.4 | +0.0356 | -31.9 |
| right (q_y) | R26 | 9 | +0.423547 | +0.0780 | +0.0745 | +4.6 | +0.0731 | +6.6 |
| right (q_y) | R13 | 1 | +0.493110 | -0.1875 | -0.1649 | +13.7 | -0.1680 | +11.6 |
| right (q_y) | R13 | 2 | +0.485934 | -0.0468 | -0.0515 | -9.1 | -0.0483 | -3.2 |
| right (q_y) | R13 | 5 | +0.463610 | +0.0819 | +0.0514 | +59.5 | +0.0511 | +60.2 |
| right (q_y) | R13 | 12 | +0.397834 | +0.1294 | +0.0769 | +68.2 | +0.0769 | +68.2 |

### Wall values (heat flux x 1e4)

| curve | q_x lid | q_x floor | q_y left | q_y right |
|---|---|---|---|---|
| published DVM (wall vertex) | -1.4284 | -0.1519 | +0.3873 | -0.4006 |
| published R26 (wall marker) | -1.4287 | -0.0408 | +0.3872 | -0.4004 |
| published R13 (wall marker) | -1.6368 | -0.1803 | no marker | no marker |
| present R26, 25 x 25 | -1.0093 | -0.0959 | +0.2399 | -0.2497 |
| present R26, 29 x 29 | -0.9628 | -0.0916 | +0.2294 | -0.2394 |
| present R26, 34 x 34 | -0.9248 | -0.0873 | +0.2201 | -0.2304 |
| present R26, 40 x 40 | -0.8900 | -0.0841 | +0.2114 | -0.2217 |
| present R26, 48 x 48 | -0.8590 | -0.0811 | +0.2033 | -0.2137 |
| present R26, 56 x 56 | -0.8381 | -0.0789 | +0.1976 | -0.2080 |
| present R26, 64 x 64 | -0.8232 | -0.0773 | +0.1935 | -0.2039 |
| present R26, 76 x 76 | -0.8077 | -0.0756 | +0.1890 | -0.1996 |
| present R26, 90 x 90 | -0.7957 | -0.0742 | +0.1855 | -0.1961 |
| present R26 (90 x 90) / published DVM | 0.557 | 0.489 | 0.479 | 0.489 |
| diagnostic: present R26 extrapolated to zero wall-cell size, straight line through the two finest grids | -0.7336 | -0.0669 | +0.1673 | -0.1780 |
| diagnostic: the same with the parabola through the three finest grids | -0.7420 | -0.0670 | +0.1684 | -0.1792 |

Size of the wall cell of the present grids: 25 x 25: 0.01233, 29 x 29: 0.01038, 34 x 34: 0.00867, 40 x 40: 0.00723, 48 x 48: 0.00592, 56 x 56: 0.00501, 64 x 64: 0.00435, 76 x 76: 0.00362, 90 x 90: 0.00304.

### Relative L2 differences

| quantity | reference | 25 x 25 | 29 x 29 | 34 x 34 | 40 x 40 | 48 x 48 | 56 x 56 | 64 x 64 | 76 x 76 | 90 x 90 |
|---|---|---|---|---|---|---|---|---|---|---|
| ux | published R26 (19 markers) | 0.0094 | 0.0086 | 0.0089 | 0.0065 | 0.0053 | 0.0043 | 0.0036 | 0.0030 | 0.0027 |
| ux | published DVM (89 vertices) | 0.0160 | 0.0138 | 0.0136 | 0.0116 | 0.0100 | 0.0090 | 0.0084 | 0.0077 | 0.0072 |
| ux | published DVM at the R26 marker coordinates | 0.0142 | 0.0136 | 0.0136 | 0.0113 | 0.0101 | 0.0092 | 0.0083 | 0.0078 | 0.0073 |
| uy | published R26 (25 markers) | 0.0376 | 0.0328 | 0.0289 | 0.0255 | 0.0238 | 0.0223 | 0.0218 | 0.0209 | 0.0203 |
| uy | published DVM (96 vertices) | 0.0415 | 0.0366 | 0.0324 | 0.0295 | 0.0271 | 0.0257 | 0.0247 | 0.0238 | 0.0232 |
| uy | published DVM at the R26 marker coordinates | 0.0414 | 0.0365 | 0.0327 | 0.0291 | 0.0271 | 0.0254 | 0.0247 | 0.0235 | 0.0228 |
| qx | published R26 (16 markers) | 0.5297 | 0.4583 | 0.4177 | 0.4015 | 0.3962 | 0.3979 | 0.4011 | 0.4058 | 0.4104 |
| qx | published DVM (82 vertices) | 1.0123 | 0.7890 | 0.6298 | 0.5292 | 0.4640 | 0.4352 | 0.4208 | 0.4119 | 0.4084 |
| qx | published DVM at the R26 marker coordinates | 0.5086 | 0.4405 | 0.4041 | 0.3915 | 0.3892 | 0.3929 | 0.3973 | 0.4032 | 0.4088 |
| qy | published R26 (18 markers) | 0.7261 | 0.6103 | 0.5434 | 0.5074 | 0.4884 | 0.4829 | 0.4822 | 0.4842 | 0.4871 |
| qy | published DVM (85 vertices) | 1.2170 | 0.9322 | 0.7374 | 0.6042 | 0.5141 | 0.4702 | 0.4470 | 0.4299 | 0.4210 |
| qy | published DVM at the R26 marker coordinates | 0.6853 | 0.5735 | 0.5109 | 0.4793 | 0.4646 | 0.4618 | 0.4631 | 0.4667 | 0.4707 |

| quantity | published R26 against DVM | published R13 against DVM |
|---|---|---|
| ux | 0.0054 | 0.0053 |
| uy | 0.0079 | 0.0080 |
| qx | 0.0763 | 0.1709 |
| qy | 0.0680 | 0.4328 |

### Change between successive grids

Largest change on 401 points as a fraction of the finest-grid range; in brackets the relative L2 change.

| quantity | 25->29 | 29->34 | 34->40 | 40->48 | 48->56 | 56->64 | 64->76 | 76->90 |
|---|---|---|---|---|---|---|---|---|
| ux | 0.0045 (0.0052) | 0.0036 (0.0042) | 0.0024 (0.0031) | 0.0017 (0.0024) | 0.0011 (0.0016) | 0.0008 (0.0011) | 0.0006 (0.0010) | 0.0005 (0.0007) |
| uy | 0.0075 (0.0070) | 0.0057 (0.0055) | 0.0037 (0.0040) | 0.0029 (0.0032) | 0.0020 (0.0021) | 0.0015 (0.0014) | 0.0012 (0.0013) | 0.0008 (0.0009) |
| qx | 0.0949 (0.2122) | 0.0685 (0.1911) | 0.0496 (0.1555) | 0.0378 (0.1353) | 0.0223 (0.0861) | 0.0154 (0.0579) | 0.0160 (0.0570) | 0.0125 (0.0409) |
| qy | 0.1176 (0.2054) | 0.0861 (0.1736) | 0.0608 (0.1454) | 0.0470 (0.1244) | 0.0276 (0.0782) | 0.0176 (0.0523) | 0.0164 (0.0514) | 0.0113 (0.0368) |
| wall value lid, relative change | -0.0461 | -0.0395 | -0.0376 | -0.0349 | -0.0243 | -0.0177 | -0.0188 | -0.0149 |
| wall value floor, relative change | -0.0446 | -0.0473 | -0.0367 | -0.0360 | -0.0265 | -0.0202 | -0.0224 | -0.0186 |
| wall value left, relative change | -0.0437 | -0.0402 | -0.0396 | -0.0384 | -0.0279 | -0.0210 | -0.0229 | -0.0187 |
| wall value right, relative change | -0.0414 | -0.0374 | -0.0376 | -0.0364 | -0.0263 | -0.0197 | -0.0215 | -0.0175 |

### Where the heat-flux difference from the published R26 lies

Share of the squared difference at the published marker coordinates that lies within 0.1 L0 of a wall, and the relative L2 difference over the remaining points.

| quantity | grid | markers (near wall) | share near the walls | relative L2, all | relative L2, interior | relative L2, near wall |
|---|---|---|---|---|---|---|
| ux | 76 x 76 | 19 (6) | 0.726 | 0.0030 | 0.0037 | 0.0029 |
| ux | 90 x 90 | 19 (6) | 0.688 | 0.0027 | 0.0035 | 0.0025 |
| uy | 76 x 76 | 25 (8) | 0.210 | 0.0209 | 0.0205 | 0.0227 |
| uy | 90 x 90 | 25 (8) | 0.234 | 0.0203 | 0.0196 | 0.0232 |
| qx | 76 x 76 | 16 (6) | 0.940 | 0.4058 | 0.7322 | 0.3971 |
| qx | 90 x 90 | 16 (6) | 0.954 | 0.4104 | 0.6486 | 0.4046 |
| qy | 76 x 76 | 18 (8) | 0.906 | 0.4842 | 0.6417 | 0.4737 |
| qy | 90 x 90 | 18 (8) | 0.923 | 0.4871 | 0.5829 | 0.4811 |

### Heat flux: relative L2 difference of the present R26 with the points next to the walls left out

Present R26 against the published R26 markers, the published DVM line (at its own vertices); a point is left out when its distance from the nearest wall on the centreline is not larger than the stated value.

| quantity | reference | points left out | points kept (of) | 64 x 64 | 76 x 76 | 90 x 90 |
|---|---|---|---|---|---|---|
| qx | published R26 | none | 16 (16) | 0.4011 | 0.4058 | 0.4104 |
| qx | published R26 | within 0.02 L0 of a wall | 13 (16) | 0.7589 | 0.6699 | 0.6140 |
| qx | published R26 | within 0.05 L0 of a wall | 11 (16) | 0.8488 | 0.7290 | 0.6455 |
| qx | published DVM | none | 82 (82) | 0.4208 | 0.4119 | 0.4084 |
| qx | published DVM | within 0.02 L0 of a wall | 76 (82) | 0.5876 | 0.5017 | 0.4462 |
| qx | published DVM | within 0.05 L0 of a wall | 68 (82) | 0.5651 | 0.4696 | 0.4040 |
| qy | published R26 | none | 18 (18) | 0.4822 | 0.4842 | 0.4871 |
| qy | published R26 | within 0.02 L0 of a wall | 13 (18) | 0.6338 | 0.5584 | 0.5075 |
| qy | published R26 | within 0.05 L0 of a wall | 11 (18) | 0.6558 | 0.5776 | 0.5242 |
| qy | published DVM | none | 85 (85) | 0.4470 | 0.4299 | 0.4210 |
| qy | published DVM | within 0.02 L0 of a wall | 79 (85) | 0.4194 | 0.3555 | 0.3120 |
| qy | published DVM | within 0.05 L0 of a wall | 71 (85) | 0.4305 | 0.3628 | 0.3157 |

### Published R26 and R13 markers against the published DVM line

| quantity | model | all markers: points, relative L2 | more than 0.05 L0 from a wall: points, relative L2 |
|---|---|---|---|
| ux | R26 | 19, 0.0054 | 16, 0.0066 |
| ux | R13 | 19, 0.0053 | 16, 0.0064 |
| uy | R26 | 25, 0.0079 | 20, 0.0062 |
| uy | R13 | 25, 0.0080 | 20, 0.0062 |
| qx | R26 | 16, 0.0763 | 11, 0.1690 |
| qx | R13 | 18, 0.1709 | 11, 0.6429 |
| qy | R26 | 18, 0.0680 | 11, 0.2065 |
| qy | R13 | 18, 0.4328 | 11, 0.7062 |

## A-priori closure test (DSMC, Kn = 0.1)

rho0 = 1, R T_w = 1, L0 = 1 (psi, Omega in rho0 (R T_w)^(5/2), phi in rho0 (R T_w)^2); DSMC run as sampled, lid speed 0.2098 (R T_w)^(1/2) = 5 x Yang et al.; distance from the lid in mean free paths lambda = Kn L0 = 0.1 L0; values listed x 1e3; scatter = half difference of the two half-samples. DSMC pool `DSMC_YANG_20261127/fetched_poolB`.

| moment | band (mean free paths) | cells | DSMC moment | scatter | gradient closure | scatter | closure / DSMC |
|---|---|---|---|---|---|---|---|
| psi_xyy | 0-0.25 | 4 | +4.0491 | 0.0333 | -25.0130 | 0.1905 | -6.177 |
| psi_xyy | 0.25-0.5 | 4 | -9.1426 | 0.0159 | -23.1991 | 0.3723 | +2.537 |
| psi_xyy | 0.5-1 | 8 | -15.0792 | 0.0611 | -22.0150 | 0.2705 | +1.460 |
| psi_xyy | 1-1.5 | 8 | -16.6107 | 0.0296 | -18.3824 | 0.1355 | +1.107 |
| psi_xyy | 1.5-2.5 | 16 | -13.1955 | 0.0826 | -12.1934 | 0.2678 | +0.924 |
| psi_xyy | 2.5-4 | 24 | -5.0791 | 0.0854 | -3.8651 | 0.1174 | +0.761 |
| Omega_x | 0-0.25 | 4 | +13.8459 | 0.3789 | -69.4654 | 0.1269 | -5.017 |
| Omega_x | 0.25-0.5 | 4 | -1.0848 | 0.3984 | -55.6282 | 0.1698 | +51.278 |
| Omega_x | 0.5-1 | 8 | -10.0736 | 0.3301 | -44.7689 | 1.6418 | +4.444 |
| Omega_x | 1-1.5 | 8 | -13.3042 | 0.3151 | -29.7967 | 0.6898 | +2.240 |
| Omega_x | 1.5-2.5 | 16 | -12.7597 | 0.2175 | -19.5953 | 1.1754 | +1.536 |
| Omega_x | 2.5-4 | 24 | -8.2980 | 0.1175 | -8.2846 | 0.0572 | +0.998 |
| phi_xyyy | 0-0.25 | 4 | +19.5831 | 0.0408 | +40.8849 | 0.0058 | +2.088 |
| phi_xyyy | 0.25-0.5 | 4 | +14.4389 | 0.0131 | +19.2077 | 0.0070 | +1.330 |
| phi_xyyy | 0.5-1 | 8 | +8.8990 | 0.0567 | +9.1670 | 0.0191 | +1.030 |
| phi_xyyy | 1-1.5 | 8 | +3.2689 | 0.0168 | +1.9031 | 0.0237 | +0.582 |
| phi_xyyy | 1.5-2.5 | 16 | -2.2030 | 0.0175 | -3.7766 | 0.0350 | +1.714 |
| phi_xyyy | 2.5-4 | 24 | -5.0386 | 0.0011 | -6.0503 | 0.0317 | +1.201 |
| m_xyy (R13) | 0-0.25 | 4 | -2.6243 | 0.0003 | +13.8566 | 0.0777 | -5.280 |
| m_xyy (R13) | 0.25-0.5 | 4 | +5.2095 | 0.0046 | +16.6179 | 0.0081 | +3.190 |
| m_xyy (R13) | 0.5-1 | 8 | +10.5252 | 0.0149 | +18.8505 | 0.0778 | +1.791 |
| m_xyy (R13) | 1-1.5 | 8 | +13.6098 | 0.0332 | +19.9090 | 0.1426 | +1.463 |
| m_xyy (R13) | 1.5-2.5 | 16 | +13.3836 | 0.0093 | +17.4766 | 0.0328 | +1.306 |
| m_xyy (R13) | 2.5-4 | 24 | +8.0972 | 0.0037 | +9.3756 | 0.0256 | +1.158 |
| R_xy (R13) | 0-0.25 | 4 | +33.2915 | 0.0655 | +44.0028 | 0.1595 | +1.322 |
| R_xy (R13) | 0.25-0.5 | 4 | +27.5959 | 0.0138 | +25.5347 | 0.0319 | +0.925 |
| R_xy (R13) | 0.5-1 | 8 | +20.2383 | 0.0466 | +14.2306 | 0.0600 | +0.703 |
| R_xy (R13) | 1-1.5 | 8 | +11.8469 | 0.1112 | +7.1628 | 0.2915 | +0.605 |
| R_xy (R13) | 1.5-2.5 | 16 | +2.9732 | 0.0281 | +0.1504 | 0.2338 | +0.051 |
| R_xy (R13) | 2.5-4 | 24 | -4.6796 | 0.0431 | -4.1988 | 0.1842 | +0.897 |

Curves of `fig_closure_wall_distance`: centred running mean over 7 cells for the cells more than 0.5 mean free paths (0.05 L0) from the lid, per-cell values nearer the lid; the band table above uses the per-cell values. R.m.s. half-sample scatter within 4 mean free paths of the lid (x 1e3), per cell -> as drawn: psi_xyy DSMC 0.175 -> 0.106, closure 0.497 -> 0.267; Omega_x DSMC 0.678 -> 0.411, closure 1.734 -> 1.134; phi_xyyy DSMC 0.057 -> 0.038, closure 0.152 -> 0.056. Largest change of a drawn curve by the running mean (x 1e3): psi_xyy DSMC 0.57, closure 0.94; Omega_x DSMC 1.52, closure 3.54; phi_xyyy DSMC 0.13, closure 0.51.

The same band means with the first DSMC pool (18 blocks) and with the pool used, x 1e3:

| moment | band | DSMC moment: first pool | pool used | gradient closure: first pool | pool used |
|---|---|---|---|---|---|
| psi_xyy | 0-0.25 | +4.407 ± 0.394 | +4.049 ± 0.033 | -23.679 ± 2.665 | -25.013 ± 0.191 |
| psi_xyy | 0.25-0.5 | -8.900 ± 0.419 | -9.143 ± 0.016 | -23.925 ± 0.227 | -23.199 ± 0.372 |
| psi_xyy | 0.5-1 | -15.103 ± 0.039 | -15.079 ± 0.061 | -21.972 ± 0.094 | -22.015 ± 0.271 |
| psi_xyy | 1-1.5 | -16.690 ± 0.213 | -16.611 ± 0.030 | -18.921 ± 0.255 | -18.382 ± 0.135 |
| psi_xyy | 1.5-2.5 | -13.112 ± 0.081 | -13.195 ± 0.083 | -12.052 ± 0.016 | -12.193 ± 0.268 |
| psi_xyy | 2.5-4 | -5.036 ± 0.230 | -5.079 ± 0.085 | -3.726 ± 0.162 | -3.865 ± 0.117 |
| Omega_x | 0-0.25 | +13.565 ± 0.053 | +13.846 ± 0.379 | -66.869 ± 6.639 | -69.465 ± 0.127 |
| Omega_x | 0.25-0.5 | -0.374 ± 0.051 | -1.085 ± 0.398 | -54.382 ± 1.095 | -55.628 ± 0.170 |
| Omega_x | 0.5-1 | -9.128 ± 0.431 | -10.074 ± 0.330 | -44.361 ± 1.072 | -44.769 ± 1.642 |
| Omega_x | 1-1.5 | -14.001 ± 0.767 | -13.304 ± 0.315 | -32.478 ± 0.008 | -29.797 ± 0.690 |
| Omega_x | 1.5-2.5 | -12.372 ± 0.015 | -12.760 ± 0.218 | -18.254 ± 0.064 | -19.595 ± 1.175 |
| Omega_x | 2.5-4 | -8.304 ± 0.003 | -8.298 ± 0.118 | -8.385 ± 0.024 | -8.285 ± 0.057 |
| phi_xyyy | 0-0.25 | +19.516 ± 0.037 | +19.583 ± 0.041 | +40.471 ± 0.094 | +40.885 ± 0.006 |
| phi_xyyy | 0.25-0.5 | +14.394 ± 0.142 | +14.439 ± 0.013 | +19.087 ± 0.019 | +19.208 ± 0.007 |
| phi_xyyy | 0.5-1 | +8.880 ± 0.010 | +8.899 ± 0.057 | +9.333 ± 0.046 | +9.167 ± 0.019 |
| phi_xyyy | 1-1.5 | +3.306 ± 0.007 | +3.269 ± 0.017 | +1.900 ± 0.124 | +1.903 ± 0.024 |
| phi_xyyy | 1.5-2.5 | -2.141 ± 0.040 | -2.203 ± 0.017 | -3.798 ± 0.266 | -3.777 ± 0.035 |
| phi_xyyy | 2.5-4 | -5.007 ± 0.012 | -5.039 ± 0.001 | -6.011 ± 0.106 | -6.050 ± 0.032 |

Cell next to the lid (0.0313 mean free paths): psi_xyy DSMC +13.89, closure -24.89; Omega_x DSMC +24.89, closure -74.72; phi_xyyy DSMC +22.05, closure +51.68 (x 1e3).

First change of sign counted from the lid (mean free paths): psi_xyy DSMC 0.159, closure 4.023; Omega_x DSMC 0.363, closure 5.552; phi_xyyy DSMC 1.626, closure 1.448.

Sensitivity of the closure band means (x 1e3) to the numerical differentiation:

| variant | moment | 0-0.25 | 0.25-0.5 | 0.5-1 | 1-1.5 | 1.5-2.5 | 2.5-4 |
|---|---|---|---|---|---|---|---|
| as source script (3-cell mean, one-sided first-order difference in the wall cell) | psi_xyy | -25.01 | -23.20 | -22.02 | -18.38 | -12.19 | -3.87 |
| as source script (3-cell mean, one-sided first-order difference in the wall cell) | Omega_x | -69.47 | -55.63 | -44.77 | -29.80 | -19.60 | -8.28 |
| as source script (3-cell mean, one-sided first-order difference in the wall cell) | phi_xyyy | +40.88 | +19.21 | +9.17 | +1.90 | -3.78 | -6.05 |
| no 3-cell mean | psi_xyy | -24.97 | -23.24 | -22.10 | -18.39 | -12.15 | -3.87 |
| no 3-cell mean | Omega_x | -69.31 | -55.76 | -45.05 | -29.83 | -19.45 | -8.31 |
| no 3-cell mean | phi_xyyy | +41.99 | +19.04 | +9.15 | +1.87 | -3.78 | -6.05 |
| 3-cell mean, second-order one-sided difference in the wall cell | psi_xyy | -25.11 | -23.20 | -22.02 | -18.38 | -12.19 | -3.87 |
| 3-cell mean, second-order one-sided difference in the wall cell | Omega_x | -69.79 | -55.63 | -44.77 | -29.80 | -19.60 | -8.28 |
| 3-cell mean, second-order one-sided difference in the wall cell | phi_xyyy | +42.07 | +19.21 | +9.17 | +1.90 | -3.78 | -6.05 |
| strip of 4 cells | psi_xyy | -24.38 | -23.69 | -21.89 | -18.23 | -12.08 | -3.94 |
| strip of 4 cells | Omega_x | -67.99 | -59.80 | -48.17 | -29.58 | -19.37 | -8.26 |
| strip of 4 cells | phi_xyyy | +40.76 | +19.28 | +9.19 | +2.02 | -3.72 | -6.09 |
| strip of 16 cells | psi_xyy | -25.39 | -23.67 | -22.09 | -18.47 | -12.32 | -3.58 |
| strip of 16 cells | Omega_x | -69.47 | -55.33 | -43.79 | -31.22 | -20.45 | -9.19 |
| strip of 16 cells | phi_xyyy | +41.05 | +19.19 | +9.10 | +1.76 | -3.91 | -5.99 |

## Tangential heat flux over shear stress at the middle of the lid

| case | grid | present q_x/(sigma_xy (RT)^(1/2)) | published DVM q_x / present sigma_xy | present / published DVM |
|---|---|---|---|---|
| Kn0.1 | 25 x 25 | 0.0145 | 0.1688 | 0.0857 |
| Kn0.1 | 34 x 34 | 0.0130 | 0.1686 | 0.0773 |
| Kn0.1 | 48 x 48 | 0.0126 | 0.1687 | 0.0745 |
| Kn0.1 | 64 x 64 | 0.0123 | 0.1688 | 0.0727 |
| Kn0.01 | 25 x 25 | 0.1538 | 0.2176 | 0.7066 |
| Kn0.01 | 29 x 29 | 0.1470 | 0.2180 | 0.6741 |
| Kn0.01 | 34 x 34 | 0.1408 | 0.2175 | 0.6474 |
| Kn0.01 | 40 x 40 | 0.1358 | 0.2179 | 0.6231 |
| Kn0.01 | 48 x 48 | 0.1312 | 0.2182 | 0.6014 |
| Kn0.01 | 56 x 56 | 0.1281 | 0.2184 | 0.5867 |
| Kn0.01 | 64 x 64 | 0.1259 | 0.2185 | 0.5763 |
| Kn0.01 | 76 x 76 | 0.1236 | 0.2185 | 0.5655 |
| Kn0.01 | 90 x 90 | 0.1218 | 0.2186 | 0.5570 |

Exact linear Couette solution of the R26 equations, |q_x(wall)|/(sigma_xy (RT)^(1/2)): Kn0.1: 0.12346, Kn0.05: 0.12379, Kn0.01: 0.12379.

## Agreement with the stored prototype numbers (same definitions)

```
{
 "NUMBERS_KN001.json": {
  "max_abs_diff_present_vs_R26": 0.0,
  "max_abs_diff_present_vs_DVM_prototype_definition": 0.0,
  "max_abs_diff_successive_L2_change": 0.0
 },
 "YANG_GRID_FINAL.json": {
  "max_abs_diff_present_vs_R26_legacy_markers": 0.0,
  "max_abs_diff_successive_change": 0.0
 },
 "DSMC_CLOSURE_VS_WALL_DISTANCE.json (first DSMC pool)": {
  "max_abs_diff_profiles": 0.0,
  "max_abs_diff_band_table": 0.0
 },
 "YANG_REFS.json (first DSMC pool)": {
  "max_abs_diff_L2_against_DSMC_and_scatter": 0.0
 }
}
```
