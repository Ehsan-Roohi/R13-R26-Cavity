"""Numbers of the cavity validation (appendix): lid-driven cavity of Yang, Tang & Yang, Appl. Sci. 9, 2733 (2019), Kn = 0.1 (their fig. 7) and
Kn = 0.01 (their fig. 5); present R26 solutions, present DSMC (Kn = 0.1) and the a-priori closure test.  Everything is recomputed from the stored
data; no solver is run.  The four figure scripts of this folder import the loaders of this module, so figures and numbers use the same data.

    python -B NUMBERS_CAVITY.py      ->  NUMBERS_CAVITY.json, NUMBERS_CAVITY.md   (this folder)

Units of the profiles (as Yang et al.): u/(2RT0)^(1/2), q/[rho0 (2RT0)^(3/2)]; coordinate centred on the cavity, -0.5 ... 0.5 (lid at y = +0.5,
moving in +x).  The present R26 states are stored with rho0 = 1, RT0 = 1: velocities are divided by sqrt(2), heat fluxes by 2 sqrt(2).

Definitions (the same as YANG_GRID_20261126/fig_yang_grid_final.py unless stated):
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
  numbers        every number (L2 differences, nearest-cell values, scatter, band table) uses the per-cell DSMC values.  Drawing only: the DSMC
                 line of the heat-flux figure and the curves of the closure figure get a centred running mean along the centreline
                 (FIGURE_RUNNING_MEAN_CELLS and CLOSURE_FIGURE_RUNNING_MEAN_CELLS cells; the widths used are stated with the tables below) for
                 the cells more than FIGURE_KEEP = 0.05 L0 from both walls; the cells nearer a wall are drawn as they are.
"""
import csv, hashlib, itertools, json, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MIN = ROOT / 'PAPERS_AUDIT_20261127' / 'mining'; F5 = ROOT / 'YANG_KN001_20261128' / 'fig5'
GF = ROOT / 'YANG_GRID_20261126' / 'fetched'; KF = ROOT / 'YANG_KN001_20261128' / 'fetched'
DS = ROOT / 'DSMC_YANG_20261127' / 'fetched_poolB'            # DSMC pool used (57 blocks, 1.14e6 samples per cell)
DS_FIRST = ROOT / 'DSMC_YANG_20261127' / 'fetched'            # first pool (18 blocks, 3.6e5 samples per cell): checks against the prototype numbers only
FIGURE_RUNNING_MEAN_CELLS = 7                                 # DSMC line of the heat-flux figure: centred running mean along the centreline (cells of L0/160)
FIGURE_KEEP = 0.05                                            # ... applied only to the cells more than this distance (L0) from both walls
CLOSURE_FIGURE_RUNNING_MEAN_CELLS = 7                         # the same for the curves of the closure figure (0: per-cell values are drawn)
PUBLISHED = {0.1: dict(figure='fig. 7', dvm=MIN / 'yang2019_fig7_dvm_vector.csv', r26=MIN / 'yang2019_fig7_r26_vector_direct.csv', r13=MIN / 'yang2019_fig7_r13_vector.csv',
                       report=MIN / 'yang_fig7_vector_report.json'),
             0.01: dict(figure='fig. 5', dvm=F5 / 'yang2019_fig5_dvm_vector.csv', r26=F5 / 'yang2019_fig5_r26_vector.csv', r13=F5 / 'yang2019_fig5_r13_vector.csv',
                        report=F5 / 'yang_fig5_vector_report.json')}
PRESENT = {0.1: {25: GF / 'YANG_LEVEL_N025.npz', 34: GF / 'YANG_LEVEL_N034.npz', 48: GF / 'YANG_LEVEL_N048.npz', 64: GF / 'YANG_N064_it140.npz'},
           0.01: {n: KF / ('LEVEL_%02d_N%03d_Kn0p01000.npz' % (lev, n)) for lev, n in zip(range(7, 16), (25, 29, 34, 40, 48, 56, 64, 76, 90))}}
LEGACY_R26_CSV = Path('<local>/yang_reference/yang2019_fig7_r26_vector.csv')   # marker file used on 27 Nov
INDEX = {'ux': 1, 'uy': 2, 'qx': 4, 'qy': 5}                  # STATE_ORDER of the R26 solver: rho, vx, vy, theta, qx, qy, sigma_xx, sigma_xy, ...
DIV = {'ux': np.sqrt(2.0), 'uy': np.sqrt(2.0), 'qx': 2.0 * np.sqrt(2.0), 'qy': 2.0 * np.sqrt(2.0)}
QS = ('ux', 'uy', 'qx', 'qy')
WALLS = {'lid': ('qx', +1), 'floor': ('qx', -1), 'left': ('qy', -1), 'right': ('qy', +1)}      # wall: (quantity, sign of the centred coordinate at the wall)
LID_FACTOR = 5.0                                              # lid speed of the DSMC run / lid speed of Yang et al. (DSMC_YANG_20261127/make_packet.py)
PDF_STEP_PT = 0.06                                            # coordinate lattice of the publisher PDF (1/1200 in), checked on the path dump of page 11
BANDS = [(0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0)]
CLOSURE_NAMES = ['psi_xyy', 'Omega_x', 'phi_xyyy', 'm_xyy (R13)', 'R_xy (R13)']
l2 = lambda a, b: float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b))
_cache = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''): h.update(blk)
    return h.hexdigest()


def scripts_at_7pt(label_size=9.0):
    """Figure scripts, after style.apply(): sub- and superscripts of the axis labels at 7 pt.  matplotlib sets them at 0.7 of the label size (6.3 pt for
    the 9-pt labels of style.py); the rule of this folder is lettering of 7 pt or more.  The factor is a module constant of matplotlib's mathtext
    layout (not an rc parameter); if a later matplotlib has no such constant, nothing is changed."""
    try:
        import matplotlib._mathtext as mt
        if hasattr(mt, 'SHRINK_FACTOR') and label_size * mt.SHRINK_FACTOR < 7.0: mt.SHRINK_FACTOR = 7.0 / float(label_size)
    except Exception:
        pass


# ---------------------------------------------------------------------------------------------------------------- published curves
def read_curves(path, value_key='value'):
    """{quantity: (coordinate, value)} in file order, which is increasing coordinate (asserted); nothing is dropped or sorted."""
    d = {q: [] for q in QS}
    with open(path, newline='', encoding='utf8') as f:
        for row in csv.DictReader(f): d[row['quantity']].append((float(row['coordinate_over_L0']), float(row[value_key])))
    out = {}
    for q, v in d.items():
        a = np.array(v); assert a.ndim == 2 and (np.diff(a[:, 0]) > 0).all(), (path, q); out[q] = (a[:, 0], a[:, 1])
    return out


def published(kn):
    """{'dvm' | 'r26' | 'r13': {quantity: (coordinate, value)}} of Yang et al. (vector data of the publisher PDF)."""
    if ('pub', kn) not in _cache: _cache['pub', kn] = {k: read_curves(PUBLISHED[kn][k]) for k in ('dvm', 'r26', 'r13')}
    return _cache['pub', kn]


def pdf_resolution(kn):
    """Resolution of the published values: one step of the PDF coordinate lattice (0.06 pt) in data units, per panel, from the axis-tick calibration
    stored in the extraction reports.  {quantity: (step of the value, step of the coordinate)}"""
    rep = json.loads(PUBLISHED[kn]['report'].read_text())['panels']; out = {}
    for p in rep.values():
        if 'data_per_pt' in p: per = dict(horizontal=abs(p['data_per_pt']['horizontal']), vertical=abs(p['data_per_pt']['vertical']))
        else:
            per = {}
            for ax in ('horizontal', 'vertical'):
                t = np.array(p['major_ticks_pt_to_label'][ax]); per[ax] = abs(float(np.polyfit(t[:, 0], t[:, 1], 1)[0]))
        value_axis = 'horizontal' if p['coordinate'].startswith('y') else 'vertical'      # panels (a), (c) are drawn with the coordinate y/L0 upwards
        coord_axis = 'vertical' if value_axis == 'horizontal' else 'horizontal'
        out[p['quantity']] = (PDF_STEP_PT * per[value_axis], PDF_STEP_PT * per[coord_axis])
    return out


# ---------------------------------------------------------------------------------------------------------------- present R26
def state(kn, n):
    """(state [ny, nx, 17], x, y, largest |scaled residual|) of the present R26 solution on the n x n grid."""
    if ('S', kn, n) not in _cache:
        with np.load(PRESENT[kn][n], allow_pickle=False) as z:
            assert abs(float(z['kn']) - kn) < 1e-12 and z['state'].shape == (n, n, 17), PRESENT[kn][n]
            _cache['S', kn, n] = (z['state'].astype(float), z['x'].astype(float), z['y'].astype(float), float(np.abs(z['residual']).max()))
    return _cache['S', kn, n]


def profile(S, q, coord):
    """Centreline profile in the units of Yang et al. at centred coordinates coord (clipped to the cavity), as fig_yang_grid_final.py."""
    a, x, y = S[:3]; c = np.clip(np.asarray(coord, float) + 0.5, 0.0, 1.0)
    pts = np.column_stack((c, np.full_like(c, 0.5))) if q in ('ux', 'qx') else np.column_stack((np.full_like(c, 0.5), c))
    return RegularGridInterpolator((y, x), a[..., INDEX[q]], bounds_error=True)(pts) / DIV[q]


def nodes(S, q):
    """Centred node coordinates along the centreline of quantity q; the bilinear profile is piecewise linear between them."""
    return (S[2] if q in ('ux', 'qx') else S[1]) - 0.5


# ---------------------------------------------------------------------------------------------------------------- present DSMC
def _dsmc_raw(pool=None):
    """(all blocks, even half, other half, info) of the lab-frame moments of a DSMC pool; block counts and file hashes from its POOL2.json"""
    pool = DS if pool is None else pool
    if ('raw', pool) not in _cache:
        info = json.loads((pool / 'POOL2.json').read_text())['KN010']; na, ne = info['blocks_all'], info['blocks_even']; assert 0 < ne < na
        for name in ('KN010_LAB56_ALL.npy', 'KN010_LAB56_EVEN.npy'): assert sha256(pool / name) == info['files'][name]['sha256'], (pool, name)
        A = np.load(pool / 'KN010_LAB56_ALL.npy').astype(float); E = np.load(pool / 'KN010_LAB56_EVEN.npy').astype(float)
        assert A.shape == (56, 160, 160) == E.shape and abs(E[0].mean() / A[0].mean() - 1) < 1e-9          # both files hold block means
        _cache['raw', pool] = (A, E, (na * A - ne * E) / (na - ne), info)                                    # all, even half, other half
    return _cache['raw', pool]


def _lab56():
    if str(ROOT / 'QPARTS_FIG_20261127') not in sys.path: sys.path.insert(0, str(ROOT / 'QPARTS_FIG_20261127'))
    import lab56_fields
    return lab56_fields


def dsmc_profiles(pool=None):
    """({quantity: (cell-centre coordinate, mean, half-sample scatter)}, info) in the units of Yang et al., per cell (nothing smoothed); exactly the
    reduction of YANG_GRID_20261126/fig_yang_with_refs.py and YANG_CLOSURE_ID_20261128/cavity/score_variants.py."""
    pool = DS if pool is None else pool
    if ('dsmc', pool) not in _cache:
        A, E, O, info = _dsmc_raw(pool); LF = _lab56()
        col = lambda a: a[:, 76:84].mean(axis=1); row = lambda a: a[76:84, :].mean(axis=0); anti = lambda a: .5 * (a - a[::-1])

        def prof(lab):
            f = LF.fields_from_lab(lab); u, v, qx, qy = f['v'][..., 0], f['v'][..., 1], f['q'][..., 0], f['q'][..., 1]
            return dict(ux=col(u) / DIV['ux'] / LID_FACTOR, qx=col(qx) / DIV['qx'] / LID_FACTOR, uy=anti(row(v)) / DIV['uy'] / LID_FACTOR, qy=anti(row(qy)) / DIV['qy'] / LID_FACTOR)
        pa, pe, po = prof(A), prof(E), prof(O); xc = (np.arange(160) + .5) / 160 - .5
        _cache['dsmc', pool] = ({q: (xc, pa[q], .5 * np.abs(pe[q] - po[q])) for q in QS},
                                dict(pool=str(pool.relative_to(ROOT)).replace('\\', '/'), cells='160 x 160', blocks_all=info['blocks_all'], blocks_even_half=info['blocks_even'],
                                     blocks_other_half=info['blocks_all'] - info['blocks_even'], runs=info['runs'], samples_per_cell=info['samples_per_cell'], lid_speed_over_Yang=LID_FACTOR,
                                     lid_speed_over_sqrt_RTw=LID_FACTOR * 10.0 / (208.0 * 273.0) ** .5, strip_cells=8))
        _cache['dsmc_halves', pool] = (pe, po)
    return _cache['dsmc', pool]


def running_mean_away_from_walls(v, cells, keep=FIGURE_KEEP):
    """For drawing only.  v: values in the 160 cells along a centreline.  The cells whose centre is more than `keep` (L0) from both walls are replaced by the
    centred running mean over `cells` cells (odd); the cells within `keep` of a wall are returned unchanged, so the wall layer is not smeared.  cells < 2: copy."""
    v = np.asarray(v, float); out = v.copy(); n = len(v)
    if cells < 2: return out
    assert cells % 2 == 1; h = cells // 2; xc = (np.arange(n) + .5) / n - .5
    for i in np.flatnonzero((0.5 - np.abs(xc)) > keep): out[i] = v[i - h:i + h + 1].mean()
    return out


def dsmc_profiles_for_figure(cells=None):
    """{quantity: (cell-centre coordinate, mean, half-sample scatter)} as drawn in the heat-flux figure: mean and the two half-sample profiles processed with
    running_mean_away_from_walls (the scatter is half the difference of the processed half-sample profiles)."""
    cells = FIGURE_RUNNING_MEAN_CELLS if cells is None else cells; D = dsmc_profiles()[0]; pe, po = _cache['dsmc_halves', DS]; f = lambda v: running_mean_away_from_walls(v, cells)
    return {q: (D[q][0], f(D[q][1]), .5 * np.abs(f(pe[q]) - f(po[q]))) for q in QS}


# ---------------------------------------------------------------------------------------------------------------- a-priori closure test
def closure_test(smooth=True, edge_order=1, strip=(76, 84), pool=None):
    """DSMC moments psi_xyy, Omega_x, phi_xyyy (and m_xyy, R_xy) on the vertical centreline against their gradient closures evaluated from the DSMC
    fields; the evaluation of YANG_CLOSURE_ID_20261128/dsmc_closure_vs_wall_distance.py (defaults reproduce it):
       psi_ijk = -(27 mu/(7 Y1)) d(R_<ij/rho)/dx_k>,  Omega_i = -(7/3) mu d(Delta/rho)/dx_i - 4 mu d(R_ij/rho)/dx_j,  phi_ijkl = -(4 mu/C1) d(m_<ijk/rho)/dx_l>,
       m_ijk = -2 mu d(sigma_<ij/rho)/dx_k>,  R_ij = -(24/5) mu d(q_<i/rho)/dx_j>      (linear parts; Gu & Emerson 2009, eqs (23), (26) and the R13 closures)
    Units rho0 = 1, R T_w = 1, L0 = 1, at the lid speed of the DSMC run (not scaled); mu = Kn sqrt(2/pi) theta, Kn = 0.1, C1 = 2.097, Y1 = 1.698; mean free
    path = Kn L0.  Mean over the strip of 8 cells about the centreline; d/dy: central differences (one-sided in the wall cells) of the strip means after a
    3-cell running mean (wall cells unchanged) if smooth; d/dx: difference of the two neighbouring strips of the same width.
    Returns dict(d = distance from the lid in mean free paths (160 cells), names -> dict(dsmc, closure, dsmc_scatter, closure_scatter, bands,
    halves = the four per-cell profiles of the two half-samples))."""
    pool = DS if pool is None else pool; key = ('closure', smooth, edge_order, strip, pool)
    if key in _cache: return _cache[key]
    A, E, O, info = _dsmc_raw(pool); LF = _lab56(); ex = LF.ex
    src = str(ROOT / 'YANG_SENS_20261127' / 'VAB' / 'source')
    if src not in sys.path: sys.path.insert(0, src)
    from r26_tensor_closures import stf2_project, stf3_project, stf4_project
    Kn, C1, Y1 = 0.1, 2.097, 1.698; h = 1.0 / 160; I3 = np.eye(3); X, Y = 0, 1; lo, hi = strip; w = hi - lo
    col = lambda a, l=lo, u=hi: a[:, l:u].mean(axis=1)

    def sm(v):
        if not smooth: return v
        s = v.copy(); s[1:-1] = (v[:-2] + v[1:-1] + v[2:]) / 3; return s

    def grad(a):                                              # (160, 3, ...), derivative index first; d/dz = 0
        gy = np.gradient(sm(col(a)), h, axis=0, edge_order=edge_order); gx = (col(a, hi, hi + w) - col(a, lo - w, lo)) / (2 * w * h)
        return np.stack([gx, gy, np.zeros_like(gx)], axis=1)

    def evaluate(lab):
        lab = lab / np.mean(lab[0]); r, u, C = LF.central(lab, maxdeg=5); sh = r.shape
        C2 = np.empty(sh + (3, 3)); C3 = np.empty(sh + (3, 3, 3)); C4 = np.empty(sh + (3, 3, 3, 3)); B = np.empty(sh + (3, 3)); A5 = np.empty(sh + (3, 3, 3))
        for i, j in itertools.product(range(3), repeat=2):
            C2[..., i, j] = C[ex((i, j))]; B[..., i, j] = sum(C[ex((i, j, k, k))] for k in range(3))
        for i, j, k in itertools.product(range(3), repeat=3):
            C3[..., i, j, k] = C[ex((i, j, k))]; A5[..., i, j, k] = sum(C[ex((i, j, k, l, l))] for l in range(3))
        for i, j, k, l in itertools.product(range(3), repeat=4): C4[..., i, j, k, l] = C[ex((i, j, k, l))]
        theta = np.trace(C2, axis1=-2, axis2=-1) / (3 * r); sigma = C2 - (r * theta)[..., None, None] * I3; q = .5 * np.einsum('...ikk->...i', C3)
        m = C3 - .4 * (np.einsum('...i,jk->...ijk', q, I3) + np.einsum('...j,ik->...ijk', q, I3) + np.einsum('...k,ij->...ijk', q, I3))
        trB = np.trace(B, axis1=-2, axis2=-1); R = B - (trB / 3)[..., None, None] * I3 - 7 * theta[..., None, None] * sigma; Delta = trB - 15 * r * theta ** 2
        A1 = np.einsum('...ikk->...i', A5); Atf = A5 - .2 * (np.einsum('...i,jk->...ijk', A1, I3) + np.einsum('...j,ik->...ijk', A1, I3) + np.einsum('...k,ij->...ijk', A1, I3))
        psi = Atf - 9 * theta[..., None, None, None] * m; Om = A1 - 28 * theta[..., None] * q; phi = stf4_project(C4)
        for t, sub in ((m, '...iik->...k'), (psi, '...iik->...k'), (R, '...ii->...'), (sigma, '...ii->...'), (phi, '...iikl->...kl')):
            assert np.abs(np.einsum(sub, t)).max() < 1e-9      # the tensors are trace free
        mu = col(Kn * np.sqrt(2 / np.pi) * theta)
        gR = grad(R / r[..., None, None]); gm = grad(m / r[..., None, None, None]); gD = grad(Delta / r); gs = grad(sigma / r[..., None, None]); gq = grad(q / r[..., None])
        psi_c = -(27 / (7 * Y1)) * mu[:, None, None, None] * stf3_project(np.einsum('ydij->yijd', gR))
        Om_c = -(7 / 3) * mu[:, None] * gD - 4 * mu[:, None] * np.einsum('yjij->yi', gR)
        phi_c = -(4 / C1) * mu[:, None, None, None, None] * stf4_project(np.einsum('ydijk->yijkd', gm))
        m_c = -2 * mu[:, None, None, None] * stf3_project(np.einsum('ydij->yijd', gs))
        R_c = -(24 / 5) * mu[:, None, None] * stf2_project(np.einsum('ydi->yid', gq))
        return {'psi_xyy': (col(psi[..., X, Y, Y]), psi_c[:, X, Y, Y]), 'Omega_x': (col(Om[..., X]), Om_c[:, X]), 'phi_xyyy': (col(phi[..., X, Y, Y, Y]), phi_c[:, X, Y, Y, Y]),
                'm_xyy (R13)': (col(m[..., X, Y, Y]), m_c[:, X, Y, Y]), 'R_xy (R13)': (col(R[..., X, Y]), R_c[:, X, Y])}

    Ev = {k: evaluate(v) for k, v in (('all', A), ('even', E), ('odd', O))}
    y = (np.arange(160) + .5) / 160; d = (1.0 - y) / Kn; out = dict(d=d)
    for n in CLOSURE_NAMES:
        a, c = Ev['all'][n]; se = .5 * np.abs(Ev['even'][n][0] - Ev['odd'][n][0]); sc = .5 * np.abs(Ev['even'][n][1] - Ev['odd'][n][1]); bands = []
        for lo_, hi_ in BANDS:
            s = (d >= lo_) & (d < hi_); A_, C_ = float(a[s].mean()), float(c[s].mean())
            bands.append(dict(lo=lo_, hi=hi_, cells=int(s.sum()), dsmc=A_, closure=C_, closure_over_dsmc=C_ / A_,
                              dsmc_scatter=float(.5 * abs(Ev['even'][n][0][s].mean() - Ev['odd'][n][0][s].mean())),
                              closure_scatter=float(.5 * abs(Ev['even'][n][1][s].mean() - Ev['odd'][n][1][s].mean()))))
        out[n] = dict(dsmc=a, closure=c, dsmc_scatter=se, closure_scatter=sc, bands=bands,
                      halves=dict(dsmc=(Ev['even'][n][0], Ev['odd'][n][0]), closure=(Ev['even'][n][1], Ev['odd'][n][1])))
    _cache[key] = out
    return out


def closure_for_figure(cells=None):
    """(distance from the lid in mean free paths, {name: dict(dsmc, closure, dsmc_scatter, closure_scatter)}) as drawn in the closure figure: with
    cells = CLOSURE_FIGURE_RUNNING_MEAN_CELLS > 1 the curves and the half-sample profiles get running_mean_away_from_walls (cells more than 0.05 L0 = 0.5 mean
    free paths from the lid); with 0 the per-cell values of closure_test are returned."""
    cells = CLOSURE_FIGURE_RUNNING_MEAN_CELLS if cells is None else cells; C = closure_test(); f = lambda v: running_mean_away_from_walls(v, cells); out = {}
    for n in CLOSURE_NAMES:
        H = C[n]['halves']
        out[n] = dict(dsmc=f(C[n]['dsmc']), closure=f(C[n]['closure']), dsmc_scatter=.5 * np.abs(f(H['dsmc'][0]) - f(H['dsmc'][1])), closure_scatter=.5 * np.abs(f(H['closure'][0]) - f(H['closure'][1])))
    return C['d'], out


# ---------------------------------------------------------------------------------------------------------------- numbers
def near_wall_published(kn, count=4):
    """The `count` published markers nearest each wall (R26 and R13) against the published DVM line: DVM interpolated linearly at the marker coordinate, and
    the DVM vertex of the same node (nearest vertex; the three data sets of Yang et al. share their near-wall nodes).  Values x 1e4."""
    P = published(kn); res = pdf_resolution(kn); out = {}
    for wall, (q, sgn) in WALLS.items():
        cd, vd = P['dvm'][q]; rank = np.empty(len(cd), int); rank[np.argsort(0.5 - sgn * cd)] = np.arange(len(cd))      # vertex index counted from the wall
        iw = int(np.argmin(0.5 - sgn * cd))
        rec = dict(quantity=q, wall_coordinate=0.5 * sgn, dvm_wall_vertex=dict(coordinate=float(cd[iw]), value_x1e4=float(1e4 * vd[iw])),
                   resolution_value_x1e4=float(1e4 * res[q][0]), resolution_coordinate=float(res[q][1]))
        for k in ('r26', 'r13'):
            c, v = P[k][q]; rows = []
            for i in np.argsort(0.5 - sgn * c)[:count]:
                j = int(np.argmin(np.abs(cd - c[i]))); di = float(np.interp(c[i], cd, vd))
                rows.append(dict(coordinate=float(c[i]), distance_from_wall=float(0.5 - sgn * c[i]), is_wall_node=bool(abs(0.5 - sgn * c[i]) < 1e-3), value_x1e4=float(1e4 * v[i]),
                                 dvm_interpolated_x1e4=1e4 * di, relative_difference_interpolated=float(v[i] / di - 1),
                                 dvm_vertex_index_from_wall=int(rank[j]), dvm_vertex_coordinate=float(cd[j]), dvm_vertex_x1e4=float(1e4 * vd[j]),
                                 relative_difference_vertex=float(v[i] / vd[j] - 1), same_node=bool(abs(cd[j] - c[i]) < 1e-3)))
            rec[k] = rows
        out[wall] = rec
    return out


def wall_value(S, wall):
    q, sgn = WALLS[wall]
    return float(1e4 * profile(S, q, np.array([0.5 * sgn]))[0])


def wall_value_extrapolation(kn):
    """Diagnostic only: the present wall values against the size h1 of the wall cell (stretched grids), extrapolated to h1 = 0 with the straight line
    through the two finest grids and with the parabola through the three finest grids."""
    grids = sorted(PRESENT[kn]); h1 = np.array([state(kn, n)[1][1] - state(kn, n)[1][0] for n in grids]); out = dict(wall_cell_size={str(n): float(h) for n, h in zip(grids, h1)})
    for wall in WALLS:
        v = np.array([wall_value(state(kn, n), wall) for n in grids])
        out[wall] = dict(slope_between_successive_grids={'%d->%d' % (grids[i], grids[i + 1]): float((v[i + 1] - v[i]) / (h1[i + 1] - h1[i])) for i in range(len(grids) - 1)},
                         linear_two_finest_x1e4=float(np.polyval(np.polyfit(h1[-2:], v[-2:], 1), 0.0)), quadratic_three_finest_x1e4=float(np.polyval(np.polyfit(h1[-3:], v[-3:], 2), 0.0)),
                         finest_grid_x1e4=float(v[-1]))
    return out


def first_sign_change(d, v):
    """distance of the first change of sign of v counted from the wall (d decreasing with the index), linear interpolation between the two cells; None if none"""
    for j in range(len(v) - 1, 0, -1):
        if v[j] * v[j - 1] < 0: return float(d[j] + (d[j - 1] - d[j]) * v[j] / (v[j] - v[j - 1]))
    return None


def l2_table(kn):
    P = published(kn); grids = sorted(PRESENT[kn]); out = {}
    for q in QS:
        cr, vr = P['r26'][q]; cd, vd = P['dvm'][q]; c3, v3 = P['r13'][q]; inb = (cd >= -.5) & (cd <= .5)
        out[q] = dict(
            present_vs_published_R26={str(n): l2(profile(state(kn, n), q, cr), vr) for n in grids},
            present_vs_published_DVM={str(n): l2(profile(state(kn, n), q, cd), vd) for n in grids},
            present_vs_published_DVM_at_R26_marker_coordinates={str(n): l2(profile(state(kn, n), q, cr), np.interp(cr, cd, vd)) for n in grids},
            published_R26_vs_DVM=l2(vr, np.interp(cr, cd, vd)), published_R13_vs_DVM=l2(v3, np.interp(c3, cd, vd)),
            points=dict(R26_markers=int(len(cr)), R13_markers=int(len(c3)), DVM_vertices=int(len(cd)), DVM_vertices_beyond_0p5=int((~inb).sum())),
            prototype_definition_DVM_wall_vertices_beyond_0p5_dropped=dict(
                present_vs_published_DVM={str(n): l2(profile(state(kn, n), q, cd[inb]), vd[inb]) for n in grids},
                published_R26_vs_DVM=l2(vr, np.interp(cr, cd[inb], vd[inb])), published_R13_vs_DVM=l2(v3, np.interp(c3, cd[inb], vd[inb]))))
    return out


def grid_change(kn):
    grids = sorted(PRESENT[kn]); s = np.linspace(-0.5, 0.5, 401); out = {}
    for q in QS:
        Pr = [profile(state(kn, n), q, s) for n in grids]; rng = float(Pr[-1].max() - Pr[-1].min())
        out[q] = dict(max_change_over_finest_range={'%d->%d' % (grids[i], grids[i + 1]): float(np.abs(Pr[i + 1] - Pr[i]).max() / rng) for i in range(len(grids) - 1)},
                      relative_L2_change={'%d->%d' % (grids[i], grids[i + 1]): l2(Pr[i], Pr[i + 1]) for i in range(len(grids) - 1)},
                      finest_grid_range=rng)
    for wall in WALLS:
        v = [wall_value(state(kn, n), wall) for n in grids]
        out.setdefault('wall_value_relative_change', {})[wall] = {'%d->%d' % (grids[i], grids[i + 1]): float(v[i + 1] / v[i] - 1) for i in range(len(grids) - 1)}
    return out


def near_wall_split(kn, reference='r26'):
    """Share of the squared difference (present R26 minus published curve, at the published points) that lies within 0.1 L0 of a wall, and the relative L2
    difference over the near-wall points and over the remaining points separately."""
    P = published(kn); out = {}
    for q in QS:
        c, v = P[reference][q]; near = np.abs(c) > 0.4; out[q] = dict(points=int(len(c)), points_near_wall=int(near.sum()))
        for n in sorted(PRESENT[kn]):
            e = profile(state(kn, n), q, c) - v
            out[q][str(n)] = dict(share_of_squared_difference_near_wall=float((e[near] ** 2).sum() / (e ** 2).sum()), relative_L2_all=float(np.linalg.norm(e) / np.linalg.norm(v)),
                                  relative_L2_interior=float(np.linalg.norm(e[~near]) / np.linalg.norm(v[~near])), relative_L2_near_wall=float(np.linalg.norm(e[near]) / np.linalg.norm(v[near])))
    return out


def keep(c, d):
    """points more than d (in L0) from both walls met by the centreline; d = None keeps every point"""
    return np.ones(len(c), bool) if d is None else (0.5 - np.abs(c)) > d


def heat_flux_L2_by_wall_exclusion(kn, exclusions, with_dsmc=False):
    """Relative L2 difference of the present R26 heat flux from the published R26 markers, the published DVM line (evaluated at its own vertices) and, at
    Kn = 0.1, the present DSMC (cell centres), over all points and over the points more than d from a wall, with the number of points kept."""
    P = published(kn); grids = sorted(PRESENT[kn]); out = {}
    for q in ('qx', 'qy'):
        refs = {'published_R26': P['r26'][q], 'published_DVM': P['dvm'][q]}
        if with_dsmc: refs['present_DSMC'] = dsmc_profiles()[0][q][:2]
        out[q] = {}
        for name, (c, v) in refs.items():
            out[q][name] = {}
            for d in exclusions:
                s = keep(c, d)
                out[q][name]['all_points' if d is None else 'excluding_within_%g_L0_of_a_wall' % d] = dict(
                    points_kept=int(s.sum()), points_all=int(len(c)), **{str(n): l2(profile(state(kn, n), q, c[s]), v[s]) for n in grids})
    return out


def published_models_vs_DVM_by_wall_exclusion(kn, exclusions=(None, 0.05)):
    """Relative L2 difference of the published R26 (and R13) markers from the published DVM line interpolated at the marker coordinates, over all markers and
    over the markers more than d from a wall."""
    P = published(kn); out = {}
    for k in ('r26', 'r13'):
        out['published_%s_vs_DVM' % k.upper()] = {}
        for q in QS:
            c, v = P[k][q]; dv = np.interp(c, *P['dvm'][q]); rec = {}
            for d in exclusions:
                s = keep(c, d); rec['all_points' if d is None else 'excluding_within_%g_L0_of_a_wall' % d] = dict(points_kept=int(s.sum()), points_all=int(len(c)), relative_L2=l2(v[s], dv[s]))
            out['published_%s_vs_DVM' % k.upper()][q] = rec
    return out


def figure_smoothing_numbers():
    """What the running mean of the heat-flux figure does to the DSMC half-sample scatter (r.m.s. over the centreline, heat flux x 1e4) and to the profile."""
    D = dsmc_profiles()[0]; F = dsmc_profiles_for_figure(); xc = D['qx'][0]; inner = (0.5 - np.abs(xc)) > FIGURE_KEEP; rms = lambda v: float(1e4 * np.sqrt(np.mean(v ** 2)))
    out = dict(running_mean_cells=FIGURE_RUNNING_MEAN_CELLS, running_mean_width_L0=FIGURE_RUNNING_MEAN_CELLS / 160.0, unchanged_within_L0_of_a_wall=FIGURE_KEEP,
               cells_smoothed=int(inner.sum()), cells_unchanged=int((~inner).sum()))
    for q in ('qx', 'qy'):
        out[q] = dict(rms_half_sample_scatter_per_cell_x1e4=rms(D[q][2]), rms_half_sample_scatter_as_drawn_x1e4=rms(F[q][2]),
                      rms_half_sample_scatter_per_cell_smoothed_cells_only_x1e4=rms(D[q][2][inner]), rms_half_sample_scatter_as_drawn_smoothed_cells_only_x1e4=rms(F[q][2][inner]),
                      rms_profile_x1e4=rms(D[q][1]), largest_change_of_the_profile_by_the_running_mean_x1e4=float(1e4 * np.abs(F[q][1] - D[q][1]).max()),
                      rms_change_of_the_profile_by_the_running_mean_x1e4=rms(F[q][1] - D[q][1]))
    return out


def dsmc_numbers(pool=None):
    D, info = dsmc_profiles(pool); P = published(0.1); grids = sorted(PRESENT[0.1]); out = dict(info=info, nearest_cell_x1e4={}, relative_L2={})
    for wall, (q, sgn) in WALLS.items():
        xc, m, e = D[q]; i = -1 if sgn > 0 else 0; cd, vd = P['dvm'][q]; cr, vr = P['r26'][q]; c3, v3 = P['r13'][q]
        out['nearest_cell_x1e4'][wall] = dict(quantity=q, coordinate=float(xc[i]), value=float(1e4 * m[i]), half_sample_scatter=float(1e4 * e[i]),
                                              published_DVM_line_at_same_coordinate=float(1e4 * np.interp(xc[i], cd, vd)),
                                              published_R26_markers_interpolated_at_same_coordinate=float(1e4 * np.interp(xc[i], cr, vr)),
                                              published_R13_markers_interpolated_at_same_coordinate=float(1e4 * np.interp(xc[i], c3, v3)),
                                              present_R26_at_same_coordinate={str(n): float(1e4 * profile(state(0.1, n), q, np.array([xc[i]]))[0]) for n in grids})
    for q in QS:
        xc, m, e = D[q]; inner = np.abs(xc) < 0.4; cd, vd = P['dvm'][q]; cr, vr = P['r26'][q]; c3, v3 = P['r13'][q]
        md, mr, m3 = [(c > xc[0]) & (c < xc[-1]) for c in (cd, cr, c3)]
        out['relative_L2'][q] = dict(
            present_vs_DSMC_whole_centreline={str(n): l2(profile(state(0.1, n), q, xc), m) for n in grids},
            present_vs_DSMC_excluding_0p1_from_walls={str(n): l2(profile(state(0.1, n), q, xc[inner]), m[inner]) for n in grids},
            cells=int(len(xc)), cells_excluding_0p1_from_walls=int(inner.sum()),
            published_DVM_vs_DSMC=l2(vd[md], np.interp(cd[md], xc, m)), published_R26_vs_DSMC=l2(vr[mr], np.interp(cr[mr], xc, m)), published_R13_vs_DSMC=l2(v3[m3], np.interp(c3[m3], xc, m)),
            published_DVM_vs_DSMC_excluding_0p1_from_walls=l2(vd[np.abs(cd) < 0.4], np.interp(cd[np.abs(cd) < 0.4], xc, m)),
            published_R26_vs_DSMC_excluding_0p1_from_walls=l2(vr[np.abs(cr) < 0.4], np.interp(cr[np.abs(cr) < 0.4], xc, m)),
            dsmc_half_sample_scatter_rms_over_rms=float(np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(m ** 2))))
    return out


def couette_and_lid_ratio():
    """q_x/(sigma_xy sqrt(RT)) at the middle of the lid in the present R26 solutions (state components 4 and 7, RT = component 3), the published DVM heat flux
    over the same present shear stress, and the exact linear Couette value of the R26 equations (1-D Chebyshev solution of YANG_CLOSURE_ID_20261128/couette_general.py)."""
    out = dict(lid_centre={})
    for kn in (0.1, 0.01):
        qd = published(kn)['dvm']['qx'][1][-1] * DIV['qx']; qr = published(kn)['r26']['qx'][1][-1] * DIV['qx']; rec = {}
        for n in sorted(PRESENT[kn]):
            a, x, y = state(kn, n)[:3]; I = lambda k: float(RegularGridInterpolator((y, x), a[..., k])([[1.0, 0.5]])[0]); q, s, th = I(4), I(7), I(3)
            rec[str(n)] = dict(present_qx_over_sigma_xy_sqrt_RT=q / (s * np.sqrt(th)), published_DVM_qx_over_present_sigma_xy=qd / s, published_R26_qx_over_present_sigma_xy=qr / s,
                               present_over_published_DVM=q / qd, sigma_xy=s)
        out['lid_centre']['Kn%g' % kn] = rec
    try:
        p = str(ROOT / 'YANG_CLOSURE_ID_20261128')
        if p not in sys.path: sys.path.insert(0, p)
        import couette_general as CG
        out['exact_linear_R26_Couette_wall_qx_over_sigma_xy_sqrt_RT'] = {'Kn%g' % k: dict(n96=CG.solve(k)['kappa'], n64=CG.solve(k, n=64)['kappa']) for k in (0.1, 0.05, 0.01)}
    except Exception as exc:                                  # the cross-check is optional
        out['exact_linear_R26_Couette_wall_qx_over_sigma_xy_sqrt_RT'] = 'not evaluated: %r' % (exc,)
    return out


def legacy_marker_check():
    """The L2 values quoted on 27 Nov (0.590, 0.723) were computed with an earlier marker file that lacks three wall markers; recompute with that file."""
    if not LEGACY_R26_CSV.exists(): return 'legacy marker file not found'
    leg = read_curves(LEGACY_R26_CSV, 'published_R26_value'); new = published(0.1)['r26']; out = {}
    for q in QS:
        cl, vl = leg[q]; cn, vn = new[q]; missing = [float(c) for c in cn if np.abs(cl - c).min() > 1e-3]
        out[q] = dict(markers_legacy=int(len(cl)), markers_now=int(len(cn)), markers_missing_in_legacy_file_at=missing,
                      present_vs_published_R26_legacy_markers={str(n): l2(profile(state(0.1, n), q, cl), vl) for n in sorted(PRESENT[0.1])})
    return out


def stored_prototype_check(rec):
    """Largest differences between the recomputed numbers and the numbers stored by the prototype scripts, where the definition is the same."""
    out = {}
    try:
        old = json.loads((ROOT / 'YANG_KN001_20261128' / 'NUMBERS_KN001.json').read_text()); new = rec['Kn0.01']['relative_L2']; d1, d2, d3 = [], [], []
        for q in QS:
            for n, v in old[q]['present_vs_YangR26'].items(): d1.append(abs(v - new[q]['present_vs_published_R26'][n]))
            for n, v in old[q]['present_vs_YangDVM'].items(): d2.append(abs(v - new[q]['prototype_definition_DVM_wall_vertices_beyond_0p5_dropped']['present_vs_published_DVM'][n]))
            for k, v in old[q]['successive_change'].items(): d3.append(abs(v - rec['Kn0.01']['grid_change'][q]['relative_L2_change'][k]))
        out['NUMBERS_KN001.json'] = dict(max_abs_diff_present_vs_R26=max(d1), max_abs_diff_present_vs_DVM_prototype_definition=max(d2), max_abs_diff_successive_L2_change=max(d3))
    except Exception as exc: out['NUMBERS_KN001.json'] = 'not compared: %r' % (exc,)
    try:
        old = json.loads((ROOT / 'YANG_GRID_20261126' / 'YANG_GRID_FINAL.json').read_text()); leg = rec['Kn0.1']['legacy_marker_file']; d1, d2 = [], []
        for q in QS:
            for n, v in old['relative_L2_vs_Yang'][q].items(): d1.append(abs(v - leg[q]['present_vs_published_R26_legacy_markers'][n]))
            for k, v in old['successive_change'][q].items(): d2.append(abs(v - rec['Kn0.1']['grid_change'][q]['max_change_over_finest_range'][k]))
        out['YANG_GRID_FINAL.json'] = dict(max_abs_diff_present_vs_R26_legacy_markers=max(d1), max_abs_diff_successive_change=max(d2))
    except Exception as exc: out['YANG_GRID_FINAL.json'] = 'not compared: %r' % (exc,)
    try:                                                      # the prototypes used the first DSMC pool: the same code is run on that pool for the comparison
        old = json.loads((ROOT / 'YANG_CLOSURE_ID_20261128' / 'DSMC_CLOSURE_VS_WALL_DISTANCE.json').read_text()); C = closure_test(pool=DS_FIRST); d1, d2 = [], []
        for n in CLOSURE_NAMES:
            d1.append(float(np.abs(np.array(old[n]['dsmc']) - C[n]['dsmc']).max())); d1.append(float(np.abs(np.array(old[n]['closure']) - C[n]['closure']).max()))
            for a, b in zip(old[n]['bands'], C[n]['bands']): d2 += [abs(a[k] - b[k]) for k in ('dsmc', 'closure', 'dsmc_scatter', 'closure_scatter')]
        out['DSMC_CLOSURE_VS_WALL_DISTANCE.json (first DSMC pool)'] = dict(max_abs_diff_profiles=max(d1), max_abs_diff_band_table=max(d2))
    except Exception as exc: out['DSMC_CLOSURE_VS_WALL_DISTANCE.json (first DSMC pool)'] = 'not compared: %r' % (exc,)
    try:
        old = json.loads((ROOT / 'YANG_GRID_20261126' / 'YANG_REFS.json').read_text()); new = dsmc_numbers(DS_FIRST)['relative_L2']; d1 = []
        for q in QS:
            d1 += [abs(old[q]['present64_vs_DSMC'] - new[q]['present_vs_DSMC_whole_centreline']['64']), abs(old[q]['YangR26_vs_DSMC'] - new[q]['published_R26_vs_DSMC']),
                   abs(old[q]['YangDVM_vs_DSMC'] - new[q]['published_DVM_vs_DSMC']), abs(old[q]['dsmc_half_difference_rms_over_rms'] - new[q]['dsmc_half_sample_scatter_rms_over_rms'])]
        out['YANG_REFS.json (first DSMC pool)'] = dict(max_abs_diff_L2_against_DSMC_and_scatter=max(d1))
    except Exception as exc: out['YANG_REFS.json (first DSMC pool)'] = 'not compared: %r' % (exc,)
    return out


def compute():
    rec = dict(meta=dict(
        case='Lid-driven cavity of Yang, Tang & Yang, Appl. Sci. 9, 2733 (2019): Kn = 0.1 (their fig. 7) and Kn = 0.01 (their fig. 5)',
        units='u/(2RT0)^(1/2); q/[rho0 (2RT0)^(3/2)], heat fluxes listed x 1e4; coordinates centred, -0.5 ... 0.5, lid at +0.5',
        definitions=__doc__.split('Definitions')[1].strip(),
        published_data={('Kn%g' % kn): {k: str(PUBLISHED[kn][k].relative_to(ROOT)).replace('\\', '/') for k in ('dvm', 'r26', 'r13')} for kn in PUBLISHED},
        present_R26={('Kn%g' % kn): {str(n): dict(file=str(p.relative_to(ROOT)).replace('\\', '/'), largest_scaled_residual=state(kn, n)[3]) for n, p in PRESENT[kn].items()} for kn in PRESENT},
        sha256={str(p.relative_to(ROOT)).replace('\\', '/'): sha256(p) for p in
                [PUBLISHED[kn][k] for kn in PUBLISHED for k in ('dvm', 'r26', 'r13')] + [p for kn in PRESENT for p in PRESENT[kn].values()] +
                [d / f for d in (DS, DS_FIRST) for f in ('KN010_LAB56_ALL.npy', 'KN010_LAB56_EVEN.npy', 'POOL2.json')]}))
    for kn in (0.1, 0.01):
        P = published(kn); grids = sorted(PRESENT[kn]); res = pdf_resolution(kn)
        k = dict(grids=grids, published_resolution={q: dict(value=res[q][0], coordinate=res[q][1]) for q in QS},
                 published_near_wall=near_wall_published(kn),
                 present_wall_values_x1e4={str(n): {wall: wall_value(state(kn, n), wall) for wall in WALLS} for n in grids},
                 relative_L2=l2_table(kn), grid_change=grid_change(kn), near_wall_split_vs_published_R26=near_wall_split(kn, 'r26'),
                 near_wall_split_vs_published_DVM=near_wall_split(kn, 'dvm'))
        nf = grids[-1]; k['wall_ratio_present_finest_over_published_DVM'] = {
            wall: k['present_wall_values_x1e4'][str(nf)][wall] / k['published_near_wall'][wall]['dvm_wall_vertex']['value_x1e4'] for wall in WALLS}
        k['present_wall_value_extrapolation_diagnostic'] = wall_value_extrapolation(kn)
        k['heat_flux_L2_by_wall_exclusion'] = heat_flux_L2_by_wall_exclusion(kn, (None, 0.05, 0.1) if kn == 0.1 else (None, 0.02, 0.05), with_dsmc=(kn == 0.1))
        k['published_models_vs_DVM_by_wall_exclusion'] = published_models_vs_DVM_by_wall_exclusion(kn)
        rec['Kn%g' % kn] = k
    rec['Kn0.1']['dsmc'] = dsmc_numbers(); rec['Kn0.1']['dsmc']['figure_running_mean'] = figure_smoothing_numbers(); rec['Kn0.1']['legacy_marker_file'] = legacy_marker_check()
    F1 = dsmc_numbers(DS_FIRST)                              # first pool, for the record of what changed
    rec['Kn0.1']['dsmc_first_pool'] = dict(info=F1['info'], nearest_cell_x1e4={w: {k: F1['nearest_cell_x1e4'][w][k] for k in ('quantity', 'coordinate', 'value', 'half_sample_scatter')} for w in WALLS},
                                           relative_L2={q: {k: F1['relative_L2'][q][k] for k in ('present_vs_DSMC_whole_centreline', 'present_vs_DSMC_excluding_0p1_from_walls',
                                                                                                'published_DVM_vs_DSMC', 'published_R26_vs_DSMC', 'dsmc_half_sample_scatter_rms_over_rms')} for q in QS})
    C = closure_test(); C1 = closure_test(pool=DS_FIRST)
    rec['closure_test'] = dict(
        units='rho0 = 1, R T_w = 1, L0 = 1 (psi, Omega in rho0 (R T_w)^(5/2), phi in rho0 (R T_w)^2); DSMC run as sampled, lid speed %.4f (R T_w)^(1/2) = 5 x Yang et al.; '
              'distance from the lid in mean free paths lambda = Kn L0 = 0.1 L0; values listed x 1e3; scatter = half difference of the two half-samples' % dsmc_profiles()[1]['lid_speed_over_sqrt_RTw'],
        definition=closure_test.__doc__.split('Returns')[0].strip(),
        bands_x1e3={n: [dict(band='%g-%g' % (b['lo'], b['hi']), cells=b['cells'], dsmc=1e3 * b['dsmc'], closure=1e3 * b['closure'], closure_over_dsmc=b['closure_over_dsmc'],
                             dsmc_scatter=1e3 * b['dsmc_scatter'], closure_scatter=1e3 * b['closure_scatter']) for b in C[n]['bands']] for n in CLOSURE_NAMES},
        wall_cell=dict(distance_mfp=float(C['d'][-1]), **{n: dict(dsmc_x1e3=float(1e3 * C[n]['dsmc'][-1]), closure_x1e3=float(1e3 * C[n]['closure'][-1])) for n in CLOSURE_NAMES}),
        first_sign_change_from_the_lid_mfp={n: dict(dsmc_moment=first_sign_change(C['d'], C[n]['dsmc']), gradient_closure=first_sign_change(C['d'], C[n]['closure'])) for n in CLOSURE_NAMES},
        dsmc_pool=dsmc_profiles()[1]['pool'], figure_running_mean_cells=CLOSURE_FIGURE_RUNNING_MEAN_CELLS,
        rms_half_sample_scatter_within_4_mfp_x1e3={n: dict(dsmc=float(1e3 * np.sqrt(np.mean(C[n]['dsmc_scatter'][C['d'] <= 4.0] ** 2))), closure=float(1e3 * np.sqrt(np.mean(C[n]['closure_scatter'][C['d'] <= 4.0] ** 2))))
                                                   for n in CLOSURE_NAMES},
        figure_running_mean_effect_within_4_mfp_x1e3={n: {k: dict(
            rms_half_sample_scatter_per_cell=float(1e3 * np.sqrt(np.mean(C[n][k + '_scatter'][C['d'] <= 4.0] ** 2))),
            rms_half_sample_scatter_as_drawn=float(1e3 * np.sqrt(np.mean(closure_for_figure()[1][n][k + '_scatter'][C['d'] <= 4.0] ** 2))),
            largest_change_of_the_curve=float(1e3 * np.abs(closure_for_figure()[1][n][k] - C[n][k])[C['d'] <= 4.0].max()),
            rms_change_of_the_curve=float(1e3 * np.sqrt(np.mean((closure_for_figure()[1][n][k] - C[n][k])[C['d'] <= 4.0] ** 2)))) for k in ('dsmc', 'closure')} for n in CLOSURE_NAMES[:3]},
        first_pool_bands_x1e3={n: [dict(band='%g-%g' % (b['lo'], b['hi']), dsmc=1e3 * b['dsmc'], closure=1e3 * b['closure'], closure_over_dsmc=b['closure_over_dsmc'],
                                        dsmc_scatter=1e3 * b['dsmc_scatter'], closure_scatter=1e3 * b['closure_scatter']) for b in C1[n]['bands']] for n in CLOSURE_NAMES},
        sensitivity_closure_bands_x1e3={})
    for label, kw in (('as source script (3-cell mean, one-sided first-order difference in the wall cell)', {}), ('no 3-cell mean', dict(smooth=False)),
                      ('3-cell mean, second-order one-sided difference in the wall cell', dict(edge_order=2)), ('strip of 4 cells', dict(strip=(78, 82))), ('strip of 16 cells', dict(strip=(72, 88)))):
        V = closure_test(**kw)
        rec['closure_test']['sensitivity_closure_bands_x1e3'][label] = {n: dict(closure=[1e3 * b['closure'] for b in V[n]['bands']], dsmc=[1e3 * b['dsmc'] for b in V[n]['bands']]) for n in ('psi_xyy', 'Omega_x', 'phi_xyyy')}
    rec['couette_cross_check'] = couette_and_lid_ratio()
    rec['stored_prototype_check'] = stored_prototype_check(rec)
    return rec


# ---------------------------------------------------------------------------------------------------------------- readable table
def markdown(rec):
    L = []; add = L.append
    f4 = lambda v: '%+.4f' % v; pc = lambda v: '%+.1f' % (100 * v); f3 = lambda v: '%.4f' % v
    add('# Cavity validation: numbers'); add('')
    add('Written by `NUMBERS_CAVITY.py`; every number is recomputed from the stored data. ' + rec['meta']['case'] + '.'); add('')
    add('Units: ' + rec['meta']['units'] + '.'); add('')
    add('Definitions'); add(''); add('```'); add(rec['meta']['definitions']); add('```'); add('')
    for kn in ('Kn0.1', 'Kn0.01'):
        K = rec[kn]; grids = [str(n) for n in K['grids']]; add('## Kn = %s' % kn[2:]); add('')
        add('### Published curves next to the walls (heat flux x 1e4)'); add('')
        add('The four published markers nearest each wall. "DVM at marker" is the published DVM line interpolated at the marker coordinate; "DVM vertex" is the vertex of the DVM line '
            'at the same node (node 0 = wall). One step of the PDF coordinate lattice is %.4f (q_x x 1e4), %.4f (q_y x 1e4) and about %.1e in the coordinate.' % (
                1e4 * K['published_resolution']['qx']['value'], 1e4 * K['published_resolution']['qy']['value'], K['published_resolution']['qy']['coordinate'])); add('')
        add('| wall | model | node | coordinate | marker | DVM at marker | difference % | DVM vertex | difference % |'); add('|---|---|---|---|---|---|---|---|---|')
        for wall in WALLS:
            W = K['published_near_wall'][wall]
            for k in ('r26', 'r13'):
                for r in W[k]:
                    add('| %s (%s) | %s | %d | %+.6f | %s | %s | %s | %s | %s |' % (wall, {'qx': 'q_x', 'qy': 'q_y'}[W['quantity']], k.upper(), r['dvm_vertex_index_from_wall'], r['coordinate'], f4(r['value_x1e4']),
                        f4(r['dvm_interpolated_x1e4']), pc(r['relative_difference_interpolated']), f4(r['dvm_vertex_x1e4']), pc(r['relative_difference_vertex'])))
        add('')
        add('### Wall values (heat flux x 1e4)'); add('')
        add('| curve | q_x lid | q_x floor | q_y left | q_y right |'); add('|---|---|---|---|---|')
        add('| published DVM (wall vertex) | ' + ' | '.join(f4(K['published_near_wall'][w]['dvm_wall_vertex']['value_x1e4']) for w in WALLS) + ' |')
        for k in ('r26', 'r13'):
            add('| published %s (wall marker) | ' % k.upper() + ' | '.join(f4(K['published_near_wall'][w][k][0]['value_x1e4']) if K['published_near_wall'][w][k][0]['is_wall_node'] else 'no marker' for w in WALLS) + ' |')
        for n in grids: add('| present R26, %s x %s | ' % (n, n) + ' | '.join(f4(K['present_wall_values_x1e4'][n][w]) for w in WALLS) + ' |')
        if 'dsmc' in K:
            D = K['dsmc']['nearest_cell_x1e4']
            add('| present DSMC, nearest cell (|coordinate| = %.6f) | ' % abs(D['lid']['coordinate']) + ' | '.join('%+.4f ± %.4f' % (D[w]['value'], D[w]['half_sample_scatter']) for w in WALLS) + ' |')
            add('| published DVM line at the DSMC cell centre | ' + ' | '.join(f4(D[w]['published_DVM_line_at_same_coordinate']) for w in WALLS) + ' |')
            add('| present R26, 64 x 64, at the DSMC cell centre | ' + ' | '.join(f4(D[w]['present_R26_at_same_coordinate']['64']) for w in WALLS) + ' |')
        add('| present R26 (%s x %s) / published DVM | ' % (grids[-1], grids[-1]) + ' | '.join('%.3f' % K['wall_ratio_present_finest_over_published_DVM'][w] for w in WALLS) + ' |')
        X_ = K['present_wall_value_extrapolation_diagnostic']
        add('| diagnostic: present R26 extrapolated to zero wall-cell size, straight line through the two finest grids | ' + ' | '.join(f4(X_[w]['linear_two_finest_x1e4']) for w in WALLS) + ' |')
        add('| diagnostic: the same with the parabola through the three finest grids | ' + ' | '.join(f4(X_[w]['quadratic_three_finest_x1e4']) for w in WALLS) + ' |'); add('')
        add('Size of the wall cell of the present grids: ' + ', '.join('%s x %s: %.5f' % (n, n, X_['wall_cell_size'][n]) for n in grids) + '.'); add('')
        add('### Relative L2 differences'); add('')
        add('| quantity | reference | ' + ' | '.join('%s x %s' % (n, n) for n in grids) + ' |'); add('|---|---|' + '---|' * len(grids))
        for q in QS:
            T = K['relative_L2'][q]
            add('| %s | published R26 (%d markers) | ' % (q, T['points']['R26_markers']) + ' | '.join(f3(T['present_vs_published_R26'][n]) for n in grids) + ' |')
            add('| %s | published DVM (%d vertices) | ' % (q, T['points']['DVM_vertices']) + ' | '.join(f3(T['present_vs_published_DVM'][n]) for n in grids) + ' |')
            add('| %s | published DVM at the R26 marker coordinates | ' % q + ' | '.join(f3(T['present_vs_published_DVM_at_R26_marker_coordinates'][n]) for n in grids) + ' |')
        add('')
        add('| quantity | published R26 against DVM | published R13 against DVM |'); add('|---|---|---|')
        for q in QS: add('| %s | %.4f | %.4f |' % (q, K['relative_L2'][q]['published_R26_vs_DVM'], K['relative_L2'][q]['published_R13_vs_DVM']))
        add('')
        add('### Change between successive grids'); add('')
        keys = list(K['grid_change']['ux']['max_change_over_finest_range'])
        add('Largest change on 401 points as a fraction of the finest-grid range; in brackets the relative L2 change.'); add('')
        add('| quantity | ' + ' | '.join(keys) + ' |'); add('|---|' + '---|' * len(keys))
        for q in QS: add('| %s | ' % q + ' | '.join('%.4f (%.4f)' % (K['grid_change'][q]['max_change_over_finest_range'][k], K['grid_change'][q]['relative_L2_change'][k]) for k in keys) + ' |')
        for w in WALLS: add('| wall value %s, relative change | ' % w + ' | '.join('%+.4f' % K['grid_change']['wall_value_relative_change'][w][k] for k in keys) + ' |')
        add('')
        add('### Where the heat-flux difference from the published R26 lies'); add('')
        add('Share of the squared difference at the published marker coordinates that lies within 0.1 L0 of a wall, and the relative L2 difference over the remaining points.'); add('')
        add('| quantity | grid | markers (near wall) | share near the walls | relative L2, all | relative L2, interior | relative L2, near wall |'); add('|---|---|---|---|---|---|---|')
        for q in QS:
            T = K['near_wall_split_vs_published_R26'][q]
            for n in grids[-2:]:
                add('| %s | %s x %s | %d (%d) | %.3f | %.4f | %.4f | %.4f |' % (q, n, n, T['points'], T['points_near_wall'], T[n]['share_of_squared_difference_near_wall'], T[n]['relative_L2_all'], T[n]['relative_L2_interior'], T[n]['relative_L2_near_wall']))
        add('')
        add('### Heat flux: relative L2 difference of the present R26 with the points next to the walls left out'); add('')
        show = grids[-3:] if kn == 'Kn0.01' else grids[-2:]
        add('Present R26 against the published R26 markers, the published DVM line (at its own vertices)' + (' and the present DSMC (at its cell centres)' if 'dsmc' in K else '') +
            '; a point is left out when its distance from the nearest wall on the centreline is not larger than the stated value.'); add('')
        add('| quantity | reference | points left out | points kept (of) | ' + ' | '.join('%s x %s' % (n, n) for n in show) + ' |'); add('|---|---|---|---|' + '---|' * len(show))
        for q in ('qx', 'qy'):
            for name, T in K['heat_flux_L2_by_wall_exclusion'][q].items():
                for key, r in T.items():
                    add('| %s | %s | %s | %d (%d) | ' % (q, name.replace('_', ' '), 'none' if key == 'all_points' else 'within %s L0 of a wall' % key.split('_')[2], r['points_kept'], r['points_all']) +
                        ' | '.join(f3(r[n]) for n in show) + ' |')
        add('')
        add('### Published R26 and R13 markers against the published DVM line'); add('')
        add('| quantity | model | all markers: points, relative L2 | more than 0.05 L0 from a wall: points, relative L2 |'); add('|---|---|---|---|')
        for q in QS:
            for m_ in ('R26', 'R13'):
                T = K['published_models_vs_DVM_by_wall_exclusion']['published_%s_vs_DVM' % m_][q]; a_, b_ = T['all_points'], T['excluding_within_0.05_L0_of_a_wall']
                add('| %s | %s | %d, %.4f | %d, %.4f |' % (q, m_, a_['points_kept'], a_['relative_L2'], b_['points_kept'], b_['relative_L2']))
        add('')
        if 'dsmc' in K:
            D = K['dsmc']; add('### Present R26 against present DSMC (relative L2 on the DSMC cell centres)'); add('')
            add('DSMC (pool `%s`): %s cells, %d blocks from %d runs (%d samples per cell; half-samples of %d and %d blocks), lid speed %.4f (R T_w)^(1/2) = %g x Yang et al., profiles divided by %g.' % (
                D['info']['pool'], D['info']['cells'], D['info']['blocks_all'], D['info']['runs'], D['info']['samples_per_cell'], D['info']['blocks_even_half'], D['info']['blocks_other_half'],
                D['info']['lid_speed_over_sqrt_RTw'], D['info']['lid_speed_over_Yang'], D['info']['lid_speed_over_Yang'])); add('')
            R_ = D['figure_running_mean']
            add('Drawing of the DSMC line in `fig_yang2019_heat_flux_check` only (all numbers of this file use the per-cell values): centred running mean over %d cells (%.5f L0) along the centreline for the '
                '%d cells more than %.2f L0 from both walls, the %d cells nearer a wall unchanged; the band is half the difference of the two half-sample profiles processed in the same way. '
                'R.m.s. half-sample scatter over the centreline (x 1e4), per cell -> as drawn: q_x %.4f -> %.4f, q_y %.4f -> %.4f (over the smoothed cells only: q_x %.4f -> %.4f, q_y %.4f -> %.4f); '
                'the running mean changes the profile by at most %.4f (q_x) and %.4f (q_y), r.m.s. %.4f and %.4f.' % (
                    R_['running_mean_cells'], R_['running_mean_width_L0'], R_['cells_smoothed'], R_['unchanged_within_L0_of_a_wall'], R_['cells_unchanged'],
                    R_['qx']['rms_half_sample_scatter_per_cell_x1e4'], R_['qx']['rms_half_sample_scatter_as_drawn_x1e4'], R_['qy']['rms_half_sample_scatter_per_cell_x1e4'], R_['qy']['rms_half_sample_scatter_as_drawn_x1e4'],
                    R_['qx']['rms_half_sample_scatter_per_cell_smoothed_cells_only_x1e4'], R_['qx']['rms_half_sample_scatter_as_drawn_smoothed_cells_only_x1e4'],
                    R_['qy']['rms_half_sample_scatter_per_cell_smoothed_cells_only_x1e4'], R_['qy']['rms_half_sample_scatter_as_drawn_smoothed_cells_only_x1e4'],
                    R_['qx']['largest_change_of_the_profile_by_the_running_mean_x1e4'], R_['qy']['largest_change_of_the_profile_by_the_running_mean_x1e4'],
                    R_['qx']['rms_change_of_the_profile_by_the_running_mean_x1e4'], R_['qy']['rms_change_of_the_profile_by_the_running_mean_x1e4'])); add('')
            add('| quantity | region | ' + ' | '.join('%s x %s' % (n, n) for n in grids) + ' | published DVM | published R26 | DSMC scatter rms/rms |'); add('|---|---|' + '---|' * (len(grids) + 3))
            for q in QS:
                T = D['relative_L2'][q]
                add('| %s | whole centreline (%d cells) | ' % (q, T['cells']) + ' | '.join(f3(T['present_vs_DSMC_whole_centreline'][n]) for n in grids) + ' | %.4f | %.4f | %.4f |' % (T['published_DVM_vs_DSMC'], T['published_R26_vs_DSMC'], T['dsmc_half_sample_scatter_rms_over_rms']))
                add('| %s | more than 0.1 L0 from the walls (%d cells) | ' % (q, T['cells_excluding_0p1_from_walls']) + ' | '.join(f3(T['present_vs_DSMC_excluding_0p1_from_walls'][n]) for n in grids) +
                    ' | %.4f | %.4f | |' % (T['published_DVM_vs_DSMC_excluding_0p1_from_walls'], T['published_R26_vs_DSMC_excluding_0p1_from_walls']))
            add('')
            O_ = K['dsmc_first_pool']; N_ = D
            add('### DSMC pools: first pool (%d blocks, %d samples per cell) and pool used (%d blocks, %d samples per cell)' % (
                O_['info']['blocks_all'], O_['info']['samples_per_cell'], N_['info']['blocks_all'], N_['info']['samples_per_cell'])); add('')
            add('| number | first pool | pool used |'); add('|---|---|---|')
            for w in WALLS:
                add('| nearest cell, %s (%s at %+.6f), x 1e4 | %+.4f ± %.4f | %+.4f ± %.4f |' % (w, {'qx': 'q_x', 'qy': 'q_y'}[O_['nearest_cell_x1e4'][w]['quantity']], O_['nearest_cell_x1e4'][w]['coordinate'],
                    O_['nearest_cell_x1e4'][w]['value'], O_['nearest_cell_x1e4'][w]['half_sample_scatter'], N_['nearest_cell_x1e4'][w]['value'], N_['nearest_cell_x1e4'][w]['half_sample_scatter']))
            for q in QS:
                for key, lab in (('present_vs_DSMC_whole_centreline', 'whole centreline'), ('present_vs_DSMC_excluding_0p1_from_walls', 'more than 0.1 L0 from the walls')):
                    for n in grids[-2:]:
                        add('| relative L2, present R26 %s x %s against DSMC, %s, %s | %.4f | %.4f |' % (n, n, q, lab, O_['relative_L2'][q][key][n], N_['relative_L2'][q][key][n]))
                add('| relative L2, published DVM against DSMC, %s | %.4f | %.4f |' % (q, O_['relative_L2'][q]['published_DVM_vs_DSMC'], N_['relative_L2'][q]['published_DVM_vs_DSMC']))
                add('| relative L2, published R26 against DSMC, %s | %.4f | %.4f |' % (q, O_['relative_L2'][q]['published_R26_vs_DSMC'], N_['relative_L2'][q]['published_R26_vs_DSMC']))
                add('| DSMC half-sample scatter, r.m.s. over r.m.s. of the profile, %s | %.4f | %.4f |' % (q, O_['relative_L2'][q]['dsmc_half_sample_scatter_rms_over_rms'], N_['relative_L2'][q]['dsmc_half_sample_scatter_rms_over_rms']))
            add('')
            G = K['legacy_marker_file']
            if isinstance(G, dict):
                add('### Marker file of 27 November'); add('')
                add('The values 0.590 (q_x) and 0.723 (q_y) quoted for 64 x 64 were computed with the earlier marker file, which lacks the markers listed below; with all markers the values are those of the table above.'); add('')
                add('| quantity | markers then / now | missing then at | relative L2 with the earlier markers, ' + ', '.join('%s x %s' % (n, n) for n in grids) + ' |'); add('|---|---|---|---|')
                for q in QS: add('| %s | %d / %d | %s | %s |' % (q, G[q]['markers_legacy'], G[q]['markers_now'], ', '.join('%+.4f' % c for c in G[q]['markers_missing_in_legacy_file_at']) or 'none',
                                                             ', '.join(f3(G[q]['present_vs_published_R26_legacy_markers'][n]) for n in grids)))
                add('')
    C = rec['closure_test']; add('## A-priori closure test (DSMC, Kn = 0.1)'); add(''); add(C['units'] + '. DSMC pool `%s`.' % C['dsmc_pool']); add('')
    add('| moment | band (mean free paths) | cells | DSMC moment | scatter | gradient closure | scatter | closure / DSMC |'); add('|---|---|---|---|---|---|---|---|')
    for n in CLOSURE_NAMES:
        for b in C['bands_x1e3'][n]: add('| %s | %s | %d | %+.4f | %.4f | %+.4f | %.4f | %+.3f |' % (n, b['band'], b['cells'], b['dsmc'], b['dsmc_scatter'], b['closure'], b['closure_scatter'], b['closure_over_dsmc']))
    add('')
    add('Curves of `fig_closure_wall_distance`: ' + ('per-cell values, no running mean.' if C['figure_running_mean_cells'] < 2 else
        'centred running mean over %d cells for the cells more than 0.5 mean free paths (0.05 L0) from the lid, per-cell values nearer the lid; the band table above uses the per-cell values.' % C['figure_running_mean_cells']) +
        ' R.m.s. half-sample scatter within 4 mean free paths of the lid (x 1e3), per cell -> as drawn: ' +
        '; '.join('%s DSMC %.3f -> %.3f, closure %.3f -> %.3f' % (n, *(C['figure_running_mean_effect_within_4_mfp_x1e3'][n][k][j] for k in ('dsmc', 'closure') for j in ('rms_half_sample_scatter_per_cell', 'rms_half_sample_scatter_as_drawn')))
                  for n in CLOSURE_NAMES[:3]) + '. Largest change of a drawn curve by the running mean (x 1e3): ' +
        '; '.join('%s DSMC %.2f, closure %.2f' % (n, C['figure_running_mean_effect_within_4_mfp_x1e3'][n]['dsmc']['largest_change_of_the_curve'], C['figure_running_mean_effect_within_4_mfp_x1e3'][n]['closure']['largest_change_of_the_curve'])
                  for n in CLOSURE_NAMES[:3]) + '.'); add('')
    add('The same band means with the first DSMC pool (18 blocks) and with the pool used, x 1e3:'); add('')
    add('| moment | band | DSMC moment: first pool | pool used | gradient closure: first pool | pool used |'); add('|---|---|---|---|---|---|')
    for n in CLOSURE_NAMES[:3]:
        for b1, b2 in zip(C['first_pool_bands_x1e3'][n], C['bands_x1e3'][n]):
            add('| %s | %s | %+.3f ± %.3f | %+.3f ± %.3f | %+.3f ± %.3f | %+.3f ± %.3f |' % (n, b1['band'], b1['dsmc'], b1['dsmc_scatter'], b2['dsmc'], b2['dsmc_scatter'], b1['closure'], b1['closure_scatter'], b2['closure'], b2['closure_scatter']))
    add('')
    S_ = C['first_sign_change_from_the_lid_mfp']; W_ = C['wall_cell']
    add('Cell next to the lid (%.4f mean free paths): ' % W_['distance_mfp'] + '; '.join('%s DSMC %+.2f, closure %+.2f' % (n, W_[n]['dsmc_x1e3'], W_[n]['closure_x1e3']) for n in CLOSURE_NAMES[:3]) + ' (x 1e3).'); add('')
    add('First change of sign counted from the lid (mean free paths): ' + '; '.join('%s DSMC %s, closure %s' % (n, *('%.3f' % S_[n][k] if S_[n][k] is not None else 'none' for k in ('dsmc_moment', 'gradient_closure')))
                                                                               for n in CLOSURE_NAMES[:3]) + '.'); add('')
    add('Sensitivity of the closure band means (x 1e3) to the numerical differentiation:'); add('')
    add('| variant | moment | ' + ' | '.join('%g-%g' % b for b in BANDS) + ' |'); add('|---|---|' + '---|' * len(BANDS))
    for lab, V in C['sensitivity_closure_bands_x1e3'].items():
        for n in ('psi_xyy', 'Omega_x', 'phi_xyyy'): add('| %s | %s | ' % (lab, n) + ' | '.join('%+.2f' % v for v in V[n]['closure']) + ' |')
    add('')
    X = rec['couette_cross_check']; add('## Tangential heat flux over shear stress at the middle of the lid'); add('')
    add('| case | grid | present q_x/(sigma_xy (RT)^(1/2)) | published DVM q_x / present sigma_xy | present / published DVM |'); add('|---|---|---|---|---|')
    for kn in ('Kn0.1', 'Kn0.01'):
        for n, r in X['lid_centre'][kn].items(): add('| %s | %s x %s | %.4f | %.4f | %.4f |' % (kn, n, n, r['present_qx_over_sigma_xy_sqrt_RT'], r['published_DVM_qx_over_present_sigma_xy'], r['present_over_published_DVM']))
    add('')
    E = X['exact_linear_R26_Couette_wall_qx_over_sigma_xy_sqrt_RT']
    if isinstance(E, dict): add('Exact linear Couette solution of the R26 equations, |q_x(wall)|/(sigma_xy (RT)^(1/2)): ' + ', '.join('%s: %.5f' % (k, v['n96']) for k, v in E.items()) + '.')
    add('')
    add('## Agreement with the stored prototype numbers (same definitions)'); add(''); add('```'); add(json.dumps(rec['stored_prototype_check'], indent=1)); add('```'); add('')
    return '\n'.join(L)


if __name__ == '__main__':
    rec = compute()
    (HERE / 'NUMBERS_CAVITY.json').write_text(json.dumps(rec, indent=1), encoding='utf8')
    (HERE / 'NUMBERS_CAVITY.md').write_text(markdown(rec), encoding='utf8')
    print('written', HERE / 'NUMBERS_CAVITY.json', 'and', HERE / 'NUMBERS_CAVITY.md')
