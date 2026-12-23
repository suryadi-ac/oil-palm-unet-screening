"""Deterministic terrain + BMP terrace alignment generator (portable thesis port).

Ported from the thesis terrace proposal scenario.  It is a deterministic
terrain/BMP design scenario, NOT the unmodified U-Net output, and makes no E*
claim.  Row SHAPE follows genuine elevation contours of the smoothed DTM; row
SPACING is enforced independently by a Euclidean distance field so successive
alignments land in the BMP 8-12 m inter-terrace band, with a coverage-driven
gap-fill pass for residual ground farther than 12 m from any row.  Planting
points advance by 8.2 m *Euclidean chord* along each accepted line and share one
incremental spatial hash with the retained flat 9.2 m points.

The original module owns its constants and geometry primitives here; the
scene assembly (DTM + block/land-use polygons, or a precomputed domain raster)
is configurable through `load_scene`, so no private path, block name or
workbook dependency survives.

NOT claimed: bench width, cut/fill volumes, riser geometry, longitudinal grade,
drainage, stability, field or engineering approval, learned terrace geometry.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import contourpy
import numpy as np
import shapely
from rasterio.features import rasterize
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import mapping

from . import bmp_common as C
from .bmp_common import (
    CORRIDOR_M,
    DESIGN_APRON_M,
    ELEV_STEP_M,
    FLAT_SPACING,
    LEVEL_FIELD,
    MAX_FILL_ROUNDS,
    MAX_ROW_SPACING,
    MIN_COMP_PX,
    MIN_ROW_SPACING,
    MIN_RUN_LEN,
    PHI_STEP_M,
    PLANT_SPACING,
    SMOOTH_SIGMA_M,
    TARGET_SPACING,
    TRANSITION_SPACING,
    cumlen,
    epsg_tag,
    gradient_components,
    known_mask,
    load_dtm,
    load_mask,
    px_to_xy,
    read_polygons,
    split_landuse,
    block_attributes,
    slope_percent,
    synth_plane,
    simplify_runs,
)

CELL_HA = 0.25 / 10000.0
SLOPE_TOL = 1e-9
BAND_HALF_M = C.BAND_HALF_M
SHARE_TOL = C.SHARE_TOL

STATUS_LABELS = {
    0: "unsupported_no_terrain_support",
    1: "prohibited_reference_nonplantable",
    2: "steep_gt40pct_not_planted",
    4: "flat_E_below_train_p25",
    5: "flat_model_probability_below_0.5",
    6: "flat_candidate_domain",
    7: "terrace_new_alignment_corridor_le_half_target",
    8: "terrace_between_rows_halfTarget_to_12m",
    9: "terrace_unresolved_gap_gt12m",
    10: "terrace_component_too_small_no_attempt",
    255: "outside_block_domain",
}


# ------------------------------------------------------------------ source layers
class ExactRef:
    """Exact source-polygon admissibility via STRtrees (vectorised, no point loops)."""

    def __init__(self, pos_geoms, exc_geoms):
        self.pos_tree = shapely.STRtree(np.array(list(pos_geoms), dtype=object))
        self.exc_tree = shapely.STRtree(np.array(list(exc_geoms), dtype=object))

    def in_positive(self, xy):
        out = np.zeros(len(xy), bool)
        if len(xy) == 0:
            return out
        idx = self.pos_tree.query(shapely.points(xy[:, 0], xy[:, 1]), predicate="within")
        out[idx[0]] = True
        return out

    def hits_excluded(self, xy):
        out = np.zeros(len(xy), bool)
        if len(xy) == 0:
            return out
        idx = self.exc_tree.query(shapely.points(xy[:, 0], xy[:, 1]), predicate="intersects")
        out[idx[0]] = True
        return out

    def ok(self, xy, block_geom):
        xy = np.asarray(xy, dtype="float64")
        if len(xy) == 0:
            return np.zeros(0, bool)
        return (shapely.contains_xy(block_geom, xy[:, 0], xy[:, 1])
                & self.in_positive(xy) & (~self.hits_excluded(xy)))


# ------------------------------------------------------------------ spatial hash
class SpatialHash:
    """Incremental Euclidean spatial hash; exact checks over ceil(r/h) cells each way."""

    def __init__(self, cell, max_radius):
        self.h = float(cell)
        self.k = int(math.ceil(max_radius / self.h)) + 1
        self.cells = {}
        self.x = []
        self.y = []
        self.kind = []
        self.ids = []

    def _key(self, x, y):
        return (int(math.floor(x / self.h)), int(math.floor(y / self.h)))

    def add(self, x, y, kind, pid):
        self.cells.setdefault(self._key(x, y), []).append(len(self.x))
        self.x.append(float(x))
        self.y.append(float(y))
        self.kind.append(kind)
        self.ids.append(pid)

    def nearest(self, x, y, exclude_id=None):
        """Nearest point of EACH kind -> {kind: (distance, id)}."""
        kx, ky = self._key(x, y)
        h, k = self.h, self.k
        xs, ys, kinds, ids = self.x, self.y, self.kind, self.ids
        best = {}
        for ix in range(kx - k, kx + k + 1):
            for iy in range(ky - k, ky + k + 1):
                bucket = self.cells.get((ix, iy))
                if not bucket:
                    continue
                for j in bucket:
                    if exclude_id is not None and ids[j] == exclude_id:
                        continue
                    dx = x - xs[j]
                    dy = y - ys[j]
                    d2 = dx * dx + dy * dy
                    cur = best.get(kinds[j])
                    if cur is None or d2 < cur[0]:
                        best[kinds[j]] = (d2, ids[j])
        return {kk: (math.sqrt(v[0]), v[1]) for kk, v in best.items()}

    def clearance_ok(self, x, y, kind_a, exclude_id=None):
        """True when `(x,y)` satisfies the required spacing against every kind present."""
        near = self.nearest(x, y, exclude_id)
        for kind_b, (d, _) in near.items():
            if d < required_spacing(kind_a, kind_b) - 1e-9:
                return False, near
        return True, near


def required_spacing(kind_a, kind_b):
    if kind_a == "flat" and kind_b == "flat":
        return FLAT_SPACING
    if kind_a == "terrace" and kind_b == "terrace":
        return PLANT_SPACING
    return TRANSITION_SPACING   # provisional, documented in the summary


# ------------------------------------------------------------------ geometry helpers
def contour_segments(zsub, level):
    cg = contourpy.contour_generator(z=zsub, name="serial", line_type=contourpy.LineType.Separate)
    out = []
    for ln in cg.lines(level):
        if ln is not None and len(ln) >= 2:
            out.append(np.asarray(ln, dtype="float64"))
    return out


def resample_polyline(xy, step):
    xy = np.asarray(xy, dtype="float64")
    if len(xy) < 2:
        return xy.copy()
    s = cumlen(xy)
    L = s[-1]
    if L <= 0:
        return xy[:1].copy()
    t = np.arange(0.0, L, step)
    if t[-1] < L:
        t = np.append(t, L)
    return np.column_stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])])


def place_points_on_line(xy, spacing, anchor=0.0):
    """Points whose EUCLIDEAN chord to the previous point is >= spacing (not arc length)."""
    xy = np.asarray(xy, dtype="float64")
    if len(xy) < 2:
        return np.zeros((0, 2)), np.zeros(0)
    seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    if len(xy) < 3 or float(seg.max()) > spacing * 0.25:
        # the bisection below walks vertex indices, so a sparse polyline is
        # densified first; dense 0.25 m contour lines are left untouched
        xy = resample_polyline(xy, spacing * 0.25)
        seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    s = cumlen(xy)
    if s[-1] < spacing * 0.5:
        return np.zeros((0, 2)), np.zeros(0)
    idx = np.arange(len(xy), dtype="float64")
    a = min(anchor, s[-1])
    cur = np.array([np.interp(a, s, xy[:, 0]), np.interp(a, s, xy[:, 1])])
    pts, arcs = [cur], [a]
    j = int(np.searchsorted(s, a)) + 1
    while j < len(xy):
        while j < len(xy) and math.hypot(xy[j, 0] - cur[0], xy[j, 1] - cur[1]) < spacing:
            j += 1
        if j >= len(xy):
            break
        lo, hi = j - 1, j
        while hi - lo > 0.4:
            mid = 0.5 * (lo + hi)
            mx = np.interp(mid, idx, xy[:, 0])
            my = np.interp(mid, idx, xy[:, 1])
            if math.hypot(mx - cur[0], my - cur[1]) < spacing:
                lo = mid
            else:
                hi = mid
        px = np.interp(hi, idx, xy[:, 0])
        py = np.interp(hi, idx, xy[:, 1])
        cur = np.array([px, py])
        pts.append(cur)
        arcs.append(float(np.interp(hi, idx, s)))
        j = int(hi) + 1
    return np.array(pts), np.array(arcs)


# ------------------------------------------------------------------ synthetic tests
def run_synthetic_tests():
    """Geometric assertions for the terrace stage (pure synthetic planes)."""
    res = {}
    ny, nx = 220, 220
    z = synth_plane(ny, nx, 0.20, 0.0)
    ex, nyv = gradient_components(z)
    assert abs(ex[100, 100] - 0.20) < 1e-9 and abs(nyv[100, 100]) < 1e-9, (ex[100, 100], nyv[100, 100])
    pct = np.hypot(ex, nyv) * 100.0
    assert abs(pct[100, 100] - 20.0) < 1e-6
    segs = contour_segments(z, 10.0)
    assert len(segs) == 1, len(segs)
    ln = segs[0]
    assert np.ptp(ln[:, 0]) < 1e-6 and np.ptp(ln[:, 1]) > 50, (np.ptp(ln[:, 0]), np.ptp(ln[:, 1]))
    res["east_rising_20pct"] = {
        "gx": ex[100, 100], "gy": nyv[100, 100], "slope_pct": pct[100, 100],
        "contour_runs_north_south": True, "contour_span_px": float(np.ptp(ln[:, 1])),
        "fixed_10m_elevation_interval_gives_row_gap_m": 10.0 / 0.20,
        "note": "on a 20% plane a 10 m elevation interval gives 50 m row spacing, so a fixed "
                "elevation step cannot hold the BMP 8-12 m band; only distance-driven marching can",
    }
    z2 = synth_plane(ny, nx, 0.0, 0.30)
    ex2, ny2 = gradient_components(z2)
    assert abs(ny2[100, 100] - 0.30) < 1e-9 and abs(ex2[100, 100]) < 1e-9
    ln2 = contour_segments(z2, 5.0)[0]
    assert np.ptp(ln2[:, 1]) < 1e-6 and np.ptp(ln2[:, 0]) > 50
    res["north_rising_30pct"] = {"gx": ex2[100, 100], "gy": ny2[100, 100],
                                 "contour_runs_east_west": True,
                                 "contour_span_px": float(np.ptp(ln2[:, 0]))}
    p45 = np.hypot(*gradient_components(synth_plane(10, 10, 0.45, 0.0))) * 100
    assert abs(p45[5, 5] - 45.0) < 1e-6
    res["steep_45pct"] = {"slope_pct": float(p45[5, 5]), "class": "steep_not_terrace"}

    gx = 0.22
    z3 = synth_plane(300, 380, gx, 0.0)
    comp = np.ones(z3.shape, bool)
    lines, diag = march_component(z3, comp, 0.5, TARGET_SPACING, MIN_ROW_SPACING,
                                  MAX_ROW_SPACING, MIN_RUN_LEN, smooth=False)
    assert len(lines) >= 5, (len(lines), diag)
    gaps = _row_gaps(sorted(lines, key=lambda a: float(a[:, 0].mean())), 0.5)
    assert gaps.min() >= MIN_ROW_SPACING - 1e-6, (gaps.min(), gaps)
    assert gaps.max() <= MAX_ROW_SPACING, (gaps.max(), gaps)
    res["marching_22pct_plane"] = {
        "rows": len(lines), "row_gap_min_m": float(gaps.min()), "row_gap_max_m": float(gaps.max()),
        "row_gap_mean_m": float(gaps.mean()), "target_m": TARGET_SPACING,
        "thresholds_m": [MIN_ROW_SPACING, MAX_ROW_SPACING],
        "fixed_elevation_step_would_give_m": TARGET_SPACING / gx,
        "regions_visited": diag.get("regions_visited"), "rounds": diag.get("rounds")}
    for part in lines:
        assert np.ptp(part[:, 0]) < 0.75, np.ptp(part[:, 0])
    res["marching_22pct_plane"]["rows_follow_contour_tangent"] = True
    z3n = synth_plane(300, 380, 0.0, 0.22)
    linesn, _ = march_component(z3n, np.ones(z3n.shape, bool), 0.5, TARGET_SPACING,
                                MIN_ROW_SPACING, MAX_ROW_SPACING, MIN_RUN_LEN, smooth=False)
    assert len(linesn) >= 5
    for part in linesn:
        assert np.ptp(part[:, 1]) < 0.75, np.ptp(part[:, 1])
    res["marching_north_rising_plane"] = {"rows": len(linesn), "rows_run_east_west": True}

    th = np.linspace(0, np.deg2rad(150), 400)
    arc = np.column_stack([20.0 * np.cos(th), 20.0 * np.sin(th)])
    p_ok, _ = place_points_on_line(arc, PLANT_SPACING)
    chord_ok = np.hypot(np.diff(p_ok[:, 0]), np.diff(p_ok[:, 1]))
    assert chord_ok.min() >= PLANT_SPACING - 1e-6, chord_ok.min()
    s = cumlen(arc)
    t = np.arange(0.0, s[-1], PLANT_SPACING)
    naive = np.column_stack([np.interp(t, s, arc[:, 0]), np.interp(t, s, arc[:, 1])])
    chord_naive = np.hypot(np.diff(naive[:, 0]), np.diff(naive[:, 1]))
    assert chord_naive.min() < PLANT_SPACING - 1e-3, chord_naive.min()
    res["point_chord_vs_arc"] = {"naive_arc_step_min_chord_m": float(chord_naive.min()),
                                 "euclidean_safe_min_chord_m": float(chord_ok.min()),
                                 "rule": "8.2 m Euclidean chord, not 8.2 m chainage"}

    rng = np.random.default_rng(7)
    pts = np.column_stack([rng.uniform(-60, 60, 900), rng.uniform(-60, 60, 900)])
    sh = SpatialHash(PLANT_SPACING, max(FLAT_SPACING, PLANT_SPACING, TRANSITION_SPACING))
    for i, (x, y) in enumerate(pts):
        sh.add(x, y, "terrace" if i % 3 else "flat", i)
    tree = cKDTree(pts)
    probes = 0
    for i in range(0, 900, 7):
        d_tree = tree.query(pts[i], k=2)[0][1]
        near = sh.nearest(pts[i][0], pts[i][1], exclude_id=i)
        d_hash = min(v[0] for v in near.values())
        assert abs(d_tree - d_hash) < 1e-9, (i, d_tree, d_hash)
        probes += 1
    sh2 = SpatialHash(PLANT_SPACING, FLAT_SPACING)
    sh2.add(0.0, 0.0, "flat", 0)
    sh2.add(PLANT_SPACING, 0.0, "flat", 1)
    near2 = sh2.nearest(PLANT_SPACING - 1e-9, 0.0, exclude_id=1)
    assert abs(near2["flat"][0] - PLANT_SPACING) < 1e-6, near2
    sh3 = SpatialHash(PLANT_SPACING, FLAT_SPACING)
    sh3.add(8.5, 0.0, "terrace", 10)
    sh3.add(9.0, 0.0, "flat", 11)
    ok3, near3 = sh3.clearance_ok(0.0, 0.0, "terrace")
    assert not ok3, near3
    sh4 = SpatialHash(PLANT_SPACING, FLAT_SPACING)
    sh4.add(8.5, 0.0, "terrace", 10)
    ok4, near4 = sh4.clearance_ok(0.0, 0.0, "terrace")
    assert ok4, near4
    res["pair_kind_clearance"] = {"single_nearest_would_accept": True,
                                  "per_kind_check_rejects_9m_flat_pair": True,
                                  "per_kind_check_accepts_8p5m_terrace_pair": True}
    assert required_spacing("flat", "flat") == FLAT_SPACING
    assert required_spacing("terrace", "terrace") == PLANT_SPACING
    assert required_spacing("flat", "terrace") == TRANSITION_SPACING
    res["spatial_hash"] = {"probes": probes, "cell_boundary_pair_m": PLANT_SPACING,
                           "pair_rules": {"flat-flat": FLAT_SPACING,
                                          "terrace-terrace": PLANT_SPACING,
                                          "flat-terrace_provisional": TRANSITION_SPACING}}

    zz = synth_plane(200, 220, 0.20, 0.0)
    comp7 = np.ones(zz.shape, bool)
    comp7[:, 100:120] = False
    lines7, _ = march_component(zz, comp7, 0.5, TARGET_SPACING, MIN_ROW_SPACING,
                                MAX_ROW_SPACING, MIN_RUN_LEN, smooth=False)
    bad = sum(int((((ln[:, 0] >= 100) & (ln[:, 0] < 120)).sum())) for ln in lines7)
    assert bad == 0, bad
    res["exclusion_clip"] = {"runs": len(lines7), "vertices_inside_hole": bad}

    z8 = synth_plane(320, 400, 0.22, 0.0)
    comp8 = np.zeros(z8.shape, bool)
    comp8[10:310, 176:276] = True
    seed = [np.column_stack([np.full(300, float(c)), np.arange(10, 310, 1.0)])
            for c in (190, 190 + int(round(30.0 / 0.5)))]
    g_before = _row_gaps(sorted(seed, key=lambda a: float(a[:, 0].mean())), 0.5)
    assert abs(g_before.max() - 30.0) < 1e-6, g_before
    phi8, _, _ = cross_slope_field(z8, comp8, 0.5, smooth=False)
    D0 = ndi.distance_transform_edt(~_rasterise_rows(comp8, seed)) * 0.5
    n_far_before = int((D0[comp8] > MAX_ROW_SPACING).sum())
    assert n_far_before > 0
    fs = {}
    filled = fill_gaps(phi8, comp8, seed, 0.5, MIN_ROW_SPACING, MAX_ROW_SPACING, MIN_RUN_LEN,
                       rounds=3, stats=fs)
    all8 = sorted(seed + filled, key=lambda a: float(a[:, 0].mean()))
    D1 = ndi.distance_transform_edt(~_rasterise_rows(comp8, all8)) * 0.5
    n_far_after = int((D1[comp8] > MAX_ROW_SPACING).sum())
    assert len(filled) >= 1, fs
    assert n_far_after < n_far_before, (n_far_before, n_far_after)
    g_after = _row_gaps(all8, 0.5)
    assert g_after.min() >= MIN_ROW_SPACING - 1e-6, g_after
    res["gap_fill"] = {"seed_rows": len(seed), "rows_added": len(filled),
                       "seed_gap_m": float(g_before.max()),
                       "gap_min_after_m": float(g_after.min()),
                       "gap_max_after_m": float(g_after.max()),
                       "cells_beyond_12m_before": n_far_before,
                       "cells_beyond_12m_after": n_far_after,
                       "reduction_fraction": float(1.0 - n_far_after / n_far_before),
                       "note": "coverage-driven insertion into residual regions; monotone repair, "
                               "not a guarantee that a 30 m seed gap closes fully in one pass"}

    def cls(p):
        if p > 40.0:
            return 2
        if p > 15.0:
            return 3
        return 6

    assert cls(15.0) == 6 and cls(15.0000001) == 3 and cls(40.0) == 3 and cls(40.0000001) == 2
    res["class_boundaries"] = {"15.0": cls(15.0), "15.0000001": cls(15.0000001),
                               "40.0": cls(40.0), "40.0000001": cls(40.0000001),
                               "convention": "BMP bands (15,30] and (30,40]; >40 not planted"}
    res["_all_passed"] = True
    return res


def _rasterise_rows(comp, rows):
    acc = np.zeros(comp.shape, bool)
    h, w = comp.shape
    for part in rows:
        ci = np.clip(np.rint(part[:, 0]).astype(int), 0, w - 1)
        ri = np.clip(np.rint(part[:, 1]).astype(int), 0, h - 1)
        acc[ri, ci] = True
    return acc


def _row_gaps(lines, res_m):
    gaps = []
    for a, b in zip(lines, lines[1:]):
        pa = np.column_stack([a[:, 0] * res_m, -a[:, 1] * res_m])
        pb = np.column_stack([b[:, 0] * res_m, -b[:, 1] * res_m])
        gaps.append(float(cKDTree(pb).query(resample_polyline(pa, 2.0), k=1)[0].min()))
    return np.array(gaps) if gaps else np.zeros(0)


# ------------------------------------------------------------------ marching core
def _prep(zz, comp, res_m, smooth):
    """Smooth `zz`; validity is taken from the DATA, not from `comp`.

    Using `comp` as the smoothing validity zeroes the Gaussian denominator near
    every component edge, which on narrow 15-40% ribbons discards much of the
    field.  Callers pass the full window DTM so smoothing sees neighbouring
    ground.
    """
    z = np.asarray(zz, dtype="float64")
    known = np.isfinite(z)
    if smooth:
        num = ndi.gaussian_filter(np.where(known, z, 0.0), SMOOTH_SIGMA_M / res_m, mode="nearest")
        den = ndi.gaussian_filter(known.astype("float64"), SMOOTH_SIGMA_M / res_m, mode="nearest")
        z = np.where(known & (den > 0.98), num / np.maximum(den, 1e-9), np.nan)
    else:
        z = np.where(known, z, np.nan)
    return z


def cross_slope_field(zsub, comp, res_m, smooth=True, seed_elev_pct=2.0):
    """phi = anisotropic cross-slope distance (metres).

    Edge cost is |ds . u_hat| where u_hat is the local unit upslope direction, so
    level sets of phi run ACROSS the steepest slope, i.e. contour-tangent
    curves.  Row spacing is enforced separately by a Euclidean distance field.
    """
    z = _prep(zsub, comp, res_m, smooth)
    gx, gy = gradient_components(z, res_m)
    mag = np.hypot(gx, gy)
    ok = np.isfinite(mag) & (mag > 1e-4) & comp
    ux = np.where(ok, gx / np.where(ok, mag, 1.0), 0.0)
    uy = np.where(ok, gy / np.where(ok, mag, 1.0), 0.0)
    h, w = z.shape
    idx = -np.ones((h, w), dtype=np.int64)
    ys, xs = np.nonzero(comp)
    n = len(ys)
    if n < 60:
        return None, None, {"reason": "no_finite_support"}
    idx[ys, xs] = np.arange(n)
    rows_, cols_, dat_ = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1)):
        r2, c2 = ys + dr, xs + dc
        inb = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        r2c, c2c = np.clip(r2, 0, h - 1), np.clip(c2, 0, w - 1)
        m = inb & comp[r2c, c2c]
        if not m.any():
            continue
        i0 = np.flatnonzero(m)
        i1 = idx[r2c[m], c2c[m]]
        ex, ey = dc * res_m, -dr * res_m
        mnx = 0.5 * (ux[ys[m], xs[m]] + ux[r2c[m], c2c[m]])
        mny = 0.5 * (uy[ys[m], xs[m]] + uy[r2c[m], c2c[m]])
        nm = np.hypot(mnx, mny)
        good = nm > 1e-6
        cost = np.zeros(len(i0))
        cost[good] = np.abs(ex * mnx[good] / nm[good] + ey * mny[good] / nm[good])
        rows_.append(i0[good])
        cols_.append(i1[good])
        dat_.append(cost[good])
    if not rows_:
        return None, None, {"reason": "no_graph_edges"}
    G = coo_matrix((np.concatenate(dat_), (np.concatenate(rows_), np.concatenate(cols_))),
                   shape=(n, n)).tocsr()
    zv = z[ys, xs]
    fin = np.isfinite(zv)
    if fin.sum() < 60:
        return None, None, {"reason": "no_finite_support"}
    thr = np.percentile(zv[fin], seed_elev_pct)
    roots = np.flatnonzero(fin & (zv <= thr))
    dist = dijkstra(G, directed=False, indices=roots.astype("int32"), min_only=True)
    phi = np.full((h, w), np.nan)
    phi[ys, xs] = np.where(np.isfinite(dist), dist, np.nan)
    diag = {"cells": int(n), "edges": int(G.nnz // 2), "roots": int(len(roots)),
            "unreachable": int((~np.isfinite(dist)).sum()),
            "phi_max": float(np.nanmax(phi[comp])) if np.isfinite(phi[comp]).any() else None}
    return phi, z, diag


def _accept(part, acc_local, acc_global, origin, res_m, w, h):
    ci = np.clip(np.rint(part[:, 0]).astype(int), 0, w - 1)
    ri = np.clip(np.rint(part[:, 1]).astype(int), 0, h - 1)
    acc_local[ri, ci] = True
    if acc_global is not None:
        r0, c0 = origin
        acc_global[np.clip(ri + r0, 0, acc_global.shape[0] - 1),
                   np.clip(ci + c0, 0, acc_global.shape[1] - 1)] = True


def march_component(zsub, comp, res_m, target, min_spacing, max_spacing, min_run,
                    smooth=True, accepted_global=None, global_origin=None,
                    max_rows=400, stats=None):
    """Grow NEW cross-slope alignments over one connected terrain component.

    Row SHAPE comes from level sets of the level field, genuine smoothed-DTM
    elevation contours by default.  Row SPACING is enforced independently: a
    candidate is accepted only where its Euclidean distance to every
    already-accepted row is >= min_spacing, and new rows are inserted from the
    downhill foot upward, so the layout converges toward `target` instead of a
    fixed elevation step.  Returns contour arrays in (col, row) window space.
    """
    if LEVEL_FIELD == "elevation":
        phi = _prep(zsub, comp, res_m, smooth)
        pdiag = {"field": "elevation"}
        lev = np.where(comp, phi, np.nan)
        step = ELEV_STEP_M
        reason_prefix = "elevation"
    else:
        phi, _, pdiag = cross_slope_field(zsub, comp, res_m, smooth)
        lev = phi
        step = PHI_STEP_M
        reason_prefix = "phi"
    if lev is None or phi is None:
        if stats is not None:
            stats.update(pdiag)
        return [], pdiag
    h, w = phi.shape
    local_acc = np.zeros((h, w), bool)

    def dist_map():
        if accepted_global is None:
            return ndi.distance_transform_edt(~local_acc) * res_m
        r0, c0 = global_origin
        sub = accepted_global[r0:r0 + h, c0:c0 + w]
        return ndi.distance_transform_edt(~sub) * res_m

    def candidate_rows(level, D, region, clearance):
        out = []
        for seg in contour_segments(lev, level):
            cols, rws = seg[:, 0], seg[:, 1]
            ci = np.clip(np.rint(cols).astype(int), 0, w - 1)
            ri = np.clip(np.rint(rws).astype(int), 0, h - 1)
            inside = comp[ri, ci]
            if region is not None:
                inside &= region[ri, ci]
            dd = D[ri, ci]
            keep = inside & (dd >= clearance - 1e-9)
            for a, b in simplify_runs(keep):
                if b - a < 1:
                    continue
                out.append(np.column_stack([cols[a:b + 1], rws[a:b + 1]]))
        return out

    def length_ok(part):
        loc = np.column_stack([part[:, 0] * res_m, -part[:, 1] * res_m])
        return float(cumlen(loc)[-1])

    rows = []
    diag = {"levels_tried": 0, "runs_short_rejected": 0, "runs_short_rejected_m": 0.0,
            "rows_proposed": 0, "rows_trim_dropped": 0}
    diag.update({k: v for k, v in pdiag.items() if k != "reason"})

    pv = lev[comp]
    pv = pv[np.isfinite(pv)]
    if len(pv) < 60:
        diag["reason"] = f"no_finite_{reason_prefix}"
        if stats is not None:
            stats.update(diag)
        return [], diag
    lv0, lv1 = float(np.percentile(pv, 1.0)), float(np.percentile(pv, 99.0))
    if lv1 - lv0 < 2.0 * step:
        diag["reason"] = f"{reason_prefix}_span_too_small"
        if stats is not None:
            stats.update(diag)
        return [], diag
    n_levels = int((lv1 - lv0) / step) + 1
    for i in range(n_levels):
        lvl = lv0 + i * step
        D = dist_map()
        got = []
        for part in candidate_rows(lvl, D, None, target):
            L = length_ok(part)
            if L < min_run:
                diag["runs_short_rejected"] += 1
                diag["runs_short_rejected_m"] += L
                continue
            got.append(part)
        diag["levels_tried"] += 1
        if not got:
            continue
        for part in got:
            ci = np.clip(np.rint(part[:, 0]).astype(int), 0, w - 1)
            ri = np.clip(np.rint(part[:, 1]).astype(int), 0, h - 1)
            dnow = dist_map()
            if not np.all(dnow[ri, ci] >= min_spacing - 1e-9):
                diag["runs_same_level_conflict"] = diag.get("runs_same_level_conflict", 0) + 1
                continue
            _accept(part, local_acc, accepted_global, global_origin, res_m, w, h)
            rows.append(part)
            diag["rows_proposed"] += 1
        if len(rows) >= max_rows:
            break
    if not rows:
        diag["reason"] = "no_row_cleared_target_spacing"
    if stats is not None:
        stats.update(diag)
    return rows, diag


def fill_gaps(phi, comp, lines, res_m, min_spacing, max_spacing, min_run, rounds=1,
              stats=None):
    """Coverage-driven repair: insert cross-slope rows inside residual regions wider than 12 m.

    Operates on residual connected components of `comp` whose distance to every
    accepted row exceeds max_spacing.  Each insertion is re-checked against the
    8 m clearance.
    """
    if not lines or phi is None:
        return []
    h, w = comp.shape
    acc = _rasterise_rows(comp, lines)
    added = []
    stat = {"rounds": 0, "regions": 0, "accepted": 0, "rejected_short": 0,
            "residual_px_before": 0, "residual_px_after": 0}
    for rnd in range(rounds):
        D = ndi.distance_transform_edt(~acc) * res_m
        res_mask = comp & (D > max_spacing)
        stat["residual_px_before" if rnd == 0 else "residual_px_after"] = int(res_mask.sum())
        if not res_mask.any():
            break
        lab, n = ndi.label(res_mask, structure=np.ones((3, 3), "uint8"))
        if n == 0:
            break
        sizes = np.bincount(lab.ravel())
        stat["rounds"] += 1
        for k in range(1, n + 1):
            if sizes[k] < 120:
                continue
            sel = lab == k
            rr, cc = np.nonzero(sel)
            jj = int(np.argmax(D[rr, cc]))
            lvl = float(phi[rr[jj], cc[jj]])
            if not np.isfinite(lvl):
                continue
            stat["regions"] += 1
            for seg in contour_segments(phi, lvl):
                cols, rws = seg[:, 0], seg[:, 1]
                ci = np.clip(np.rint(cols).astype(int), 0, w - 1)
                ri = np.clip(np.rint(rws).astype(int), 0, h - 1)
                keep = comp[ri, ci] & sel[ri, ci] & (D[ri, ci] >= min_spacing - 1e-9)
                for a, b in simplify_runs(keep):
                    if b - a < 1:
                        continue
                    part = np.column_stack([cols[a:b + 1], rws[a:b + 1]])
                    loc = np.column_stack([part[:, 0] * res_m, -part[:, 1] * res_m])
                    if float(cumlen(loc)[-1]) < min_run:
                        stat["rejected_short"] += 1
                        continue
                    ci2 = np.clip(np.rint(part[:, 0]).astype(int), 0, w - 1)
                    ri2 = np.clip(np.rint(part[:, 1]).astype(int), 0, h - 1)
                    if not np.all(D[ri2, ci2] >= min_spacing - 1e-9):
                        continue
                    acc[ri2, ci2] = True
                    added.append(part)
                    stat["accepted"] += 1
    D = ndi.distance_transform_edt(~acc) * res_m
    stat["residual_px_after"] = int((comp & (D > max_spacing)).sum())
    if stats is not None:
        stats.update(stat)
    return added


def _nudge_along(xy, arc, delta):
    s = cumlen(xy)
    a = min(arc + delta, s[-1])
    return (float(np.interp(a, s, xy[:, 0])), float(np.interp(a, s, xy[:, 1])))


def _mk_line(b, k, si, xy, provenance, block_ids, block_names):
    return {"block_row": b, "block_id": block_ids[b], "block_name": block_names[b],
            "component": int(k), "row_seq": int(si),
            "xy": np.asarray(xy, dtype="float64"), "provenance": provenance}


# ------------------------------------------------------------------ scene assembly
def build_design_support(zsmooth, observed, terr, positive_mask, bid, classified_steep,
                         res_m, apron_m=DESIGN_APRON_M):
    """Design support = published band | smoothed same-band apron within apron_m.

    The published 15-40% band can be narrow slivers; joining each band to
    permitted, non-steep, in-block ground within `apron_m` lets a row run
    continuously.  It is a modelling construct, not a planting rule: reported
    areas stay measured on the untouched band.
    """
    near_band = ndi.distance_transform_edt(~terr) <= apron_m / res_m
    gx_s, gy_s = gradient_components(zsmooth, res_m)
    slope_smooth = np.hypot(gx_s, gy_s) * 100.0
    apron = near_band & positive_mask & (bid > 0) & observed & ~classified_steep & ~terr
    apron &= (slope_smooth > 15.0) & (slope_smooth <= 40.0)
    support = (terr | apron) & observed
    return support, apron


def load_scene(dtm, blocks, positive=None, excluded=None, *, block_suffix=None,
               landuse_suffix=None, block_id_key="ID_BLOK", block_name_key="BLOK",
               landuse_key="LANDUSE", positive_value="Areal Tanam",
               domain_raster=None, domain_values=(3,), domain_class=3,
               support_raster=None, epsg=None, log=None):
    """Assemble the standard local terrain/support/exclusion context.

    * `dtm`            single-band north-up GeoTIFF, 0.5 m native convention.
    * `blocks`         GeoJSON or zipped shapefile (`block_suffix` selects the
                       .shp member) with one polygon per block.
    * `positive` / `excluded`  GeoJSON/zip polygon layers.  Without them, a
                       `landuse_suffix` layer inside the block zip is split on
                       `landuse_key`; with neither, the blocks are positive and
                       nothing is excluded.
    * `domain_raster`  optional previous status raster; pixels equal to
                       `domain_values` (default class 3) are the terrace domain.
    * `support_raster` optional terrain-support mask; default is the design
                       support (band | apron) rebuilt from the DTM.

    Returns a `TerrainContext` with `crs`, `epsg`, `cls_old`, `apron`,
    `pos_mask`, `exc_mask`, `observed` attached.  `cls_old` is the supplied
    domain raster when given, else the flat-stage residual classes recomputed
    from the DTM without the optional E*/probability gates.
    """
    say = log or (lambda *_: None)
    zf, T, crs, nodata = load_dtm(dtm)
    C.check_north_up(T)
    observed = known_mask(zf, nodata)
    res_m = float(T.a)
    H, W = zf.shape
    epsg = int(epsg) if epsg is not None else epsg_tag(crs)

    block_items = read_polygons(blocks, suffix=block_suffix)
    block_geoms = [g for g, _ in block_items]
    block_ids, block_names = block_attributes(block_items, block_id_key, block_name_key)
    pos_geoms = exc_geoms = None
    if positive is not None:
        pos_geoms = [g for g, _ in read_polygons(positive, suffix=None)]
    if excluded is not None:
        exc_geoms = [g for g, _ in read_polygons(excluded, suffix=None)]
    if (pos_geoms is None or exc_geoms is None) and landuse_suffix and str(blocks).lower().endswith(".zip"):
        land_items = read_polygons(blocks, suffix=landuse_suffix)
        lp, le = split_landuse(land_items, landuse_key, positive_value)
        pos_geoms = lp if pos_geoms is None else pos_geoms
        exc_geoms = le if exc_geoms is None else exc_geoms
    if pos_geoms is None:
        pos_geoms = list(block_geoms)
    if exc_geoms is None:
        exc_geoms = []

    bid = rasterize([(mapping(g), i + 1) for i, g in enumerate(block_geoms)],
                    out_shape=(H, W), transform=T, dtype="uint16", all_touched=False)
    if int(bid.max()) != len(block_geoms):
        raise ValueError("block raster did not reproduce every block polygon")
    posm = rasterize([(mapping(g), 1) for g in pos_geoms], out_shape=(H, W), transform=T,
                     dtype="uint8").astype(bool)
    excm = rasterize([(mapping(g), 1) for g in exc_geoms], out_shape=(H, W), transform=T,
                     dtype="uint8").astype(bool)
    # A default positive layer is the block footprint, so exclusion normally sits
    # inside it: exclusions win through `allowed = pos & ~exc` and the exact
    # per-point/per-sample reference check, never through a mask overlap error.

    slope = slope_percent(zf, observed, res_m).astype("float32")
    zsmooth = _prep(zf, None, res_m, True).astype("float32")

    if domain_raster is not None:
        import rasterio

        with rasterio.open(domain_raster) as d:
            if (d.height, d.width) != (H, W) or not d.transform.almost_equals(T):
                raise ValueError("domain raster grid does not match the DTM")
            dom_arr = d.read(1)
        cls_old = dom_arr.astype("uint8")
        terr = np.isin(dom_arr, [int(v) for v in domain_values]) & observed
    else:
        from . import bmp_flat

        terr = observed & posm & ~excm & (bid > 0) & (slope > 15.0) & (slope <= 40.0)
        cls_old = bmp_flat.classify_pixels(slope, observed & (bid > 0),
                                           posm & ~excm & (bid > 0), bid > 0)
    if terr.any():
        bad = terr & ~((slope > 15.0) & (slope <= 40.0))
        if bad.any():
            raise ValueError("terrace domain outside the 15-40%% band at %d cells" % int(bad.sum()))

    if support_raster is not None:
        support, _ = load_mask(support_raster)
        if support.shape != zf.shape:
            raise ValueError("support raster shape does not match the DTM")
        support = support & observed
        apron = np.zeros_like(terr)
    else:
        support, apron = build_design_support(zsmooth, observed, terr, posm & ~excm, bid,
                                               cls_old == 2, res_m)
    # Pixel masks are a superset at sub-pixel edges; lines and points are always
    # checked against the exact source polygons, so support may touch an
    # exclusion boundary without being clipped here.

    ctx = C.TerrainContext(zsmooth, support, slope, T, ExactRef(pos_geoms, exc_geoms),
                           block_geoms, bid, terr, block_ids, block_names, cls_old=cls_old)
    ctx.crs = crs
    ctx.epsg = epsg
    ctx.nodata = nodata
    ctx.observed = observed
    ctx.apron = apron
    ctx.pos_mask = posm
    ctx.exc_mask = excm
    say("scene: %d blocks, %d positive, %d excluded polygons; terr %.2f ha; support %.2f ha" % (
        len(block_geoms), len(pos_geoms), len(exc_geoms),
        terr.sum() * C.cell_ha(res_m), support.sum() * C.cell_ha(res_m)))
    return ctx


# ------------------------------------------------------------------ proposal generation
def generate_proposal(ctx, flat_xy=None, *, target=TARGET_SPACING,
                      min_spacing=MIN_ROW_SPACING, max_spacing=MAX_ROW_SPACING,
                      min_run=MIN_RUN_LEN, min_comp_px=MIN_COMP_PX,
                      skip_gap_fill=False, max_fill_rounds=MAX_FILL_ROUNDS,
                      smooth=False, limit_blocks=None, max_rows=400, log=None):
    """Run the terrace proposal over every block that carries design support.

    Rows are generated by `march_component` per block window over the whole
    design support (one march per block, not per ribbon component), clipped at
    the exact source boundaries, then gap-filled and converted to 8.2 m planting
    points jointly with the retained flat points through one shared spatial hash.
    Returns a dict with lines, terrace points, rejected entries and diagnostics.
    """
    say = log or (lambda *_: None)
    T, H, W, res_m = ctx.T, ctx.H, ctx.W, ctx.res_m
    bid, terr, support = ctx.bid, ctx.terr, ctx.support
    ref = ctx.ref
    nb = len(ctx.block_geoms)
    flat_xy = np.zeros((0, 2)) if flat_xy is None else np.asarray(flat_xy, dtype="float64").reshape(-1, 2)

    cnt = np.bincount(bid[support].astype(np.int64), minlength=nb + 1)
    order = [b for b in range(1, nb + 1) if cnt[b] > 0]
    order.sort(key=lambda b: -int(cnt[b]))
    if limit_blocks:
        order = order[:limit_blocks]
    say("%d blocks contain terrace design support" % len(order))

    accepted = np.zeros((H, W), bool)
    lines = []
    rejected = []
    block_diag = {}
    fill_total = {"rounds": 0, "regions": 0, "accepted": 0, "rejected_short": 0}
    march_tot = {"levels_tried": 0, "runs_short_rejected": 0, "runs_short_rejected_m": 0.0,
                 "rows_proposed": 0, "runs_same_level_conflict": 0}

    for bi in order:
        b = bi - 1
        geom = ctx.block_geoms[b]
        minx, miny, maxx, maxy = geom.bounds
        c0 = max(0, int(math.floor((minx - T.c) / T.a)) - 8)
        c1 = min(W, int(math.ceil((maxx - T.c) / T.a)) + 8)
        r0 = max(0, int(math.floor((T.f - maxy) / (-T.e))) - 8)
        r1 = min(H, int(math.ceil((T.f - miny) / (-T.e))) + 8)
        if c1 - c0 < 4 or r1 - r0 < 4:
            raise AssertionError((ctx.block_ids[b], r0, r1, c0, c1, geom.bounds))
        if not (bid[r0:r1, c0:c1] == bi).any():
            raise AssertionError((ctx.block_ids[b], "window misses raster footprint"))
        zwin = ctx.z[r0:r1, c0:c1]
        npx = int((terr[r0:r1, c0:c1] & np.isfinite(zwin) & (bid[r0:r1, c0:c1] == bi)).sum())
        dom = support[r0:r1, c0:c1] & np.isfinite(zwin) & (bid[r0:r1, c0:c1] == bi)
        spos = int(dom.sum())
        if spos == 0:
            continue
        lab, ncomp = ndi.label(dom, structure=np.ones((3, 3), "uint8"))
        sizes = np.bincount(lab.ravel())
        big = [k for k in range(1, ncomp + 1) if sizes[k] >= min_comp_px]
        small_px = int(sum(sizes[k] for k in range(1, ncomp + 1) if sizes[k] < min_comp_px))
        b_rows = 0
        b_fill = 0
        # ONE march per block over the whole design support: the 15-40% ribbons
        # are slivers, so a per-component march degenerates.  Components only
        # tag rows with a stable parent id.
        if big:
            st = {}
            rows, diag = march_component(zwin, dom, res_m, target, min_spacing, max_spacing,
                                         min_run, smooth=smooth, accepted_global=accepted,
                                         global_origin=(r0, c0), max_rows=max_rows, stats=st)
            for kk in march_tot:
                march_tot[kk] += type(march_tot[kk])(st.get(kk, 0))
            if not rows:
                rejected.append({"block_row": b, "block_id": ctx.block_ids[b], "component": 0,
                                 "component_px": int(spos),
                                 "reason": diag.get("reason", "no_row_accepted"),
                                 "detail": {kk: v for kk, v in diag.items() if kk != "reason"}})
            else:
                if not skip_gap_fill:
                    fs = {}
                    phi_c = np.where(dom, zwin, np.nan)
                    extra = fill_gaps(phi_c, dom, rows, res_m, min_spacing, max_spacing,
                                      min_run, rounds=max_fill_rounds, stats=fs)
                    for kk in fill_total:
                        fill_total[kk] += int(fs.get(kk, 0))
                    for part in extra:
                        ci = np.clip(np.rint(part[:, 0]).astype(int) + c0, 0, W - 1)
                        ri = np.clip(np.rint(part[:, 1]).astype(int) + r0, 0, H - 1)
                        accepted[ri, ci] = True
                    rows = rows + extra
                    b_fill += len(extra)
                # order rows downhill -> uphill by mean elevation for stable chainage
                zfill = np.where(dom, zwin, np.nan)
                elev = [float(np.nanmean(zfill[
                    np.clip(np.rint(p[:, 1]).astype(int), 0, zwin.shape[0] - 1),
                    np.clip(np.rint(p[:, 0]).astype(int), 0, zwin.shape[1] - 1)]))
                    for p in rows]
                for si, part in enumerate([r for _, r in sorted(zip(elev, rows),
                                                                key=lambda t: t[0])]):
                    vals = lab[np.clip(np.rint(part[:, 1]).astype(int), 0, dom.shape[0] - 1),
                               np.clip(np.rint(part[:, 0]).astype(int), 0, dom.shape[1] - 1)]
                    vals = vals[vals > 0]
                    k = int(np.bincount(vals).argmax()) if len(vals) else 0
                    xy = px_to_xy(T, part[:, 0] + c0, part[:, 1] + r0)
                    dense = resample_polyline(xy, 0.25)
                    ok = ref.ok(dense, geom)
                    if ok.all():
                        lines.append(_mk_line(b, k, si, xy, "accepted", ctx.block_ids, ctx.block_names))
                        b_rows += 1
                        continue
                    kept_any = False
                    for a, b2 in simplify_runs(ok):
                        if b2 - a < 4:
                            continue
                        seg = dense[a:b2 + 1]
                        L = float(cumlen(seg)[-1])
                        if L < min_run:
                            rejected.append({"block_row": b, "block_id": ctx.block_ids[b],
                                             "component": k, "row_seq": si,
                                             "reason": "source_clip_below_min_run",
                                             "length_m": L})
                            continue
                        lines.append(_mk_line(b, k, si, seg, "source_geometry_clipped",
                                              ctx.block_ids, ctx.block_names))
                        b_rows += 1
                        kept_any = True
                    rejected.append({"block_row": b, "block_id": ctx.block_ids[b], "component": k,
                                     "row_seq": si, "reason": "source_geometry_partial_clip",
                                     "kept_fraction": float(ok.mean()), "kept": kept_any})
        block_diag[bi] = {"terrace_px": npx, "support_px": spos, "components": int(ncomp),
                          "components_used": len(big), "small_component_px": small_px,
                          "rows": b_rows, "gap_fill_rows": b_fill}
        say("block %s: band %.2f ha | support %.2f ha | %d comps | %d rows (%d gap-fill)" % (
            ctx.block_ids[b], npx * C.cell_ha(res_m), spos * C.cell_ha(res_m), ncomp, b_rows, b_fill))

    for i, ln in enumerate(lines):
        ln["line_id"] = "T%03d-%05d-%03d-%05d" % (ln["block_row"], ln["component"],
                                                 ln["row_seq"], i)
        ln["parent_id"] = "PARENT-T%03d-%05d" % (ln["block_row"], ln["component"])
        ln["length_m"] = float(cumlen(ln["xy"])[-1])

    # ---- planting points jointly with the retained flat points
    sh = SpatialHash(PLANT_SPACING, max(FLAT_SPACING, PLANT_SPACING, TRANSITION_SPACING))
    for i, (x, y) in enumerate(flat_xy):
        sh.add(x, y, "flat", i)
    terr_pts = []
    pt_rejected = []
    n_cand = 0
    pid = 0
    for ln in lines:
        pts, arcs = place_points_on_line(ln["xy"], PLANT_SPACING, anchor=0.5)
        for (x, y), arc in zip(pts, arcs):
            n_cand += 1
            best = None
            last_near = {}
            last_xy = (x, y)
            for step in range(0, 13):
                cand = _nudge_along(ln["xy"], arc, step * 0.5)
                ok_pair, near = sh.clearance_ok(cand[0], cand[1], "terrace")
                if ok_pair:
                    best = (cand, step * 0.5)
                    break
                last_near, last_xy = near, cand
            if best is None:
                worst_kind, worst_d, worst_need = None, None, None
                for kb, (d, _pid) in last_near.items():
                    need = required_spacing("terrace", kb)
                    if worst_d is None or (d - need) < (worst_d - worst_need):
                        worst_kind, worst_d, worst_need = kb, d, need
                pt_rejected.append({"block_row": ln["block_row"], "block_id": ln["block_id"],
                                    "line_id": ln["line_id"], "x": last_xy[0], "y": last_xy[1],
                                    "reason": "spacing_conflict", "nearest_kind": worst_kind,
                                    "nearest_m": worst_d, "required_m": worst_need})
                continue
            cand, nudge = best
            if not ref.ok(np.array([cand]), ctx.block_geoms[ln["block_row"]])[0]:
                pt_rejected.append({"block_row": ln["block_row"], "block_id": ln["block_id"],
                                    "line_id": ln["line_id"], "x": cand[0], "y": cand[1],
                                    "reason": "source_geometry"})
                continue
            pid += 1
            sh.add(cand[0], cand[1], "terrace", pid)
            terr_pts.append({"point_id": "P%07d" % pid, "x": float(cand[0]), "y": float(cand[1]),
                             "block_row": ln["block_row"], "block_id": ln["block_id"],
                             "block_name": ln["block_name"], "line_id": ln["line_id"],
                             "parent_id": ln["parent_id"], "chainage_m": float(arc),
                             "nudge_m": float(nudge), "line_length_m": ln["length_m"],
                             "provenance": ln["provenance"], "sumber": "baru",
                             "field_approved": False})
    say("generated %d alignment rows; terrace points %d of %d candidates (%d rejected)" % (
        len(lines), len(terr_pts), n_cand, len(pt_rejected)))
    return {"lines": lines, "terr_pts": terr_pts, "pt_rejected": pt_rejected, "rejected": rejected,
            "block_diag": block_diag, "march_tot": march_tot, "fill_total": fill_total,
            "accepted_mask": accepted, "n_cand": n_cand}


def partition_terrace(cls_old, terr, lines, T, res_m=0.5):
    """Split the old class 3 into 7..10 using distance to the accepted lines.

    7 corridor (<= 5 m), 8 between rows (5..12 m), 9 unresolved gap (> 12 m),
    10 component smaller than MIN_COMP_PX.  Other classes are untouched.
    """
    terr = np.asarray(terr, bool)
    H, W = cls_old.shape
    cls_new = np.asarray(cls_old).astype("uint8").copy()
    acc_mask = np.zeros((H, W), bool)
    for ln in lines:
        ci = np.clip(np.rint((ln["xy"][:, 0] - T.c) / T.a - 0.5).astype(int), 0, W - 1)
        ri = np.clip(np.rint((ln["xy"][:, 1] - T.f) / T.e - 0.5).astype(int), 0, H - 1)
        acc_mask[ri, ci] = True
    Dpx = ndi.distance_transform_edt(~acc_mask) * res_m
    lab_env, _ = ndi.label(terr, structure=np.ones((3, 3), "uint8"))
    sz_env = np.bincount(lab_env.ravel())
    small_lab = sz_env < MIN_COMP_PX
    small_lab[0] = False
    small_mask = small_lab[lab_env] & terr
    part = np.zeros(int(terr.sum()), dtype="uint8")
    dd = Dpx[terr]
    sm = small_mask[terr]
    part[(dd <= CORRIDOR_M) & ~sm] = 7
    part[(dd > CORRIDOR_M) & (dd <= MAX_ROW_SPACING) & ~sm] = 8
    part[(dd > MAX_ROW_SPACING) & ~sm] = 9
    part[sm] = 10
    cls_new[terr] = part
    if int((cls_new == 3).sum()) != 0:
        raise AssertionError("terrace domain class 3 was not fully partitioned")
    for k in (0, 1, 2, 4, 5, 6):
        if int((cls_new == k).sum()) != int((np.asarray(cls_old) == k).sum()):
            raise AssertionError("class %d changed outside the terrace domain" % k)
    counts = {k: int((cls_new == k).sum()) for k in (7, 8, 9, 10)}
    return cls_new, Dpx, counts


# ------------------------------------------------------------------ exports
def write_lines(out, lines, epsg):
    """LineString GeoJSON + CSV for the proposed alignments."""
    out = Path(out)
    feats = ({"type": "Feature",
              "geometry": {"type": "LineString",
                           "coordinates": [[round(float(x), 3), round(float(y), 3)]
                                           for x, y in ln["xy"]]},
              "properties": {"line_id": ln["line_id"], "parent_id": ln["parent_id"],
                             "block_id": ln["block_id"], "block_name": ln["block_name"],
                             "length_m": round(ln["length_m"], 2), "newly_generated": True,
                             "field_approved": False, "provenance": ln["provenance"],
                             "design_source": "DETERMINISTIC_TERRAIN_BMP_PROPOSAL"}}
             for ln in lines)
    C.write_feature_collection(out / ("teras_alignments_EPSG%s.geojson" % epsg),
                               "new_terrace_alignments", feats, epsg)
    with (out / "teras_alignments.csv").open("w", newline="") as h:
        wr = csv.writer(h)
        wr.writerow(["line_id", "parent_id", "block_row", "block_id", "block_name", "component",
                     "row_seq", "length_m", "vertices", "provenance", "newly_generated",
                     "field_approved", "design_source"])
        for ln in lines:
            wr.writerow([ln["line_id"], ln["parent_id"], ln["block_row"], ln["block_id"],
                         ln["block_name"], ln["component"], ln["row_seq"],
                         round(ln["length_m"], 3), len(ln["xy"]), ln["provenance"], True, False,
                         "DETERMINISTIC_TERRAIN_BMP_PROPOSAL"])
    return out


def write_points(out, terr_pts, flat_xy, epsg):
    """Terrace point CSV/GeoJSON plus the combined flat+terrace point list."""
    out = Path(out)
    cols = ["point_id", "x", "y", "block_row", "block_id", "block_name", "line_id", "parent_id",
            "chainage_m", "nudge_m", "line_length_m", "E_star", "probability", "provenance",
            "field_approved", "design_source"]
    with (out / ("titik_teras_EPSG%s.csv" % epsg)).open("w", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=cols)
        wr.writeheader()
        for pt in terr_pts:
            r = {k: pt.get(k) for k in cols}
            r["x"] = round(pt["x"], 4)
            r["y"] = round(pt["y"], 4)
            r["chainage_m"] = round(pt["chainage_m"], 3)
            r["nudge_m"] = round(pt["nudge_m"], 2)
            r["line_length_m"] = round(pt["line_length_m"], 2)
            r["E_star"] = None if pt.get("E_star") is None else round(pt["E_star"], 6)
            r["probability"] = None if pt.get("probability") is None else round(pt["probability"], 6)
            r["field_approved"] = False
            r["design_source"] = "DETERMINISTIC_TERRAIN_BMP_PROPOSAL"
            wr.writerow(r)
    feats = ({"type": "Feature",
              "geometry": {"type": "Point",
                           "coordinates": [round(pt["x"], 4), round(pt["y"], 4)]},
              "properties": {"point_id": pt["point_id"], "block_id": pt["block_id"],
                             "line_id": pt["line_id"], "parent_id": pt["parent_id"],
                             "chainage_m": round(pt["chainage_m"], 2),
                             "newly_generated": True, "field_approved": False}}
             for pt in terr_pts)
    C.write_feature_collection(out / ("titik_teras_EPSG%s.geojson" % epsg),
                               "new_terrace_points", feats, epsg)
    with (out / "titik_gabungan_datar_teras.csv").open("w", newline="") as h:
        wr = csv.writer(h)
        wr.writerow(["point_id", "kind", "x", "y", "block_id", "line_id"])
        for i, (x, y) in enumerate(flat_xy):
            wr.writerow(["F%d" % i, "flat_retained", round(float(x), 4), round(float(y), 4), "", ""])
        for pt in terr_pts:
            wr.writerow([pt["point_id"], "terrace_new", round(pt["x"], 4), round(pt["y"], 4),
                         pt["block_id"], pt["line_id"]])
    return out


def write_accounting(out, cls_old, cls_new, bid, block_ids, block_names, block_geoms,
                     lines, terr_pts, block_diag, res_m=0.5):
    """Per-block terrace accounting CSV (rows for every block polygon)."""
    out = Path(out)
    cell = C.cell_ha(res_m)
    rows = []
    for b in range(len(block_ids)):
        m = bid == (b + 1)
        poly_ha = block_geoms[b].area / 1e4
        if not m.any():
            rows.append(dict(block_row=b, block_id=block_ids[b], block_name=block_names[b],
                             ha_polygon=round(poly_ha, 4), ha_terrace_domain=0.0,
                             ha_raster_block=0.0, ha_corridor=0.0, ha_between_rows=0.0,
                             ha_gap_gt12=0.0, ha_too_small=0.0, pct_domain_in_corridor=0.0,
                             components=0, components_used=0, rows_generated=0,
                             gap_fill_rows=0, points_generated=0, status="no_raster_footprint"))
            continue
        c_old = np.bincount(np.asarray(cls_old)[m], minlength=8)
        c_new = np.bincount(np.asarray(cls_new)[m], minlength=11)
        terr_px = int(c_old[3])
        cov = int(c_new[7])
        nl = sum(1 for ln in lines if ln["block_row"] == b)
        npt = sum(1 for pt in terr_pts if pt["block_row"] == b)
        d = block_diag.get(b + 1, {})
        if terr_px == 0:
            status = "no_terrace_domain"
        elif nl == 0:
            status = "terrace_domain_unresolved"
        elif cov / terr_px < 0.25:
            status = "partially_generated_low_coverage"
        else:
            status = "generated"
        rows.append(dict(
            block_row=b, block_id=block_ids[b], block_name=block_names[b],
            ha_polygon=round(poly_ha, 4),
            ha_terrace_domain=round(terr_px * cell, 4),
            ha_raster_block=round(float(c_old.sum() * cell), 4),
            ha_corridor=round(cov * cell, 4),
            ha_between_rows=round(c_new[8] * cell, 4),
            ha_gap_gt12=round(c_new[9] * cell, 4),
            ha_too_small=round(c_new[10] * cell, 4),
            pct_domain_in_corridor=round(100.0 * cov / terr_px, 2) if terr_px else 0.0,
            components=d.get("components", 0), components_used=d.get("components_used", 0),
            rows_generated=nl, gap_fill_rows=d.get("gap_fill_rows", 0),
            points_generated=npt, status=status))
    with (out / "akuntansi_teras_per_blok.csv").open("w", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return rows


def point_spacing_audit(terr_xy, flat_xy):
    """Count pairwise spacing violations among terrace and flat points."""
    terr_xy = np.asarray(terr_xy, dtype="float64").reshape(-1, 2)
    flat_xy = np.asarray(flat_xy, dtype="float64").reshape(-1, 2)
    all_xy = np.vstack([flat_xy, terr_xy]) if len(flat_xy) else terr_xy
    if len(all_xy) < 2:
        return {"n_titik_teras": int(len(terr_xy)), "n_titik_datar": int(len(flat_xy)),
                "n_pasangan_dalam_9_2m": 0, "violations_total": 0, "violations_terrace_terrace": 0}
    kinds = np.array(["flat"] * len(flat_xy) + ["terrace"] * len(terr_xy))
    tree = cKDTree(all_xy)
    pairs = tree.query_pairs(max(FLAT_SPACING, PLANT_SPACING, TRANSITION_SPACING) + 1e-9,
                             output_type="ndarray")
    viol = viol_tt = 0
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        dd = np.hypot(all_xy[i, 0] - all_xy[j, 0], all_xy[i, 1] - all_xy[j, 1])
        both_flat = (kinds[i] == "flat") & (kinds[j] == "flat")
        both_terr = (kinds[i] == "terrace") & (kinds[j] == "terrace")
        req = np.where(both_flat, FLAT_SPACING, np.where(both_terr, PLANT_SPACING, TRANSITION_SPACING))
        bad = dd < req - 1e-3   # 1 mm tolerance: CSV coordinates are rounded to 4 decimals
        viol = int(bad.sum())
        viol_tt = int((bad & both_terr).sum())
    return {"n_titik_teras": int(len(terr_xy)), "n_titik_datar": int(len(flat_xy)),
            "n_pasangan_dalam_9_2m": int(len(pairs)), "violations_total": viol,
            "violations_terrace_terrace": viol_tt}


def summarise_terrace(out, ctx, cls_old, cls_new, lines, terr_pts, pt_rejected, rejected,
                      block_diag, march_tot, fill_total, flat_xy, terr_xy, tests, params,
                      domain_cov):
    """Write ringkasan_teras.json; returns the summary dict."""
    out = Path(out)
    res_m = ctx.res_m
    cell = C.cell_ha(res_m)
    terr = ctx.terr
    t3 = int((np.asarray(cls_old) == 3).sum())
    counts_new = {int(k): int((cls_new == k).sum()) for k in np.unique(cls_new)}
    part = {k: counts_new.get(k, 0) for k in (7, 8, 9, 10)}
    if sum(part.values()) != t3:
        raise AssertionError("terrace partition %s does not sum to the class-3 domain %d" % (part, t3))
    lengths = np.array([ln["length_m"] for ln in lines], dtype="float64")
    summary = {
        "scenario": "DETERMINISTIC_TERRAIN_BMP_TERRACE_PROPOSAL",
        "scenario_note": "not unmodified U-Net output; no E* or model-probability gate",
        "parameters": params,
        "lattice": {"row_target_m": TARGET_SPACING, "row_band_m": [MIN_ROW_SPACING, MAX_ROW_SPACING],
                    "plant_spacing_m": PLANT_SPACING, "flat_spacing_m": FLAT_SPACING,
                    "transition_spacing_m": TRANSITION_SPACING, "transition_is_bmp": False},
        "synthetic_tests": tests,
        "terrace_partition_px": {str(k): int(v) for k, v in part.items()},
        "terrace_partition_ha": {str(k): float(v * cell) for k, v in part.items()},
        "domain_px": {"class3_terr": t3, "design_support": int(ctx.support.sum()),
                      "apron_px": int(np.asarray(ctx.apron).sum())},
        "domain_coverage": domain_cov,
        "rows": {"n": int(len(lines)),
                 "length_total_m": float(lengths.sum()) if len(lengths) else 0.0,
                 "length_median_m": float(np.median(lengths)) if len(lengths) else None,
                 "length_min_m": float(lengths.min()) if len(lengths) else None,
                 "length_max_m": float(lengths.max()) if len(lengths) else None},
        "rejected": {"n": int(len(rejected)), "examples": rejected[:20]},
        "points": {"n_terrace": int(len(terr_pts)), "n_flat_input": int(len(flat_xy)),
                   "n_candidates": int(sum(1 for _ in terr_pts) + len(pt_rejected)),
                   "n_rejected": int(len(pt_rejected)), "rejected_examples": pt_rejected[:20]},
        "point_spacing": point_spacing_audit(terr_xy, flat_xy),
        "block_diagnostics": {str(k): v for k, v in block_diag.items()},
        "march_totals": march_tot, "fill_totals": fill_total,
        "approval": "NOT operational; no field or engineering approval",
        "coverage_claim": "exact source polygons, no buffer; pixel-centre raster differs at sub-pixel boundaries",
        "terrace_geometry_note": "8.2 m points on 8-12 m terrace rows; bench/riser/cut-fill NOT designed",
    }
    C.save_json(out / "ringkasan_teras.json", summary)
    return summary
