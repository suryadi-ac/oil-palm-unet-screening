"""Flat/undulating BMP 9.2 m planting-point generator (portable thesis port).

Extracted from the thesis agronomy point generator: a single global equilateral
triangular lattice (9.2 m, BMP spacing for slopes <= 15%) over the exact block
polygons, with the residual class raster

    0 unsupported_no_terrain_support       (in block, no terrain support)
    1 prohibited_reference_nonplantable    (outside land-use / inside exclusion)
    2 steep_gt40pct_not_planted
    3 terrace_required_15to40pct_unresolved_no_generation
    4 flat_E_below_train_p25               (only when evidence + theta given)
    5 flat_model_probability_below_0.5     (only when a probability raster given)
    6 flat_candidate_domain

Every retained point sits on an in-block lattice node whose pixel is class 6 and
which passes the exact polygon checks (positive reference, no exclusion, pixel
allowed).  No field or engineering approval is claimed.

The thesis run gated classes 4/5 on prepared-tile E* and a weighted model
probability raster; both are optional here so the generator also works on plain
DTM + block/land-use polygons.  Without them, flat allowed ground is directly
class 6 and the summary records that the gates were not applied.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import shapely
from shapely.validation import make_valid

from . import bmp_common as C

CLASS_LABELS = {
    0: "unsupported_no_terrain_support",
    1: "prohibited_reference_nonplantable",
    2: "steep_gt40pct_not_planted",
    3: "terrace_required_15to40pct_unresolved_no_generation",
    4: "flat_E_below_train_p25",
    5: "flat_model_probability_below_0.5",
    6: "flat_candidate_domain",
}
CLASS_NAMES_ID = {
    0: "Tidak didukung (tanpa DTM)",
    1: "Referensi terlarang / non-tanam",
    2: ">40% curam — tidak ditanam",
    3: "15–40% butuh teras (belum digenerate)",
    4: "Datar — E* di bawah ambang",
    5: "Datar — ditahan model (p<0.5)",
    6: "Datar — domain kandidat",
}
CSV_FIELDS = ["candidate_id", "x", "y", "block_row", "block_id", "block_name", "estate",
              "supported", "slope_pct", "slope_deg", "E_star", "probability",
              "positive_reference", "excluded_intersect", "pixel_allowed", "status_code",
              "status_label", "reject_reason", "retained", "field_approved",
              "lattice_spacing_m", "source"]


def geometry_checks(spacing):
    """Assertions for spacing geometry and degree->percent conversion."""
    results = {}
    for d, want in [(45.0, 100.0), (0.0, 0.0)]:
        got = float(C.deg_to_pct(d))
        assert abs(got - want) < 1e-9, (d, got, want)
    back = float(np.rad2deg(np.arctan(0.15)))
    assert abs(float(C.deg_to_pct(back)) - 15.0) < 1e-9
    assert abs(float(C.deg_to_pct(np.rad2deg(np.arctan(0.40)))) - 40.0) < 1e-9
    results["deg_to_percent"] = {"45deg": 100.0, "15pct_deg": back,
                                 "15pct_back": float(C.deg_to_pct(back))}
    s = float(spacing)
    dy = s * np.sqrt(3) / 2
    pts = [(k * s + (n % 2) * (s / 2), n * dy) for n in range(-5, 6) for k in range(-5, 6)]
    pts = np.array(pts)
    from scipy.spatial import cKDTree

    nn = cKDTree(pts).query(pts, k=2)[0][:, 1]
    assert abs(nn.min() - s) < 1e-9 and abs(nn.max() - s) < 1e-9, nn.min()
    results["lattice_nn"] = {"spacing": s, "min_nn": float(nn.min()), "max_nn": float(nn.max())}

    def cls(p):
        if p > 40:
            return 2
        if p > 15:
            return 3
        return 6

    assert cls(15.0) == 6 and cls(15.0000001) == 3 and cls(40.0) == 3 and cls(40.0000001) == 2
    results["boundary_classes"] = {"15.0": cls(15.0), "15.0000001": cls(15.0000001),
                                   "40.0": cls(40.0), "40.0000001": cls(40.0000001)}
    return results


def classify_pixels(slope_pct, support, allowed, dom, observed=None, evidence=None, theta=None,
                    prob=None, prob_threshold=0.5, prob_nodata=None,
                    slope_flat_max=15.0, slope_steep_min=40.0):
    """Residual class raster (see module docstring) from full-grid arrays.

    `dom` marks the block domain; anything outside it stays 255.  Cells in the
    domain without terrain support are class 0.  `evidence` (E*) and `prob`
    gates are applied only when both the raster and its threshold are given.
    A supported cell whose probability is NoData or non-finite is an error, as
    in the thesis generator.
    """
    slope_pct = np.asarray(slope_pct, dtype="float64")
    dom = np.asarray(dom, bool)
    cls = np.full(dom.shape, 255, dtype="uint8")
    cls[dom] = 0
    sup = dom & np.asarray(support, bool)
    if observed is not None:
        sup &= np.asarray(observed, bool)
    allowed = np.asarray(allowed, bool)
    cls[sup & ~allowed] = 1
    rest = sup & allowed
    cls[rest & (slope_pct > slope_steep_min)] = 2
    cls[rest & (slope_pct > slope_flat_max) & (slope_pct <= slope_steep_min)] = 3
    flat = rest & (slope_pct <= slope_flat_max)
    if evidence is not None and theta is not None:
        ev = np.asarray(evidence, dtype="float64")
        below = flat & ~(ev >= theta)
        cls[below] = 4
        ok = flat & (ev >= theta)
    else:
        ok = flat
    if prob is not None:
        pq = np.asarray(prob, dtype="float64")
        bad = ~np.isfinite(pq)
        if prob_nodata is not None:
            bad |= pq == prob_nodata
        bad &= sup
        if bad.any():
            raise ValueError("probability NoData under terrain support: %d cells" % int(bad.sum()))
        cls[ok & ~np.isfinite(pq)] = 5
        cls[ok & (pq < prob_threshold)] = 5
        cls[ok & np.isfinite(pq) & (pq >= prob_threshold)] = 6
    else:
        cls[ok] = 6
    return cls


def enumerate_lattice(spacing, block_union, pos_union, exc_union, bid, support, pos_mask,
                      exc_mask, slope_pct, T, H, W, evidence=None, prob=None, theta=None,
                      prob_threshold=0.5, prob_nodata=None, slope_flat_max=15.0,
                      slope_steep_min=40.0):
    """Enumerate the global triangular lattice and classify each node.

    The lattice is one shared equilateral grid (9.2 m for flat land) with a
    single phase across all blocks.  A node survives to the numeric stage when
    it falls in the block raster and inside the exact block footprint; its
    status code is then the node-level mirror of the pixel classes, with the
    exact reference polygons taking precedence over the raster masks.
    """
    s = float(spacing)
    dy = s * np.sqrt(3) / 2
    res = float(abs(T.a))
    left, top = T.c, T.f
    xb0, yb0, xb1, yb1 = block_union.bounds
    n0 = int(np.floor(yb0 / dy)) - 1
    n1 = int(np.ceil(yb1 / dy)) + 1
    xs, ys = [], []
    for n in range(n0, n1 + 1):
        yy = n * dy
        if yy < yb0 - s or yy > yb1 + s:
            continue
        phase = (n % 2) * (s / 2)
        k0 = int(np.floor((xb0 - phase) / s)) - 1
        k1 = int(np.ceil((xb1 - phase) / s)) + 1
        xx = k0 * s + phase + np.arange(k1 - k0 + 1) * s
        keep = (xx >= xb0 - s) & (xx <= xb1 + s)
        xx = xx[keep]
        xs.append(xx)
        ys.append(np.full(xx.shape, yy))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    ri = np.floor((top - y) / res).astype(np.int64)
    ci = np.floor((x - left) / res).astype(np.int64)
    ok = (ri >= 0) & (ri < H) & (ci >= 0) & (ci < W)
    x, y, ri, ci = x[ok], y[ok], ri[ok], ci[ok]
    bpt = np.asarray(bid)[ri, ci].astype(np.int64)
    keep = bpt > 0
    x, y, ri, ci, bpt = x[keep], y[keep], ri[keep], ci[keep], bpt[keep]
    block_ok = shapely.contains_xy(block_union, x, y)
    x, y, ri, ci, bpt = x[block_ok], y[block_ok], ri[block_ok], ci[block_ok], bpt[block_ok]
    # deterministic order: northing desc, easting asc
    order = np.lexsort((x, -y))
    x, y, ri, ci, bpt = x[order], y[order], ri[order], ci[order], bpt[order]
    block_ok = shapely.contains_xy(block_union, x, y)
    pos_ok = shapely.contains_xy(pos_union, x, y)
    exc_hit = shapely.intersects_xy(exc_union, x, y)
    pix_allowed = np.asarray(pos_mask)[ri, ci].astype(bool) & ~np.asarray(exc_mask)[ri, ci].astype(bool)
    allowed_ok = pos_ok & (~exc_hit) & pix_allowed

    N = len(x)
    status = np.zeros(N, dtype="uint8")
    pct = np.asarray(slope_pct, dtype="float64")[ri, ci] if N else np.zeros(0)
    sup = np.asarray(support, bool)[ri, ci] if N else np.zeros(0, bool)
    st = np.zeros(N, dtype="uint8")
    st[sup & ~allowed_ok] = 1
    rest = sup & allowed_ok
    st[rest & (pct > slope_steep_min)] = 2
    st[rest & (pct > slope_flat_max) & (pct <= slope_steep_min)] = 3
    flat = rest & (pct <= slope_flat_max)
    Earr = np.full(N, np.nan, dtype="float64")
    pq = np.full(N, np.nan, dtype="float64")
    if evidence is not None and theta is not None:
        Earr = np.asarray(evidence, dtype="float64")[ri, ci] if N else np.zeros(0)
        st[flat & (Earr < theta)] = 4
        restf = flat & (Earr >= theta)
    else:
        restf = flat
    if prob is not None:
        pq = np.asarray(prob, dtype="float64")[ri, ci] if N else np.zeros(0)
        bad = sup & (~np.isfinite(pq))
        if prob_nodata is not None:
            bad |= sup & (pq == prob_nodata)
        if bad.any():
            raise ValueError("probability is NoData/non-finite at %d supported lattice nodes"
                             % int(bad.sum()))
        st[restf & ~np.isfinite(pq)] = 5
        st[restf & (pq < prob_threshold)] = 5
        st[restf & np.isfinite(pq) & (pq >= prob_threshold)] = 6
    else:
        st[restf] = 6
    status[:] = st
    slope_deg = C.pct_to_deg(pct) if N else np.zeros(0)
    return {
        "x": x, "y": y, "ri": ri, "ci": ci, "bid": bpt, "status": status,
        "slope_pct": pct, "slope_deg": slope_deg, "E": Earr, "prob": pq,
        "allowed_ok": allowed_ok, "pos_ok": pos_ok, "exc_hit": exc_hit, "block_ok": block_ok,
        "supported": sup,
    }


def _point_rows(P, block_ids, block_names, spacing, estate, indices):
    labels = CLASS_LABELS
    for i in indices:
        st = int(P["status"][i])
        b = int(P["bid"][i]) - 1
        yield [i + 1, round(float(P["x"][i]), 6), round(float(P["y"][i]), 6), b,
               block_ids[b], block_names[b], estate,
               bool(st != 0),
               None if np.isnan(P["slope_pct"][i]) else round(float(P["slope_pct"][i]), 5),
               None if np.isnan(P["slope_deg"][i]) else round(float(P["slope_deg"][i]), 5),
               None if np.isnan(P["E"][i]) else round(float(P["E"][i]), 6),
               None if np.isnan(P["prob"][i]) else round(float(P["prob"][i]), 6),
               bool(P["pos_ok"][i]), bool(P["exc_hit"][i]), bool(P["allowed_ok"][i]),
               st, labels[st], "" if st == 6 else labels[st], bool(st == 6), False, spacing,
               "NEW_AGRONOMY_LATTICE_NOT_EXISTING_PALMS"]


def write_point_csvs(out, P, block_ids, block_names, spacing, estate=""):
    """Write the all-nodes and retained-point CSVs; returns their paths."""
    out = Path(out)
    all_csv = out / "titik_awal_semua.csv"
    ret_csv = out / "titik_datar_dipertahankan.csv"
    N = len(P["x"])
    for path, idx in [(all_csv, np.arange(N)), (ret_csv, np.flatnonzero(P["status"] == 6))]:
        with path.open("w", newline="") as h:
            wr = csv.writer(h)
            wr.writerow(CSV_FIELDS)
            wr.writerows(_point_rows(P, block_ids, block_names, spacing, estate, idx))
    return all_csv, ret_csv


def write_point_geojsons(out, P, block_ids, epsg):
    """Write the streamed GeoJSON point layers (all nodes, retained flat only)."""
    out = Path(out)
    labels = CLASS_LABELS
    paths = []
    for path, idx, name in [
        (out / ("titik_awal_semua_EPSG%s.geojson" % epsg), np.arange(len(P["x"])),
         "all_initial_positions"),
        (out / ("titik_datar_dipertahankan_EPSG%s.geojson" % epsg),
         np.flatnonzero(P["status"] == 6), "retained_flat_points"),
    ]:
        def feats(P=P, idx=idx):
            for i in idx:
                st = int(P["status"][i])
                b = int(P["bid"][i]) - 1
                yield {"type": "Feature",
                       "geometry": {"type": "Point",
                                    "coordinates": [round(float(P["x"][i]), 6),
                                                    round(float(P["y"][i]), 6)]},
                       "properties": {"candidate_id": int(i + 1), "block_id": block_ids[b],
                                      "status_code": st, "status_label": labels[st],
                                      "retained": bool(st == 6), "field_approved": False}}

        C.write_feature_collection(path, name, feats(), epsg)
        paths.append(path)
    return paths


def write_status_raster(path, class_g, T, crs, epsg, spacing, theta=None,
                        prob_threshold=0.5, has_evidence=False, has_probability=False):
    """Georeferenced residual status GeoTIFF with the thesis class tags."""
    import rasterio

    H, W = class_g.shape
    prof = dict(driver="GTiff", width=W, height=H, count=1, crs=crs, transform=T,
                dtype="uint8", nodata=255, compress="deflate")
    if W >= 512 and H >= 512:
        prof.update(tiled=True, blockxsize=512, blockysize=512)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(class_g, 1)
        dst.update_tags(
            **{f"class_{k}": v for k, v in CLASS_LABELS.items()},
            nodata="255=outside_block_domain",
            slope_units="percent = tan(deg)*100; flat<=15, terrace 15<x<=40, steep >40",
            theta_Estar=str(theta) if theta is not None else "not_applied",
            probability_threshold=str(prob_threshold),
            evidence_gate="applied" if has_evidence else "not_applied",
            probability_gate="applied" if has_probability else "not_applied",
            lattice_spacing_m=str(spacing),
            crs_epsg=str(epsg),
            source="agronomy rules + DTM terrain support + reference polygons",
            approval="NOT operational; no field or engineering approval",
        )
    return path


def accounting_rows(class_g, bid, block_geoms, block_ids, block_names, P, n_blocks, res_m=0.5):
    """Per-block residual accounting in hectares plus lattice node counts."""
    in_block = bid > 0
    counts = np.bincount(class_g[in_block].ravel(), minlength=7)[:7]
    cell = C.cell_ha(res_m)
    class_ha = {int(k): float(counts[k] * cell) for k in range(7)}
    bidv = bid[in_block].astype(np.int32)
    clsv = class_g[in_block].astype(np.int32)
    hist2 = np.bincount((bidv * 8 + clsv), minlength=(n_blocks + 1) * 8).reshape(n_blocks + 1, 8)
    pcount = np.bincount(P["bid"].astype(np.int32), minlength=n_blocks + 1)
    rcount = np.bincount(P["bid"][P["status"] == 6].astype(np.int32), minlength=n_blocks + 1)
    rows = []
    for b in range(n_blocks):
        c = hist2[b + 1, :7]
        poly_ha = float(block_geoms[b].area / 1e4)
        ras_ha = float(c.sum() * cell)
        rows.append(dict(block_row=b, block_id=block_ids[b], block_name=block_names[b],
                         ha_polygon=poly_ha, ha_raster_block=ras_ha,
                         ha_poly_minus_raster=poly_ha - ras_ha,
                         ha_block_outside_raster=max(0.0, poly_ha - ras_ha),
                         ha_class_0=float(c[0] * cell), ha_class_1=float(c[1] * cell),
                         ha_class_2=float(c[2] * cell), ha_class_3_terrace=float(c[3] * cell),
                         ha_class_4=float(c[4] * cell), ha_class_5=float(c[5] * cell),
                         ha_class_6_candidate=float(c[6] * cell),
                         points_initial=int(pcount[b + 1]), points_retained=int(rcount[b + 1])))
    return rows, class_ha


def write_accounting_csv(path, rows):
    if not rows:
        return path
    with Path(path).open("w", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return path


def summarise(class_g, bid, block_geoms, block_ids, block_names, P, spacing, theta, epsg,
              prob_threshold=0.5, rules_flat=None, rules_terrace=None, rules_gap=None,
              has_evidence=False, has_probability=False, res_m=0.5):
    """Design summary: class areas, retained lattice nodes, capacity and spacing audit."""
    in_block = bid > 0
    counts = np.bincount(class_g[in_block].ravel(), minlength=7)[:7]
    cell = C.cell_ha(res_m)
    class_ha = {int(k): float(counts[k] * cell) for k in range(7)}
    status_counts = {int(k): int((P["status"] == k).sum()) for k in range(7)}
    ret = np.flatnonzero(P["status"] == 6)
    N = len(P["x"])
    if len(ret) > 1:
        from scipy.spatial import cKDTree

        coords = np.column_stack([P["x"][ret], P["y"][ret]])
        nn = cKDTree(coords).query(coords, k=2)[0][:, 1]
        if nn.min() < spacing - 1e-6:
            raise AssertionError("retained lattice spacing %.6f < %.6f" % (nn.min(), spacing))
        nn_min, nn_max = float(nn.min()), float(nn.max())
    elif len(ret) == 1:
        nn_min = nn_max = None
    else:
        nn_min = nn_max = None
    for arr, name, cond in ((P["slope_pct"], "slope_pct<=15", P["slope_pct"][ret] <= 15.0 + C.SLOPE_TOL),):
        if len(ret) and not np.all(cond):
            raise AssertionError("retained node violates %s" % name)
    cap_cell = spacing * spacing * np.sqrt(3) / 2
    cap = class_ha[6] * 10000 / cap_cell
    lat_on6 = int(np.sum(class_g[P["ri"], P["ci"]] == 6))
    ret6 = int(np.sum((P["status"] == 6) & (class_g[P["ri"], P["ci"]] == 6)))
    block_area_ha = float(sum(g.area for g in block_geoms) / 1e4)
    return dict(
        spacing_m=spacing,
        lattice="shared global triangular (equilateral), single phase across all blocks",
        theta_Estar=theta, probability_threshold=prob_threshold,
        evidence_gate="applied" if has_evidence else "not_applied",
        probability_gate="applied" if has_probability else "not_applied",
        rules_flat_spacing_m=rules_flat, rules_terrace_spacing_m=rules_terrace,
        rules_terrace_pattern=rules_gap,
        initial_positions=N, retained_flat=int(len(ret)),
        status_counts=status_counts, class_pixels_ha=class_ha,
        eligible_candidate_ha=class_ha[6],
        terrace_area_left_ungenerated_ha=class_ha[3],
        candidate_capacity_points=float(cap),
        candidate_capacity_unfilled=float(cap - len(ret)),
        lattice_positions_on_candidate_pixels=lat_on6,
        candidate_pixel_positions_retained=ret6,
        candidate_pixel_positions_rejected_by_exact_geometry=int(lat_on6 - ret6),
        global_min_nn_m=nn_min, global_max_nn_m=nn_max,
        blocks=len(block_ids), block_area_ha=block_area_ha,
        raster_block_domain_ha=float(sum(class_ha.values())),
        block_area_outside_raster_ha=float(block_area_ha - sum(class_ha.values())),
        crs="EPSG:%s" % epsg,
        approval="research candidate only; NOT field or engineering approved",
        terrace_geometry="NOT generated here; see the terrace stage",
        coverage_claim="exact source polygons, no buffer; pixel-centre raster differs at sub-pixel boundaries",
        source="agronomy rules + DTM terrain + reference polygons",
    )


def make_union(geoms):
    from shapely.ops import unary_union

    return unary_union([make_valid(g) for g in geoms])
