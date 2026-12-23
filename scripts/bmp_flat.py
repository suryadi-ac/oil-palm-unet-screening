#!/usr/bin/env python3
"""Flat/undulating BMP 9.2 m planting-point generator (CLI).

Standard local inputs only: a north-up DTM GeoTIFF, block polygons and an
optional excluded/positive polygon layer, all passed on the command line.  No
workbook path or block name is built in.  Writes residual-class points, the
status raster, per-block accounting and the design summary to `--out`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import Polygon, mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import bmp_common as C
from src import bmp_flat as F
from src.bmp_common import (
    FLAT_SPACING,
    check_north_up,
    epsg_tag,
    known_mask,
    load_dtm,
    load_mask,
    read_polygons,
    slope_percent,
    split_landuse,
    block_attributes,
)


def build_parser():
    ap = argparse.ArgumentParser(
        description="Residual class map + flat BMP 9.2 m candidate points over block polygons.")
    ap.add_argument("--dtm", required=True, help="single-band north-up DTM GeoTIFF (0.5 m convention)")
    ap.add_argument("--blocks", required=True, help="GeoJSON or zipped shapefile of block polygons")
    ap.add_argument("--positive", help="optional polygon layer of plantable ground")
    ap.add_argument("--excluded", help="optional polygon layer of excluded ground")
    ap.add_argument("--block-suffix", help="zip member suffix for the block layer")
    ap.add_argument("--landuse-suffix", help="zip member suffix for the land-use layer")
    ap.add_argument("--block-id-key", default="ID_BLOK")
    ap.add_argument("--block-name-key", default="BLOK")
    ap.add_argument("--landuse-key", default="LANDUSE")
    ap.add_argument("--positive-value", default="Areal Tanam")
    ap.add_argument("--support-raster", help="optional terrain-support mask raster (default: DTM support)")
    ap.add_argument("--evidence-raster", help="optional E* raster for the flat evidence gate")
    ap.add_argument("--theta", type=float, help="E* threshold (with --evidence-raster)")
    ap.add_argument("--probability-raster", help="optional model-probability raster")
    ap.add_argument("--prob-threshold", type=float, default=0.5)
    ap.add_argument("--prob-nodata", type=float)
    ap.add_argument("--spacing", type=float, default=FLAT_SPACING, help="lattice spacing in metres")
    ap.add_argument("--estate", default="", help="optional estate label written to the point CSV")
    ap.add_argument("--out", required=True, help="output directory (created)")
    ap.add_argument("--epsg", type=int, help="override the EPSG code used in file names")
    ap.add_argument("--quiet", action="store_true")
    return ap


def _read_same_grid(path, shape, T, what):
    with rasterio.open(path) as d:
        if (d.height, d.width) != shape or not d.transform.almost_equals(T):
            raise ValueError("%s grid does not match the DTM" % what)
        return d.read(1)


def main(argv=None):
    args = build_parser().parse_args(argv)
    log = (lambda *_: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr, flush=True))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    zf, T, crs, nodata = load_dtm(args.dtm)
    check_north_up(T)
    res_m = float(T.a)
    H, W = zf.shape
    epsg = int(args.epsg) if args.epsg is not None else epsg_tag(crs)
    observed = known_mask(zf, nodata)

    block_items = read_polygons(args.blocks, suffix=args.block_suffix)
    block_geoms = [g for g, _ in block_items]
    block_ids, block_names = block_attributes(block_items, args.block_id_key, args.block_name_key)
    pos_geoms = [g for g, _ in read_polygons(args.positive, suffix=None)] if args.positive else None
    exc_geoms = [g for g, _ in read_polygons(args.excluded, suffix=None)] if args.excluded else None
    if (pos_geoms is None or exc_geoms is None) and args.landuse_suffix and args.blocks.lower().endswith(".zip"):
        lp, le = split_landuse(read_polygons(args.blocks, suffix=args.landuse_suffix),
                               args.landuse_key, args.positive_value)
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

    support = observed & (bid > 0)
    if args.support_raster:
        sup, _ = load_mask(args.support_raster)
        if sup.shape != (H, W):
            raise ValueError("support raster shape does not match the DTM")
        support = sup & observed
    dom = bid > 0
    allowed = posm & ~excm

    evidence = theta = prob = None
    if args.evidence_raster:
        evidence = _read_same_grid(args.evidence_raster, (H, W), T, "evidence")
        if args.theta is None:
            raise ValueError("--theta is required with --evidence-raster")
        theta = float(args.theta)
    if args.probability_raster:
        prob = _read_same_grid(args.probability_raster, (H, W), T, "probability").astype("float64")
        pnod = args.prob_nodata
        if pnod is None:
            with rasterio.open(args.probability_raster) as d:
                pnod = d.nodata
        prob_nd = pnod if pnod is not None and not (isinstance(pnod, float) and np.isnan(pnod)) else None
        if prob_nd is not None:
            prob = np.where(prob == prob_nd, np.nan, prob)

    slope = slope_percent(zf, observed, res_m)
    class_g = F.classify_pixels(slope, support, allowed, dom, observed=observed,
                                evidence=evidence, theta=theta, prob=prob,
                                prob_threshold=args.prob_threshold, prob_nodata=None)

    from shapely.ops import unary_union
    from shapely.validation import make_valid

    block_u = F.make_union(block_geoms)
    pos_u = unary_union([make_valid(g) for g in pos_geoms]) if pos_geoms else block_u
    exc_u = unary_union([make_valid(g) for g in exc_geoms]) if exc_geoms else Polygon()
    P = F.enumerate_lattice(args.spacing, block_u, pos_u, exc_u, bid, support, posm, excm,
                            slope, T, H, W, evidence=evidence, prob=prob, theta=theta,
                            prob_threshold=args.prob_threshold, prob_nodata=None)

    F.write_point_csvs(out, P, block_ids, block_names, args.spacing, estate=args.estate)
    F.write_point_geojsons(out, P, block_ids, epsg)
    F.write_status_raster(out / ("status_residual_EPSG%s.tif" % epsg), class_g, T, crs, epsg,
                          args.spacing, theta=theta, prob_threshold=args.prob_threshold,
                          has_evidence=evidence is not None, has_probability=prob is not None)
    rows, _class_ha = F.accounting_rows(class_g, bid, block_geoms, block_ids, block_names, P,
                                        len(block_geoms), res_m=res_m)
    F.write_accounting_csv(out / "akuntansi_residual_per_blok.csv", rows)
    rules, r_flat, r_terrace, r_gap = C.load_rules(None)
    summary = F.summarise(class_g, bid, block_geoms, block_ids, block_names, P, args.spacing,
                          theta, epsg, prob_threshold=args.prob_threshold, rules_flat=r_flat,
                          rules_terrace=r_terrace, rules_gap=r_gap,
                          has_evidence=evidence is not None, has_probability=prob is not None,
                          res_m=res_m)
    summary["dtm_resolution_m"] = res_m
    summary["inputs"] = {"dtm": str(args.dtm), "blocks": str(args.blocks),
                         "positive": str(args.positive) if args.positive else None,
                         "excluded": str(args.excluded) if args.excluded else None}
    summary["technical_report_scope"] = {
        "claimed": "candidate flat planting positions on a shared 9.2 m triangular lattice",
        "not_claimed": "existing palms, bench/riser design, cut/fill, drainage, field or engineering approval",
    }
    tests = F.geometry_checks(args.spacing)
    C.save_json(out / "uji_sintetik.json", tests)
    C.save_json(out / "ringkasan_desain.json", summary)
    log("flat: %d lattice nodes, %d retained -> %s" % (
        summary["initial_positions"], summary["retained_flat"], out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
