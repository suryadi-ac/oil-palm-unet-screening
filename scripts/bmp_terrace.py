#!/usr/bin/env python3
"""Deterministic BMP terrace alignment generator (CLI).

Builds the terrace domain from local terrain (DTM) and block/exclusion polygons
(or a supplied domain raster), marches 8-12 m rows along genuine elevation
contours, fills gaps farther than 12 m from any row, places 8.2 m planting
points jointly with retained flat points, and writes lines, points, the
residual status raster, per-block accounting and the summary to `--out`.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import bmp_common as C
from src import bmp_terrace as T
from src.bmp_common import (
    DESIGN_APRON_M,
    FLAT_SPACING,
    MAX_FILL_ROUNDS,
    MAX_ROW_SPACING,
    MIN_COMP_PX,
    MIN_ROW_SPACING,
    MIN_RUN_LEN,
    PLANT_SPACING,
    SMOOTH_SIGMA_M,
    TARGET_SPACING,
    TRANSITION_SPACING,
)


def build_parser():
    ap = argparse.ArgumentParser(
        description="Deterministic terrain/BMP terrace proposal: 8-12 m rows on elevation "
                    "contours, 8.2 m planting points, residual classes 7-10.")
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
    ap.add_argument("--domain-raster", help="optional previous status raster; class 3 is the domain")
    ap.add_argument("--support-raster", help="optional terrain-support mask raster")
    ap.add_argument("--flat-csv", help="optional retained flat points CSV (x,y) to share the hash with")
    ap.add_argument("--target", type=float, default=TARGET_SPACING, help="target row spacing (m)")
    ap.add_argument("--min-comp-px", type=int, default=MIN_COMP_PX)
    ap.add_argument("--max-fill-rounds", type=int, default=MAX_FILL_ROUNDS)
    ap.add_argument("--skip-gap-fill", action="store_true")
    ap.add_argument("--smooth", action="store_true", help="smooth the DTM before contouring")
    ap.add_argument("--limit-blocks", type=int, help="debug: process only the largest N blocks")
    ap.add_argument("--no-synthetic-tests", action="store_true")
    ap.add_argument("--out", required=True, help="output directory (created)")
    ap.add_argument("--epsg", type=int, help="override the EPSG code used in file names")
    ap.add_argument("--quiet", action="store_true")
    return ap


def _read_flat_csv(path):
    if path is None:
        return np.zeros((0, 2), dtype="float64")
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as h:
        for row in csv.DictReader(h):
            if row.get("x") and row.get("y"):
                rows.append([float(row["x"]), float(row["y"])])
    return np.array(rows, dtype="float64").reshape(-1, 2)


def write_status_raster(path, cls_new, ctx, nodata=255):
    prof = {"driver": "GTiff", "height": ctx.H, "width": ctx.W, "count": 1, "dtype": "uint8",
            "crs": getattr(ctx, "crs", None), "transform": ctx.T, "nodata": nodata,
            "compress": "deflate"}
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(np.asarray(cls_new, dtype="uint8"), 1)
    return path


def main(argv=None):
    args = build_parser().parse_args(argv)
    log = (lambda *_: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr, flush=True))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tests = None
    if not args.no_synthetic_tests:
        tests = T.run_synthetic_tests()
        C.save_json(out / "uji_sintetik_teras.json", tests)
        log("synthetic terrace tests passed: %s" % tests.get("_all_passed"))

    ctx = T.load_scene(args.dtm, args.blocks, args.positive, args.excluded,
                       block_suffix=args.block_suffix, landuse_suffix=args.landuse_suffix,
                       block_id_key=args.block_id_key, block_name_key=args.block_name_key,
                       landuse_key=args.landuse_key, positive_value=args.positive_value,
                       domain_raster=args.domain_raster, support_raster=args.support_raster,
                       epsg=args.epsg, log=log)
    epsg = int(args.epsg) if args.epsg is not None else int(ctx.epsg)
    res_m = ctx.res_m
    flat_xy = _read_flat_csv(args.flat_csv)

    proposal = T.generate_proposal(
        ctx, flat_xy, target=args.target, min_comp_px=args.min_comp_px,
        skip_gap_fill=args.skip_gap_fill, max_fill_rounds=args.max_fill_rounds,
        smooth=args.smooth, limit_blocks=args.limit_blocks, log=log)
    lines = proposal["lines"]
    terr_pts = proposal["terr_pts"]

    cls_new, _D, counts = T.partition_terrace(ctx.cls_old, ctx.terr, lines, ctx.T, res_m)
    terr_xy = np.array([[p["x"], p["y"]] for p in terr_pts], dtype="float64").reshape(-1, 2)

    T.write_lines(out, lines, epsg)
    T.write_points(out, terr_pts, flat_xy, epsg)
    write_status_raster(out / ("status_teras_EPSG%s.tif" % epsg), cls_new, ctx)
    T.write_accounting(out, ctx.cls_old, cls_new, ctx.bid, ctx.block_ids, ctx.block_names,
                       ctx.block_geoms, lines, terr_pts, proposal["block_diag"], res_m=res_m)

    terr_px = int(ctx.terr.sum())
    domain_cov = {
        "terr_px": terr_px,
        "design_support_px": int(ctx.support.sum()),
        "corridor_px": int(counts[7]),
        "between_rows_px": int(counts[8]),
        "gap_gt12_px": int(counts[9]),
        "too_small_px": int(counts[10]),
        "corridor_fraction_of_domain": round(counts[7] / terr_px, 4) if terr_px else 0.0,
        "corridor_fraction_of_domain_plus_apron": round(counts[7] / max(int((ctx.terr | ctx.apron).sum()), 1), 4),
    }
    params = {
        "plant_m": PLANT_SPACING, "flat_m": FLAT_SPACING, "transition_m": TRANSITION_SPACING,
        "row_min_m": MIN_ROW_SPACING, "row_max_m": MAX_ROW_SPACING, "target_m": float(args.target),
        "min_run_m": MIN_RUN_LEN, "min_comp_px": int(args.min_comp_px),
        "smooth_sigma_m": SMOOTH_SIGMA_M, "design_apron_m": DESIGN_APRON_M,
        "max_fill_rounds": int(args.max_fill_rounds), "res_m": res_m,
        "epsg": epsg, "smooth": bool(args.smooth), "gap_fill_enabled": not args.skip_gap_fill,
    }
    summary = T.summarise_terrace(out, ctx, ctx.cls_old, cls_new, lines, terr_pts,
                                  proposal["pt_rejected"], proposal["rejected"],
                                  proposal["block_diag"], proposal["march_tot"],
                                  proposal["fill_total"], flat_xy, terr_xy, tests, params,
                                  domain_cov)
    log("terrace: %d rows, %d points, partition %s" % (len(lines), len(terr_pts), counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
