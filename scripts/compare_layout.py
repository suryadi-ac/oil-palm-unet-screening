#!/usr/bin/env python3
"""Paired comparison of an expert/planned planting layout against a design layout.

Public research code porting the paired layout comparison protocol:

- clipping to an explicit common support: block boundary -> footprint polygon ->
  optional feature-support polygon (e.g. the five-feature valid domain).  The
  density denominator is the area (ha) of that common support, so every point
  count and density uses one declared denominator;
- exhaustive attrition: each delivered point that is not in the common support
  is attributed to exactly one exclusive reason (outside block / inside block
  but outside footprint / inside footprint but without feature support), and
  the three counts are checked to sum to n_missing;
- density per hectare on the common support, plus delivered density;
- minimum-spacing logic: nearest-neighbour spacing within each kind, pair
  violations under the rule distance with a 1 mm rounding tolerance and a
  marginal band in [rule - tol, rule), threshold-tightening sensitivity, and
  the compliance share of neighbouring pairs (neighbour = d < near_mult x rule;
  the multiplier is only a search window, the rule has no maximum spacing);
- one-to-one bipartite matching (Hopcroft-Karp) between two point sets at a
  tolerance, with nearest-neighbour distances in both directions, so a single
  point cannot be counted as matching several;
- corridor overlap of two line layers, both clipped to the block: Dice, IoU,
  recall, precision and symmetric Hausdorff of buffered corridors.

Everything is driven by an explicit config JSON; no paths, block identifiers or
coordinates are embedded in this code.  No training and no new accuracy claim.
Point-in-polygon tests are vector-based (no rasterisation); see
docs/comparison.md for the limitations this implies.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree

KINDS = ("flat", "terrace")
DEFAULT_RULES = {
    "flat_spacing_m": 9.2,
    "terrace_spacing_m": 8.2,
    "transition_spacing_m": 9.2,
    "tolerance_m": 0.001,
    "match_tolerance_m": 2.5,
    "compliance_near_mult": 1.5,
    "sensitivities": [0.001, 0.01, 0.1],
    "corridor_buffer_m": 5.0,
}


class ConfigError(ValueError):
    """Invalid comparison configuration or input."""


# ------------------------------------------------------------------- tiny helpers
def jnum(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, allow_nan=False, default=jnum)
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path = Path(path)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = fields or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def stats(values, prefix: str = "") -> dict:
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if a.size == 0:
        return {f"{prefix}n": 0}
    return {
        f"{prefix}n": int(a.size),
        f"{prefix}mean": float(a.mean()),
        f"{prefix}sd": float(a.std(ddof=1)) if a.size > 1 else None,
        f"{prefix}min": float(a.min()),
        f"{prefix}p05": float(np.percentile(a, 5)),
        f"{prefix}median": float(np.median(a)),
        f"{prefix}p95": float(np.percentile(a, 95)),
        f"{prefix}max": float(a.max()),
    }


def _load_union(path):
    """Union of every polygon/line in a GeoJSON feature collection."""
    from shapely.geometry import shape
    from shapely.ops import unary_union

    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(doc, dict) and doc.get("type") == "FeatureCollection":
        geoms = [shape(f["geometry"]) for f in doc.get("features", []) if f.get("geometry")]
    elif isinstance(doc, dict) and doc.get("type") == "Feature":
        geoms = [shape(doc["geometry"])]
    elif isinstance(doc, dict) and "coordinates" in doc:
        geoms = [shape(doc)]
    else:
        raise ConfigError(f"cannot read GeoJSON geometry from {path}")
    if not geoms:
        raise ConfigError(f"no geometry features in {path}")
    return unary_union(geoms)


# ------------------------------------------------------------------ clipping logic
def clip_point_set(pts, block, footprint, support=None) -> dict:
    """Vector clipping to block -> footprint -> optional feature support."""
    from shapely.geometry import Point
    from shapely.prepared import prep

    pts = [(float(x), float(y)) for x, y in pts]
    n = len(pts)
    p_blk, p_foot = prep(block), prep(footprint)
    p_sup = prep(support) if support is not None else None
    in_blk = [p_blk.covers(Point(p)) for p in pts]
    in_foot = [p_foot.covers(Point(p)) for p in pts]
    in_sup = [True] * n if p_sup is None else [p_sup.covers(Point(p)) for p in pts]
    common = [in_blk[i] and in_foot[i] and in_sup[i] for i in range(n)]

    missing = [i for i in range(n) if not common[i]]
    out_blk = [i for i in missing if not in_blk[i]]
    out_foot = [i for i in missing if in_blk[i] and not in_foot[i]]
    foot_no_sup = [i for i in missing if in_blk[i] and in_foot[i]]
    accounted = len(out_blk) + len(out_foot) + len(foot_no_sup)
    return dict(
        n_delivered=n,
        n_in_block=int(sum(in_blk)),
        n_in_footprint=int(sum(in_foot)),
        n_in_support=int(sum(in_sup)),
        n_common_support=int(sum(common)),
        n_missing_common_support=len(missing),
        missing_reasons_berurutan={
            "di_luar_batas_blok": len(out_blk),
            "dalam_blok_tapi_di_luar_footprint": len(out_foot),
            "dalam_footprint_tapi_tanpa_support": len(foot_no_sup),
            "jumlah_terhitung": accounted,
            "n_missing": len(missing),
            "jumlah_sama_dengan_n_missing": accounted == len(missing),
        },
        common=common,
        in_block=in_blk,
        in_footprint=in_foot,
    )


# --------------------------------------------------------------- spacing / matching
def nn_stats(coords) -> dict:
    if len(coords) < 2:
        return {"n": len(coords), "nn_n": 0}
    d, _ = cKDTree(coords).query(coords, k=2)
    v = d[:, 1]
    return {"n": len(coords), **stats(v, "nn_")}


def pair_violations(coords_a, coords_b, thr, tol=0.001, same_set=False) -> dict:
    """Pairs closer than thr - tol are violations; [thr-tol, thr) is marginal.

    The 1 mm default tolerance absorbs 4-decimal coordinate rounding: a nominal
    rule distance can appear as slightly below the threshold without being a
    real violation.
    """
    a = np.asarray(coords_a, dtype=float).reshape(-1, 2)
    b = np.asarray(coords_b, dtype=float).reshape(-1, 2)
    if len(a) == 0 or len(b) == 0 or thr <= 0:
        return {
            "ambang_m": round(float(thr), 6), "toleransi_m": float(tol),
            "pasangan_pelanggaran": 0, "titik_unik_terlibat": 0,
            "pasangan_marginal_dalam_toleransi": 0, "jarak_min_m": None,
        }
    r = max(float(thr), 0.0) * 1.0000001
    lists = cKDTree(a).query_ball_tree(cKDTree(b), r=r)
    below, band = set(), set()
    for i, js in enumerate(lists):
        for j in js:
            if same_set and j <= i:
                continue
            key = (i, j)
            if key in below or key in band:
                continue
            d = math.dist(a[i], a[j] if same_set else b[j])
            (below if d < thr else band).add(key)
    real, marginal = set(), set(band)
    for key in below:
        i, j = key
        d = math.dist(a[i], a[j] if same_set else b[j])
        (real if d < thr - tol else marginal).add(key)
    uniq = set()
    for i, j in real:
        uniq.add(("a", i))
        uniq.add(("b", j))
    dmin = None
    if real:
        dmin = float(min(math.dist(a[i], a[j] if same_set else b[j]) for i, j in real))
    return {
        "ambang_m": round(float(thr), 6),
        "toleransi_m": round(float(tol), 6),
        "pasangan_pelanggaran": int(len(real)),
        "titik_unik_terlibat": int(len(uniq)),
        "pasangan_marginal_dalam_toleransi": int(len(marginal)),
        "jarak_min_m": dmin,
    }


def compliance_stats(coords, thr, tol=0.001, near_mult=1.5):
    """Share of neighbouring pairs meeting the lower spacing bound.

    Neighbouring pairs are all unordered pairs with d < near_mult x thr; that
    multiplier is only a search radius, not an upper rule bound.  Compliance is
    the share of those pairs with d >= thr - tol.
    """
    n = len(coords)
    if n < 2:
        return None
    coords = np.asarray(coords, dtype=float).reshape(-1, 2)
    lo = float(thr) - float(tol)
    hi = float(thr) * float(near_mult)
    pairs = cKDTree(coords).query_pairs(r=hi, output_type="ndarray")
    if pairs.size == 0:
        return None
    d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    ok = int((d >= lo).sum())
    return {
        "jarak_aturan_m": round(float(thr), 6),
        "ambang_bawah_m": round(lo, 6),
        "radius_pencarian_pasangan_m": round(hi, 6),
        "n_pasangan_bertetangga": int(len(d)),
        "n_memenuhi_batas_bawah": ok,
        "n_di_bawah_batas": int(len(d) - ok),
        "kepatuhan": round(ok / len(d), 6),
        "jarak_pasangan_p05_m": round(float(np.percentile(d, 5)), 4),
        "jarak_pasangan_median_m": round(float(np.median(d)), 4),
        "jarak_pasangan_p95_m": round(float(np.percentile(d, 95)), 4),
    }


def bipartite_match(coords_a, coords_b, tol: float) -> dict:
    """Maximum one-to-one matching on the graph of pairs with d <= tol."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    a = np.asarray(coords_a, dtype=float).reshape(-1, 2)
    b = np.asarray(coords_b, dtype=float).reshape(-1, 2)
    tol = float(tol)
    if len(a) == 0 or len(b) == 0:
        return {
            "toleransi_m": tol, "n_titik_a": int(len(a)), "n_titik_b": int(len(b)),
            "n_pasangan_matching_maksimal": 0, "porsi_a_tercocokkan": None,
            "porsi_b_tercocokkan": None,
            "jarak_nn_a_ke_b": stats([], "m_"), "jarak_nn_b_ke_a": stats([], "m_"),
            "porsi_a_nn_le_tol": None, "porsi_b_nn_le_tol": None,
            "metode": "maksimum bipartit (Hopcroft-Karp) pada pasangan d <= toleransi; "
                      "setiap titik dipakai paling banyak satu kali",
        }
    lists = cKDTree(b).query_ball_point(a, r=tol)
    rows_i, cols_j = [], []
    for i, js in enumerate(lists):
        for j in js:
            rows_i.append(i)
            cols_j.append(j)
    n_match = 0
    if rows_i:
        g = csr_matrix((np.ones(len(rows_i), dtype=np.int8), (rows_i, cols_j)),
                       shape=(len(a), len(b)))
        mm = maximum_bipartite_matching(g, perm_type="column")
        n_match = int((mm >= 0).sum())
    d_ab, _ = cKDTree(b).query(a, k=1)
    d_ba, _ = cKDTree(a).query(b, k=1)
    return {
        "toleransi_m": tol,
        "n_titik_a": int(len(a)),
        "n_titik_b": int(len(b)),
        "n_pasangan_matching_maksimal": n_match,
        "porsi_a_tercocokkan": round(n_match / len(a), 6),
        "porsi_b_tercocokkan": round(n_match / len(b), 6),
        "jarak_nn_a_ke_b": stats(d_ab.tolist(), "m_"),
        "jarak_nn_b_ke_a": stats(d_ba.tolist(), "m_"),
        "porsi_a_nn_le_tol": round(float((d_ab <= tol).mean()), 6),
        "porsi_b_nn_le_tol": round(float((d_ba <= tol).mean()), 6),
        "metode": "maksimum bipartit (Hopcroft-Karp) pada pasangan d <= toleransi; "
                  "setiap titik dipakai paling banyak satu kali, sehingga angka tidak dapat "
                  "digelembungkan dengan memberi satu titik ke banyak pasangan",
    }


# ------------------------------------------------------------------ corridor overlap
def corridor_compare(geom_a, geom_b, block, buffer_m: float = 5.0) -> dict:
    """Corridor overlap of two line layers after clipping both to the block."""
    a = geom_a.intersection(block)
    b = geom_b.intersection(block)
    buf = float(buffer_m)
    ca = a.buffer(buf)
    cb = b.buffer(buf)
    inter = ca.intersection(cb).area
    uni = ca.union(cb).area
    dice = (2 * inter / (ca.area + cb.area)) if (ca.area + cb.area) > 0 else None
    iou = (inter / uni) if uni > 0 else None
    recall = (1 - a.difference(cb).length / a.length) if a.length > 0 else None
    precision = (1 - b.difference(ca).length / b.length) if b.length > 0 else None
    hd = a.hausdorff_distance(b) if (not a.is_empty and not b.is_empty) else None
    return {
        "buffer_m": buf,
        "clip": "both line layers are clipped to the block polygon before comparison",
        "panjang_a_terpotong_m": round(float(a.length), 3),
        "panjang_b_terpotong_m": round(float(b.length), 3),
        "luas_koridor_a_ha": round(float(ca.area) / 1e4, 4),
        "luas_koridor_b_ha": round(float(cb.area) / 1e4, 4),
        "luas_irisan_koridor_ha": round(float(inter) / 1e4, 4),
        "dice": round(dice, 6) if dice is not None else None,
        "iou": round(iou, 6) if iou is not None else None,
        "recall_a_dalam_buffer_b": round(recall, 6) if recall is not None else None,
        "precision_b_dalam_buffer_a": round(precision, 6) if precision is not None else None,
        "hausdorff_simetris_m": round(float(hd), 3) if hd is not None else None,
        "definisi": "Dice = 2|A n B|/(|A|+|B|), IoU = |A n B|/|A u B| with A/B the buffered "
                    "corridors; recall = 1 - length of A outside corridor B / length A; "
                    "precision = 1 - length of B outside corridor A / length B; "
                    "Hausdorff is already symmetric (max of both directions)",
        "catatan": "Hausdorff is dominated by the single farthest segment and is not a typical "
                   "agreement measure; Dice/IoU measure corridor overlap, not design truth",
    }


# ----------------------------------------------------------------------- inputs
def read_points_csv(path, *, kind_column=None, kind_map=None, default_kind="flat"):
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as fh:
        rdr = csv.DictReader(fh)
        fields = set(rdr.fieldnames or [])
        if not {"x", "y"} <= fields:
            raise ConfigError(f"points CSV {path} needs columns x and y")
        if kind_column and kind_column not in fields:
            raise ConfigError(f"points CSV {path} missing kind column {kind_column!r}")
        for r in rdr:
            x, y = float(r["x"]), float(r["y"])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ConfigError(f"non-finite point in {path}")
            if kind_column:
                raw = str(r[kind_column]).strip()
                kind = (kind_map or {}).get(raw, raw)
            else:
                kind = str(default_kind)
            if kind not in KINDS:
                raise ConfigError(
                    f"unknown kind {kind!r} in {path}; expected one of {list(KINDS)}")
            rows.append((x, y, kind))
    return rows


def _ha(area_m2: float) -> float:
    return round(float(area_m2) / 1e4, 4)


# ---------------------------------------------------------------------- analysis
def analyse(config: dict) -> dict:
    from shapely.ops import unary_union

    rules = dict(DEFAULT_RULES)
    rules.update(config.get("rules") or {})
    for key in ("flat_spacing_m", "terrace_spacing_m", "transition_spacing_m",
                "match_tolerance_m", "compliance_near_mult", "corridor_buffer_m"):
        if float(rules[key]) <= 0:
            raise ConfigError(f"rule {key} must be positive")
    tol = float(rules["tolerance_m"])
    near_mult = float(rules["compliance_near_mult"])

    for key in ("block", "footprint"):
        if not config.get(key):
            raise ConfigError(f"config needs {key!r} GeoJSON path")
    block = _load_union(config["block"])
    footprint = _load_union(config["footprint"])
    support = _load_union(config["support"]) if config.get("support") else None

    foot_in = footprint.intersection(block)
    common_geom = foot_in if support is None else foot_in.intersection(support)
    common_ha = _ha(common_geom.area)
    clip = OrderedDict([
        ("block_area_ha", _ha(block.area)),
        ("footprint_area_ha", _ha(footprint.area)),
        ("footprint_in_block_ha", _ha(foot_in.area)),
        ("support_area_ha", _ha(support.area) if support is not None else None),
        ("support_in_footprint_ha", _ha(common_geom.area)),
        ("common_support_ha", common_ha),
        ("catatan", "clipping is vector-only (block -> footprint -> feature support); "
                    "no raster cell-centre classification is applied"),
    ])

    sets_cfg = config.get("sets") or {}
    if not sets_cfg:
        raise ConfigError("config needs at least one entry in 'sets'")

    sets = OrderedDict()
    for name, spec in sets_cfg.items():
        if not spec.get("csv"):
            raise ConfigError(f"set {name!r} needs a 'csv' path")
        rows = read_points_csv(
            spec["csv"], kind_column=spec.get("kind_column"),
            kind_map=spec.get("kind_map") or {}, default_kind=spec.get("default_kind", "flat"))
        sets[name] = rows

    out_sets = OrderedDict()
    csv_rows = []
    for name, rows in sets.items():
        spec = sets_cfg[name]
        pts = [(x, y) for x, y, _ in rows]
        kinds = [k for _, _, k in rows]
        clipres = clip_point_set(pts, block, footprint, support)
        common = clipres["common"]

        by_kind = OrderedDict()
        for kind in KINDS:
            idx = [i for i, k in enumerate(kinds) if k == kind]
            cidx = [i for i in idx if common[i]]
            coords_all = [pts[i] for i in idx]
            coords_com = [pts[i] for i in cidx]
            by_kind[kind] = {
                "n_delivered": len(idx),
                "n_common_support": len(cidx),
                "nn_jarak_semua": nn_stats(coords_all),
                "nn_jarak_common": nn_stats(coords_com),
            }

        spacing = {
            "flat": float(rules["flat_spacing_m"]),
            "terrace": float(rules["terrace_spacing_m"]),
            "transition": float(rules["transition_spacing_m"]),
        }
        flat_coords = [pts[i] for i, k in enumerate(kinds) if k == "flat"]
        terr_coords = [pts[i] for i, k in enumerate(kinds) if k == "terrace"]
        all_coords = [(x, y) for x, y, _ in rows]

        within = {
            "flat": pair_violations(flat_coords, flat_coords, spacing["flat"], tol=tol,
                                    same_set=True),
            "terrace": pair_violations(terr_coords, terr_coords, spacing["terrace"], tol=tol,
                                       same_set=True),
        }
        cross = pair_violations(flat_coords, terr_coords, spacing["transition"], tol=tol,
                                same_set=False)
        all_as_terrace = pair_violations(all_coords, all_coords, spacing["terrace"], tol=tol,
                                         same_set=True)
        all_as_flat = pair_violations(all_coords, all_coords, spacing["flat"], tol=tol,
                                      same_set=True)

        sensitivity = OrderedDict()
        for extra in rules.get("sensitivities") or []:
            extra = float(extra)
            sensitivity[f"{extra:.3f}"] = {
                "flat_dalam_jenis": pair_violations(
                    flat_coords, flat_coords, spacing["flat"] - extra, tol=0.0, same_set=True),
                "terrace_dalam_jenis": pair_violations(
                    terr_coords, terr_coords, spacing["terrace"] - extra, tol=0.0, same_set=True),
                "lintas_jenis": pair_violations(
                    flat_coords, terr_coords, spacing["transition"] - extra, tol=0.0),
            }
        sensitivity["catatan"] = (
            "thresholds are TIGHTENED by each extra amount (tol=0) so 4-decimal rounding is not "
            "reported as a violation; the entry at extra == tolerance_m must equal the main "
            "violation counts")

        compliance = {
            "flat": compliance_stats(flat_coords, spacing["flat"], tol=tol, near_mult=near_mult),
            "terrace": compliance_stats(terr_coords, spacing["terrace"], tol=tol,
                                        near_mult=near_mult),
            "definisi": "neighbouring pairs = all unordered pairs with d < near_mult x rule; "
                        "that radius is only a search window, not an upper rule bound; "
                        "compliance = share of neighbouring pairs with d >= rule - tolerance",
        }

        n = clipres["n_delivered"]
        n_common = clipres["n_common_support"]
        entry = OrderedDict([
            ("label", spec.get("label", name)),
            ("n_delivered", n),
            ("n_in_block", clipres["n_in_block"]),
            ("n_in_footprint", clipres["n_in_footprint"]),
            ("n_in_support", clipres["n_in_support"]),
            ("n_common_support", n_common),
            ("n_missing_common_support", clipres["n_missing_common_support"]),
            ("missing_reasons_berurutan", clipres["missing_reasons_berurutan"]),
            ("denominator_ha_common", common_ha),
            ("kepadatan_titik_per_ha_common",
             round(n_common / common_ha, 4) if common_ha else None),
            ("kepadatan_titik_per_ha_delivered",
             round(n / common_ha, 4) if common_ha else None),
            ("sel_common_per_titik",
             round(common_ha * 1e4 / n_common, 3) if n_common else None),
            ("per_jenis", by_kind),
            ("aturan_jarak_m", spacing),
            ("pelanggaran_jarak", {
                "dalam_jenis": within,
                "lintas_jenis_flat_terrace": cross,
                "semua_titik_lt_terrace_rule": all_as_terrace,
                "semua_titik_lt_flat_rule": all_as_flat,
                "definisi": "unordered pairs with d < rule - tolerance are violations; pairs in "
                            "[rule - tolerance, rule) are reported as marginal (coordinate "
                            "rounding band); within-kind uses same-set filtering i<j",
            }),
            ("sensitivitas_ambang", sensitivity),
            ("kepatuhan_jarak", compliance),
        ])
        out_sets[name] = entry
        csv_rows.append({
            "set": name, "label": entry["label"],
            "n_delivered": n, "n_in_block": entry["n_in_block"],
            "n_in_footprint": entry["n_in_footprint"], "n_in_support": entry["n_in_support"],
            "n_common_support": n_common,
            "kepadatan_titik_per_ha_common": entry["kepadatan_titik_per_ha_common"],
            "kepadatan_titik_per_ha_delivered": entry["kepadatan_titik_per_ha_delivered"],
            "violasi_flat": within["flat"]["pasangan_pelanggaran"],
            "violasi_terrace": within["terrace"]["pasangan_pelanggaran"],
            "violasi_lintas": cross["pasangan_pelanggaran"],
        })

    matching = []
    for pair in config.get("match_pairs") or []:
        a_name, b_name = pair.get("a"), pair.get("b")
        if a_name not in sets or b_name not in sets:
            raise ConfigError(f"match_pairs refers to unknown set: {pair!r}")
        tol_match = float(pair.get("tolerance_m", rules["match_tolerance_m"]))
        coords_a = [(x, y) for x, y, _ in sets[a_name]]
        coords_b = [(x, y) for x, y, _ in sets[b_name]]
        res = bipartite_match(coords_a, coords_b, tol_match)
        res = OrderedDict([("a", a_name), ("b", b_name), *res.items()])
        matching.append(res)

    corridor = None
    if config.get("corridor"):
        c = config["corridor"]
        if not (c.get("a") and c.get("b")):
            raise ConfigError("corridor needs GeoJSON paths 'a' and 'b'")
        corridor = corridor_compare(
            _load_union(c["a"]), _load_union(c["b"]), block,
            buffer_m=float(c.get("buffer_m", rules["corridor_buffer_m"])))

    return OrderedDict([
        ("clip", clip),
        ("rules", rules),
        ("sets", out_sets),
        ("matching", matching),
        ("corridor", corridor),
        ("limitations", [
            "vector point-in-polygon clipping only: no 0.5 m raster cell-centre classification, "
            "so edge points are not reclassified by rasterisation",
            "spacing statistics use delivered points; density uses the common support",
            "no terrain profile / slope channel analysis is ported here",
            "corridor overlap and matching are descriptive, not significance tests",
        ]),
        ("_csv_rows", csv_rows),
    ])


def run_cli(args) -> int:
    out = Path(args.out)
    if out.exists():
        raise ConfigError(f"output directory already exists: {out} (use a fresh path)")
    config = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    summary = analyse(config)
    csv_rows = summary.pop("_csv_rows")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "summary.json", summary)
    write_csv(out / "point_sets.csv", csv_rows)
    match_rows = [dict((k, v) for k, v in m.items() if not isinstance(v, dict))
                  for m in summary["matching"]]
    write_csv(out / "matching.csv", match_rows)
    print(f"compared {len(summary['sets'])} point sets on "
          f"{summary['clip']['common_support_ha']} ha common support")
    print(f"outputs: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True, help="comparison config JSON")
    p.add_argument("--out", required=True, help="fresh output directory")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_cli(args)
    except (ConfigError, ValueError, KeyError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
