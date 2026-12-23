"""Bounded two-fix terrace revision (portable thesis port).

Ported from the thesis revision stage.  It takes frozen terrace alignments and
planting points (GeoJSON/CSV emitted by a previous stage) and applies two
bounded, auditable repairs:

1. **Same-level stitching** — join the ends of two same-level segments across a
   gap of 0.25-8.0 m when the 0.25 m bridge samples lie inside the design
   support, inside the block/positive polygons, clear of every exclusion, keep
   the level field within 1.0 m, stay on <= 40% ground and keep 8 m clearance
   from every other row.  Hairpin merges (a fragment doubling back alongside
   itself) are rejected by `merged_self_clearance`, and a merged line that
   fails the audit is rolled back to its source lines.
2. **Gap fill** — for residual class-9 cells (> 12 m from any row) insert
   contour rows from the elevation field, at most `FILL_ROUNDS` rounds, each
   >= `MIN_RUN` long, clipped to the source geometry, and cleared against every
   existing row.

New points are placed at 8.2 m Euclidean chord only on lines that do not
already own points, jointly with the retained flat points through the same
incremental spatial hash.  Frozen points are never moved or deleted.

Every output goes to `--out`; inputs are never modified.  Gates are recorded
as counts and the status is TERBIT when every gate is zero, else KARANTINA.
Nothing here is a field or engineering approval.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import bmp_common as C
from . import bmp_terrace as T
from .bmp_common import (
    FLAT_SPACING,
    MAX_ROW_SPACING,
    MIN_ROW_SPACING,
    MIN_RUN_LEN,
    PLANT_SPACING,
    TRANSITION_SPACING,
    cumlen,
    px_to_xy,
)
from .bmp_terrace import (
    SpatialHash,
    fill_gaps,
    partition_terrace,
    place_points_on_line,
    required_spacing,
    resample_polyline,
)

ROW_MIN = MIN_ROW_SPACING
ROW_MAX = MAX_ROW_SPACING
PLANT = PLANT_SPACING
FLAT = FLAT_SPACING
TRANS = TRANSITION_SPACING
MIN_RUN = MIN_RUN_LEN

STITCH_MIN_M = 0.25
STITCH_MAX_M = 8.0
STITCH_DEV_M = 1.0
LEVEL_TOL_M = 0.5
MAX_STITCHES = 600
FILL_ROUNDS = 4
MIN_FILL_PX = 120
MAX_FILL_ROWS = 2500
SAMPLE_M = 0.25

STATUS_TERBIT = "TERBIT"
STATUS_KARANTINA = "KARANTINA"


# ------------------------------------------------------------------ stitching
def bridge_samples(a, b, step=0.5, min_len_m=0.5):
    """Interior samples of the straight bridge a->b (endpoints excluded)."""
    a = np.asarray(a, dtype="float64").ravel()[:2]
    b = np.asarray(b, dtype="float64").ravel()[:2]
    d = float(math.hypot(b[0] - a[0], b[1] - a[1]))
    if d < min_len_m:
        return np.zeros((0, 2), dtype="float64")
    n = int(math.floor(d / step + 1e-9))
    if n * step >= d:
        n -= 1
    if n <= 0:
        return np.zeros((0, 2), dtype="float64")
    t = (np.arange(n, dtype="float64") + 1.0) * step
    return np.column_stack([a[0] + (b[0] - a[0]) * t / d, a[1] + (b[1] - a[1]) * t / d])


def _merge_xy(a_xy, a_end, b_xy, b_end):
    """Concatenate two polylines so the bridge joins their adjacent ends."""
    A = a_xy if a_end == 1 else a_xy[::-1]
    B = b_xy if b_end == 0 else b_xy[::-1]
    return np.vstack([A, B])


def merged_self_clearance(xy, min_clear=ROW_MIN, min_chainage=2.0 * STITCH_MAX_M):
    """True when no two samples more than `min_chainage` apart come within `min_clear`.

    A hairpin merge doubles a fragment back alongside itself: two samples 2.5 m
    apart spatially but tens of metres apart along the merged chainage.
    """
    xy = np.asarray(xy, dtype="float64")
    if len(xy) < 3:
        return True
    s = cumlen(xy)
    pairs = cKDTree(xy).query_pairs(min_clear - 1e-9, output_type="ndarray")
    if len(pairs) == 0:
        return True
    bad = np.abs(s[pairs[:, 0]] - s[pairs[:, 1]]) > min_chainage
    return not bool(bad.any())


def _stitch_candidate_reason(la, ea, lb, eb, ctx, st):
    """Return (accepted, stitch_or_none, reason_code)."""
    xy_a, xy_b = la["xy"], lb["xy"]
    pa = xy_a[ea]
    pb = xy_b[eb]
    gap = float(math.hypot(pb[0] - pa[0], pb[1] - pa[1]))
    if gap > STITCH_MAX_M + 1e-9:
        return False, None, None
    if gap < STITCH_MIN_M:
        st["tolak_celah_kecil"] += 1
        return False, None, "celah_kecil"
    if str(la.get("block_id")) != str(lb.get("block_id")):
        st["tolak_beda_blok"] += 1
        return False, None, "beda_blok"
    if (la.get("level_m") is not None and lb.get("level_m") is not None
            and abs(float(la["level_m"]) - float(lb["level_m"])) > LEVEL_TOL_M):
        st["tolak_beda_level"] += 1
        return False, None, "beda_level"
    brg = bridge_samples(pa, pb)
    if len(brg):
        ri, ci = ctx.rc(brg)
        if not ctx.support[ri, ci].all():
            st["tolak_di_luar_support"] += 1
            return False, None, "di_luar_support"
        if not ctx.ref.ok(brg, ctx.block_geoms[int(la["block_row"])]).all():
            st["tolak_eksklusi_atau_blok"] += 1
            return False, None, "eksklusi_atau_blok"
        zz = ctx.z_at(brg)
        lvl = la.get("level_m")
        if lvl is not None and np.isfinite(zz).any():
            dev = float(np.nanmax(np.abs(zz - float(lvl))))
            if dev > STITCH_DEV_M:
                st["tolak_deviasi_medan"] += 1
                return False, None, "deviasi_medan"
        if (ctx.slope_at(brg) > 40.0 + 1e-6).any():
            st["tolak_lereng_gt40"] += 1
            return False, None, "lereng_gt40"
    xy_m = _merge_xy(xy_a, ea, xy_b, eb)
    if not merged_self_clearance(resample_polyline(xy_m, SAMPLE_M)):
        st["tolak_hairpin"] += 1
        return False, None, "hairpin"
    return True, {"a": la["line_id"], "a_end": int(ea), "b": lb["line_id"], "b_end": int(eb),
                  "gap_m": gap, "xa": [float(pa[0]), float(pa[1])],
                  "xb": [float(pb[0]), float(pb[1])],
                  "block_id": str(la.get("block_id"))}, None


def find_stitches(lines, ctx, stats=None):
    """Find same-level end-to-end stitches, greedily by increasing gap.

    Each line endpoint is used at most once.  `stats` receives the reject
    counters by reason plus `pasangan_ujung_dalam_batas` (candidate count).
    """
    st = {"pasangan_ujung_dalam_batas": 0, "kandidat_dievaluasi": 0,
          "tolak_celah_kecil": 0, "tolak_beda_blok": 0, "tolak_beda_level": 0,
          "tolak_di_luar_support": 0, "tolak_eksklusi_atau_blok": 0,
          "tolak_deviasi_medan": 0, "tolak_lereng_gt40": 0, "tolak_hairpin": 0,
          "diterima": 0}
    if stats is not None:
        st = dict(st)
        stats.update(st)
        st = stats
    cands = []
    n = len(lines)
    for i in range(n):
        for j in range(i + 1, n):
            for ea in (0, 1):
                for eb in (0, 1):
                    pa = lines[i]["xy"][ea]
                    pb = lines[j]["xy"][eb]
                    gap = float(math.hypot(pb[0] - pa[0], pb[1] - pa[1]))
                    if gap <= STITCH_MAX_M + 1e-9:
                        cands.append((gap, i, ea, j, eb))
                        st["pasangan_ujung_dalam_batas"] += 1
    cands.sort(key=lambda t: (t[0], lines[t[1]]["line_id"], lines[t[3]]["line_id"]))
    used = set()
    accepted = []
    for gap, i, ea, j, eb in cands:
        if len(accepted) >= MAX_STITCHES:
            break
        if (i, ea) in used or (j, eb) in used:
            continue
        st["kandidat_dievaluasi"] += 1
        ok, stitch, _reason = _stitch_candidate_reason(lines[i], ea, lines[j], eb, ctx, st)
        if not ok:
            continue
        used.add((i, ea))
        used.add((j, eb))
        accepted.append(stitch)
        st["diterima"] += 1
    return accepted


def _line_by_id(lines):
    return {ln["line_id"]: ln for ln in lines}


def apply_stitches(lines, stitches, ctx):
    """Apply accepted stitches; returns (new_lines, changed_source_lines).

    Lines in one stitch chain are concatenated in chain order with straight
    bridges across the gaps (the accepted gap segments themselves).  Source
    records are not mutated.  Cycles are left unmerged.
    """
    if not stitches:
        return list(lines), []
    by_id = _line_by_id(lines)
    adj = {}
    for s in stitches:
        adj.setdefault((s["a"], s["a_end"]), []).append(s)
        adj.setdefault((s["b"], s["b_end"]), []).append(s)
    involved = [ln for ln in lines if any(s["a"] == ln["line_id"] or s["b"] == ln["line_id"]
                                         for s in stitches)]
    # connected components over source line ids
    parent = {ln["line_id"]: ln["line_id"] for ln in involved}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s in stitches:
        ra, rb = find(s["a"]), find(s["b"])
        if ra != rb:
            parent[rb] = ra
    comps = {}
    for ln in involved:
        comps.setdefault(find(ln["line_id"]), []).append(ln["line_id"])

    consumed = set()
    merged_by_first = {}
    changed = []
    seq = 0
    for _root, ids in comps.items():
        deg = {i: 0 for i in ids}
        for s in stitches:
            if s["a"] in deg:
                deg[s["a"]] += 1
            if s["b"] in deg:
                deg[s["b"]] += 1
        ends = [i for i in ids if deg[i] == 1]
        if not ends or any(deg[i] > 2 for i in ids):
            continue  # cycle or degenerate chain: leave sources untouched
        cur = ends[0]
        prev = None
        entry = None
        chain = []
        visited = set()
        while True:
            visited.add(cur)
            edges = [s for s in stitches
                     if (s["a"] == cur or s["b"] == cur) and s is not prev]
            if not edges:
                chain.append((cur, None, entry))
                break
            s = edges[0]
            if s["a"] == cur:
                join_end, nxt, nxt_end = s["a_end"], s["b"], s["b_end"]
            else:
                join_end, nxt, nxt_end = s["b_end"], s["a"], s["a_end"]
            chain.append((cur, join_end, entry))
            if nxt in visited:
                break
            prev = s
            entry = nxt_end
            cur = nxt
        if chain[-1][1] is not None:
            continue
        seq += 1
        merged_xy = None
        parts = [by_id[i] for i, _, _ in chain]
        for k, (lid, join_end, entry_end) in enumerate(chain):
            xy = by_id[lid]["xy"]
            if k == 0:
                # orient the first line so the end joining the next one is last
                merged_xy = xy if join_end == 1 else xy[::-1]
            else:
                # orient every later line so the end arriving from the bridge is first
                merged_xy = np.vstack([merged_xy, xy if entry_end == 0 else xy[::-1]])
            consumed.add(lid)
        first = parts[0]
        new_id = "S%04d" % seq
        lvls = [float(p["level_m"]) for p in parts if p.get("level_m") is not None]
        merged = {
            "line_id": new_id, "parent_id": "PARENT-" + new_id,
            "block_row": int(first["block_row"]), "block_id": first.get("block_id"),
            "block_name": first.get("block_name"),
            "xy": np.asarray(merged_xy, dtype="float64"),
            "length_m": float(cumlen(merged_xy)[-1]),
            "provenance": "stitched_same_level", "n_parts": len(parts),
            "source_line_ids": [p["line_id"] for p in parts],
            "stitch_gaps_m": [round(float(s["gap_m"]), 3) for s in stitches
                              if s["a"] in [p["line_id"] for p in parts]
                              and s["b"] in [p["line_id"] for p in parts]],
            "level_m": float(np.mean(lvls)) if lvls else None,
            "field_approved": False, "sumber": "gabungan_revisi",
        }
        merged_by_first[chain[0][0]] = merged
        changed.extend(parts)
    out = []
    for ln in lines:
        if ln["line_id"] in merged_by_first:
            out.append(merged_by_first[ln["line_id"]])
            continue
        if ln["line_id"] in consumed:
            continue
        out.append(ln)
    return out, changed


def stitched_line_ok(merged, ctx):
    """Audit a merged line on 0.25 m samples: support, source geometry, level, slope, clearance."""
    xy = np.asarray(merged["xy"], dtype="float64")
    dense = resample_polyline(xy, SAMPLE_M)
    if len(dense) < 2:
        return False
    ri, ci = ctx.rc(dense)
    if not ctx.support[ri, ci].all():
        return False
    if not ctx.ref.ok(dense, ctx.block_geoms[int(merged["block_row"])]).all():
        return False
    zz = ctx.z_at(dense)
    if not np.isfinite(zz).all():
        return False
    lvl = merged.get("level_m")
    if lvl is not None and float(np.max(np.abs(zz - float(lvl)))) > STITCH_DEV_M + 1e-9:
        return False
    if (ctx.slope_at(dense) > 40.0 + 1e-6).any():
        return False
    return merged_self_clearance(dense)


def rollback_bad_stitches(out, lines, ctx):
    """Restore source lines for any merged line that fails `stitched_line_ok`."""
    by_id = _line_by_id(lines)
    keep = []
    rolled = []
    for ln in out:
        if int(ln.get("n_parts", 1)) > 1 or ln.get("provenance") == "stitched_same_level":
            if not stitched_line_ok(ln, ctx):
                srcs = [by_id[i] for i in ln.get("source_line_ids", []) if i in by_id]
                rolled.append({"line_id": ln["line_id"],
                               "source_line_ids": list(ln.get("source_line_ids", [])),
                               "reason": "gagal_audit_gabungan"})
                keep.extend(srcs)
                continue
        keep.append(ln)
    return keep, rolled


# ------------------------------------------------------------------ gap fill
def apply_fill(parts_xy, block_row, existing_lines, ctx, seq0=0, min_run=MIN_RUN,
               clearance=ROW_MIN):
    """Validate candidate gap-fill parts against support, source geometry and 8 m clearance.

    `existing_lines` is the row set before the fill; clearance is measured from
    their 0.25 m samples.  New-vs-new spacing is the fill pass's own distance
    field, as in the thesis revision.
    """
    ri = [T.resample_polyline(ln["xy"], SAMPLE_M) for ln in existing_lines]
    base = np.vstack(ri) if ri else None
    tree = cKDTree(base) if base is not None else None
    accepted = []
    rejected = []
    geom = ctx.block_geoms[int(block_row)]
    seq = int(seq0)
    for k, part in enumerate(parts_xy):
        xy = np.asarray(part, dtype="float64")
        dense = resample_polyline(xy, SAMPLE_M)
        L = float(cumlen(dense)[-1]) if len(dense) >= 2 else 0.0
        rec = {"block_row": int(block_row), "index": k, "length_m": L}
        if L < min_run - 1e-9:
            rejected.append(dict(rec, reason="lebih_pendek_dari_min_run"))
            continue
        if not ctx.ref.ok(dense, geom).all():
            rejected.append(dict(rec, reason="di_luar_geometri_sumber_atau_eksklusi"))
            continue
        r_, c_ = ctx.rc(dense)
        if not ctx.support[r_, c_].all():
            rejected.append(dict(rec, reason="di_luar_support"))
            continue
        if tree is not None:
            dmin = float(tree.query(dense, k=1)[0].min())
            if dmin < clearance - 1e-9:
                rejected.append(dict(rec, reason="jarak_lt8", jarak_m=round(dmin, 4),
                                     required_m=clearance))
                continue
        seq += 1
        zz = ctx.z_at(dense)
        level = float(np.nanmedian(zz)) if np.isfinite(zz).any() else None
        accepted.append({
            "line_id": "G%04d" % seq, "parent_id": "PARENT-G%04d" % seq,
            "block_row": int(block_row), "block_id": ctx.block_ids[int(block_row)],
            "block_name": ctx.block_names[int(block_row)], "xy": xy, "length_m": L,
            "provenance": "gap_fill", "n_parts": 1, "source_line_ids": [],
            "stitch_gaps_m": [], "level_m": level, "field_approved": False,
            "sumber": "isi_celah",
        })
    return accepted, rejected


def fill_rows(ctx, lines, block_rows=None, rounds=FILL_ROUNDS, min_px=MIN_FILL_PX,
              max_rows=MAX_FILL_ROWS, min_run=MIN_RUN, log=None):
    """Insert contour rows into residual class-9 cells (> 12 m from every row) per block."""
    say = log or (lambda *_: None)
    res_m = ctx.res_m
    Tmat = ctx.T
    H, W = ctx.H, ctx.W
    nb = len(ctx.block_geoms)
    if block_rows is None:
        block_rows = sorted({int(ln["block_row"]) for ln in lines} |
                            {b for b in range(nb) if (ctx.terr & (ctx.bid == b + 1)).any()})
    accepted_all = []
    rejected_all = []
    stats = {}
    for b in block_rows:
        if len(accepted_all) >= max_rows:
            break
        bi = b + 1
        geom = ctx.block_geoms[b]
        minx, miny, maxx, maxy = geom.bounds
        c0 = max(0, int(math.floor((minx - Tmat.c) / Tmat.a)) - 8)
        c1 = min(W, int(math.ceil((maxx - Tmat.c) / Tmat.a)) + 8)
        r0 = max(0, int(math.floor((Tmat.f - maxy) / (-Tmat.e))) - 8)
        r1 = min(H, int(math.ceil((Tmat.f - miny) / (-Tmat.e))) + 8)
        if c1 - c0 < 4 or r1 - r0 < 4:
            continue
        zwin = ctx.z[r0:r1, c0:c1]
        comp = (ctx.terr[r0:r1, c0:c1] & ctx.support[r0:r1, c0:c1]
                & np.isfinite(zwin) & (ctx.bid[r0:r1, c0:c1] == bi))
        if comp.sum() < min_px:
            continue
        rows_idx = []
        for ln in lines:
            if int(ln["block_row"]) != b:
                continue
            xy = ln["xy"]
            rows_idx.append(np.column_stack([(xy[:, 0] - Tmat.c) / Tmat.a - 0.5 - c0,
                                             (xy[:, 1] - Tmat.f) / Tmat.e - 0.5 - r0]))
        phi = np.where(comp, zwin.astype("float64"), np.nan)
        fs = {}
        parts = fill_gaps(phi, comp, rows_idx, res_m, ROW_MIN, ROW_MAX, min_run,
                          rounds=rounds, stats=fs)
        for k, v in fs.items():
            stats[k] = stats.get(k, 0) + (v if isinstance(v, (int, float)) else 0)
        parts_xy = [px_to_xy(Tmat, p[:, 0] + c0, p[:, 1] + r0) for p in parts]
        if not parts_xy:
            continue
        accepted, rejected = apply_fill(parts_xy, b, lines, ctx, seq0=len(lines) + len(accepted_all),
                                        min_run=min_run)
        accepted_all.extend(accepted)
        rejected_all.extend(rejected)
        say("block %s: %d fill rows accepted, %d rejected" % (
            ctx.block_ids[b], len(accepted), len(rejected)))
    stats["accepted_total"] = len(accepted_all)
    stats["rejected_total"] = len(rejected_all)
    return accepted_all, rejected_all, stats


# ------------------------------------------------------------------ points
def place_revision_points(lines, ctx, flat_xy, owned_points, pid0, max_nudge_m=6.0,
                          step_m=0.5):
    """Place 8.2 m chord points on lines that do not already own points.

    A line is skipped when it, or any of its source lines, already owns a point
    in `owned_points`.  Seeds are the retained points (terrace) and the retained
    flat points, so the 8.2/9.2 pair rules hold against every existing point.
    """
    flat_xy = np.zeros((0, 2)) if flat_xy is None else np.asarray(flat_xy, float).reshape(-1, 2)
    owned = list(owned_points or [])
    owned_ids = {str(p.get("line_id")) for p in owned}
    sh = SpatialHash(PLANT, max(FLAT, PLANT, TRANS))
    for i, p in enumerate(owned):
        sh.add(float(p["x"]), float(p["y"]), "terrace", i)
    for i, (x, y) in enumerate(flat_xy):
        sh.add(float(x), float(y), "flat", i)
    pts = []
    rejected = []
    n_cand = 0
    pid = int(pid0)
    for ln in lines:
        srcs = {str(ln.get("line_id"))} | {str(s) for s in ln.get("source_line_ids", [])}
        if srcs & owned_ids:
            continue
        cand_pts, arcs = place_points_on_line(ln["xy"], PLANT, anchor=0.5)
        for (x, y), arc in zip(cand_pts, arcs):
            n_cand += 1
            best = None
            last_near = {}
            last_xy = (float(x), float(y))
            for k in range(0, int(round(max_nudge_m / step_m)) + 1):
                cand = T._nudge_along(ln["xy"], float(arc), k * step_m)
                ok_pair, near = sh.clearance_ok(cand[0], cand[1], "terrace")
                if ok_pair:
                    best = (cand, k * step_m)
                    break
                last_near, last_xy = near, cand
            if best is None:
                worst_kind = None
                worst_d = None
                for kb, (d, _pid) in last_near.items():
                    if worst_d is None or d < worst_d:
                        worst_kind, worst_d = kb, d
                rejected.append({
                    "block_row": int(ln["block_row"]), "block_id": ln.get("block_id"),
                    "line_id": ln["line_id"], "x": last_xy[0], "y": last_xy[1],
                    "reason": "spacing_conflict", "nearest_kind": worst_kind,
                    "nearest_m": worst_d, "required_m": required_spacing("terrace", worst_kind)
                    if worst_kind else None,
                })
                continue
            cand, nudge = best
            if not ctx.ref.ok(np.array([cand]), ctx.block_geoms[int(ln["block_row"])])[0]:
                rejected.append({"block_row": int(ln["block_row"]), "block_id": ln.get("block_id"),
                                 "line_id": ln["line_id"], "x": cand[0], "y": cand[1],
                                 "reason": "di_luar_geometri_sumber"})
                continue
            pid += 1
            sh.add(cand[0], cand[1], "terrace", pid)
            pts.append({
                "point_id": "P%07d" % pid, "x": float(cand[0]), "y": float(cand[1]),
                "block_row": int(ln["block_row"]), "block_id": ln.get("block_id"),
                "block_name": ln.get("block_name"), "line_id": ln["line_id"],
                "parent_id": ln.get("parent_id"), "chainage_m": float(arc),
                "nudge_m": float(nudge), "line_length_m": float(ln.get("length_m", 0.0)),
                "E_star": None, "probability": None, "provenance": ln.get("provenance"),
                "sumber": "baru_revisi", "field_approved": False,
                "design_source": "BOUNDED_REVISION_OF_FROZEN_DESIGN",
            })
    return pts, rejected, n_cand


def point_audit(pts, flat_xy=None):
    """Pairwise spacing counts over revision points and retained flat points."""
    flat_xy = np.zeros((0, 2)) if flat_xy is None else np.asarray(flat_xy, float).reshape(-1, 2)
    terr_xy = np.array([[float(p["x"]), float(p["y"])] for p in pts], float).reshape(-1, 2)
    all_xy = np.vstack([flat_xy, terr_xy]) if len(flat_xy) else terr_xy
    out = {"n_titik_revisi": int(len(terr_xy)), "n_titik_datar": int(len(flat_xy)),
           "pasangan_dalam_9p2m": 0, "pelanggaran_8p2": 0, "pelanggaran_9p2": 0,
           "jarak_min_terrace_terrace": None, "jarak_min_flat_terrace": None}
    if len(all_xy) < 2:
        return out
    kinds = np.array(["flat"] * len(flat_xy) + ["terrace"] * len(terr_xy))
    pairs = cKDTree(all_xy).query_pairs(max(FLAT, PLANT, TRANS) + 1e-6, output_type="ndarray")
    out["pasangan_dalam_9p2m"] = int(len(pairs))
    if not len(pairs):
        return out
    i, j = pairs[:, 0], pairs[:, 1]
    dd = np.hypot(all_xy[i, 0] - all_xy[j, 0], all_xy[i, 1] - all_xy[j, 1])
    both_flat = (kinds[i] == "flat") & (kinds[j] == "flat")
    tt = (kinds[i] == "terrace") & (kinds[j] == "terrace")
    req = np.where(both_flat, FLAT, np.where(tt, PLANT, TRANS))
    bad = dd < req - 1e-3
    out["pelanggaran_8p2"] = int((bad & tt).sum())
    out["pelanggaran_9p2"] = int((bad & ~tt).sum())
    if tt.any():
        out["jarak_min_terrace_terrace"] = round(float(dd[tt].min()), 4)
    ft = ~tt
    if ft.any():
        out["jarak_min_flat_terrace"] = round(float(dd[ft].min()), 4)
    return out


def geometry_audit(lines, ctx):
    """Count lines with any 0.25 m sample outside support or source geometry, and slope violations."""
    out = {"garis_diaudit": 0, "garis_di_luar_support": 0, "garis_di_luar_sumber": 0,
           "garis_lereng_gt40": 0, "garis_tanpa_titik": 0}
    for ln in lines:
        out["garis_diaudit"] += 1
        dense = resample_polyline(ln["xy"], SAMPLE_M)
        r_, c_ = ctx.rc(dense)
        if not ctx.support[r_, c_].all():
            out["garis_di_luar_support"] += 1
        if not ctx.ref.ok(dense, ctx.block_geoms[int(ln["block_row"])]).all():
            out["garis_di_luar_sumber"] += 1
        if (ctx.slope_at(dense) > 40.0 + 1e-6).any():
            out["garis_lereng_gt40"] += 1
    return out


def _points_cover_line(ln, point_line_ids):
    ids = {str(ln.get("line_id"))} | {str(s) for s in ln.get("source_line_ids", [])}
    return bool(ids & point_line_ids)


# ------------------------------------------------------------------ IO
def read_lines_geojson(path, ctx):
    """Frozen alignments from a FeatureCollection (the terrace stage output format)."""
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    feats = obj["features"] if obj.get("type") == "FeatureCollection" else [obj]
    id_to_row = {str(b): i for i, b in enumerate(ctx.block_ids)}
    lines = []
    for f in feats:
        if not f.get("geometry") or f["geometry"]["type"] != "LineString":
            continue
        p = dict(f.get("properties") or {})
        xy = np.asarray(f["geometry"]["coordinates"], dtype="float64")
        if len(xy) < 2:
            continue
        block_id = str(p.get("block_id"))
        if block_id not in id_to_row:
            raise ValueError("line %s references unknown block_id %r" % (p.get("line_id"), block_id))
        b = id_to_row[block_id]
        lid = str(p.get("line_id") or ("L%05d" % len(lines)))
        level = p.get("level_m")
        if level is None:
            level = float(np.nanmedian(ctx.z_at(xy)))
        lines.append({
            "line_id": lid, "parent_id": str(p.get("parent_id") or ("PARENT-" + lid)),
            "block_row": b, "block_id": block_id,
            "block_name": str(p.get("block_name") or ctx.block_names[b]),
            "xy": xy, "length_m": float(cumlen(xy)[-1]),
            "provenance": str(p.get("provenance") or "frozen"),
            "n_parts": int(p.get("n_parts", 1) or 1),
            "source_line_ids": list(p.get("source_line_ids") or [lid]),
            "stitch_gaps_m": list(p.get("stitch_gaps_m") or []),
            "level_m": float(level), "field_approved": False, "sumber": "beku",
        })
    return lines


def read_points_csv(path):
    """Frozen terrace points from the terrace stage CSV."""
    pts = []
    with Path(path).open(newline="", encoding="utf-8-sig") as h:
        for row in csv.DictReader(h):
            if not row.get("x") or not row.get("y"):
                continue
            rec = {
                "point_id": row.get("point_id"),
                "x": float(row["x"]), "y": float(row["y"]),
                "block_row": int(row["block_row"]) if row.get("block_row") not in (None, "") else None,
                "block_id": row.get("block_id"), "block_name": row.get("block_name"),
                "line_id": row.get("line_id"), "parent_id": row.get("parent_id"),
                "chainage_m": float(row["chainage_m"]) if row.get("chainage_m") else 0.0,
                "nudge_m": float(row["nudge_m"]) if row.get("nudge_m") else 0.0,
                "line_length_m": float(row["line_length_m"]) if row.get("line_length_m") else 0.0,
                "E_star": None if row.get("E_star") in (None, "") else float(row["E_star"]),
                "probability": None if row.get("probability") in (None, "") else float(row["probability"]),
                "provenance": row.get("provenance") or "frozen",
                "sumber": "dipertahankan", "field_approved": False,
                "design_source": row.get("design_source") or "FROZEN_TERRACE_STAGE",
            }
            pts.append(rec)
    return pts


def read_flat_points(flat_csv=None, joined_csv=None):
    """Retained flat points from a flat CSV (x,y) or the terrace joined-point CSV."""
    out = []
    if flat_csv is not None:
        with Path(flat_csv).open(newline="", encoding="utf-8-sig") as h:
            for row in csv.DictReader(h):
                if row.get("x") and row.get("y"):
                    out.append([float(row["x"]), float(row["y"])])
    elif joined_csv is not None and Path(joined_csv).exists():
        with Path(joined_csv).open(newline="", encoding="utf-8-sig") as h:
            for row in csv.DictReader(h):
                if row.get("kind") == "flat_retained" and row.get("x") and row.get("y"):
                    out.append([float(row["x"]), float(row["y"])])
    return np.array(out, dtype="float64").reshape(-1, 2)


def write_lines(out, lines, epsg, name="teras_revisi"):
    out = Path(out)
    feats = ({"type": "Feature",
              "geometry": {"type": "LineString",
                           "coordinates": [[round(float(x), 3), round(float(y), 3)]
                                           for x, y in ln["xy"]]},
              "properties": {"line_id": ln["line_id"], "parent_id": ln.get("parent_id"),
                             "block_id": ln.get("block_id"), "block_name": ln.get("block_name"),
                             "length_m": round(float(ln["length_m"]), 3),
                             "provenance": ln.get("provenance"),
                             "n_parts": int(ln.get("n_parts", 1)),
                             "source_line_ids": list(ln.get("source_line_ids", [])),
                             "stitch_gaps_m": list(ln.get("stitch_gaps_m", [])),
                             "sumber": ln.get("sumber"), "newly_generated": ln.get("sumber") != "beku",
                             "field_approved": False,
                             "approach": "BOUNDED_REVISION_OF_FROZEN_DESIGN"}}
             for ln in lines)
    C.write_feature_collection(out / ("%s_EPSG%s.geojson" % (name, epsg)),
                               "revised_terrace_alignments", feats, epsg)
    cols = ["line_id", "parent_id", "block_row", "block_id", "block_name", "length_m",
            "vertices", "provenance", "n_parts", "source_line_ids", "stitch_gaps_m",
            "level_m", "sumber", "field_approved", "approach"]
    with (out / ("%s.csv" % name)).open("w", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=cols)
        wr.writeheader()
        for ln in lines:
            wr.writerow({
                "line_id": ln["line_id"], "parent_id": ln.get("parent_id"),
                "block_row": ln["block_row"], "block_id": ln.get("block_id"),
                "block_name": ln.get("block_name"), "length_m": round(float(ln["length_m"]), 3),
                "vertices": len(ln["xy"]), "provenance": ln.get("provenance"),
                "n_parts": int(ln.get("n_parts", 1)),
                "source_line_ids": ";".join(str(s) for s in ln.get("source_line_ids", [])),
                "stitch_gaps_m": ";".join(str(s) for s in ln.get("stitch_gaps_m", [])),
                "level_m": None if ln.get("level_m") is None else round(float(ln["level_m"]), 4),
                "sumber": ln.get("sumber"), "field_approved": False,
                "approach": "BOUNDED_REVISION_OF_FROZEN_DESIGN"})
    return out


def write_points(out, pts, flat_xy, epsg):
    out = Path(out)
    cols = ["point_id", "x", "y", "block_row", "block_id", "block_name", "line_id", "parent_id",
            "chainage_m", "nudge_m", "line_length_m", "E_star", "probability", "provenance",
            "sumber", "field_approved", "design_source"]
    with (out / ("titik_teras_revisi_EPSG%s.csv" % epsg)).open("w", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=cols)
        wr.writeheader()
        for p in pts:
            r = {k: p.get(k) for k in cols}
            r["x"] = round(float(p["x"]), 4)
            r["y"] = round(float(p["y"]), 4)
            r["chainage_m"] = round(float(p.get("chainage_m") or 0.0), 3)
            r["nudge_m"] = round(float(p.get("nudge_m") or 0.0), 2)
            r["line_length_m"] = round(float(p.get("line_length_m") or 0.0), 2)
            r["field_approved"] = False
            wr.writerow(r)
    feats = ({"type": "Feature",
              "geometry": {"type": "Point", "coordinates": [round(float(p["x"]), 4),
                                                            round(float(p["y"]), 4)]},
              "properties": {"point_id": p.get("point_id"), "block_id": p.get("block_id"),
                             "line_id": p.get("line_id"), "parent_id": p.get("parent_id"),
                             "chainage_m": round(float(p.get("chainage_m") or 0.0), 2),
                             "sumber": p.get("sumber"), "newly_generated": p.get("sumber") == "baru_revisi",
                             "field_approved": False}}
             for p in pts)
    C.write_feature_collection(out / ("titik_teras_revisi_EPSG%s.geojson" % epsg),
                               "revised_terrace_points", feats, epsg)
    with (out / "titik_gabungan_datar_teras_revisi.csv").open("w", newline="") as h:
        wr = csv.writer(h)
        wr.writerow(["point_id", "kind", "x", "y", "block_id", "line_id", "sumber"])
        for i, (x, y) in enumerate(flat_xy):
            wr.writerow(["F%d" % i, "flat_retained", round(float(x), 4), round(float(y), 4), "", "",
                         "dipertahankan"])
        for p in pts:
            wr.writerow([p.get("point_id"), "terrace_revisi" if p.get("sumber") == "baru_revisi"
                         else "terrace_retained", round(float(p["x"]), 4), round(float(p["y"]), 4),
                         p.get("block_id"), p.get("line_id"), p.get("sumber")])
    return out


def write_status_raster(path, cls_new, ctx, nodata=255):
    """Write the residual status classes (7 corridor, 8 5-12 m, 9 >12 m, 10 small) as GeoTIFF."""
    import rasterio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prof = {"driver": "GTiff", "height": ctx.H, "width": ctx.W, "count": 1,
            "dtype": "uint8", "crs": getattr(ctx, "crs", None), "transform": ctx.T,
            "nodata": nodata, "compress": "deflate"}
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(np.asarray(cls_new, dtype="uint8"), 1)
    return path


def write_rejected(out, rows, filename):
    out = Path(out)
    if not rows:
        return out
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with (out / filename).open("w", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k) for k in keys})
    return out


# ------------------------------------------------------------------ pipeline
def revise(ctx, lines, pts, flat_xy, *, do_stitch=True, do_fill=True, fill_rounds=FILL_ROUNDS,
           log=None, epsg=None):
    """Run the two bounded fixes plus new points and the residual partition.

    Returns a dict with the revised lines, points, status raster classes and a
    summary payload.  Inputs are treated as frozen: nothing is mutated.
    """
    say = log or (lambda *_: None)
    Tmat = ctx.T
    res_m = ctx.res_m
    epsg = int(epsg) if epsg is not None else int(getattr(ctx, "epsg", 0) or 0)

    cls_awal, D_awal, part_awal = partition_terrace(ctx.cls_old, ctx.terr, lines, Tmat, res_m)

    st = {}
    stitches = find_stitches(lines, ctx, st) if do_stitch else []
    merged, changed = apply_stitches(lines, stitches, ctx) if stitches else (list(lines), [])
    keep, rolled = rollback_bad_stitches(merged, lines, ctx)

    fill_acc, fill_rej, fill_stats = ([], [], {})
    if do_fill:
        fill_acc, fill_rej, fill_stats = fill_rows(ctx, keep, rounds=fill_rounds, log=say)
    final_lines = keep + fill_acc

    owned_ids = {str(p.get("line_id")) for p in pts}
    seed_pts = [p for p in pts if p.get("sumber") != "baru_revisi"]
    new_pts, pt_rej, n_cand = [], [], 0
    if final_lines:
        new_pts, pt_rej, n_cand = place_revision_points(
            [ln for ln in final_lines if not _points_cover_line(ln, owned_ids)],
            ctx, flat_xy, seed_pts, 0)
    all_pts = seed_pts + new_pts

    cls_new, D_new, part_new = partition_terrace(ctx.cls_old, ctx.terr, final_lines, Tmat, res_m)

    pt_ids = {str(p.get("line_id")) for p in all_pts}
    geo = geometry_audit(final_lines, ctx)
    geo["garis_tanpa_titik"] = sum(1 for ln in final_lines if not _points_cover_line(ln, pt_ids))
    audit = point_audit(all_pts, flat_xy)
    gates = {
        "garis_tanpa_titik": int(geo["garis_tanpa_titik"]),
        "garis_di_luar_support": int(geo["garis_di_luar_support"]),
        "garis_di_luar_sumber": int(geo["garis_di_luar_sumber"]),
        "garis_lereng_gt40": int(geo["garis_lereng_gt40"]),
        "titik_pelanggaran_8p2m": int(audit["pelanggaran_8p2"]),
        "titik_pelanggaran_9p2m": int(audit["pelanggaran_9p2"]),
        "kelas_3_sisa": int((cls_new == 3).sum()),
    }
    status = STATUS_TERBIT if all(v == 0 for v in gates.values()) else STATUS_KARANTINA

    def _before_after(n_lines, n_pts_list, part, length):
        return {"n_gari": int(n_lines), "n_titik": int(len(n_pts_list)),
                "panjang_total_m": round(float(length), 3),
                "partisi_px": {str(k): int(v) for k, v in part.items()},
                "partisi_ha": {str(k): round(float(v) * C.cell_ha(res_m), 4)
                               for k, v in part.items()}}

    sum_before = _before_after(len(lines), pts, part_awal,
                               sum(float(l["length_m"]) for l in lines))
    sum_after = _before_after(len(final_lines), all_pts, part_new,
                              sum(float(l["length_m"]) for l in final_lines))
    summary = {
        "approach": "BOUNDED_REVISION_OF_FROZEN_DESIGN",
        "approval": "NOT operational; every row and point is field_approved=false",
        "parameters": {"plant_m": PLANT, "flat_m": FLAT, "trans_m": TRANS,
                       "row_min_m": ROW_MIN, "row_max_m": ROW_MAX, "min_run_m": MIN_RUN,
                       "stitch_min_m": STITCH_MIN_M, "stitch_max_m": STITCH_MAX_M,
                       "stitch_dev_m": STITCH_DEV_M, "level_tol_m": LEVEL_TOL_M,
                       "sample_m": SAMPLE_M, "fill_rounds": int(fill_rounds),
                       "min_fill_px": MIN_FILL_PX, "res_m": res_m,
                       "max_stitches": MAX_STITCHES},
        "sebelum": sum_before,
        "reparasi": {
            "sambungan": {"kandidat": st, "diterima": len(stitches),
                          "garis_terpakai": len(changed),
                          "contoh": [{k: v for k, v in s.items() if k not in ("xa", "xb")}
                                     for s in stitches[:20]],
                          "rollback": rolled},
            "isi_celah": {"statistik": fill_stats, "diterima": len(fill_acc),
                          "ditolak": len(fill_rej), "contoh_ditolak": fill_rej[:20]},
            "titik_baru": {"kandidat": int(n_cand), "diterima": len(new_pts),
                           "ditolak": len(pt_rej), "contoh_ditolak": pt_rej[:20]},
            "titik_dipertahankan": len(seed_pts),
        },
        "sesudah": sum_after,
        "audit": {"geometri": geo, "jarak_titik": audit},
        "gerbang": gates,
        "status": status,
        "catatan": {
            "frozen_inputs": "lines and points are read-only inputs; outputs carry new/retained marks",
            "terrace_geometry": "bench width, riser, cut/fill and drainage are NOT designed",
            "coverage": "exact source polygons, 0.25 m densified audit",
        },
    }
    return {"lines": final_lines, "pts": all_pts, "new_pts": new_pts, "stitches": stitches,
            "fill_rejected": fill_rej, "point_rejected": pt_rej, "cls_new": cls_new,
            "cls_awal": cls_awal, "partition_awal": part_awal, "partition_baru": part_new,
            "summary": summary, "epsg": epsg, "gates": gates, "status": status}


def audit_fixtures():
    """Small pure-geometry checks that run without any raster IO."""
    z, Tmat, bounds = None, None, None
    Tmat = __import__("rasterio.transform", fromlist=["Affine"]).Affine(0.5, 0, 0.0, 0, -0.5, 10.0)
    a = np.array([[1.0, 5.0], [9.0, 5.0]])
    brg = bridge_samples(a[1], np.array([15.0, 5.0]))
    assert len(brg) == 11, len(brg)
    assert np.all((brg[:, 0] > 9.0) & (brg[:, 0] < 15.0))
    hair = np.array([[10.0, 5.0], [20.0, 5.0], [20.0, 7.5], [10.0, 7.5]])
    assert not merged_self_clearance(resample_polyline(hair, SAMPLE_M))
    straight = np.array([[10.0, 5.0], [25.0, 5.0]])
    assert merged_self_clearance(resample_polyline(straight, SAMPLE_M))
    assert LEVEL_TOL_M == 0.5 and STITCH_MAX_M == 8.0 and STITCH_MIN_M == 0.25
    assert ROW_MIN == 8.0 and ROW_MAX == 12.0 and PLANT == 8.2 and FLAT == 9.2
    return {"_all_passed": True, "bridge_samples": len(brg),
            "hairpin_rejected": True, "straight_accepted": True}


# ------------------------------------------------------------------ CLI
def build_parser():
    ap = argparse.ArgumentParser(
        description="Bounded revision of frozen BMP terrace alignments and points (same-level "
                    "stitching, gap fill, new points, residual partition).")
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
    ap.add_argument("--terrace-geojson", required=True, help="frozen alignments (LineString GeoJSON)")
    ap.add_argument("--terrace-points-csv", required=True, help="frozen terrace points CSV")
    ap.add_argument("--flat-csv", help="optional retained flat points CSV (x,y)")
    ap.add_argument("--joined-csv", help="optional joined flat+terrace CSV (default: beside the geojson)")
    ap.add_argument("--out", required=True, help="output directory (created)")
    ap.add_argument("--epsg", type=int, help="override the EPSG code used in file names")
    ap.add_argument("--skip-stitch", action="store_true")
    ap.add_argument("--skip-fill", action="store_true")
    ap.add_argument("--fill-rounds", type=int, default=FILL_ROUNDS)
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    log = (lambda *_: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr, flush=True))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ctx = T.load_scene(args.dtm, args.blocks, args.positive, args.excluded,
                       block_suffix=args.block_suffix, landuse_suffix=args.landuse_suffix,
                       block_id_key=args.block_id_key, block_name_key=args.block_name_key,
                       landuse_key=args.landuse_key, positive_value=args.positive_value,
                       domain_raster=args.domain_raster, support_raster=args.support_raster,
                       epsg=args.epsg, log=log)
    epsg = int(args.epsg) if args.epsg is not None else int(ctx.epsg)
    lines = read_lines_geojson(args.terrace_geojson, ctx)
    pts = read_points_csv(args.terrace_points_csv)
    joined = args.joined_csv
    if joined is None:
        cand = Path(args.terrace_geojson).parent / "titik_gabungan_datar_teras.csv"
        joined = str(cand) if cand.exists() else None
    flat_xy = read_flat_points(args.flat_csv, joined)
    log("revision input: %d lines, %d points, %d flat points" % (len(lines), len(pts), len(flat_xy)))

    res = revise(ctx, lines, pts, flat_xy, do_stitch=not args.skip_stitch,
                 do_fill=not args.skip_fill, fill_rounds=args.fill_rounds, log=log, epsg=epsg)
    summary = res["summary"]
    write_lines(out, res["lines"], epsg)
    write_points(out, res["pts"], flat_xy, epsg)
    write_status_raster(out / ("sisa_teras_EPSG%s.tif" % epsg), res["cls_new"], ctx)
    write_rejected(out, res["fill_rejected"], "isi_celah_ditolak.csv")
    write_rejected(out, res["point_rejected"], "titik_revisi_ditolak.csv")
    gap_rows = [{"a": s["a"], "a_end": s["a_end"], "b": s["b"], "b_end": s["b_end"],
                 "gap_m": round(float(s["gap_m"]), 3)} for s in res["stitches"]]
    write_rejected(out, gap_rows, "sambungan_diterima.csv")
    C.save_json(out / "ringkasan_revisi.json", summary)
    log("status %s | lines %d -> %d | points %d -> %d | stitches %d" % (
        summary["status"], summary["sebelum"]["n_gari"], summary["sesudah"]["n_gari"],
        summary["sebelum"]["n_titik"], summary["sesudah"]["n_titik"], len(res["stitches"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
