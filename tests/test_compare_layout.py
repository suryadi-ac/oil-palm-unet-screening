"""Tests for scripts/compare_layout.py (paired expert layout comparison).

Synthetic tiny fixtures only: a 100 x 100 m block (1 ha), a 50 x 50 m footprint,
a 40 x 40 m support polygon, two point sets and two short terrace lines.
Scientific behaviours covered: clipping to the common support with exhaustive
attrition, density per hectare, minimum-spacing violations with 1 mm tolerance
and marginal band, compliance, one-to-one bipartite matching, corridor overlap.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, box, mapping

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "compare_layout.py"

from scripts import compare_layout as cl  # noqa: E402


def _geojson(tmp: Path, name: str, geoms):
    feats = [{"type": "Feature", "properties": {}, "geometry": mapping(g)} for g in geoms]
    p = tmp / name
    p.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    return p


def _points_csv(tmp: Path, name: str, rows):
    p = tmp / name
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "y", "kind"])
        w.writerows(rows)
    return p


# --------------------------------------------------------------------- unit tests
def test_pair_violations_tolerance_band():
    a = [(0.0, 0.0), (9.9995, 0.0)]
    out = cl.pair_violations(a, a, 10.0, tol=0.001, same_set=True)
    assert out["pasangan_pelanggaran"] == 0
    assert out["pasangan_marginal_dalam_toleransi"] == 1
    assert out["jarak_min_m"] is None

    b = [(0.0, 0.0), (9.998, 0.0)]
    out = cl.pair_violations(b, b, 10.0, tol=0.001, same_set=True)
    assert out["pasangan_pelanggaran"] == 1
    assert out["pasangan_marginal_dalam_toleransi"] == 0
    assert out["jarak_min_m"] == pytest.approx(9.998)
    assert out["titik_unik_terlibat"] == 2


def test_compliance_counts_neighbour_pairs_against_lower_bound():
    # rule 10 m, search window 15 m (inclusive): pairs at 5 m and 15 m (0,0)-(0,20) ignored
    coords = [(0.0, 0.0), (0.0, 5.0), (0.0, 20.0)]
    out = cl.compliance_stats(coords, 10.0, tol=0.001, near_mult=1.5)
    assert out["n_pasangan_bertetangga"] == 2
    assert out["n_di_bawah_batas"] == 1
    assert out["kepatuhan"] == 0.5
    assert cl.compliance_stats([(0.0, 0.0)], 10.0) is None


def test_bipartite_match_is_one_to_one():
    a = [(0.0, 0.0), (0.5, 0.0)]
    b = [(0.0, 0.0)]
    out = cl.bipartite_match(a, b, 1.0)
    assert out["n_pasangan_matching_maksimal"] == 1
    assert out["porsi_a_tercocokkan"] == pytest.approx(0.5)
    assert out["porsi_b_tercocokkan"] == pytest.approx(1.0)


def test_corridor_compare_identical_lines_are_perfect():
    blk = box(0, 0, 100, 100)
    a = LineString([(0, 20), (50, 20)])
    b = LineString([(0, 21), (50, 21)])
    out = cl.corridor_compare(a, b, blk, buffer_m=5.0)
    assert out["dice"] > 0.8 and out["iou"] > 0.8
    assert out["recall_a_dalam_buffer_b"] == pytest.approx(1.0)
    assert out["precision_b_dalam_buffer_a"] == pytest.approx(1.0)
    assert out["hausdorff_simetris_m"] < 100.0

    same = cl.corridor_compare(a, a, blk, buffer_m=5.0)
    assert same["dice"] == pytest.approx(1.0)
    assert same["hausdorff_simetris_m"] == pytest.approx(0.0)


def test_clip_attrition_is_exhaustive():
    blk = box(0, 0, 100, 100)
    foot = box(0, 0, 50, 50)
    sup = box(0, 0, 40, 40)
    pts = [(10.0, 10.0), (45.0, 45.0), (60.0, 60.0), (110.0, 10.0)]
    out = cl.clip_point_set(pts, blk, foot, sup)
    assert out["n_delivered"] == 4
    assert out["n_common_support"] == 1
    assert out["n_missing_common_support"] == 3
    a = out["missing_reasons_berurutan"]
    assert a["di_luar_batas_blok"] == 1
    assert a["dalam_blok_tapi_di_luar_footprint"] == 1
    assert a["dalam_footprint_tapi_tanpa_support"] == 1
    assert a["jumlah_sama_dengan_n_missing"] is True


# ------------------------------------------------------------------ CLI end-to-end
def _cli_config(tmp: Path):
    blk = _geojson(tmp, "block.geojson", [box(0, 0, 100, 100)])
    foot = _geojson(tmp, "footprint.geojson", [box(0, 0, 50, 50)])
    sup = _geojson(tmp, "support.geojson", [box(0, 0, 40, 40)])
    design = _points_csv(tmp, "design.csv", [
        [10.0, 10.0, "flat"], [10.0, 30.0, "flat"], [30.0, 10.0, "flat"],
        [10.0, 25.0, "flat"],
        [45.0, 45.0, "flat"],   # in footprint, outside five-feature support
        [60.0, 60.0, "flat"],   # in block, outside footprint
        [110.0, 10.0, "flat"],  # outside block
        [10.0, 38.0, "terrace"], [25.0, 38.0, "terrace"],
    ])
    expert = _points_csv(tmp, "expert.csv", [
        [10.0, 10.0, "flat"], [10.0, 30.0, "flat"], [30.0, 10.0, "flat"],
        [10.0, 38.0, "terrace"], [25.0, 38.0, "terrace"],
    ])
    line_a = _geojson(tmp, "lines_design.geojson", [LineString([(0, 20), (50, 20)])])
    line_b = _geojson(tmp, "lines_expert.geojson", [LineString([(0, 21), (50, 21)])])
    cfg = {
        "block": str(blk),
        "footprint": str(foot),
        "support": str(sup),
        "sets": {
            "design": {"csv": str(design), "kind_column": "kind", "label": "design"},
            "expert": {"csv": str(expert), "kind_column": "kind", "label": "expert"},
        },
        "rules": {
            "flat_spacing_m": 9.2,
            "terrace_spacing_m": 8.2,
            "transition_spacing_m": 9.2,
            "tolerance_m": 0.001,
            "match_tolerance_m": 2.5,
            "compliance_near_mult": 1.5,
            "sensitivities": [0.001, 0.01, 0.1],
            "corridor_buffer_m": 5.0,
        },
        "match_pairs": [{"a": "design", "b": "expert", "tolerance_m": 2.5}],
        "corridor": {"a": str(line_a), "b": str(line_b), "buffer_m": 5.0},
    }
    p = tmp / "config.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


def test_cli_comparison_summary(tmp_path):
    cfg = _cli_config(tmp_path)
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--config", str(cfg), "--out", str(out)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert (out / "point_sets.csv").exists() and (out / "matching.csv").exists()

    clip = summary["clip"]
    assert clip["block_area_ha"] == pytest.approx(1.0)
    assert clip["footprint_in_block_ha"] == pytest.approx(0.25)
    assert clip["support_in_footprint_ha"] == pytest.approx(0.16)
    assert clip["common_support_ha"] == pytest.approx(0.16)

    ds = summary["sets"]["design"]
    assert ds["n_delivered"] == 9
    assert ds["n_in_block"] == 8
    assert ds["n_in_footprint"] == 7
    assert ds["n_common_support"] == 6
    assert ds["missing_reasons_berurutan"]["di_luar_batas_blok"] == 1
    assert ds["missing_reasons_berurutan"]["dalam_blok_tapi_di_luar_footprint"] == 1
    assert ds["missing_reasons_berurutan"]["dalam_footprint_tapi_tanpa_support"] == 1
    assert ds["missing_reasons_berurutan"]["jumlah_sama_dengan_n_missing"] is True
    assert ds["kepadatan_titik_per_ha_common"] == pytest.approx(6 / 0.16)
    assert ds["kepadatan_titik_per_ha_delivered"] == pytest.approx(9 / 0.16)

    vio = ds["pelanggaran_jarak"]
    assert vio["dalam_jenis"]["flat"]["pasangan_pelanggaran"] == 1
    assert vio["dalam_jenis"]["terrace"]["pasangan_pelanggaran"] == 0
    assert vio["lintas_jenis_flat_terrace"]["pasangan_pelanggaran"] == 1
    assert vio["lintas_jenis_flat_terrace"]["jarak_min_m"] == pytest.approx(8.0)

    comp = ds["kepatuhan_jarak"]["flat"]
    assert comp["n_pasangan_bertetangga"] == 1
    assert comp["kepatuhan"] == 0.0

    m = summary["matching"][0]
    assert m["n_titik_a"] == 9 and m["n_titik_b"] == 5
    assert m["n_pasangan_matching_maksimal"] == 5
    assert m["porsi_a_tercocokkan"] == pytest.approx(5 / 9)
    assert m["porsi_b_tercocokkan"] == pytest.approx(1.0)

    cor = summary["corridor"]
    assert cor["dice"] > 0.8


def test_cli_refuses_existing_output_dir(tmp_path):
    cfg = _cli_config(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--config", str(cfg), "--out", str(out)],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "already exists" in (proc.stderr + proc.stdout)


def test_cli_requires_kind_values_to_be_known(tmp_path):
    cfg = _cli_config(tmp_path)
    data = json.loads(Path(cfg).read_text(encoding="utf-8"))
    bad = _points_csv(tmp_path, "bad.csv", [[10.0, 10.0, "unknown-kind"]])
    data["sets"]["design"]["csv"] = str(bad)
    Path(cfg).write_text(json.dumps(data), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--config", str(cfg), "--out", str(tmp_path / "out2")],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "kind" in (proc.stderr + proc.stdout)
