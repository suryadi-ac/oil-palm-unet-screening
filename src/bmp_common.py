"""Shared constants and pure helpers for the BMP flat/terrace/revision modules.

Portable extraction of the thesis code: the BMP spacing rules (flat 9.2 m
triangular lattice, 8-12 m terrace rows, 8.2 m along-terrace planting) and
the small geometry/IO helpers used by every stage.  No private paths, block
names, workbook ids or survey data: every input path is an argument.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

# ---- BMP rule constants (metres) -------------------------------------------
TARGET_SPACING = 10.0          # centre of the BMP 8-12 m inter-terrace band
MIN_ROW_SPACING = 8.0          # BMP lower bound = placement clearance
MAX_ROW_SPACING = 12.0         # BMP upper bound = excessive-gap threshold
PLANT_SPACING = 8.2            # BMP along-terrace planting distance
FLAT_SPACING = 9.2             # BMP flat/undulating triangular pattern
TRANSITION_SPACING = 9.2       # PROVISIONAL flat<->terrace rule (NOT a BMP value)
MIN_COMP_PX = 400              # 100 m2 at 0.5 m: algorithmic, reporting-only guard
MIN_RUN_LEN = 12.0             # sliver guard, NOT a BMP minimum length
SMOOTH_SIGMA_M = 1.5           # contours are of the smoothed DTM
CORRIDOR_M = TARGET_SPACING / 2.0   # coverage-assignment half-width (NOT a bench)
GAP_HALF_M = MAX_ROW_SPACING / 2.0  # cells farther than this from every row: gap
MAX_FILL_ROUNDS = 2
PHI_STEP_M = 1.0
LEVEL_FIELD = "elevation"      # 'elevation' contours, 'phi' cross-slope field
ELEV_STEP_M = 0.25             # candidate elevation contours
DESIGN_APRON_M = 12.0          # modelling aid joining a band to same-band ground
BAND_HALF_M = 0.25
SHARE_TOL = 0.55
SLOPE_TOL = 1e-9


def cell_ha(res_m=0.5):
    """Hectares per pixel for a square pixel of `res_m` metres."""
    return float(res_m) * float(res_m) / 10000.0


def deg_to_pct(deg):
    """Slope degrees -> percent grade (rise/run*100)."""
    deg = np.asarray(deg, dtype="float64")
    return np.tan(np.deg2rad(deg)) * 100.0


def pct_to_deg(pct):
    """Percent grade -> slope degrees."""
    pct = np.asarray(pct, dtype="float64")
    return np.rad2deg(np.arctan(pct / 100.0))


def px_to_xy(T, cols, rows):
    """Raster (col, row) pixel centres -> map (x, y)."""
    x = T.c + (np.asarray(cols, dtype="float64") + 0.5) * T.a
    y = T.f + (np.asarray(rows, dtype="float64") + 0.5) * T.e
    return np.column_stack([x, y])


def cumlen(xy):
    """Cumulative planar length along a polyline."""
    xy = np.asarray(xy, dtype="float64")
    if len(xy) < 2:
        return np.zeros(len(xy))
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])))])


def simplify_runs(mask):
    """Contiguous True runs of a boolean array as (start, end) inclusive pairs."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


def gradient_components(z, res=0.5):
    """Return (dz/dx_east, dz/dy_north); raster row axis is south-positive."""
    gr, gc = np.gradient(np.asarray(z, dtype="float64"), res)
    return gc, -gr


def slope_percent(z, observed, res_m=0.5):
    """Slope percent from a north-up DTM; NaN where support is missing."""
    z = np.where(observed, np.asarray(z, dtype="float64"), np.nan)
    gx, gy = gradient_components(z, res_m)
    return np.hypot(gx, gy) * 100.0


def synth_plane(ny, nx, gx, gy, res=0.5):
    """North-up test plane (row index grows SOUTH), matching the raster convention."""
    cc = np.arange(nx) * res
    rr = (ny - 1 - np.arange(ny)) * res
    X, Y = np.meshgrid(cc, rr)
    return gx * X + gy * Y


def known_mask(z, nodata=None):
    """Observed-terrain mask: finite values that are not the declared NoData."""
    z = np.asarray(z)
    ok = np.isfinite(z)
    if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
        ok &= z != nodata
    return ok


# ---- small IO helpers -------------------------------------------------------
def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False,
                              default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))
    tmp.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def layer(z, suffix, encoding="utf-8"):
    """Read one shapefile layer out of an open ZipFile: list of (geom, props)."""
    import shapefile  # pyshp
    from shapely.geometry import shape

    name = next(n for n in z.namelist() if n.endswith(suffix))
    stem = name[:-4]
    rr = shapefile.Reader(shp=io.BytesIO(z.read(name)), shx=io.BytesIO(z.read(stem + ".shx")),
                          dbf=io.BytesIO(z.read(stem + ".dbf")), encoding=encoding,
                          encodingErrors="replace")
    keys = [f[0] for f in rr.fields[1:]]
    return [(shape(s.shape.__geo_interface__), dict(zip(keys, s.record)))
            for s in rr.iterShapeRecords()]


def read_polygons(source, suffix=None, encoding="utf-8"):
    """Vector source -> [(make_valid geom, props)].

    `source` is either a zipped shapefile (`suffix` selects the .shp member) or
    a GeoJSON/JSON FeatureCollection of polygons.
    """
    import shapefile  # noqa: F401  (fail early when a zip needs pyshp)
    from shapely.geometry import shape
    from shapely.validation import make_valid

    source = Path(source)
    if source.suffix.lower() == ".zip":
        if not suffix:
            raise ValueError("zip vector source needs a layer suffix (e.g. 'example_layer.shp')")
        with zipfile.ZipFile(source) as z:
            items = layer(z, suffix, encoding=encoding)
    else:
        obj = json.loads(source.read_text(encoding="utf-8-sig"))
        feats = obj["features"] if obj.get("type") == "FeatureCollection" else [obj]
        items = [(shape(f["geometry"]), dict(f.get("properties") or {}))
                 for f in feats if f.get("geometry")]
    return [(make_valid(g), p) for g, p in items]


def split_landuse(items, key="LANDUSE", positive="Areal Tanam"):
    """Split land-use features into (positive, excluded) geometry lists."""
    pos = [g for g, p in items if str(p.get(key, "")).strip().lower() == str(positive).strip().lower()]
    exc = [g for g, p in items if str(p.get(key, "")).strip().lower() != str(positive).strip().lower()]
    return pos, exc


def block_attributes(items, id_key="ID_BLOK", name_key="BLOK"):
    """Falling back attribute names, so column naming stays configurable."""
    ids, names = [], []
    for i, (_, p) in enumerate(items):
        bid = p.get(id_key)
        if bid in (None, ""):
            bid = p.get("block_id", p.get("BLOCK_ID", p.get("id", f"B{i + 1:03d}")))
        bname = p.get(name_key)
        if bname in (None, ""):
            bname = p.get("block_name", p.get("BLOCK_NAME", p.get("name", str(bid))))
        ids.append(str(bid))
        names.append(str(bname))
    if len(set(ids)) != len(ids):
        raise ValueError("block ids are not unique")
    return ids, names


def load_rules(path=None):
    """Read a BMP agronomy-rule JSON when given; otherwise return the defaults.

    Returns (rules, flat_spacing_m, terrace_spacing_m, terrace_gap_pattern).
    Rule rows carry `pattern` and `spacing`; the flat pattern contains
    'Segi tiga sama sisi' and the terrace pattern contains 'teras'.  Values in
    brackets are ignored because only the first spacing number is used.
    """
    flat_spacing = terrace_spacing = terrace_gap = None
    rules = {"rows": []}
    if path is not None:
        rules = load_json(path)
        for row in rules.get("rows", []):
            pat = row.get("pattern") or ""
            sp = row.get("spacing")
            if not pat or not sp:
                continue
            first = float(str(sp).split("x")[0].strip())
            if "Segi tiga sama sisi" in pat:
                flat_spacing = first if flat_spacing is None else min(flat_spacing, first)
            if "teras" in pat.lower():
                terrace_spacing = first
                terrace_gap = pat
    if flat_spacing is None:
        flat_spacing = FLAT_SPACING
    if terrace_spacing is None:
        terrace_spacing = PLANT_SPACING
    if terrace_gap is None:
        terrace_gap = f"teras {MIN_ROW_SPACING:g}-{MAX_ROW_SPACING:g} m"
    return rules, flat_spacing, terrace_spacing, terrace_gap


def load_dtm(path):
    """Read a single-band DTM GeoTIFF -> (z with NaN NoData, transform, crs, nodata)."""
    import rasterio

    with rasterio.open(path) as d:
        z = d.read(1).astype("float32")
        T = d.transform
        crs = d.crs
        nodata = d.nodata
    known = known_mask(z, nodata)
    zf = np.where(known, z, np.nan).astype("float32")
    return zf, T, crs, nodata


def load_mask(path):
    """Read a 2-D raster mask -> bool array (nonzero and not NoData)."""
    import rasterio

    with rasterio.open(path) as d:
        arr = d.read(1)
        nodata = d.nodata
    out = arr != 0
    if nodata is not None:
        out &= arr != nodata
    return out.astype(bool), arr.dtype


def check_north_up(T):
    """The generators assume a north-up, square-pixel grid with positive wx."""
    if abs(T.b) > 1e-12 or abs(T.d) > 1e-12 or T.a <= 0 or T.e >= 0:
        raise ValueError("raster must be north-up with positive pixel size: %r" % (T,))
    if abs(abs(T.a) - abs(T.e)) > 1e-9:
        raise ValueError("square pixels required: %r" % (T,))


def epsg_tag(crs, fallback=None):
    """Numeric EPSG code from a rasterio CRS, else the fallback."""
    try:
        code = crs.to_epsg() if crs is not None else None
    except Exception:
        code = None
    if code is None:
        code = fallback
    if code is None:
        raise ValueError("CRS has no EPSG code; pass an explicit code")
    return int(code)


def write_feature_collection(path, name, features, epsg):
    """Stream a GeoJSON FeatureCollection with the thesis CRS block."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as h:
        h.write('{"type":"FeatureCollection","name":"%s","crs":{"type":"name",'
                '"properties":{"name":"urn:ogc:def:crs:EPSG::%d"}},"features":[' % (name, int(epsg)))
        first = True
        for feat in features:
            if not first:
                h.write(",")
            h.write(json.dumps(feat, separators=(",", ":"), ensure_ascii=False))
            first = False
        h.write("]}")


# ---- shared terrain context -------------------------------------------------
class TerrainContext:
    """Terrain/reference context shared by the terrace and revision stages.

    Arrays are north-up: row 0 is the northern edge, `T.e` is negative.
    `block_row` everywhere is the 0-based index into `block_geoms`, and the
    block raster `bid` holds `block_row + 1` on that block's pixels.
    """

    def __init__(self, z, support, slope, T, ref, block_geoms, bid, terr,
                 block_ids, block_names, cls_old=None):
        self.z = np.asarray(z, dtype="float32")
        self.support = np.asarray(support, bool)
        self.support_dil = ndi.binary_dilation(self.support, iterations=1)
        self.slope = np.asarray(slope, dtype="float32")
        self.T = T
        self.H, self.W = self.z.shape
        self.res_m = float(T.a)
        self.ref = ref
        self.block_geoms = list(block_geoms)
        self.bid = bid
        self.terr = np.asarray(terr, bool)
        self.block_ids = list(block_ids)
        self.block_names = list(block_names)
        self.cls_old = cls_old

    def rc(self, xy):
        xy = np.asarray(xy, dtype="float64")
        ci = np.clip(np.floor((xy[:, 0] - self.T.c) / self.T.a).astype(int), 0, self.W - 1)
        ri = np.clip(np.floor((self.T.f - xy[:, 1]) / (-self.T.e)).astype(int), 0, self.H - 1)
        return ri, ci

    def z_at(self, xy):
        ri, ci = self.rc(xy)
        return self.z[ri, ci].astype("float64")

    def slope_at(self, xy):
        ri, ci = self.rc(xy)
        return self.slope[ri, ci].astype("float64")

    def support_at(self, xy):
        ri, ci = self.rc(xy)
        return self.support[ri, ci]

    def block_geom(self, block_row):
        return self.block_geoms[int(block_row)]
