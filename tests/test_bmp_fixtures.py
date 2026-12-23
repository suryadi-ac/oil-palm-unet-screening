"""Shared synthetic-input builders for the BMP module tests.

Not a test module itself: no test functions live here.  Every builder writes
small synthetic, CRS-tagged files into a temporary workspace so the BMP
generators can be exercised end to end without survey data.
"""

import json

import numpy as np
import rasterio
from rasterio.transform import Affine
from shapely.geometry import mapping, box

CRS = "EPSG:32650"
RES = 0.5
ORIGIN_X = 500000.0
ORIGIN_Y = 100000.0


def plane_grid(nx, ny, gx, gy, res=RES):
    """North-up plane: column index grows east, row index grows south.

    Elevation rise per metre east is gx and per metre north is gy, so the slope
    percent is hypot(gx, gy) * 100.  Returns (z, transform, bounds).
    """
    cc = np.arange(nx) * res
    rr = (ny - 1 - np.arange(ny)) * res
    X, Y = np.meshgrid(cc, rr)
    z = (10.0 + gx * X + gy * Y).astype("float32")
    T = Affine(res, 0, ORIGIN_X, 0, -res, ORIGIN_Y + ny * res)
    bounds = (ORIGIN_X, ORIGIN_Y, ORIGIN_X + nx * res, ORIGIN_Y + ny * res)
    return z, T, bounds


def write_dtm(path, nx, ny, gx, gy, res=RES):
    z, T, bounds = plane_grid(nx, ny, gx, gy, res)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=nx,
        height=ny,
        count=1,
        crs=CRS,
        transform=T,
        dtype="float32",
        nodata=-9999.0,
    ) as dst:
        dst.write(z, 1)
    return z, T, bounds


def write_features(path, features):
    """features: list of (shapely_geom, dict_props)."""
    payload = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": mapping(g), "properties": dict(p)}
            for g, p in features
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def block_box(bounds, inset=None):
    x0, y0, x1, y1 = bounds
    return box(x0 + 0.25, y0 + 0.25, x1 - 0.25, y1 - 0.25)
