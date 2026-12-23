"""Multi-block thesis workflow: surveyed DTM -> land-use reference -> U-Net.

Public, configurable port of the thesis main multi-block experiment.  Survey
locations and polygon attribute names are never hard-coded: the DTM and vector
inputs are passed on the command line, and the polygon attributes that carry
class and block identity are configured by flags.  The preparation stage writes
a baseline directory whose tiles and metadata are consumable unchanged by
``scripts/spatial_validation.py``.

Stages (see ``docs/multiblock.md``):

* ``prepare``: stream DTM windows, build 5 terrain channels, rasterise block and
  land-use polygons, freeze the west-east zone split, and write tiles plus a
  normalised reference-polygon ZIP.
* ``train``: seed-by-seed U-Net training (requires CUDA and explicit
  ``--authorize-local`` authorisation).
* ``infer``: write the ensemble probability map, candidate lattice and
  evaluation documents.
* ``all``: prepare, train and infer in sequence.

No real training is executed by the test suite; the synthetic workflow test
stops after ``prepare`` and the interface to spatial-validation preflight.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

# Allow direct invocation (`python scripts/multiblock.py`) from the repo root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.targets import combine_targets  # noqa: E402
from src.terrain import terrain_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

CFG = dict(
    seeds=[42, 137, 2026],
    epochs=60,
    patience=12,
    base_filters=32,
    patch=128,
    batch=16,
    lr=1e-4,
    buffer_each_side_m=80.0,
    feature_horizon_m=32.0,
    training_max_patches_per_epoch=4096,
)
DEFAULT_CFG = CFG
DEFAULT_DISTANCES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
DEFAULT_TILE_SIZE = 512

# Canonical class labels expected by the shared-object audit in
# ``src/revision_experiments.py``.  Generic input labels are mapped to these
# only in the normalised reference ZIP written next to the baseline tiles.
CANONICAL_POSITIVE = "Areal Dapat Ditanam"
CANONICAL_NEGATIVE = "Areal Tidak Dapat Ditanam"
REFERENCE_ZIP = "reference_polygons.zip"
REFERENCE_LAYER = "reference_landuse.shp"


# --------------------------------------------------------------------- helpers
def save(path, data):
    """Write JSON atomically, converting numpy scalars to Python values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".partial")
    tmp.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )
    )
    tmp.replace(path)


def status(out, stage, **kw):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "STATUS.json", dict(stage=stage, unix=time.time(), **kw))
    print(stage, kw, flush=True)


def scores(cm):
    tn, fp, fn, tp = map(int, np.asarray(cm).ravel())
    n = tn + fp + fn + tp
    return dict(
        confusion_matrix=np.asarray(cm).tolist(),
        n=n,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        dice=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        iou=tp / (tp + fp + fn) if tp + fp + fn else None,
        accuracy=(tn + tp) / n if n else None,
    )


def confusion(y, p):
    return np.bincount(2 * np.asarray(y).astype("int64") + np.asarray(p).astype("int64"), minlength=4).reshape(2, 2)


def _file_sha(path):
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _values(text):
    if isinstance(text, (list, tuple)):
        items = text
    else:
        items = str(text).split(",")
    return [str(v).strip() for v in items if str(v).strip()]


# ----------------------------------------------------------------- vector I/O
def _zip_layer(names, layer):
    if layer:
        matches = [n for n in names if n.endswith(layer)]
        if not matches:
            raise FileNotFoundError(f"layer {layer!r} not found in archive; entries: {names}")
        return matches[0]
    shps = [n for n in names if n.endswith(".shp")]
    if len(shps) != 1:
        raise ValueError(f"archive holds {len(shps)} shapefiles; pass the layer name explicitly")
    return shps[0]


def load_vector(path, layer=None):
    """Read ``[(shapely_geometry, properties), ...]`` from GeoJSON, SHP or ZIP."""
    import shapefile as pyshp
    from shapely.geometry import shape

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".geojson", ".json"}:
        doc = json.loads(path.read_text())
        feats = doc.get("features", []) if isinstance(doc, dict) else doc
        out = []
        for feat in feats:
            geom = feat.get("geometry")
            if geom is None:
                continue
            out.append((shape(geom), dict(feat.get("properties") or {})))
        return out
    if suffix == ".shp":
        reader = pyshp.Reader(str(path), encodingErrors="replace")
        keys = [f[0] for f in reader.fields[1:]]
        return [(shape(s.shape.__geo_interface__), dict(zip(keys, s.record))) for s in reader.iterShapeRecords()]
    if suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = _zip_layer(z.namelist(), layer)
            stem = name[:-4]
            reader = pyshp.Reader(
                shp=io.BytesIO(z.read(name)),
                shx=io.BytesIO(z.read(stem + ".shx")),
                dbf=io.BytesIO(z.read(stem + ".dbf")),
                encodingErrors="replace",
            )
            keys = [f[0] for f in reader.fields[1:]]
            return [
                (shape(s.shape.__geo_interface__), dict(zip(keys, s.record)))
                for s in reader.iterShapeRecords()
            ]
    raise ValueError(f"unsupported vector format {suffix!r}; use GeoJSON, .shp or a shapefile ZIP")


def write_reference_zip(path, features, crs=None):
    """Write a normalised reference-polygon ZIP for spatial_validation audit.

    Every feature carries ``OBJECTID`` and the canonical binary ``LANDUSE_GR``
    label, so the existing shared-object audit can read it without knowing the
    original source schema.
    """
    import shapefile as pyshp
    from shapely.geometry import mapping

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(path.parent)) as tmp:
        tmp = Path(tmp)
        stem = Path(REFERENCE_LAYER).stem
        writer = pyshp.Writer(str(tmp / REFERENCE_LAYER), encoding="utf-8")
        writer.field("OBJECTID", "N", 10, 0)
        writer.field("LANDUSE_GR", "C", 64)
        for i, (geom, label) in enumerate(features, 1):
            writer.shape(mapping(geom))
            writer.record(i, label)
        writer.close()
        if crs is not None:
            try:
                (tmp / (stem + ".prj")).write_text(crs.to_wkt())
            except Exception:  # pragma: no cover - .prj is optional for pyshp reading
                pass
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(tmp.iterdir()):
                z.write(p, p.name)
    return path


# ---------------------------------------------------------- polygon preparation
def _block_id(props, field, index):
    if field:
        if field in props and props[field] is not None:
            return props[field]
        raise KeyError(f"block id field {field!r} missing from feature {index}")
    for candidate in ("id", "ID", "block_id", "block"):
        if candidate in props and props[candidate] is not None:
            return props[candidate]
    return index


def _class_map(positive_values, negative_values):
    mapping = {}
    for v in _values(positive_values):
        mapping[v] = 1
    for v in _values(negative_values):
        mapping[v] = 0
    return mapping


def class_group(value, mapping):
    return mapping.get(str(value).strip(), -1) if value is not None else -1


def _block_coverage(ds, geometry):
    """Count finite, unmasked DTM cells inside one block polygon."""
    import rasterio.features
    from rasterio.windows import Window, from_bounds
    from shapely.geometry import mapping

    minx, miny, maxx, maxy = geometry.bounds
    w = from_bounds(minx, miny, maxx, maxy, transform=ds.transform)
    c0 = max(0, int(np.floor(w.col_off)))
    r0 = max(0, int(np.floor(w.row_off)))
    c1 = min(ds.width, int(np.ceil(w.col_off + w.width)))
    r1 = min(ds.height, int(np.ceil(w.row_off + w.height)))
    if c1 <= c0 or r1 <= r0:
        return 0
    win = Window(c0, r0, c1 - c0, r1 - r0)
    a = ds.read(1, window=win, masked=True)
    obs = (~np.ma.getmaskarray(a)) & np.isfinite(a.data)
    mask = rasterio.features.rasterize(
        [(mapping(geometry), 1)],
        out_shape=(r1 - r0, c1 - c0),
        transform=ds.window_transform(win),
        dtype="uint8",
        fill=0,
    ).astype(bool)
    return int((obs & mask).sum())


def _refuse_existing(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"refusing to overwrite existing namespace: {path}")
    return path


def prepare(
    out,
    dtm_path,
    blocks_path,
    landuse_path,
    *,
    block_layer=None,
    landuse_layer=None,
    block_id_field=None,
    class_field="LANDUSE_GR",
    positive_values=(CANONICAL_POSITIVE,),
    negative_values=(CANONICAL_NEGATIVE,),
    split_quantiles=(0.7, 0.85),
    guard_m=None,
    patch=None,
    tile_size=DEFAULT_TILE_SIZE,
    distances=DEFAULT_DISTANCES,
    config=None,
    progress=True,
):
    """Build a spatial-validation-compatible baseline from configurable inputs.

    Returns a summary dict.  All paths are arguments; no survey location or
    private attribute name is embedded in the code.
    """
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window
    from shapely.geometry import box, mapping

    cfg = dict(CFG, **(config or {}))
    cfg["buffer_each_side_m"] = float(cfg["buffer_each_side_m"] if guard_m is None else guard_m)
    cfg["patch"] = int(cfg["patch"] if patch is None else patch)
    guard = float(cfg["buffer_each_side_m"])
    patch = int(cfg["patch"])
    tile_size = int(tile_size)
    distances = tuple(float(d) for d in distances)
    quantiles = tuple(float(q) for q in split_quantiles)
    if len(quantiles) != 2 or not 0 < quantiles[0] < quantiles[1] < 1:
        raise ValueError("split_quantiles must be two increasing fractions in (0, 1)")
    if tile_size <= 0 or tile_size % patch:
        raise ValueError("tile_size must be a positive multiple of patch")
    if len(distances) == 0 or max(distances) <= 0:
        raise ValueError("at least one positive horizon distance is required")

    out = _refuse_existing(out)
    dtm_path = Path(dtm_path)
    blocks_path = Path(blocks_path)
    landuse_path = Path(landuse_path)

    blocks_raw = load_vector(blocks_path, block_layer)
    landuse_raw = load_vector(landuse_path, landuse_layer)
    if not blocks_raw:
        raise ValueError("no block polygons found")
    if not landuse_raw:
        raise ValueError("no land-use polygons found")

    class_map = _class_map(positive_values, negative_values)
    if not class_map:
        raise ValueError("class mapping is empty")
    blocks = []
    for i, (geom, props) in enumerate(blocks_raw):
        blocks.append(dict(geom=geom, props=props, id=_block_id(props, block_id_field, i + 1)))

    land_by_group = {0: [], 1: []}
    normalised = []
    seen_groups = set()
    for geom, props in landuse_raw:
        value = props.get(class_field)
        group = class_group(value, class_map)
        if group not in (0, 1):
            continue
        seen_groups.add(group)
        land_by_group[group].append((geom, mapping(geom)))
        normalised.append((geom, CANONICAL_POSITIVE if group == 1 else CANONICAL_NEGATIVE))
    if not normalised:
        raise ValueError(
            f"no land-use polygon matched class field {class_field!r} values {sorted(class_map)}"
        )
    if 1 not in seen_groups:
        raise ValueError("no positive land-use polygon found")
    if 0 not in seen_groups:
        raise ValueError("no negative land-use polygon found")

    out.mkdir(parents=True, exist_ok=False)
    (out / "tiles").mkdir()
    (out / "models").mkdir()
    (out / "maps").mkdir()

    protocol = dict(
        config=cfg,
        target="reviewed land-use binary reference; NOT independently field-validated microsite suitability",
        selection="validation BCE only, no test tuning; all seeds reported; classification threshold fixed 0.5",
        inputs=[
            "elevation",
            "slope_deg",
            "aspect_sin",
            "aspect_cos",
            "geometric_exposure_Estar",
        ],
        radiation=False,
        scope="all blocks with observed DTM coverage; polygons in the DTM CRS define the supervised target",
        split=(
            "contiguous west-east zones; coverage-weighted block-centroid cuts; "
            f"{guard:g} m each-side exclusion; patches wholly in one retained zone"
        ),
        split_quantiles=list(quantiles),
        guard_m=guard,
        optimizer=(
            "AdamW; BCE+0.5Dice; plateau scheduler; max"
            f"{int(cfg['epochs'])} epochs patience {int(cfg['patience'])}; random "
            f"{int(cfg['training_max_patches_per_epoch'])} patches max per epoch"
        ),
        point_policy="shared illustrative 9m triangular lattice; no existing palms shifted; no layout invented",
        approval="research candidate only; not staking approved",
        raw_LAS_used=False,
        schema=dict(
            dtm=str(dtm_path),
            blocks=str(blocks_path),
            landuse=str(landuse_path),
            block_layer=block_layer,
            landuse_layer=landuse_layer,
            block_id_field=block_id_field,
            class_field=class_field,
            positive_values=_values(positive_values),
            negative_values=_values(negative_values),
            tile_size=tile_size,
            patch=patch,
            distances=list(distances),
            reference_zip=REFERENCE_ZIP,
            reference_layer=REFERENCE_LAYER,
        ),
    )
    save(out / "protocol.json", protocol)

    with rasterio.open(dtm_path) as ds:
        if ds.count != 1:
            raise ValueError(f"DTM must be single-band, got {ds.count} bands")
        if abs(abs(ds.res[0]) - abs(ds.res[1])) > 1e-9:
            raise ValueError(f"DTM pixels must be square, got resolution {ds.res}")
        res = float(abs(ds.res[0]))
        if res <= 0:
            raise ValueError("DTM resolution must be positive")
        grid = dict(width=ds.width, height=ds.height, transform=list(ds.transform)[:6], crs=str(ds.crs))
        save(out / "grid.json", grid)

        coverage = []
        for i, item in enumerate(blocks):
            count = _block_coverage(ds, item["geom"])
            coverage.append(count)
            c = item["geom"].centroid
            item["centroid_x"] = float(c.x)
            item["dtm_valid_cells"] = int(count)
        eligible = [b for b in blocks if b["dtm_valid_cells"] > 0]
        if len(eligible) < 3:
            raise ValueError("need at least three blocks with observed DTM coverage to form zones")
        ordered = sorted((b["centroid_x"], b["dtm_valid_cells"]) for b in eligible)
        xx, ww = np.array(ordered, dtype="float64").T
        cum = np.cumsum(ww) / ww.sum()
        cuts = [float(xx[np.searchsorted(cum, q)]) for q in quantiles]
        if not cuts[0] < cuts[1]:
            raise ValueError(f"degenerate split cuts {cuts}; adjust split_quantiles or block coverage")
        save(
            out / "split_frozen.json",
            dict(
                cuts_x=cuts,
                guard=guard,
                quantiles=list(quantiles),
                block_records=len(blocks),
                blocks=[
                    dict(
                        row=i,
                        id=b["id"],
                        centroid_x=round(b["centroid_x"], 6),
                        dtm_valid_cells=b["dtm_valid_cells"],
                        centroid_zone=int(np.searchsorted(cuts, b["centroid_x"])),
                    )
                    for i, b in enumerate(blocks)
                ],
                note=(
                    "some blocks may cross zone boundaries; this is within-estate spatial-zone "
                    "evaluation, not unseen-object proof"
                ),
            ),
        )
        save(
            out / "source.json",
            dict(
                dtm=dict(
                    path=str(dtm_path),
                    name=dtm_path.name,
                    size=dtm_path.stat().st_size,
                    mtime_ns=dtm_path.stat().st_mtime_ns,
                    sha256=_file_sha(dtm_path),
                ),
                blocks=dict(path=str(blocks_path), name=blocks_path.name, sha256=_file_sha(blocks_path)),
                landuse=dict(path=str(landuse_path), name=landuse_path.name, sha256=_file_sha(landuse_path)),
                reference_polygons=dict(name=REFERENCE_ZIP, layer=REFERENCE_LAYER),
            ),
        )

        write_reference_zip(out / REFERENCE_ZIP, normalised, crs=ds.crs)

        halo = int(np.ceil(max(distances) / res)) + 2
        manifest = []
        pos = {str(k): [] for k in range(3)}
        hist = np.zeros((3, 2), dtype="int64")
        total = np.zeros(5, dtype="float64")
        sq = np.zeros(5, dtype="float64")
        num = 0
        support = 0
        tile_seen = 0

        for r in range(0, ds.height, tile_size):
            for c in range(0, ds.width, tile_size):
                h = min(tile_size, ds.height - r)
                w = min(tile_size, ds.width - c)
                core = Window(c, r, w, h)
                bb = box(*rasterio.windows.bounds(core, ds.transform))
                bg = [
                    (mapping(b["geom"]), i + 1)
                    for i, b in enumerate(blocks)
                    if b["geom"].intersects(bb) and b["dtm_valid_cells"] > 0
                ]
                if not bg:
                    continue
                win = Window(c - halo, r - halo, tile_size + 2 * halo, tile_size + 2 * halo)
                a = ds.read(1, window=win, boundless=True, masked=True)
                z = a.data[::-1]
                obs = (~np.ma.getmaskarray(a) & np.isfinite(a.data))[::-1]
                if not obs.any():
                    continue
                f, v = terrain_features(z, obs, res, distances)
                f = f[:, ::-1, :][:, halo : halo + tile_size, halo : halo + tile_size].copy()
                v = v[::-1, :][halo : halo + tile_size, halo : halo + tile_size].copy()
                if h < tile_size:
                    v[h:] = False
                if w < tile_size:
                    v[:, w:] = False
                tr = ds.window_transform(Window(c, r, tile_size, tile_size))
                bid = rasterize(bg, out_shape=(tile_size, tile_size), transform=tr, dtype="uint16")
                v &= bid > 0
                if not v.any():
                    continue
                groups = {
                    k: [
                        (mapping(geom), 1)
                        for geom, _ in land_by_group[k]
                        if geom.intersects(bb)
                    ]
                    for k in (0, 1)
                }
                masks = {
                    k: (
                        rasterize(shapes, out_shape=(tile_size, tile_size), transform=tr, dtype="uint8").astype(bool)
                        if shapes
                        else np.zeros((tile_size, tile_size), bool)
                    )
                    for k, shapes in groups.items()
                }
                y = combine_targets(masks[1], masks[0], v)
                xs = tr.c + (np.arange(tile_size) + 0.5) * res
                zone = np.searchsorted(cuts, xs).astype("int8")
                zone[np.minimum(np.abs(xs - cuts[0]), np.abs(xs - cuts[1])) < guard] = -1
                split = np.broadcast_to(zone, (tile_size, tile_size)).copy()
                split[(y < 0) | ~v] = -1
                name = f"tile_{r}_{c}"
                folder = out / "tiles" / name
                folder.mkdir()
                for key, arr in dict(f=f, y=y, v=v, split=split, bid=bid).items():
                    np.save(folder / f"{key}.npy", arr)
                item = dict(
                    name=name,
                    row=r,
                    col=c,
                    height=h,
                    width=w,
                    valid=int(v.sum()),
                    labeled=int((y >= 0).sum()),
                )
                manifest.append(item)
                idx = len(manifest) - 1
                tile_seen += 1
                support += int(v.sum())
                for k in range(3):
                    m = split == k
                    hist[k] += np.bincount(y[m], minlength=2)
                    if k == 0:
                        vals = f[:, m].astype("float64")
                        total += vals.sum(1)
                        sq += (vals * vals).sum(1)
                        num += int(m.sum())
                    for rr in range(0, h - (patch - 1), patch):
                        for cc in range(0, w - (patch - 1), patch):
                            # Entire patch geographic extent must remain in its zone;
                            # label support may be partial.
                            zz = zone[cc : cc + patch]
                            if np.all(zz == k) and np.count_nonzero(m[rr : rr + patch, cc : cc + patch]) >= patch * patch * 0.25:
                                pos[str(k)].append([idx, rr, cc])
            if progress:
                status(out, "preparing", row=r, tiles=len(manifest), support_cells=support)

        if tile_seen == 0:
            raise ValueError("no DTM tile had block polygons with observed support")
        if num == 0:
            raise ValueError("no labelled TRAIN-zone pixels for normalisation")
        if not all(len(pos[str(k)]) > 0 and np.all(hist[k] > 0) for k in range(3)):
            raise ValueError(
                "each frozen zone needs both classes and at least one eligible patch; "
                f"histogram={hist.tolist()} patches={ {k: len(v) for k, v in pos.items()} }"
            )
        mean = total / num
        std = np.sqrt(np.maximum(sq / num - mean * mean, 1e-6))
        save(out / "manifest.json", manifest)
        save(out / "patches.json", pos)
        save(
            out / "normalization.json",
            dict(mean=mean.tolist(), std=std.tolist(), source="train pixels only"),
        )
        summary = dict(
            histogram=hist.tolist(),
            patch_counts={k: len(p) for k, p in pos.items()},
            feature_valid_cells=support,
            feature_valid_ha=support * res * res / 10000.0,
            unknown_ignored=True,
            note="splits here are the frozen baseline zones; spatial validation recomputes its own folds",
        )
        save(out / "support.json", summary)
        if progress:
            status(out, "prepared", histogram=hist.tolist(), patch_counts={k: len(p) for k, p in pos.items()})
    return dict(
        out=str(out),
        tiles=len(manifest),
        cuts_x=cuts,
        histogram=hist.tolist(),
        patch_counts={k: len(p) for k, p in pos.items()},
        reference_zip=str(out / REFERENCE_ZIP),
        reference_layer=REFERENCE_LAYER,
        config=cfg,
    )


# -------------------------------------------------------------------- dataset
class Tiles:
    """Lazy patch dataset backed by a baseline tile directory."""

    def __init__(self, positions, manifest, norm, tile_dir, patch=128):
        self.pos = positions
        self.man = manifest
        self.tile_dir = Path(tile_dir)
        self.patch = int(patch)
        self.mean = np.array(norm["mean"], "float32")[:, None, None]
        self.std = np.array(norm["std"], "float32")[:, None, None]

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, i):
        import torch

        k, r, c = self.pos[i]
        p = self.tile_dir / self.man[k]["name"]
        q = self.patch
        sl = np.s_[r : r + q, c : c + q]
        v = np.load(p / "v.npy", mmap_mode="r")[sl]
        y = np.load(p / "y.npy", mmap_mode="r")[sl]
        f = np.load(p / "f.npy", mmap_mode="r")[:, r : r + q, c : c + q]
        x = np.where(v[None], (f - self.mean) / self.std, 0).astype("float32")
        m = v & (y >= 0)
        return (
            torch.from_numpy(x),
            torch.from_numpy(np.maximum(y, 0)[None].astype("float32")),
            torch.from_numpy(m[None].astype("float32")),
        )


def _validation(model, loader, device=None):
    import torch

    device = "cuda" if device is None and torch.cuda.is_available() else (device or "cpu")
    model.eval()
    loss = 0.0
    n = 0
    cm = np.zeros((2, 2), dtype="int64")
    with torch.inference_mode():
        for x, y, m in loader:
            x = x.to(device)
            y = y.to(device)
            m = m.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                z = model(x).float()
            loss += float((torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none") * m).sum())
            n += int(m.sum())
            mask = m.cpu().numpy().astype(bool)
            cm += confusion(y.cpu().numpy()[mask], (z.sigmoid().cpu().numpy()[mask] >= 0.5))
    return loss / max(n, 1), scores(cm)


def validation(model, loader, device=None):
    return _validation(model, loader, device=device)


# --------------------------------------------------------------------- training
def _load_config(out):
    protocol = json.loads((Path(out) / "protocol.json").read_text())
    cfg = dict(CFG, **protocol.get("config", {}))
    return protocol, cfg


def train(out, authorize_local=False, progress=True):
    """Seed-by-seed U-Net training on prepared tiles (CUDA only)."""
    if not authorize_local:
        raise PermissionError("training requires explicit --authorize-local authorisation")
    import random

    import torch
    from torch.utils.data import DataLoader

    from src.model import UNet, loss_fn

    out = Path(out)
    protocol, cfg = _load_config(out)
    torch.set_num_threads(8)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; the thesis training loop is not run on CPU")
    man = json.loads((out / "manifest.json").read_text())
    pos = json.loads((out / "patches.json").read_text())
    norm = json.loads((out / "normalization.json").read_text())
    tile_dir = out / "tiles"
    patch = int(cfg["patch"])
    val = DataLoader(Tiles(pos["1"], man, norm, tile_dir, patch), batch_size=32, num_workers=0)
    for seed in cfg["seeds"]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        folder = out / "models" / f"seed_{seed}"
        folder.mkdir(exist_ok=False)
        model = UNet(5, int(cfg["base_filters"]), 0.1).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5, min_lr=1e-6)
        best = float("inf")
        bad = 0
        history = []
        for epoch in range(1, int(cfg["epochs"]) + 1):
            tic = time.time()
            model.train()
            rng = np.random.default_rng(seed + epoch)
            idx = rng.permutation(len(pos["0"]))[: int(cfg["training_max_patches_per_epoch"])]
            loader = DataLoader(
                Tiles([pos["0"][i] for i in idx], man, norm, tile_dir, patch),
                batch_size=int(cfg["batch"]),
                num_workers=0,
            )
            loss_sum = 0.0
            count = 0
            lr = opt.param_groups[0]["lr"]
            for x, y, m in loader:
                x = x.cuda()
                y = y.cuda()
                m = m.cuda()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model(x)
                    loss = loss_fn(z, y, m)
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_sum += float(loss.detach())
                count += 1
            vl, vm = validation(model, val)
            sched.step(vl)
            rec = dict(
                epoch=epoch,
                train_stochastic_loss=loss_sum / max(count, 1),
                val_bce=vl,
                val_metrics=vm,
                learning_rate_used=lr,
                seconds=time.time() - tic,
            )
            history.append(rec)
            save(folder / "history.json", history)
            ck = dict(
                model=model.state_dict(),
                seed=seed,
                epoch=epoch,
                val_bce=vl,
                normalization=norm,
                config=cfg,
            )
            torch.save(ck, folder / "last.pt")
            if vl < best:
                best = vl
                bad = 0
                torch.save(ck, folder / "best.pt")
            else:
                bad += 1
            if progress:
                status(
                    out,
                    "training",
                    seed=seed,
                    epoch=epoch,
                    val_bce=vl,
                    val_dice=vm["dice"],
                    bad_epochs=bad,
                    gpu=torch.cuda.get_device_name(),
                )
            if bad >= int(cfg["patience"]):
                break
        save(
            folder / "TRAIN_DONE.json",
            dict(
                epochs=len(history),
                stop="patience" if bad >= int(cfg["patience"]) else "epoch_cap",
                best_val_bce=best,
            ),
        )
        del model, opt
        torch.cuda.empty_cache()
    if progress:
        status(out, "training_complete")
    return dict(seeds=list(cfg["seeds"]))


# ------------------------------------------------------------- inference/report
def _infer_cfg(out):
    protocol = json.loads((Path(out) / "protocol.json").read_text())
    return dict(CFG, **protocol.get("config", {}))


def infer_and_report(out, cfg=None, progress=True):
    """Ensemble inference, probability map, candidate lattice and evaluation."""
    from sklearn.linear_model import LogisticRegression

    import torch

    from src.model import UNet

    out = Path(out)
    if cfg is None:
        cfg = _infer_cfg(out)
    man = json.loads((out / "manifest.json").read_text())
    norm = json.loads((out / "normalization.json").read_text())
    mean = np.array(norm["mean"], "float32")[:, None, None]
    std = np.array(norm["std"], "float32")[:, None, None]
    tile_dir = out / "tiles"
    patch = int(cfg["patch"])
    models = []
    for seed in cfg["seeds"]:
        ck = torch.load(out / "models" / f"seed_{seed}" / "best.pt", map_location="cpu", weights_only=True)
        m = UNet(5, int(cfg["base_filters"]), 0.1).cuda()
        m.load_state_dict(ck["model"])
        m.eval()
        models.append(m)

    # Train-only bounded sample, stable sampling with no test-based selection.
    rng = np.random.default_rng(716)
    trainx = []
    trainy = []
    for item in man:
        p = tile_dir / item["name"]
        h, w = int(item["height"]), int(item["width"])
        s = np.load(p / "split.npy")[:h, :w]
        y = np.load(p / "y.npy")[:h, :w]
        ix = np.flatnonzero(s == 0)
        if not len(ix):
            continue
        ix = rng.choice(ix, min(512, len(ix)), replace=False)
        f = np.load(p / "f.npy")[:5, :h, :w].reshape(5, -1)[:, ix].T
        trainx.append(f)
        trainy.append(y.ravel()[ix])
    tx = np.concatenate(trainx)
    ty = np.concatenate(trainy)
    lr = LogisticRegression(max_iter=500, random_state=42).fit((tx - mean[:, 0, 0]) / std[:, 0, 0], ty)
    theta = float(np.percentile(tx[:, 4], 25))
    majority = int(np.bincount(ty).argmax())
    save(
        out / "baseline_protocol.json",
        dict(
            train_sample=len(ty),
            rule="slope<=25 degrees and E*>=train sample p25",
            theta=theta,
            majority=majority,
            note="reference scores assess land-use agreement, not field microsite accuracy",
        ),
    )
    grid = json.loads((out / "grid.json").read_text())
    import rasterio
    from rasterio.windows import Window

    profile = dict(
        driver="GTiff",
        width=int(grid["width"]),
        height=int(grid["height"]),
        count=1,
        crs=grid["crs"],
        transform=rasterio.Affine(*grid["transform"][:6]),
        dtype="float32",
        nodata=-9999.0,
        compress="deflate",
        tiled=True,
    )
    cms = {name: np.zeros((2, 2), dtype="int64") for name in ["unet_ensemble", "rule", "logistic", "majority"] + [f"seed_{s}" for s in cfg["seeds"]]}
    blockcm = {}
    point_counts = {}
    point_path = out / "kandidat_titik.csv"
    (out / "maps").mkdir(parents=True, exist_ok=True)
    with rasterio.open(out / "maps/probability.tif", "w", **profile) as dst, point_path.open("w") as h:
        # Explicitly initialise unsupported cells; TIFF default zeros are not NoData.
        for _, win in dst.block_windows(1):
            dst.write(np.full((int(win.height), int(win.width)), -9999.0, "float32"), 1, window=win)
        cols = [
            "id",
            "x",
            "y",
            "block_row",
            "split",
            "slope_deg",
            "E_star",
            "probability",
            "reference_target",
            "rule_selected",
            "unet_selected",
            "retained_for_review",
            "source",
        ]
        writer = csv.writer(h)
        writer.writerow(cols)
        pid = 0
        for j, item in enumerate(man):
            p = tile_dir / item["name"]
            f = np.load(p / "f.npy")
            v = np.load(p / "v.npy")
            y = np.load(p / "y.npy")
            sp = np.load(p / "split.npy")
            bid = np.load(p / "bid.npy")
            th, tw = f.shape[1:]
            x = np.where(v[None], (f - mean) / std, 0).astype("float32")
            preds = []
            for model in models:
                outp = np.zeros((th, tw), "float32")
                with torch.inference_mode():
                    for rr in range(0, th, patch):
                        r1 = min(rr + patch, th)
                        batch = np.stack(
                            [x[:, rr:r1, cc : cc + patch] for cc in range(0, tw, patch)]
                        )
                        if batch.shape[2] != patch or batch.shape[3] != patch:
                            # Pad right/bottom edge patches to the model input size.
                            pad = np.zeros((len(batch), 5, patch, patch), "float32")
                            pad[:, :, : batch.shape[2], : batch.shape[3]] = batch
                            batch = pad
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            q = model(torch.from_numpy(batch).cuda()).float().sigmoid().cpu().numpy()[:, 0]
                        for k, cc in enumerate(range(0, tw, patch)):
                            c1 = min(cc + patch, tw)
                            outp[rr:r1, cc:c1] = q[k, : r1 - rr, : c1 - cc]
                preds.append(outp)
            prob = np.mean(preds, axis=0)
            hh, ww = int(item["height"]), int(item["width"])
            dst.write(
                np.where(v[:hh, :ww], prob[:hh, :ww], -9999.0).astype("float32"),
                1,
                window=Window(item["col"], item["row"], ww, hh),
            )
            mask = (sp[:hh, :ww] == 2) & v[:hh, :ww] & (y[:hh, :ww] >= 0)
            methods = dict(
                unet_ensemble=prob[:hh, :ww] >= 0.5,
                rule=(f[1, :hh, :ww] <= 25) & (f[4, :hh, :ww] >= theta),
                logistic=(
                    lr.predict(((f[:5, :hh, :ww].reshape(5, -1).T - mean[:, 0, 0]) / std[:, 0, 0])).reshape(hh, ww) > 0
                ),
                majority=np.full((hh, ww), majority, bool),
            )
            methods.update({f"seed_{s}": qq[:hh, :ww] >= 0.5 for s, qq in zip(cfg["seeds"], preds)})
            for name, pr in methods.items():
                cms[name] += confusion(y[:hh, :ww][mask], pr[mask])
            for b in np.unique(bid[:hh, :ww][mask]):
                bm = mask & (bid[:hh, :ww] == b)
                key = str(int(b) - 1)
                blockcm.setdefault(key, np.zeros((2, 2), dtype="int64"))
                blockcm[key] += confusion(y[:hh, :ww][bm], methods["unet_ensemble"][bm])
            tr = profile["transform"]
            xmin = tr.c + item["col"] * abs(tr.a)
            xmax = xmin + ww * abs(tr.a)
            ymax = tr.f - item["row"] * abs(tr.e)
            ymin = ymax - hh * abs(tr.e)
            dy = 9 * np.sqrt(3) / 2
            # One global lattice phase across all blocks/tiles; no per-block anchor reset.
            for line in range(int(np.ceil(ymin / dy)), int(np.ceil(ymax / dy))):
                yy = line * dy
                phase = (line % 2) * 4.5
                for k in range(int(np.ceil((xmin - phase) / 9)), int(np.ceil((xmax - phase) / 9))):
                    xx = k * 9 + phase
                    ri = int((ymax - yy) / abs(tr.e))
                    ci = int((xx - xmin) / abs(tr.a))
                    if not (0 <= ri < hh and 0 <= ci < ww and v[ri, ci]):
                        continue
                    rule = bool(methods["rule"][ri, ci])
                    unet = bool(methods["unet_ensemble"][ri, ci])
                    ret = rule and unet and y[ri, ci] == 1
                    pid += 1
                    writer.writerow(
                        [
                            pid,
                            xx,
                            yy,
                            int(bid[ri, ci]) - 1,
                            int(sp[ri, ci]),
                            float(f[1, ri, ci]),
                            float(f[4, ri, ci]),
                            float(prob[ri, ci]),
                            int(y[ri, ci]),
                            rule,
                            unet,
                            ret,
                            "ILLUSTRATIVE_9M_LATTICE_NOT_EXISTING_PALMS",
                        ]
                    )
            if progress:
                status(out, "inference", tile=j + 1, total=len(man))
    report = dict(
        test_methods={k: scores(v) for k, v in cms.items()},
        test_per_block={k: scores(v) for k, v in blockcm.items()},
        candidate_count=pid,
        exposure="dimensionless geometric proxy, not radiation",
        manual_comparator="not executed; no manual layout source verified",
        limitations=[
            "land-use reference semantics, no independent field confirmation",
            "single-estate spatial zones, source objects can span splits",
            "validation scored on retained nonoverlapping 128px patches",
            "terrain alone cannot resolve all administrative/land-use distinctions",
            "illustrative lattice; not relocation of existing palms",
            "no access/bench/cut-fill/operational approval claims",
        ],
    )
    save(out / "evaluation.json", report)
    # Independent serialized-grid support audit.
    valid_count = 0
    with rasterio.open(out / "maps/probability.tif") as ds:
        for item in man:
            p = tile_dir / item["name"]
            v = np.load(p / "v.npy")[: item["height"], : item["width"]]
            q = ds.read(1, window=Window(item["col"], item["row"], item["width"], item["height"]))
            assert np.all(q[~v] == -9999.0) and np.isfinite(q[v]).all()
            valid_count += int(v.sum())
        total = 0
        for _, win in ds.block_windows(1):
            total += int(np.count_nonzero(ds.read(1, window=win) != -9999.0))
        assert total == valid_count
    from scipy.spatial import cKDTree

    coords = []
    with point_path.open() as h:
        for r in csv.DictReader(h):
            if r["retained_for_review"] == "True":
                coords.append([float(r["x"]), float(r["y"])])
    mind = None
    if len(coords) > 1:
        mind = float(cKDTree(coords).query(coords, k=2)[0][:, 1].min())
        assert mind >= 9 - 1e-6
    save(
        out / "VERIFIED.json",
        dict(
            probability_support="PASS",
            valid_cells=valid_count,
            retained=len(coords),
            global_minimum_spacing=mind,
            scope="No field or engineering approval",
        ),
    )
    lines = [
        "# Hasil model tesis multiblok",
        "Target: rujukan tata guna lahan biner; bukan pengukuran radiasi atau validasi kelayakan lapangan.",
        "## Pengujian geografis tertahan",
        "|Metode|Dice|IoU|Precision|Recall|",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in report["test_methods"].items():
        lines.append(
            "|" + name + "|" + "|".join(f"{m[k]:.4f}" if m[k] is not None else "NA" for k in ["dice", "iou", "precision", "recall"]) + "|"
        )
    lines += ["", "Kandidat retained untuk review: " + str(len(coords)), *report["limitations"]]
    (out / "HASIL.md").write_text("\n".join(lines))
    if progress:
        status(out, "complete", training_completed=True, verified=True)
    return report


# -------------------------------------------------------------------------- CLI
def _add_prepare_args(p):
    p.add_argument("--out", required=True, help="fresh baseline output directory")
    p.add_argument("--dtm", required=True, help="single-band GeoTIFF DTM")
    p.add_argument("--blocks", required=True, help="block polygons (GeoJSON, SHP or shapefile ZIP)")
    p.add_argument("--landuse", required=True, help="land-use reference polygons (GeoJSON, SHP or shapefile ZIP)")
    p.add_argument("--block-layer", default=None, help="shapefile name inside --blocks ZIP")
    p.add_argument("--landuse-layer", default=None, help="shapefile name inside --landuse ZIP")
    p.add_argument("--block-id-field", default=None, help="optional block identifier property")
    p.add_argument("--class-field", default="LANDUSE_GR", help="property holding the land-use class")
    p.add_argument("--positive-values", default=CANONICAL_POSITIVE, help="comma-separated positive class values")
    p.add_argument("--negative-values", default=CANONICAL_NEGATIVE, help="comma-separated negative class values")
    p.add_argument("--split-quantiles", nargs=2, type=float, default=[0.7, 0.85],
                   help="two support-weighted west-east cut quantiles (default 0.7 0.85)")
    p.add_argument("--guard-m", type=float, default=None, help="guard width each side of a zone cut in metres")
    p.add_argument("--patch", type=int, default=None, help="patch size in pixels (default 128)")
    p.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE, help="baseline tile size in pixels")
    p.add_argument("--distances", nargs="+", type=float, default=list(DEFAULT_DISTANCES),
                   help="horizon distances in metres")
    p.add_argument("--seeds", nargs="+", type=int, default=list(CFG["seeds"]))
    p.add_argument("--epochs", type=int, default=int(CFG["epochs"]))
    p.add_argument("--patience", type=int, default=int(CFG["patience"]))
    p.add_argument("--base-filters", type=int, default=int(CFG["base_filters"]))


def _prepare_kwargs(args):
    return dict(
        block_layer=args.block_layer,
        landuse_layer=args.landuse_layer,
        block_id_field=args.block_id_field,
        class_field=args.class_field,
        positive_values=args.positive_values,
        negative_values=args.negative_values,
        split_quantiles=tuple(args.split_quantiles),
        guard_m=args.guard_m,
        patch=args.patch,
        tile_size=args.tile_size,
        distances=tuple(args.distances),
        config=dict(
            seeds=list(args.seeds),
            epochs=int(args.epochs),
            patience=int(args.patience),
            base_filters=int(args.base_filters),
        ),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    p_prepare = sub.add_parser("prepare", help="build baseline tiles and metadata")
    _add_prepare_args(p_prepare)

    p_train = sub.add_parser("train", help="train seeds on a prepared baseline (CUDA)")
    p_train.add_argument("--out", required=True)
    p_train.add_argument("--authorize-local", action="store_true", help="explicit authorisation for local training")

    p_infer = sub.add_parser("infer", help="inference/evaluation on trained seeds")
    p_infer.add_argument("--out", required=True)

    p_all = sub.add_parser("all", help="prepare, train and infer")
    _add_prepare_args(p_all)
    p_all.add_argument("--authorize-local", action="store_true", help="explicit authorisation for local training")

    args = ap.parse_args(argv)
    if args.stage == "prepare":
        prepare(args.out, args.dtm, args.blocks, args.landuse, **_prepare_kwargs(args))
        return 0
    if args.stage == "train":
        if not args.authorize_local:
            print("REFUSED: training requires --authorize-local", file=sys.stderr)
            return 2
        train(args.out, authorize_local=True)
        return 0
    if args.stage == "infer":
        out = Path(args.out)
        try:
            infer_and_report(out)
        except Exception as exc:
            if out.exists():
                status(out, "failed", error=repr(exc))
            raise
        return 0
    if args.stage == "all":
        if not args.authorize_local:
            print("REFUSED: training requires --authorize-local", file=sys.stderr)
            return 2
        out = Path(args.out)
        try:
            prepare(out, args.dtm, args.blocks, args.landuse, **_prepare_kwargs(args))
            train(out, authorize_local=True)
            infer_and_report(out)
        except Exception as exc:
            if out.exists():
                status(out, "failed", error=repr(exc))
            raise
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
