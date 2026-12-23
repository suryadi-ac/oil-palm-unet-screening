from pathlib import Path
import math, time
import numpy as np
from scipy import ndimage as ndi
from .common import *


def write_tif(path, array, audit, nodata=None):
    import rasterio
    from rasterio.transform import from_origin

    arr = np.asarray(array)
    arr = arr[None] if arr.ndim == 2 else arr
    profile = dict(
        driver="GTiff",
        height=arr.shape[1],
        width=arr.shape[2],
        count=len(arr),
        dtype=arr.dtype,
        transform=from_origin(
            audit["x0"],
            audit["y0"] + audit["ny"] * audit["resolution"],
            audit["resolution"],
            audit["resolution"],
        ),
        compress="deflate",
        nodata=nodata,
    )
    if audit.get("crs_wkt"):
        profile["crs"] = audit["crs_wkt"]
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr[:, ::-1, :])


def preprocess(root, out, cfg):
    import laspy

    src = (root / cfg["input_file"]).resolve()
    if not src.is_file():
        raise FileNotFoundError(
            f"Letakkan file LiDAR lengkap di {src}; .las, .laz, dan COPC didukung melalui input_file."
        )
    digest = sha(src)
    if cfg.get("expected_sha256") and digest != cfg["expected_sha256"]:
        raise ValueError("SHA-256 sumber berbeda dari konfigurasi")
    if (out / "audit.json").exists() and (out / "terrain.npz").exists():
        if load_json(out / "audit.json")["source_sha256"] != digest:
            raise ValueError("Sumber berubah. Gunakan run_name baru.")
        log("Preprocess tersimpan dan SHA-256 cocok.")
        return
    t = time.time()
    res = cfg["resolution"]
    with laspy.open(src) as reader:
        h = reader.header
        x0 = float(np.floor(h.mins[0] / res) * res)
        y0 = float(np.floor(h.mins[1] / res) * res)
        w = int(np.floor((h.maxs[0] - x0) / res)) + 1
        hh = int(np.floor((h.maxs[1] - y0) / res)) + 1
        ncell = w * hh
        if ncell > cfg["max_grid_cells"]:
            raise MemoryError(
                f"Grid {ncell:,} sel melebihi max_grid_cells. Potong area sumber secara spasial atau pilih resolusi yang dibenarkan; jangan sekadar membesarkan limit tanpa memeriksa RAM."
            )
        shape = (hh, w)
        count = np.zeros(ncell, "i4")
        gc = np.zeros(ncell, "i4")
        sums = np.zeros(ncell, "f8")
        classes = np.zeros(256, "i8")
        read = 0
        bad = 0
        sample = []
        try:
            crs = h.parse_crs()
            wkt = crs.to_wkt() if crs else None
        except Exception:
            wkt = None
        audit = {
            "source_name": "data.las",
            "source_path_config": cfg["input_file"],
            "source_sha256": digest,
            "source_bytes": src.stat().st_size,
            "header_points": int(h.point_count),
            "las_version": str(h.version),
            "point_format": int(h.point_format.id),
            "crs_wkt": wkt,
            "units_confirmed_meters": cfg["coordinate_units_confirmed_meters"],
            "resolution": res,
            "x0": x0,
            "y0": y0,
            "nx": w,
            "ny": hh,
            "ground_class_used": cfg["ground_class"],
            "classification_recomputed": False,
        }
        sampling_stride = max(1, int(h.point_count) // 100000)
        for a in reader.chunk_iterator(cfg["chunk_points"]):
            x = np.asarray(a.x)
            y = np.asarray(a.y)
            z = np.asarray(a.z)
            cl = np.asarray(a.classification)
            wh = np.asarray(a.withheld, dtype=bool)
            finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            bad += int((~finite).sum())
            classes += np.bincount(cl, minlength=256)
            ix = np.flatnonzero(finite)
            cc = np.floor((x[ix] - x0) / res).astype(int)
            rr = np.floor((y[ix] - y0) / res).astype(int)
            inside = (cc >= 0) & (cc < w) & (rr >= 0) & (rr < hh)
            if not inside.all():
                raise ValueError(
                    "Ada koordinat di luar rentang header; audit sumber diperlukan."
                )
            cell = rr * w + cc
            np.add.at(count, cell, 1)
            g = (cl[ix] == cfg["ground_class"]) & ~wh[ix]
            np.add.at(gc, cell[g], 1)
            np.add.at(sums, cell[g], z[ix[g]])
            ii = np.arange((-read) % sampling_stride, len(a), sampling_stride)
            sample.append(np.column_stack([x[ii], y[ii], z[ii], cl[ii]]))
            read += len(a)
            log(f"Baca titik {read:,}/{h.point_count:,}")
        if read != h.point_count:
            raise ValueError(
                "Jumlah record terbaca tidak sama dengan header. Sumber mungkin terpotong."
            )
    if not gc.any():
        raise ValueError(
            "Tidak ada titik ground kelas yang diminta. Jangan menganggap semua titik sebagai tanah; klasifikasi sumber perlu diperiksa."
        )
    count = count.reshape(shape)
    gc = gc.reshape(shape)
    obs = gc > 0
    raw = np.divide(sums.reshape(shape), gc, out=np.zeros(shape, "f8"), where=obs)
    dist, idx = ndi.distance_transform_edt(~obs, return_indices=True)
    filled = raw[tuple(idx)]
    dem = ndi.gaussian_filter(
        filled, sigma=cfg["smoothing_sigma_pixels"], truncate=4, mode="nearest"
    ).astype("f4")
    foot = count > 0
    support = foot & (dist * res <= cfg["fill_max_distance"])
    inside = ndi.distance_transform_edt(np.pad(support, 1))[1:-1, 1:-1] * res
    valid = support & (inside > cfg["support_edge_distance"])
    if valid.sum() < 1000:
        raise ValueError("Dukungan raster terlalu sedikit setelah masking.")
    dy, dx = np.gradient(dem, res)
    slope = np.rad2deg(np.arctan(np.hypot(dx, dy))).astype("f4")
    aspect = np.arctan2(-dx, -dy)
    norm = np.sqrt(1 + dx * dx + dy * dy)
    ex = np.zeros(shape, "f4")
    complete = np.ones(shape, bool)
    for az in range(0, 360, 45):
        ar = np.deg2rad(az)
        horizon = np.full(shape, -np.pi / 2, "f4")
        known = np.ones(shape, bool)
        for distance in cfg["horizon_distances"]:
            dr = int(round(np.cos(ar) * distance / res))
            dc = int(round(np.sin(ar) * distance / res))
            if dr == dc == 0:
                raise ValueError("Jarak horizon lebih kecil daripada resolusi raster")
            shifted = ndi.shift(
                dem, (-dr, -dc), order=0, mode="constant", cval=np.nan, prefilter=False
            )
            ok = ndi.shift(
                support.astype("u1"),
                (-dr, -dc),
                order=0,
                mode="constant",
                cval=0,
                prefilter=False,
            ).astype(bool)
            ang = np.arctan2(shifted - dem, np.hypot(dr, dc) * res)
            ang[~ok] = -np.pi / 2
            horizon = np.maximum(horizon, ang)
            known &= ok
        for el in [15, 30, 45, 60]:
            er = np.deg2rad(el)
            inc = (
                -dx * np.sin(ar) * np.cos(er)
                - dy * np.cos(ar) * np.cos(er)
                + np.sin(er)
            ) / norm
            ex += np.where(er > horizon, np.maximum(inc, 0), 0) / 32
        complete &= known
    # Raw geometric mean is already 0..1; no global maximum fitted on held-out data.
    features = np.stack([dem, slope, np.sin(aspect), np.cos(aspect), ex]).astype("f4")
    np.savez_compressed(
        out / "terrain.npz",
        features=features,
        valid=valid,
        observed=obs,
        horizon_complete=complete,
        count=count,
        gcount=gc,
    )
    audit.update(
        read_points=read,
        nonfinite_points=bad,
        classification={str(i): int(n) for i, n in enumerate(classes) if n},
        valid_cells=int(valid.sum()),
        valid_square_units=float(valid.sum() * res**2),
        runtime_seconds=time.time() - t,
        feature_names=[
            "elevation",
            "slope",
            "aspect_sin",
            "aspect_cos",
            "geometric_exposure_proxy",
        ],
        exposure_is_solar_radiation=False,
    )
    # Internal holdout: independent cells, same acquisition, not external accuracy.
    rr, cc = np.indices(shape)
    hold = obs & (
        ((rr.astype("i8") * 73856093) ^ (cc.astype("i8") * 19349663)) % 20 == 0
    )
    ret = obs & ~hold
    if ret.any():
        di, ii = ndi.distance_transform_edt(~ret, return_indices=True)
        m = hold & valid & (di * res <= cfg["fill_max_distance"])
        err = raw[tuple(ii)][m] - raw[m]
        audit["internal_elevation_holdout"] = {
            "n": len(err),
            "rmse": float(np.sqrt(np.mean(err**2))) if len(err) else None,
            "mae": float(np.mean(abs(err))) if len(err) else None,
            "external_accuracy": False,
        }
    save_json(out / "audit.json", audit)
    np.save(out / "point_sample.npy", np.concatenate(sample))
    maps = out / "maps"
    maps.mkdir(exist_ok=True)
    write_tif(
        maps / "features.tif",
        np.where(valid[None], features, np.nan).astype("f4"),
        audit,
        np.nan,
    )
    write_tif(maps / "LABEL_TEMPLATE.tif", np.full(shape, -1, "i2"), audit, -1)
    log(
        f'Raster selesai: {valid.sum():,} piksel valid; CRS: {"tersedia" if wkt else "BELUM DIKETAHUI"}'
    )


def split_regions(valid, cfg):
    H, W = valid.shape
    tf = cfg["train_fraction_before_buffer"]
    vf = cfg["validation_fraction_before_buffer"]
    res = cfg["resolution"]
    g = int(np.ceil(cfg["guard_each_side_units"] / res))
    layout = cfg["split_layout"]
    if layout not in ["T_top", "T_bottom"]:
        raise ValueError("split_layout harus T_top atau T_bottom")
    v = valid if layout == "T_top" else valid[::-1]
    cy = np.cumsum(v.sum(1))
    cut = int(np.searchsorted(cy, cy[-1] * tf)) + 1
    upper = v[cut:]
    cx = np.cumsum(upper.sum(0))
    xcut = int(np.searchsorted(cx, cx[-1] * vf / (1 - tf))) + 1
    nominal = [[0, cut, 0, W], [cut, H, 0, xcut], [cut, H, xcut, W]]
    rects = [[0, cut - g, 0, W], [cut + g, H, 0, xcut - g], [cut + g, H, xcut + g, W]]
    if layout == "T_bottom":
        nominal = [[H - b, H - a, c, d] for a, b, c, d in nominal]
        rects = [[H - b, H - a, c, d] for a, b, c, d in rects]
    split = np.zeros((H, W), "u1")
    for sid, (a, b, c, d) in enumerate(rects, 1):
        if min(b - a, d - c) < cfg["patch_size"]:
            raise ValueError(
                f"Split {sid} terlalu kecil setelah buffer. Gunakan area lebih luas atau layout lain dalam run_name baru. Tidak ada fallback ke random split."
            )
        split[a:b, c:d] = sid
    return (
        split,
        rects,
        {
            "nominal_counts": [int(valid[a:b, c:d].sum()) for a, b, c, d in nominal],
            "rectangles_rc_exclusive": rects,
            "nominal_train_validation_test": [tf, vf, 1 - tf - vf],
            "guard_each_side_units": g * res,
            "gap_between_regions_units": 2 * g * res,
            "layout": layout,
        },
    )


def prepare(root, out, cfg):
    d = np.load(out / "terrain.npz")
    f = d["features"]
    valid = d["valid"]
    res = cfg["resolution"]
    # Bound actual source-ground reach: rounded horizon + two local interpolation/smoothing radii + permitted fill distance.
    radius = (
        max(cfg["horizon_distances"])
        + res / np.sqrt(2)
        + 2 * (np.sqrt(2) * 4 * cfg["smoothing_sigma_pixels"] * res + res)
        + cfg["fill_max_distance"]
    )
    if cfg["guard_each_side_units"] < radius:
        raise ValueError(
            f'Buffer per sisi {cfg["guard_each_side_units"]} < batas dukungan fitur {radius:.2f}. Naikkan buffer, jangan turunkan untuk meloloskan evaluasi.'
        )
    split, rects, meta = split_regions(valid, cfg)
    tr = valid & (split == 1)
    theta = float(np.percentile(f[4][tr], cfg["exposure_train_percentile"]))
    teacher = ((f[1] <= cfg["slope_max_deg"]) & (f[4] >= theta)).astype("i1")
    y = teacher.copy()
    provenance = {"mode": cfg["label_mode"], "status": "RULE_IMITATION_ONLY"}
    if cfg["label_mode"] == "independent_human":
        import rasterio

        path = root / cfg["human_label_file"]
        proof = load_json(root / cfg["human_label_manifest"])
        if (
            proof.get("independent_of_rule_labels") is not True
            or not proof.get("reviewed_by")
            or not proof.get("date")
        ):
            raise ValueError(
                "Isi provenance label manusia, tanggal, dan deklarasi independensi yang benar."
            )
        with rasterio.open(path) as lab, rasterio.open(
            out / "maps/LABEL_TEMPLATE.tif"
        ) as template:
            if (
                lab.count != 1
                or lab.shape != valid.shape
                or not lab.transform.almost_equals(template.transform)
                or lab.crs != template.crs
            ):
                raise ValueError(
                    "Grid, CRS, atau transform label tidak sama dengan template. Jangan resize label otomatis."
                )
            y = lab.read(1)[::-1].copy()
        if not np.isin(y, [-1, 0, 1]).all():
            raise ValueError(
                "Label harus -1 unknown, 0, atau 1. Tidak ada konversi nilai lain otomatis."
            )
        y = y.astype("i1")
        provenance = {
            "mode": cfg["label_mode"],
            "status": "INDEPENDENCE_USER_DECLARED_NOT_VERIFIED_BY_SOFTWARE",
            "sha256": sha(path),
            "provenance": proof,
        }
    elif cfg["label_mode"] != "rule_imitation":
        raise ValueError("label_mode tidak dikenal")
    y[~valid] = -1
    for sid in [1, 2, 3]:
        values = y[valid & (split == sid) & (y >= 0)]
        if (
            len(values) < cfg["minimum_labeled_pixels_per_split"]
            or len(np.unique(values)) < 2
        ):
            raise ValueError(
                f"Split {sid}: label tidak cukup atau hanya satu kelas. Periksa peta split/label; jangan pindahkan test berdasarkan skor."
            )
    mean = f[:, tr].mean(1, dtype=np.float64).astype("f4")
    std = np.maximum(f[:, tr].std(1, dtype=np.float64), 1e-6).astype("f4")
    x = np.clip((f - mean[:, None, None]) / std[:, None, None], -10, 10).astype("f4")
    x[:, ~valid] = 0
    if not np.isfinite(x).all():
        raise ValueError("Input normalisasi berisi nonfinite")
    meta.update(
        feature_support_radius_bound=radius,
        theta_train_p25=theta,
        normalization_train_mean=mean.tolist(),
        normalization_train_std=std.tolist(),
        counts_after_buffer=[int((valid & (split == k)).sum()) for k in [1, 2, 3]],
        label_counts=[
            {
                "negative": int(((y == 0) & (split == k)).sum()),
                "positive": int(((y == 1) & (split == k)).sum()),
            }
            for k in [1, 2, 3]
        ],
        label_provenance=provenance,
    )
    np.savez_compressed(
        out / "dataset.npz", x=x, y=y, teacher=teacher, split=split, valid=valid
    )
    save_json(out / "split_protocol.json", meta)
    audit = load_json(out / "audit.json")
    write_tif(out / "maps/split.tif", split, audit, 0)
    write_tif(out / "maps/target_used.tif", y.astype("i2"), audit, -1)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(np.where(valid, split, np.nan), origin="lower", vmin=0, vmax=3)
    ax[0].set_title("0 buffer; 1 train; 2 validation; 3 test")
    ax[1].imshow(np.where(y >= 0, y, np.nan), origin="lower", vmin=0, vmax=1)
    ax[1].set_title(provenance["status"])
    fig.tight_layout()
    fig.savefig(out / "figures/split_and_labels.png", dpi=160)
    plt.close(fig)
    log(
        f'Split selesai. Sel valid train/val/test: {meta["counts_after_buffer"]}; theta dari train={theta:.6f}'
    )
