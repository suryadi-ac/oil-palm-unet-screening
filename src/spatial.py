import numpy as np, pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from .common import *
from .data import write_tif


def candidates(root, out, cfg):
    d = np.load(out / "terrain.npz")
    pr = np.load(out / "prediction_maps.npz")
    a = load_json(out / "audit.json")
    e = load_json(out / "evaluation.json")
    protocol = load_json(out / "split_protocol.json")
    f = d["features"]
    v = d["valid"]
    z, s = f[:2]
    H, W = v.shape
    r = cfg["resolution"]
    x0 = a["x0"]
    y0 = a["y0"]
    space = cfg["spacing_units"]
    cor = r * np.sqrt(2)
    pts = []
    for line, yy in enumerate(np.arange(space / 2, H * r, space * np.sqrt(3) / 2)):
        for xx in np.arange(space / 2 + (line % 2) * space / 2, W * r, space):
            ri, ci = int(yy / r), int(xx / r)
            if v[ri, ci]:
                pts.append([xx + x0, yy + y0, ri, ci])
    if not pts:
        raise ValueError(
            "Tidak ada posisi kisi dalam mask valid; periksa cakupan dan spacing."
        )
    pts = np.array(pts)
    rr = pts[:, 2].astype(int)
    cc = pts[:, 3].astype(int)
    gridtree = cKDTree(pts[:, :2])
    ir, ic = np.indices(v.shape)
    distance = gridtree.query(
        np.column_stack([x0 + (ic.ravel() + 0.5) * r, y0 + (ir.ravel() + 0.5) * r]),
        workers=1,
    )[0].reshape(v.shape)
    plant = distance < (cfg["plant_exclusion_radius"] + cor / 2)

    def components(mask, minarea):
        lab, n = ndi.label(mask)
        sizes = np.bincount(lab.ravel())
        keep = sizes * r * r >= minarea
        keep[0] = False
        mask = keep[lab]
        lab, n = ndi.label(mask)
        return mask, lab, n

    def riser(th):
        return components(v & (s >= th), cfg["riser_min_area"])

    def inside(mask):
        return np.maximum(
            0, ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] * r - cor
        )

    ris, rl, nris = riser(cfg["riser_slope_deg"])
    dr = (
        np.maximum(0, ndi.distance_transform_edt(~ris) * r - cor)
        if ris.any()
        else np.full(v.shape, np.inf)
    )
    dv = inside(v)
    support = ndi.uniform_filter(
        d["observed"].astype(float),
        size=cfg["ground_window_pixels"],
        mode="constant",
        cval=0,
    )
    terrain = v & (s <= cfg["corridor_slope_max"]) & ~plant
    wd = inside(terrain)

    def corridor(width):
        core, lab, n = components(wd >= width / 2, cfg["corridor_min_core_area"])
        length = np.full(len(pts), np.inf)
        mslope = np.full(len(pts), np.nan)
        ok = np.zeros(len(pts), bool)
        targets = np.full((len(pts), 2), np.nan)
        if core.any():
            _, near = ndi.distance_transform_edt(~core, return_indices=True)
            tr = near[0, rr, cc]
            tc = near[1, rr, cc]
            tx = x0 + (tc + 0.5) * r
            ty = y0 + (tr + 0.5) * r
            length = np.hypot(tx - pts[:, 0], ty - pts[:, 1])
            targets = np.column_stack([tx, ty])
            for i, (px, py, _, _) in enumerate(pts):
                if length[i] > cfg["connector_max_distance"]:
                    continue
                nstep = max(2, int(np.ceil(length[i] / (r / 2))) + 1)
                rs = np.floor((np.linspace(py, ty[i], nstep) - y0) / r).astype(int)
                cs = np.floor((np.linspace(px, tx[i], nstep) - x0) / r).astype(int)
                mslope[i] = float(s[rs, cs].max())
                ok[i] = v[rs, cs].all() and mslope[i] <= cfg["connector_slope_max"]
        return core, lab, n, length, mslope, ok, targets

    core, cl, ncore, length, mslope, access, targets = corridor(cfg["corridor_width"])
    edge = (dr[rr, cc] >= cfg["edge_clearance_units"]) & (
        dv[rr, cc] >= cfg["valid_clearance_units"]
    )
    ground = support[rr, cc] >= cfg["ground_fraction_min"]
    passed = edge & access & ground
    prob = pr["probability_calibrated"][rr, cc]
    rule = pr["teacher"][rr, cc].astype(bool)
    um = prob >= e["ensemble_threshold"]
    lm = (
        pr["logistic_probability"][rr, cc]
        >= e["baselines"]["logistic"]["test"]["threshold"]
    )
    rows = []
    summary = {}
    for name, select in [
        ("grid_geometry", np.ones(len(pts), bool)),
        ("rule_based", rule),
        ("logistic", lm),
        ("unet_raw", um),
        ("unet_constrained", um & rule),
    ]:
        ix = np.flatnonzero(select)
        n = len(ix)
        final = ix[passed[ix]]
        summary[name] = {
            "initial": n,
            "edge": int(edge[ix].sum()),
            "edge_access": int((edge[ix] & access[ix]).sum()),
            "final": len(final),
            "retention_percent": float(100 * len(final) / n) if n else None,
        }
        for k in ix:
            rows.append(
                {
                    "method": name,
                    "grid_id": int(k + 1),
                    "x_source": pts[k, 0],
                    "y_source": pts[k, 1],
                    "dem_z": float(z[rr[k], cc[k]]),
                    "slope_deg": float(s[rr[k], cc[k]]),
                    "exposure_proxy": float(f[4, rr[k], cc[k]]),
                    "probability_calibrated": float(prob[k]),
                    "seed_std": float(pr["seed_std"][rr[k], cc[k]]),
                    "split": int(pr["split"][rr[k], cc[k]]),
                    "riser_clearance_lower_bound": dr[rr[k], cc[k]],
                    "valid_clearance_lower_bound": dv[rr[k], cc[k]],
                    "connector_length": length[k],
                    "connector_max_slope": mslope[k],
                    "ground_fraction": support[rr[k], cc[k]],
                    "passes_edge": bool(edge[k]),
                    "passes_access": bool(access[k]),
                    "passes_ground": bool(ground[k]),
                    "passes_all": bool(passed[k]),
                    "human_review": "BELUM_DINILAI",
                    "road_connectivity": "BELUM_DIVERIFIKASI",
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out / "candidates_all.csv", index=False)
    table[table.passes_all].to_csv(
        out / "candidates_after_diagnostics.csv", index=False
    )
    # Verify spacing using coordinate distances, not cell-center approximations.
    for name, sub in table[table.passes_all].groupby("method"):
        if len(sub) > 1:
            minimum = float(
                cKDTree(sub[["x_source", "y_source"]])
                .query(sub[["x_source", "y_source"]], k=2)[0][:, 1]
                .min()
            )
            summary[name]["minimum_spacing"] = minimum
            if minimum < space - 1e-6:
                raise AssertionError("Jarak kandidat tidak memenuhi kisi")
    u = table[table.method == "unet_constrained"]
    review = u.sample(n=min(cfg["review_sample_max"], len(u)), random_state=42)[
        ["grid_id", "x_source", "y_source", "passes_all"]
    ].sort_values("grid_id")
    for col in [
        "reviewer",
        "date",
        "terrace_position_0_1_2",
        "harvest_access_0_1_2",
        "drainage_0_1_2",
        "decision",
        "reason",
        "photo_waypoint",
    ]:
        review[col] = ""
    review.to_csv(out / "review_candidates_BLANK.csv", index=False)
    sens = []
    for th in [20, 25, 30]:
        ri, _, _ = riser(th)
        dd = (
            np.maximum(0, ndi.distance_transform_edt(~ri) * r - cor)
            if ri.any()
            else np.full(v.shape, np.inf)
        )
        for clearance in [0.5, 1, 1.5]:
            good = (
                (dd[rr, cc] >= clearance)
                & (dv[rr, cc] >= cfg["valid_clearance_units"])
                & access
                & ground
            )
            sens.append(
                {
                    "riser_slope": th,
                    "clearance": clearance,
                    "rule": int((rule & good).sum()),
                    "unet_constrained": int((rule & um & good).sum()),
                }
            )
    pd.DataFrame(sens).to_csv(out / "terrace_sensitivity.csv", index=False)
    widths = []
    for width in [1, 1.5, 2]:
        co, _, _, _, _, ac, _ = corridor(width)
        good = edge & ac & ground
        widths.append(
            {
                "width": width,
                "core_area_square_units": float(co.sum() * r * r),
                "rule": int((rule & good).sum()),
                "unet_constrained": int((rule & um & good).sum()),
            }
        )
    pd.DataFrame(widths).to_csv(out / "corridor_width_sensitivity.csv", index=False)
    np.savez_compressed(
        out / "spatial_masks.npz", riser=ris, corridor_core=core, plant_exclusion=plant
    )
    write_tif(
        out / "maps/riser_proxy.tif",
        np.where(v, ris.astype("u1"), 255).astype("u1"),
        a,
        255,
    )
    write_tif(
        out / "maps/corridor_core.tif",
        np.where(v, core.astype("u1"), 255).astype("u1"),
        a,
        255,
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    cont = ax.contour(
        x0 + (np.arange(W) + 0.5) * r,
        y0 + (np.arange(H) + 0.5) * r,
        ris.astype(float),
        levels=[0.5],
    )
    bound = []
    for i, seg in enumerate(cont.allsegs[0]):
        if len(seg) >= 2:
            bound.append(
                {
                    "boundary_id": i + 1,
                    "status": "MORPHOMETRIC_PROXY_NOT_SURVEYED_TERRACE",
                    "wkt": "LINESTRING ("
                    + ", ".join(f"{xx:.3f} {yy:.3f}" for xx, yy in seg)
                    + ")",
                }
            )
    plt.close(fig)
    pd.DataFrame(bound, columns=["boundary_id", "status", "wkt"]).to_csv(
        out / "riser_boundaries_wkt.csv", index=False
    )
    fig, ax = plt.subplots(1, 3, figsize=(12, 5))
    ax[0].imshow(
        np.where(v, s, np.nan), origin="lower", vmin=0, vmax=40, cmap="terrain"
    )
    ax[0].set_title("Slope (derajat)")
    ax[1].imshow(
        np.where(v, core.astype(float) + 2 * ris, np.nan),
        origin="lower",
        vmin=0,
        vmax=2,
    )
    ax[1].set_title("Koridor potensial / riser proxy")
    ax[2].imshow(np.where(v, z, np.nan), origin="lower", cmap="gray")
    ix = np.flatnonzero(rule & um)
    ax[2].scatter(cc[ix], rr[ix], c=np.where(passed[ix], "#008566", "#ce5b37"), s=5)
    ax[2].set_title("Hijau lolos; merah perlu tinjau")
    fig.tight_layout()
    fig.savefig(out / "figures/terraces_candidates.png", dpi=170)
    plt.close(fig)
    save_json(
        out / "candidate_summary.json",
        {
            "methods": summary,
            "riser_components": nris,
            "riser_boundary_lines": len(bound),
            "corridor_components": ncore,
            "riser_square_units": float(ris.sum() * r * r),
            "corridor_core_square_units": float(core.sum() * r * r),
            "review_sample_size": len(review),
            "scope": "Same exploratory filters for all methods; no field-confirmed terrace, road network, expert-plan score or agronomic acceptance measured.",
        },
    )
    log(f"Kandidat selesai: {summary}")
