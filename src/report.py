import html, json, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from .common import *


def report(root, out, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = load_json(out / "evaluation.json")
    protocol = load_json(out / "split_protocol.json")
    a = load_json(out / "audit.json")
    cs = load_json(out / "candidate_summary.json")
    p = np.load(out / "prediction_maps.npz")
    v = p["valid"]
    target = p["target"]
    tm = v & (p["split"] == 3) & (target >= 0)
    prob = p["probability_calibrated"]
    raw = p["probability_raw"]
    figdir = out / "figures"
    rows = []
    for name, values in [
        ("ensemble_raw", e["ensemble_raw"]),
        ("ensemble_calibrated", e["ensemble_calibrated"]),
    ] + list(e["baselines"].items()):
        for subset, m in values.items():
            rows.append(
                {
                    "method": name,
                    "subset": subset,
                    **{k: val for k, val in m.items() if k != "reliability_bins"},
                }
            )
    for seed in e["seed_results"]:
        for mode in ["raw", "calibrated"]:
            for subset, m in seed[mode].items():
                rows.append(
                    {
                        "method": f'seed_{seed["seed"]}_{mode}',
                        "subset": subset,
                        **{k: val for k, val in m.items() if k != "reliability_bins"},
                    }
                )
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for seed in cfg["seeds"]:
        h = load_json(out / "models" / f"seed_{seed}" / "history.json")
        ep = [x["epoch"] for x in h]
        for ax, key in zip(
            axes, ["train_patch_objective", "val_unique_nll", "val_unique_dice_at_05"]
        ):
            ax.plot(ep, [x[key] for x in h], label=str(seed))
            ax.set_title(key)
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.2)
            ax.legend(title="Seed")
    fig.tight_layout()
    fig.savefig(figdir / "learning_curves.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for name, m in [
        ("Raw", e["ensemble_raw"]["test"]),
        ("Temperature scaling", e["ensemble_calibrated"]["test"]),
    ]:
        bins = m["reliability_bins"]
        axes[0].plot(
            [b["confidence"] for b in bins],
            [b["accuracy"] for b in bins],
            marker="o",
            label=name,
        )
    axes[0].plot([0.5, 1], [0.5, 1], "--", c="gray")
    axes[0].set(
        xlabel="Mean confidence",
        ylabel="Accuracy against target",
        title="Reliability: test pixels",
    )
    axes[0].legend()
    axes[1].hist(raw[tm], bins=30, alpha=0.5, label="Raw")
    axes[1].hist(prob[tm], bins=30, alpha=0.5, label="Calibrated")
    axes[1].set_title("Probability of target class 1")
    axes[1].legend()
    for val in [False, True]:
        err = ((prob >= 0.5) != target) & tm
        mask = err if val else tm & ~err
        axes[2].hist(
            np.maximum(prob[mask], 1 - prob[mask]),
            bins=np.linspace(0.5, 1, 21),
            alpha=0.5,
            label="Wrong" if val else "Correct",
        )
    axes[2].set_yscale("log")
    axes[2].set_title("Confidence / pixel count (log)")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(figdir / "calibration.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    arrs = [raw, prob, p["seed_std"]]
    for ax, arr, title in zip(
        axes, arrs, ["Raw probability", "Calibrated probability", "Spread across seeds"]
    ):
        im = ax.imshow(
            np.where(v, arr, np.nan),
            origin="lower",
            vmin=0,
            vmax=None if "Spread" in title else 1,
        )
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.6)
    fig.tight_layout()
    fig.savefig(figdir / "probability_maps.png", dpi=170)
    plt.close(fig)
    # Most confident errors: examples against supplied targets, never relabeled as field errors.
    er = tm & ((prob >= 0.5) != target)
    ids = np.flatnonzero(er)
    conf = np.maximum(prob.ravel()[ids], 1 - prob.ravel()[ids])
    ids = ids[np.argsort(-conf)[:200]]
    rr, cc = np.unravel_index(ids, v.shape)
    pd.DataFrame(
        {
            "row": rr,
            "col": cc,
            "x_source": a["x0"] + (cc + 0.5) * a["resolution"],
            "y_source": a["y0"] + (rr + 0.5) * a["resolution"],
            "target": target.ravel()[ids],
            "probability": prob.ravel()[ids],
            "confidence": np.maximum(prob.ravel()[ids], 1 - prob.ravel()[ids]),
            "target_status": e["label_status"]["status"],
        }
    ).to_csv(out / "most_confident_test_errors.csv", index=False)
    test = e["ensemble_calibrated"]["test"]
    tr = e["ensemble_calibrated"]["train"]
    val = e["ensemble_calibrated"]["validation"]
    status = e["label_status"]["status"]
    notes = []
    if cfg["label_mode"] == "rule_imitation":
        notes.append(
            "Target masih berasal dari slope dan E* yang diberikan sebagai input. Skor tinggi terutama mengukur peniruan aturan, bukan kebenaran agronomis; rule-based mencapai kesepakatan sempurna secara konstruksi."
        )
    if tr["dice"] - val["dice"] > 0.05:
        notes.append(
            "Gap Dice train–validation >0,05 terdeteksi sebagai penanda deskriptif; periksa kurva NLL, label, dan pergeseran distribusi. Ini bukan uji statistik overfitting."
        )
    if max(test["positive_fraction"], 1 - test["positive_fraction"]) > 0.9:
        notes.append(
            "Lebih dari 90% piksel uji berada pada satu kelas. Baca balanced accuracy, confusion matrix, dan baseline prior bersama Dice."
        )
    notes += [
        "NLL/Brier/ECE hanya berlaku terhadap target yang tersedia. Kalibrasi tidak mengubah pseudo-label menjadi label ahli.",
        "Seluruh seed dilaporkan; tidak dipilih berdasarkan skor test. Tiga seed pada satu split tidak mewakili tiga lokasi independen.",
        "Tepi hasil ekstraksi masih indikasi morfometri. Koridor menunjukkan akses lokal potensial, belum koneksi ke jalan/TPH atau verifikasi hambatan.",
        "Meter/hektare hanya boleh digunakan setelah satuan koordinat dikonfirmasi. Label ground sumber tidak diklasifikasi ulang otomatis.",
    ]
    lines = [
        "# Hasil eksperimen lokal",
        f'Run: {cfg["run_name"]}',
        f"Status label: **{status}**",
        f'Sumber: {a.get("source_name", "data")}; SHA-256 `{a["source_sha256"]}`',
        f'Jumlah titik dibaca: {a["read_points"]:,}; sel valid: {a["valid_cells"]:,}.',
        "",
        f'Test Dice: {test["dice"]:.6f}; balanced accuracy: {test["balanced_accuracy"]:.6f}; NLL: {test["nll"]:.6f}; Brier: {test["brier"]:.6f}; ECE: {test["ece_confidence_15_bins"]:.6f}.',
        f'Train / validation / test Dice: {tr["dice"]:.6f} / {val["dice"]:.6f} / {test["dice"]:.6f}.',
        f'Kesalahan berkeyakinan ≥0,95 (keputusan 0,5): {test["high_confidence_wrong"]:,} dari {test["n"]:,} piksel uji.',
        "",
        *["- " + n for n in notes],
        "",
        "## Kandidat",
        *[
            "- "
            + k
            + ": "
            + str(z["initial"])
            + " awal → "
            + str(z["final"])
            + " lolos diagnostik."
            for k, z in cs["methods"].items()
        ],
        "",
        "## Selanjutnya",
        "Paket ZIP ditulis di folder deliverables. Baca metrics.csv dan gambar, lalu tetapkan kebutuhan label independen atau uji eksternal. Jangan mengubah parameter berulang kali berdasarkan test yang sama dan menyebutnya test baru.",
    ]
    (out / "RINGKASAN_HASIL.md").write_text("\n".join(lines), encoding="utf-8")
    table = pd.DataFrame(rows)
    show = table[(table.subset == "test") & ~table.method.str.startswith("seed")][
        [
            "method",
            "dice",
            "balanced_accuracy",
            "nll",
            "brier",
            "ece_confidence_15_bins",
            "n",
        ]
    ].to_html(index=False, float_format=lambda v: f"{v:.6f}", border=0)
    contents = (
        "".join("<p>" + html.escape(x) + "</p>" for x in lines)
        + show
        + "".join(
            f'<h2>{name}</h2><img src="figures/{name}.png">'
            for name in [
                "split_and_labels",
                "learning_curves",
                "calibration",
                "probability_maps",
                "terraces_candidates",
            ]
        )
    )
    (out / "BUKA_LAPORAN.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Hasil LiDAR GPU</title><style>body{font:16px Arial;max-width:1150px;margin:40px auto;padding:20px;color:#18252b}img{max-width:100%}table{border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #ddd}p{line-height:1.5}</style>'
        + contents,
        encoding="utf-8",
    )
    log("Laporan HTML, ringkasan, grafik, dan contoh galat selesai.")


def pack(root, out, cfg):
    target = root / "deliverables"
    target.mkdir(exist_ok=True)
    path = target / f'RESULT_{cfg["run_name"]}.zip'
    manifest = {}
    files = []
    for p in out.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(out)
        if (
            p.suffix in {".pt", ".tmp"}
            or p.name
            in {"terrain.npz", "dataset.npz", "point_sample.npy", "probability_raw.npy"}
            or "maps" in rel.parts
        ):
            continue
        if p.name in {"RETURN_MANIFEST.json", "RUNNING.json"}:
            continue
        files.append(p)
    for p in sorted(files):
        manifest[p.relative_to(out).as_posix()] = {
            "bytes": p.stat().st_size,
            "sha256": sha(p),
        }
    save_json(out / "RETURN_MANIFEST.json", manifest)
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(files) + [out / "RETURN_MANIFEST.json"]:
            z.write(p, p.relative_to(out).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise IOError("ZIP hasil gagal pemeriksaan CRC")
    tmp.replace(path)
    log(
        f"KIRIM FILE INI: {path} ({path.stat().st_size/2**20:.1f} MiB). Sumber LAS dan bobot besar tetap di komputer Anda."
    )
    return path
