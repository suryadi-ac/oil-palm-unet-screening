import contextlib, random, time, subprocess, sys, platform
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .common import *
from .model import UNet, loss_fn


class Tiles(Dataset):
    def __init__(self, x, y, valid, positions, size):
        self.x = x
        self.y = y
        self.valid = valid
        self.positions = positions
        self.size = size

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        r, c = self.positions[i]
        s = self.size
        y = self.y[r : r + s, c : c + s]
        m = self.valid[r : r + s, c : c + s] & (y >= 0)
        return (
            torch.from_numpy(self.x[:, r : r + s, c : c + s].copy()),
            torch.from_numpy(np.maximum(y, 0)[None].astype("f4")),
            torch.from_numpy(m[None].astype("f4")),
        )


def device_for(cfg):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if cfg["require_cuda"] or not cfg.get("allow_cpu_for_test", False):
        raise RuntimeError(
            "CUDA tidak aktif. Training dihentikan, tidak diam-diam dialihkan ke CPU. "
            "Aktifkan GPU atau set require_cuda=false dan allow_cpu_for_test=true untuk uji kecil di CPU."
        )
    return torch.device("cpu")


def amp_context(device, cfg):
    if device.type == "cuda" and cfg["mixed_precision"]:
        return torch.autocast(
            "cuda",
            dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
    return contextlib.nullcontext()


def preflight(root, out, cfg):
    import psutil

    torch.set_num_threads(cfg["cpu_threads"])
    device = device_for(cfg)
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "ram_total_GB": psutil.virtual_memory().total / 2**30,
        "ram_available_GB": psutil.virtual_memory().available / 2**30,
        "device": str(device),
        "gpu_execution_verified": False,
    }
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(0)
        info.update(
            gpu=prop.name,
            gpu_vram_GB=prop.total_memory / 2**30,
            compute_capability=list(torch.cuda.get_device_capability()),
            compiled_architectures=torch.cuda.get_arch_list(),
            bf16=torch.cuda.is_bf16_supported(),
        )
        try:
            info["nvidia_smi"] = subprocess.check_output(
                ["nvidia-smi"], text=True, stderr=subprocess.STDOUT, timeout=20
            )
        except Exception as e:
            info["nvidia_smi"] = str(e)
    # Test exactly the configured model, patch and training batch, including backward/optimizer allocation.
    model = UNet(len(cfg["input_channels"]), cfg["base_filters"], cfg["dropout"]).to(
        device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    try:
        x = torch.randn(
            cfg["batch_size"],
            len(cfg["input_channels"]),
            cfg["patch_size"],
            cfg["patch_size"],
            device=device,
        )
        with amp_context(device, cfg):
            z = model(x)
            loss = z.float().square().mean()
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
            info["peak_allocated_GB_smoke"] = torch.cuda.max_memory_allocated() / 2**30
            info["gpu_execution_verified"] = True
        info["parameters"] = sum(p.numel() for p in model.parameters())
        info["model_forward_backward_passed"] = True
    except torch.OutOfMemoryError as e:
        raise RuntimeError(
            "VRAM tidak cukup pada konfigurasi ini. Tutup aplikasi GPU, lalu buat run_name baru dengan batch_size lebih kecil; patch/filter tidak diubah otomatis."
        ) from e
    finally:
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    save_json(out / "environment.json", info)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (out / "environment_freeze.txt").write_text(freeze, encoding="utf-8")
    log(
        f'Preflight OK: {info.get("gpu","CPU khusus tes")}, parameter {info["parameters"]:,}'
    )
    return info


@torch.inference_mode()
def infer_rectangle(model, x, valid, rect, cfg, device):
    a, b, c, d = rect
    s = cfg["patch_size"]
    positions = coords(rect, s, cfg["stride"])
    positions = [(r, k) for r, k in positions if valid[r : r + s, k : k + s].any()]
    total = np.zeros((b - a, d - c), "f4")
    weight = np.zeros_like(total)
    model.eval()
    bs = cfg["inference_batch_size"]
    for start in range(0, len(positions), bs):
        loc = positions[start : start + bs]
        inp = torch.from_numpy(
            np.stack([x[:, r : r + s, k : k + s] for r, k in loc])
        ).to(device)
        with amp_context(device, cfg):
            pred = model(inp).float().sigmoid().cpu().numpy()[:, 0]
        for (r, k), p in zip(loc, pred):
            total[r - a : r - a + s, k - c : k - c + s] += p
            weight[r - a : r - a + s, k - c : k - c + s] += 1
    out = np.divide(total, weight, out=np.full_like(total, 0.5), where=weight > 0)
    if np.any(valid[a:b, c:d] & (weight == 0)):
        raise RuntimeError("Piksel valid tidak tercakup inferensi; hentikan evaluasi.")
    return out


def train_all(root, out, cfg):
    torch.set_num_threads(cfg["cpu_threads"])
    device = device_for(cfg)
    data = np.load(out / "dataset.npz")
    x = data["x"][cfg["input_channels"]]
    y = data["y"]
    v = data["valid"]
    split = data["split"]
    meta = load_json(out / "split_protocol.json")
    rects = meta["rectangles_rc_exclusive"]
    s = cfg["patch_size"]
    pos = [
        (r, c)
        for r, c in coords(rects[0], s, cfg["stride"])
        if v[r : r + s, c : c + s].mean() >= cfg["minimum_valid_patch_fraction"]
        and ((y[r : r + s, c : c + s] >= 0) & v[r : r + s, c : c + s]).sum() >= 16
    ]
    if not pos:
        raise ValueError("Tidak ada patch latih yang memenuhi syarat.")
    save_json(
        out / "training_plan.json",
        {
            "training_patches": len(pos),
            "patch_size": s,
            "stride": cfg["stride"],
            "input_channels": cfg["input_channels"],
            "checkpoint_selection": "lowest NLL on unique validation pixels; test not read for selection",
            "augmentation": "none: aspect vector semantics preserved",
            "seeds_all_reported": cfg["seeds"],
        },
    )
    for seed in cfg["seeds"]:
        folder = out / "models" / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "TRAIN_DONE.json").exists():
            log(f"Seed {seed} sudah selesai; gunakan checkpoint tersimpan.")
            continue
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        model = UNet(
            len(cfg["input_channels"]), cfg["base_filters"], cfg["dropout"]
        ).to(device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=4, min_lr=1e-6
        )
        fp16 = (
            device.type == "cuda"
            and cfg["mixed_precision"]
            and not torch.cuda.is_bf16_supported()
        )
        scaler = torch.amp.GradScaler("cuda", enabled=fp16)
        best = float("inf")
        bad = 0
        best_epoch = 0
        start_epoch = 1
        history = []
        if (folder / "last.pt").exists():
            ck = torch.load(folder / "last.pt", map_location=device, weights_only=True)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            best = ck["best"]
            bad = ck["bad"]
            best_epoch = ck["best_epoch"]
            start_epoch = ck["epoch"] + 1
            history = [
                r
                for r in load_json(folder / "history.json")
                if r["epoch"] <= ck["epoch"]
            ]
            torch.set_rng_state(ck["rng_cpu"].cpu())
            if device.type == "cuda" and ck.get("rng_cuda") is not None:
                torch.cuda.set_rng_state_all([q.cpu() for q in ck["rng_cuda"]])
            log(f"Resume seed {seed}, epoch {start_epoch}; bukan mulai ulang.")
        a, b, c, d = rects[1]
        ym = y[a:b, c:d]
        vm = v[a:b, c:d] & (ym >= 0)
        dataset = Tiles(x, y, v, pos, s)
        for epoch in range(start_epoch, cfg["epochs"] + 1):
            if bad >= cfg["patience"]:
                break
            tic = time.time()
            model.train()
            total_loss = 0.0
            n = 0
            gen = torch.Generator().manual_seed(seed + epoch)
            loader = DataLoader(
                dataset,
                batch_size=cfg["batch_size"],
                shuffle=True,
                num_workers=0,
                pin_memory=device.type == "cuda",
                generator=gen,
            )
            for batch, (xx, yy, mm) in enumerate(loader, 1):
                xx = xx.to(device, non_blocking=True)
                yy = yy.to(device, non_blocking=True)
                mm = mm.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with amp_context(device, cfg):
                    pred = model(xx)
                    loss = loss_fn(pred, yy, mm, cfg["dice_loss_weight"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Loss tidak finite; proses dihentikan.")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
                scaler.step(opt)
                scaler.update()
                total_loss += float(loss.detach()) * len(xx)
                n += len(xx)
                if batch % 50 == 0:
                    log(f"Seed {seed} epoch {epoch}, batch {batch}/{len(loader)}")
            vp = infer_rectangle(model, x, v, rects[1], cfg, device)
            mv = metric(ym[vm], vp[vm])
            monitor = mv["nll"]
            sched.step(monitor)
            row = {
                "epoch": epoch,
                "train_patch_objective": total_loss / n,
                "val_unique_nll": monitor,
                "val_unique_dice_at_05": mv["dice"],
                "val_brier": mv["brier"],
                "learning_rate": float(opt.param_groups[0]["lr"]),
                "seconds": time.time() - tic,
            }
            history.append(row)
            if monitor < best - cfg["min_delta_nll"]:
                best = monitor
                bad = 0
                best_epoch = epoch
                torch.save(
                    {"model": model.state_dict(), "seed": seed, "epoch": epoch},
                    folder / "best.pt",
                )
            else:
                bad += 1
            save_json(folder / "history.json", history)
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best": best,
                "bad": bad,
                "best_epoch": best_epoch,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": (
                    torch.cuda.get_rng_state_all() if device.type == "cuda" else None
                ),
            }
            tmp = folder / "last.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(folder / "last.pt")
            log(
                f'Seed {seed} epoch {epoch}: train objective={row["train_patch_objective"]:.5f}; val NLL={monitor:.5f}; val Dice={mv["dice"]:.5f}; best={best_epoch}'
            )
        save_json(
            folder / "TRAIN_DONE.json",
            {
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_nll": best,
                "epochs_completed": len(history),
                "device": str(device),
                "torch_version": str(torch.__version__),
                "test_used_for_selection": False,
            },
        )
        del model, opt, sched, scaler
        if device.type == "cuda":
            torch.cuda.empty_cache()


def evaluate(root, out, cfg):
    from sklearn.linear_model import LogisticRegression

    data = np.load(out / "dataset.npz")
    x = data["x"][cfg["input_channels"]]
    y = data["y"]
    v = data["valid"]
    split = data["split"]
    teacher = data["teacher"]
    meta = load_json(out / "split_protocol.json")
    rects = meta["rectangles_rc_exclusive"]
    device = device_for(cfg)
    H, W = v.shape
    masks = {
        name: v & (split == sid) & (y >= 0)
        for sid, name in enumerate(["train", "validation", "test"], 1)
    }
    vm = masks["validation"]
    tm = masks["test"]
    results = []
    probabilities = []
    for seed in cfg["seeds"]:
        folder = out / "models" / f"seed_{seed}"
        if not (folder / "TRAIN_DONE.json").exists():
            raise RuntimeError(
                "Selesaikan semua seed sebelum evaluasi; test tidak dipakai untuk menghentikan seed."
            )
        model = UNet(
            len(cfg["input_channels"]), cfg["base_filters"], cfg["dropout"]
        ).to(device)
        ck = torch.load(folder / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        p = infer_rectangle(model, x, v, [0, H, 0, W], cfg, device)
        # Overwrite measured subsets with their own tiled predictions. No tile crosses a split boundary in evaluation.
        for rect in rects:
            a, b, c, d = rect
            p[a:b, c:d] = infer_rectangle(model, x, v, rect, cfg, device)
        t, cal = temperature(y[vm], p[vm])
        cp = sigmoid(logit(p) / t).astype("f4")
        threshold = threshold_from_val(
            y[vm], cp[vm], cfg["tune_threshold_on_validation"]
        )
        row = {
            "seed": seed,
            "checkpoint": load_json(folder / "TRAIN_DONE.json"),
            "calibration": cal,
            "threshold": threshold,
            "raw": {n: metric(y[m], p[m]) for n, m in masks.items()},
            "calibrated": {n: metric(y[m], cp[m], threshold) for n, m in masks.items()},
        }
        save_json(folder / "evaluation.json", row)
        np.save(folder / "probability_raw.npy", p)
        results.append(row)
        probabilities.append(p)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    stack = np.stack(probabilities)
    mean = stack.mean(0)
    std = stack.std(0, ddof=0)
    t, cal = temperature(y[vm], mean[vm])
    cp = sigmoid(logit(mean) / t).astype("f4")
    threshold = threshold_from_val(y[vm], cp[vm], cfg["tune_threshold_on_validation"])
    # Fit logistic only on labeled training pixels, predict in chunks to control RAM.
    rng = np.random.default_rng(42)
    inds = np.flatnonzero(masks["train"])
    pick = rng.choice(inds, min(100000, len(inds)), replace=False)
    xf = x.reshape(len(x), -1).T
    # Guarantee both classes in the fitted sample without using held-out data.
    if len(np.unique(y.ravel()[pick])) < 2:
        raise ValueError(
            "Sampel baseline latih hanya satu kelas; tingkatkan ukuran/label latih."
        )
    lr = LogisticRegression(max_iter=500, random_state=42)
    lr.fit(xf[pick], y.ravel()[pick])
    lp = np.empty(H * W, "f4")
    for a in range(0, len(lp), 200000):
        lp[a : a + 200000] = lr.predict_proba(xf[a : a + 200000])[:, 1]
    lp = lp.reshape(H, W)
    lt = threshold_from_val(y[vm], lp[vm], cfg["tune_threshold_on_validation"])
    prior = float(y[masks["train"]].mean())
    majority = np.full((H, W), prior, "f4")
    baseline = {
        name: {n: metric(y[m], arr[m], th) for n, m in masks.items()}
        for name, arr, th in [
            ("rule", teacher, 0.5),
            ("logistic", lp, lt),
            ("training_prior", majority, 0.5),
        ]
    }
    report = {
        "label_status": meta["label_provenance"],
        "seed_results": results,
        "ensemble_calibration": cal,
        "ensemble_threshold": threshold,
        "ensemble_raw": {n: metric(y[m], mean[m]) for n, m in masks.items()},
        "ensemble_calibrated": {
            n: metric(y[m], cp[m], threshold) for n, m in masks.items()
        },
        "baselines": baseline,
        "logistic_fit_pixels": len(pick),
        "seed_test_dice_mean": float(
            np.mean([r["calibrated"]["test"]["dice"] for r in results])
        ),
        "seed_test_dice_std": float(
            np.std([r["calibrated"]["test"]["dice"] for r in results])
        ),
        "uncertainty_note": "Seed spread is a diagnostic; same split is not independent replication. Calibration uses validation labels only and does not establish agronomic probability.",
    }
    # Non-overlapping test blocks: conditional descriptive bootstrap; pixels are not independent trials.
    block = []
    for r in range(0, H, 64):
        for c in range(0, W, 64):
            m = tm[r : r + 64, c : c + 64]
            if m.sum() >= 64:
                q = metric(
                    y[r : r + 64, c : c + 64][m],
                    cp[r : r + 64, c : c + 64][m],
                    threshold,
                )
                block.append(
                    {
                        "row": r,
                        "col": c,
                        **{
                            k: q[k]
                            for k in ["n", "TP", "FP", "FN", "TN", "dice", "nll"]
                        },
                    }
                )
    if len(block) >= 2:
        counts = np.array([[b[k] for k in ["TP", "FP", "FN", "TN"]] for b in block])
        draw = rng.integers(0, len(block), (1000, len(block)))
        sums = counts[draw].sum(1)
        dice = 2 * sums[:, 0] / np.maximum(2 * sums[:, 0] + sums[:, 1] + sums[:, 2], 1)
        report["conditional_block_bootstrap"] = {
            "blocks": len(block),
            "covered_test_pixels": sum(b["n"] for b in block),
            "dice_percentiles_2_5_97_5": np.percentile(dice, [2.5, 97.5]).tolist(),
            "not_cross_site_confidence_interval": True,
        }
    save_json(out / "evaluation.json", report)
    save_json(out / "test_blocks.json", block)
    np.savez_compressed(
        out / "prediction_maps.npz",
        probability_raw=mean,
        probability_calibrated=cp,
        seed_std=std,
        logistic_probability=lp,
        teacher=teacher,
        target=y,
        split=split,
        valid=v,
    )
    log(
        f'Evaluasi selesai: test Dice={report["ensemble_calibrated"]["test"]["dice"]:.5f}; label={meta["label_provenance"]["status"]}'
    )
