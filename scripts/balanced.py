"""Balanced-loss revision experiment on a prepared multi-block baseline.

Public port of the registered loss-only experiment: the negative-class BCE
weight is derived from the baseline TRAIN support histogram (n_pos / n_neg,
historical semantics), the positive Dice term is unchanged, and candidate
ensembles are compared on the retained validation patches with a preregistered
gate.  Any new artefacts go to a fresh namespace; baseline metadata and tiles
are referenced read-only through symlinks.

Training is gated: a namespace can be initialised without training, but fitting
requires both ``--run-training`` and ``--authorize-local``.  The synthetic test
suite exercises the loss, the extended metrics and namespace initialisation; it
never runs real training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import multiblock as mb  # noqa: E402
from src.model import UNet  # noqa: E402

BASELINE_LINKS = [
    "tiles",
    "manifest.json",
    "patches.json",
    "normalization.json",
    "split_frozen.json",
    "support.json",
    "grid.json",
]


def loss_balanced(z, y, m, negative_weight):
    """BCE with negative-pixel weight + unchanged 0.5 positive Dice."""
    z = z.float()
    y = y.float()
    m = m.float()
    weights = torch.where(y > 0.5, 1.0, negative_weight) * m
    bce = (torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none") * weights).sum() / weights.sum().clamp_min(1)
    p = z.sigmoid() * m
    t = y * m
    return bce + 0.5 * (1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1))


def extended(m):
    """Add negative-class Dice and macro Dice to the multiblock score record."""
    tn, fp, fn, tp = np.array(m["confusion_matrix"]).ravel()
    neg = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
    return dict(**m, dice_negative=float(neg), macro_dice=float((neg + m["dice"]) / 2))


def validation_gate(baseline, candidate):
    return bool(
        candidate["dice_negative"] > baseline["dice_negative"]
        and candidate["dice"] >= baseline["dice"] - 0.01
    )


def tile_hashes(baseline):
    baseline = Path(baseline).resolve()
    return {
        str(p.relative_to(baseline)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((baseline / "tiles").glob("*/*.npy"))
    }


def initialise_experiment(baseline, out, cfg=None):
    """Create a fresh namespace, symlink baseline inputs and freeze protocol."""
    baseline = Path(baseline).resolve()
    out = Path(out)
    mb._refuse_existing(out)
    out.mkdir(parents=True)
    (out / "models").mkdir()
    (out / "maps").mkdir()
    for name in BASELINE_LINKS:
        src = baseline / name
        if not src.exists():
            raise FileNotFoundError(f"baseline input missing: {src}")
        os.symlink(src, out / name)
    hist = np.array(json.loads((baseline / "support.json").read_text())["histogram"])
    if hist.shape != (3, 2):
        raise ValueError(f"support histogram must have shape (3, 2), got {hist.shape}")
    if int(hist[0, 0]) <= 0:
        raise ValueError("baseline TRAIN support has no negative pixels; negative weight undefined")
    nw = float(hist[0, 1] / hist[0, 0])
    config = dict(mb.CFG, **({} if cfg is None else cfg))
    config.update(epochs=60, patience=12)
    hashes = tile_hashes(baseline)
    protocol = dict(
        config=config,
        negative_weight=nw,
        change="negative-class weighted BCE only; unchanged positive Dice, architecture, seed, sampler, validation BCE selector, threshold .5",
        target="reviewed land-use reference, NOT newly reviewed microsite labels",
        exposure="E* channel retained; dimensionless geometry not physical radiation",
        data_hashes=hashes,
        test_policy="one internal diagnostic after all seeds, no further test-based tuning",
        gate=(
            "ensemble validation negative Dice improves and positive Dice decreases no more than .01 "
            "versus retained ensemble; thresholds are experimental not agronomic standards"
        ),
        promotion="no automatic operational deployment",
        initialization="fresh start",
        baseline=str(baseline),
    )
    mb.save(out / "protocol.json", protocol)
    return dict(out=out, baseline=baseline, negative_weight=nw, config=config, data_hashes=hashes)


def _ensemble(root, cfg, val):
    models = []
    for seed in cfg["seeds"]:
        model = UNet(5, int(cfg["base_filters"]), 0.1).cuda()
        ck = torch.load(Path(root) / "models" / f"seed_{seed}" / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        model.eval()
        models.append(model)
    cm = np.zeros((2, 2), dtype=np.int64)
    with torch.inference_mode():
        for x, y, m in val:
            x = x.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = sum(model(x).float().sigmoid() for model in models) / len(models)
            mask = m.numpy().astype(bool)
            cm += mb.confusion(y.numpy()[mask], p.cpu().numpy()[mask] >= 0.5)
    del models
    torch.cuda.empty_cache()
    return extended(mb.scores(cm))


def run_training(baseline, out, authorize_local=False):
    if not authorize_local:
        raise PermissionError("balanced training requires explicit --authorize-local authorisation")
    baseline = Path(baseline)
    out = Path(out)
    protocol = json.loads((out / "protocol.json").read_text())
    cfg = protocol["config"]
    nw = float(protocol["negative_weight"])
    hashes = protocol["data_hashes"]
    torch.set_num_threads(8)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; balanced training is not run on CPU")
    man = json.loads((out / "manifest.json").read_text())
    pos = json.loads((out / "patches.json").read_text())
    norm = json.loads((out / "normalization.json").read_text())
    patch = int(cfg["patch"])
    tile_dir = out / "tiles"
    from torch.utils.data import DataLoader

    val = DataLoader(mb.Tiles(pos["1"], man, norm, tile_dir, patch), batch_size=32)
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
            idx = np.random.default_rng(seed + epoch).permutation(len(pos["0"]))[: int(cfg["training_max_patches_per_epoch"])]
            loader = DataLoader(mb.Tiles([pos["0"][i] for i in idx], man, norm, tile_dir, patch), batch_size=int(cfg["batch"]))
            total = 0.0
            n = 0
            lr = opt.param_groups[0]["lr"]
            for x, y, m in loader:
                x = x.cuda()
                y = y.cuda()
                m = m.cuda()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model(x)
                    loss = loss_balanced(z, y, m, nw)
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += float(loss.detach())
                n += 1
            vl, vm = mb.validation(model, val)
            sched.step(vl)
            vm = extended(vm)
            history.append(
                dict(
                    epoch=epoch,
                    val_bce=vl,
                    val_metrics=vm,
                    train_stochastic_loss=total / max(n, 1),
                    learning_rate_used=lr,
                    seconds=time.time() - tic,
                )
            )
            mb.save(folder / "history.json", history)
            ck = dict(model=model.state_dict(), seed=seed, epoch=epoch, val_bce=vl, normalization=norm, config=cfg)
            torch.save(ck, folder / "last.pt")
            if vl < best:
                best = vl
                bad = 0
                torch.save(ck, folder / "best.pt")
            else:
                bad += 1
            mb.status(
                out,
                "training",
                seed=seed,
                epoch=epoch,
                val_bce=vl,
                dice_positive=vm["dice"],
                dice_negative=vm["dice_negative"],
            )
            if bad >= int(cfg["patience"]):
                break
        mb.save(
            folder / "TRAIN_DONE.json",
            dict(epochs=len(history), best_val_bce=best, stop="patience" if bad >= int(cfg["patience"]) else "cap"),
        )
        del model, opt
        torch.cuda.empty_cache()
    # Ensemble validation under exactly retained baseline validation patch support.
    baseline_score = _ensemble(baseline, cfg, val)
    candidate_score = _ensemble(out, cfg, val)
    gate = validation_gate(baseline_score, candidate_score)
    mb.save(
        out / "validation_comparison.json",
        dict(baseline=baseline_score, candidate=candidate_score, gate_passed=gate),
    )
    # Authorized research inference also records known-test metrics as diagnostic, not new confirmation.
    mb.infer_and_report(out)
    changed = [
        p for p, digest in hashes.items()
        if hashlib.sha256((baseline / p).read_bytes()).hexdigest() != digest
    ]
    if changed:
        raise RuntimeError(f"baseline tiles changed during training: {changed[:5]}")
    mb.save(
        out / "COMPLETE.json",
        dict(
            validation_gate_passed=bool(gate),
            test_status="internal diagnostic, previously inspected test",
            data_unchanged=True,
            operationally_promoted=False,
            exposure_channel_retained=True,
        ),
    )
    return dict(validation_gate_passed=bool(gate), baseline=baseline_score, candidate=candidate_score)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, help="directory with prepared baseline tiles and metadata")
    ap.add_argument("--out", required=True, help="fresh output namespace for the balanced experiment")
    ap.add_argument("--run-training", action="store_true", help="fit models (also needs --authorize-local)")
    ap.add_argument("--authorize-local", action="store_true", help="explicit local authorisation")
    args = ap.parse_args(argv)

    if args.run_training and not args.authorize_local:
        print(
            "REFUSED: balanced training requires --run-training --authorize-local; "
            "no namespace was written.",
            file=sys.stderr,
        )
        return 2

    out = Path(args.out)
    info = initialise_experiment(args.baseline, out)
    print(f"initialised protocol at {out} (negative_weight={info['negative_weight']:.6f})")
    if not args.run_training:
        print("dry-run default: no training launched; pass --run-training --authorize-local to fit")
        return 0
    result = run_training(args.baseline, out, authorize_local=True)
    print("COMPLETE", out, "gate_passed=", result["validation_gate_passed"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
