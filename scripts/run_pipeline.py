"""Stage runner for the terrain -> rule-reference -> U-Net -> candidate pipeline.

Stages: preprocess, prepare, train, evaluate, candidates, report, pack.
Reads a JSON config (see configs/default.example.json) and writes everything
under outputs/<run_name>/; existing runs are never overwritten silently.
"""

from pathlib import Path
import argparse, contextlib, datetime, json, os, re, shutil, sys, traceback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import load_json, save_json, sha, log

ROOT = Path(__file__).resolve().parents[1]


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def validate(c):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", c["run_name"]):
        raise ValueError("run_name hanya huruf, angka, underscore, atau minus")
    if c["patch_size"] % 16 or c["patch_size"] < 32:
        raise ValueError("patch_size minimal 32 dan kelipatan 16")
    if not 0 < c["stride"] <= c["patch_size"]:
        raise ValueError("stride harus antara 1 dan patch_size")
    if (
        not 0 < c["train_fraction_before_buffer"] < 1
        or not 0
        < c["validation_fraction_before_buffer"]
        < 1 - c["train_fraction_before_buffer"]
    ):
        raise ValueError("Proporsi split tidak sah")
    for key in [
        "resolution",
        "batch_size",
        "inference_batch_size",
        "epochs",
        "patience",
        "learning_rate",
        "spacing_units",
        "guard_each_side_units",
    ]:
        if c[key] <= 0:
            raise ValueError(key + " harus >0")
    if c["ground_window_pixels"] % 2 != 1:
        raise ValueError("Jendela ground harus ganjil")
    if (
        sorted(set(c["input_channels"])) != sorted(c["input_channels"])
        or not set(c["input_channels"]).issubset(range(5))
        or not c["input_channels"]
    ):
        raise ValueError("input_channels tidak sah")
    if not c["seeds"] or len(c["seeds"]) != len(set(c["seeds"])):
        raise ValueError("Seed kosong/duplikat")
    if not 0 <= c["dropout"] < 1:
        raise ValueError("dropout tidak sah")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices=[
            "check",
            "preprocess",
            "prepare",
            "train",
            "evaluate",
            "candidates",
            "report",
            "pack",
            "all",
        ],
    )
    ap.add_argument("--config", default="configs/default.example.json")
    ap.add_argument(
        "--workspace",
        default=None,
        help="optional workspace for config/input/outputs (default: repository root); "
        "use it to keep synthetic tests out of the tracked tree",
    )
    args = ap.parse_args()
    base = Path(args.workspace).resolve() if args.workspace else ROOT
    cfg = load_json(base / args.config)
    validate(cfg)
    out = base / "outputs" / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    for folder in ["figures", "models", "maps", "logs", "source_snapshot"]:
        (out / folder).mkdir(exist_ok=True)
    import hashlib

    code = {
        p.relative_to(ROOT).as_posix(): sha(p)
        for p in sorted((ROOT / "src").glob("*.py"))
    }
    code["scripts/run_pipeline.py"] = sha(ROOT / "scripts" / "run_pipeline.py")
    identity = {"config": cfg, "code_sha256": code}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    lockfile = out / "experiment_lock.json"
    if lockfile.exists() and load_json(lockfile)["fingerprint"] != digest:
        raise ValueError(
            "Konfigurasi/kode berubah pada run_name yang sudah ada. Gunakan run_name BARU; hasil lama tidak akan ditimpa."
        )
    save_json(lockfile, {"fingerprint": digest, **identity})
    save_json(out / "config_used.json", cfg)
    for rel in code:
        dest = out / "source_snapshot" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    import psutil

    running = out / "RUNNING.json"
    if running.exists():
        owner = load_json(running)
        pid = owner.get("pid", -1)
        if psutil.pid_exists(pid):
            try:
                if (
                    abs(
                        psutil.Process(pid).create_time()
                        - owner.get("process_start", 0)
                    )
                    < 1
                ):
                    raise RuntimeError(
                        "Run ini masih digunakan proses lain. Jangan jalankan dua proses untuk run_name yang sama."
                    )
            except psutil.NoSuchProcess:
                pass
    save_json(
        running, {"pid": os.getpid(), "process_start": psutil.Process().create_time()}
    )
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    logpath = out / "logs" / f"{stamp}_{args.stage}.log"
    status_path = out / "stage_status.json"
    status = load_json(status_path) if status_path.exists() else {}
    result = 0
    with open(
        logpath, "w", encoding="utf-8", buffering=1
    ) as fh, contextlib.redirect_stdout(
        Tee(sys.stdout, fh)
    ), contextlib.redirect_stderr(
        Tee(sys.stderr, fh)
    ):
        try:
            from src.train import preflight, train_all, evaluate
            from src.data import preprocess, prepare
            from src.spatial import candidates
            from src.report import report, pack

            stages = [
                ("preprocess", preprocess),
                ("prepare", prepare),
                ("train", train_all),
                ("evaluate", evaluate),
                ("candidates", candidates),
                ("report", report),
            ]
            if args.stage == "pack":
                pack(base, out, cfg)
            else:
                # GPU test every invocation; never silently switch a production run to CPU.
                preflight(base, out, cfg)
                if args.stage != "check":
                    limit = (
                        len(stages) - 1
                        if args.stage == "all"
                        else [n for n, _ in stages].index(args.stage)
                    )
                    for name, fn in stages[: limit + 1]:
                        if status.get(name, {}).get("state") == "DONE":
                            if name == "preprocess":
                                preprocess(
                                    base, out, cfg
                                )  # Confirm source hash when reusing a completed raster.
                            elif (
                                name == "prepare"
                                and cfg["label_mode"] == "independent_human"
                            ):
                                proof = load_json(out / "split_protocol.json")[
                                    "label_provenance"
                                ]
                                if (
                                    sha(base / cfg["human_label_file"])
                                    != proof["sha256"]
                                    or load_json(base / cfg["human_label_manifest"])
                                    != proof["provenance"]
                                ):
                                    raise ValueError(
                                        "Label/provenance berubah. Gunakan run_name baru."
                                    )
                                log("Label dan provenance tersimpan cocok.")
                            else:
                                log("Lewati tahap selesai: " + name)
                            continue
                        status[name] = {
                            "state": "RUNNING",
                            "started": datetime.datetime.now().isoformat(),
                        }
                        save_json(status_path, status)
                        fn(base, out, cfg)
                        status[name].update(
                            state="DONE", finished=datetime.datetime.now().isoformat()
                        )
                        save_json(status_path, status)
                    if args.stage in ["all", "report"]:
                        if (out / "ERROR.json").exists():
                            (out / "ERROR.json").unlink()
                        pack(base, out, cfg)
            log("SELESAI. Baca BUKA_LAPORAN.html bila tahap laporan telah dijalankan.")
        except BaseException as ex:
            result = 1
            traceback.print_exc()
            save_json(
                out / "ERROR.json",
                {
                    "type": type(ex).__name__,
                    "message": str(ex),
                    "stage_requested": args.stage,
                    "log": logpath.name,
                },
            )
            log(
                "Proses berhenti. Hasil parsial disimpan; jalankan kembali dengan konfigurasi sama untuk resume."
            )
        finally:
            if running.exists():
                running.unlink()
    return result


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print("ERROR:", e, file=sys.stderr)
        raise SystemExit(1)
