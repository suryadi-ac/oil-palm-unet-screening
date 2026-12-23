from pathlib import Path
import hashlib, json, os, platform, sys, time
import numpy as np


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    os.replace(tmp, path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def starts(a, b, size, stride):
    if b - a < size:
        raise ValueError(
            f"Region terlalu kecil untuk patch: [{a},{b}), patch {size}. Jangan kurangi buffer untuk mengejar skor; gunakan cakupan lebih luas atau rancangan split berbeda yang dicatat."
        )
    return sorted(set(range(a, b - size + 1, stride)) | {b - size})


def coords(rect, size, stride):
    r0, r1, c0, c1 = rect
    return [
        (r, c)
        for r in starts(r0, r1, size, stride)
        for c in starts(c0, c1, size, stride)
    ]


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def sigmoid(x):
    from scipy.special import expit

    return expit(x)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def metric(y, p, threshold=0.5):
    y = np.asarray(y).astype(bool)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    if not len(y):
        raise ValueError("Evaluasi kosong")
    b = p >= threshold
    tp = int((y & b).sum())
    fp = int((~y & b).sum())
    fn = int((y & ~b).sum())
    tn = int((~y & ~b).sum())
    div = lambda a, b: float(a / b) if b else None
    conf = np.maximum(p, 1 - p)
    correct = (p >= 0.5) == y
    bins = []
    ece = 0.0
    for i in range(15):
        lo = 0.5 + i * 0.5 / 15
        hi = 0.5 + (i + 1) * 0.5 / 15
        m = (conf >= lo) & (conf <= hi if i == 14 else conf < hi)
        if m.any():
            acc = float(correct[m].mean())
            confidence = float(conf[m].mean())
            ece += float(m.mean()) * abs(acc - confidence)
            bins.append(
                {
                    "low": lo,
                    "high": hi,
                    "n": int(m.sum()),
                    "confidence": confidence,
                    "accuracy": acc,
                }
            )
    return {
        "n": len(y),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "positive_fraction": float(y.mean()),
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "specificity": div(tn, tn + fp),
        "dice": div(2 * tp, 2 * tp + fp + fn),
        "iou": div(tp, tp + fp + fn),
        "accuracy": float((b == y).mean()),
        "balanced_accuracy": (
            float((tp / (tp + fn) + tn / (tn + fp)) / 2)
            if (tp + fn) * (tn + fp)
            else None
        ),
        "mcc": (
            float(
                (tp * tn - fp * fn)
                / np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
            )
            if (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
            else None
        ),
        "nll": float(-np.mean(y * np.log(p) + (~y) * np.log1p(-p))),
        "brier": float(np.mean((p - y) ** 2)),
        "ece_confidence_15_bins": ece,
        "high_confidence_wrong": int(((conf >= 0.95) & ~correct).sum()),
        "high_confidence_wrong_fraction_all": float(((conf >= 0.95) & ~correct).mean()),
        "threshold": float(threshold),
        "reliability_bins": bins,
    }


def temperature(y, p):
    from scipy.optimize import minimize_scalar

    l = logit(p).astype(float)
    y = np.asarray(y, dtype=float)

    def nll(t):
        return float(np.mean(np.logaddexp(0, l / t) - y * l / t))

    q = minimize_scalar(nll, bounds=(0.25, 10), method="bounded")
    t = float(q.x) if q.success and nll(q.x) < nll(1) else 1.0
    return t, {
        "temperature": t,
        "validation_nll_before": nll(1),
        "validation_nll_after": nll(t),
        "bounds": [0.25, 10],
        "fit_on": "validation only",
        "at_bound": t < 0.26 or t > 9.99,
    }


def threshold_from_val(y, p, tune=False):
    if not tune:
        return 0.5
    scores = [(metric(y, p, t)["dice"] or 0, t) for t in np.linspace(0.1, 0.9, 33)]
    return float(max(scores, key=lambda q: (q[0], -abs(q[1] - 0.5)))[1])
