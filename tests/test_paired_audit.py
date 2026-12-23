import numpy as np
from scripts import paired_rf_unet_audit as audit


def test_scores_on_a_small_confusion():
    cm = np.array([[8, 1], [2, 5]], dtype="int64")  # tn, fp, fn, tp
    s = audit.scores(cm)
    assert s["n"] == 16 and s["tp"] == 5 and s["fp"] == 1
    assert abs(s["dice"] - 2 * 5 / (2 * 5 + 1 + 2)) < 1e-12
    assert abs(s["macro_dice"] - (s["dice"] + s["dice_negative"]) / 2) < 1e-12
    assert s["iou"] == s["tp"] / (s["tp"] + s["fp"] + s["fn"])


def test_per_patch_counts_sum_to_the_global_confusion():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=600)
    p = rng.random(600)
    pid = rng.integers(0, 7, size=600)
    counts = audit.per_patch_cm(y, p, 0.5, pid)
    assert counts.shape == (7, 4)
    tp, fp, fn, tn = counts.sum(axis=0)
    ref = audit.cm_of(y, p, 0.5)
    assert (tn, fp, fn, tp) == (int(ref[0, 0]), int(ref[0, 1]), int(ref[1, 0]), int(ref[1, 1]))


def test_bootstrap_interval_brackets_no_difference():
    rng = np.random.default_rng(1)
    cm = rng.integers(1, 20, size=(50, 4))
    same = audit.boot_ci(cm, cm, reps=50)
    assert same["mean"] == 0.0 and same["lo"] <= 0.0 <= same["hi"]


def test_macro_from_counts_is_nan_safe():
    counts = np.array([[0, 0, 0, 0], [1, 1, 1, 0]], dtype="int64")
    out = audit.macro_from_counts(counts)
    assert np.isnan(out[0]) and np.isfinite(out[1])


def test_cli_requires_experiment_and_out():
    import pytest

    with pytest.raises(SystemExit):
        audit.main([])
