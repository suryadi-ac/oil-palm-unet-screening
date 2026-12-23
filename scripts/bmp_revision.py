#!/usr/bin/env python3
"""Bounded revision of frozen BMP terrace alignments and points (CLI).

Wraps `src.bmp_revision.main`: same-level stitching across <= 8 m gaps, gap fill
of > 12 m residual cells, new 8.2 m points only on lines lacking points, the
residual partition and the TERBIT/KARANTINA gates.  Run with `--help` for the
options.  Inputs are read-only; every output goes to `--out`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bmp_revision import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
