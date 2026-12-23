# Input data

The repository ships no survey data. Put the files here (or point `input_file` at
another path) before running `scripts/run_pipeline.py`:

| File | Purpose |
| --- | --- |
| `data.las` | Survey LiDAR point cloud (ground points must be classified, default class 2). `.laz`/`.copc.laz` also work. |
| `labels_reviewed.tif` | Only when `label_mode` is `independent_human`: the independent reference label raster. |
| `labels_provenance.json` | Provenance record for the independent labels (see `labels_provenance.example.json`). |

Rules labels (the default `rule_imitation` mode) are derived from the DTM itself, so
no label file is needed for the main experiment.  Ground-truth reference polygons are
only used by the spatial-validation stage (`scripts/spatial_validation.py`), which
takes their location on the command line or from `THESIS_DATA_DIR`.
