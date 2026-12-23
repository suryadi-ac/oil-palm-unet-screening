# LiDAR Terrain Imagery — kode penelitian tesis

Pemetaan kandidat titik tanam kelapa sawit dari terrain turunan LiDAR, U-Net dan aturan BMP. Repositori ini berisi kode penelitian yang disesuaikan agar lokasi data dapat dikonfigurasi. Data survei dan bobot model tidak dipublikasikan.

## Alur utama penelitian

1. [Persiapan multiblok dan pelatihan](docs/multiblock.md): mulai dari DTM survei (0,5 m dalam eksperimen), poligon batas dan peruntukan. `scripts/multiblock.py` menyiapkan fitur, label dan tile; `scripts/balanced.py` menguji pembobotan kelas. U-Net memprediksi probabilitas kelas tanam menurut referensi peruntukan, bukan kelayakan agronomi.
2. [Validasi spasial](#menjalankan-validasi-spasial): bandingkan empat dan lima kanal, augmentasi rotasi dan Random Forest pada zona uji bergilir. Pilih ambang pada validasi, bukan pada data uji.
3. [Pembentukan kandidat](docs/bmp.md): `scripts/bmp_flat.py`, `scripts/bmp_terrace.py` dan `scripts/bmp_revision.py` menghasilkan titik datar (9,2 m) serta usulan jalur teras dengan jarak antartitik tanam 8,2 m. Geometri dibentuk oleh aturan deterministik, bukan langsung oleh U-Net. Jarak antarjalur 8–12 m adalah sasaran desain, bukan jaminan kepatuhan.
4. [Evaluasi](docs/comparison.md): `scripts/contribution_scoring.py` membaca probabilitas kandidat yang sudah dihitung untuk menilai tambahan penolakan setelah aturan, tanpa memakai peta sebagai penyaring saat inferensi. `scripts/compare_layout.py` membandingkan rancangan pada cakupan spasial yang sama. Format masukan setiap tahap dijelaskan terpisah; skrip evaluasi tidak menjalankan inferensi checkpoint secara otomatis.

Eksperimen awal LAS dan kisi 9 m di bawah merupakan jalur historis tersendiri. Jangan gunakan label tiruan atau konfigurasi resolusinya sebagai pengganti eksperimen multiblok.

## Cakupan metodologis

1. **Pipeline klasik** (`scripts/run_pipeline.py`)
   `check → preprocess → prepare → train → evaluate → candidates → report → pack`.
   - `preprocess`: LAS/LAZ → DTM + kanal terrain 5 kanal
     `[elevasi, slope, sin(aspect), cos(aspect), exposure]` (8 azimut × elevasi
     `[15, 30, 45, 60]`); exposure dibagi 32 dan bukan radiasi.
   - `prepare`: target label *rule-imitation* dari DTM sendiri (kemiringan
     ≤ `slope_max_deg` dan exposure ≥ persentil-25 sampel train), pemisahan
     train/val/test dengan zona guard, jendela patch 64/stride 32.
   - `train`: U-Net 5 kanal (`base_filters 64`), beberapa seed, BCE+Dice
     berbobot, mixed precision bila tersedia. `require_cuda: true` menolak
     fallback CPU kecuali `allow_cpu_for_test` (khusus uji sintetis).
   - `evaluate`: kalibrasi suhu pada validasi, ambang dari validasi, metrik
     pada test; label diakui sebagai *rule-imitation*, bukan kebenaran lapangan.
   - `candidates`: kandidat titik pada kisi segitiga 9 m dengan penyaring
     tepi/akses/tanah; keluaran untuk direview, bukan rekomendasi staking.
   - `report`, `pack`: laporan HTML, ringkasan, grafik, dan ZIP hasil.
2. **Validasi spasial terdaftar** (`src/revision_experiments.py`,
   `scripts/spatial_validation.py`)
   - 3 lipatan zona spasial berputar (timur–barat), guard ≥ 80 m di kedua sisi
     setiap batas peran; validasi dalam untuk pemilihan ambang dan checkpoint.
   - Kisi 27 run: `C4` (tanpa exposure) vs `C5` (dengan exposure) × 3 lipatan ×
     3 seed, ditambah 9 run `C4` dengan augmentasi rotasi 90° yang menjaga
     konsistensi aspek; AdamW, `lr 1e-4`, `weight_decay 1e-4`,
     `ReduceLROnPlateau(0.5, patience 4)`, maks. 60 epoch, patience 12,
     `base_filters 32`, patch 128, batch 16, loss BCE berimbang (`n_pos/n_neg`
     dari piksel TRAIN) + 0,5 Dice.
   - Pembanding RandomForest kontekstual (20 fitur radius 5/15/45 px) pada
     lipatan yang sama, dengan metrik yang dihitung pada 300 piksel per patch;
     `scripts/paired_rf_unet_audit.py` mengaudit selisih skor RF vs U-Net pada
     himpunan piksel identik dengan ambang beku dan bootstrap klaster patch.
   - Prasyarat pelatihan: readiness manifest dan dua flag terpisah
     (`--run-training --authorize-local`); tanpa flag, CLI hanya memeriksa kesiapan.
3. **Label peruntukan** (`src/targets.py`): pemetaan label rujukan
   `Areal Dapat Ditanam → 1`, `Areal Tidak Dapat Ditanam → 0`, lainnya → -1
   (tidak diketahui), dengan penanganan konflik.

## Struktur repositori

```
scripts/multiblock.py           # DTM, poligon, tile, pelatihan dan inferensi
scripts/balanced.py             # eksperimen pembobotan kelas
scripts/bmp_flat.py             # kisi datar
scripts/bmp_terrace.py          # jalur dan titik teras
scripts/bmp_revision.py         # penyambungan segmen dan pengisian celah
scripts/contribution_scoring.py # perbandingan aturan dengan model
scripts/compare_layout.py       # evaluasi terhadap rancangan ahli
src/bmp_common.py               # parameter dan geometri bersama
src/bmp_flat.py                 # penyaringan titik datar
src/bmp_terrace.py              # pembentukan jalur teras
src/bmp_revision.py             # revisi geometri
docs/*.md                       # panduan teknis berbahasa Inggris
scripts/run_pipeline.py         # CLI pipeline klasik + --workspace untuk uji sintetis
scripts/spatial_validation.py   # preflight + 27 run U-Net + 3 lipatan RF
scripts/paired_rf_unet_audit.py # audit pasangan RF vs U-Net pada piksel identik
src/common.py                   # hashing, JSON I/O, metrik, kalibrasi suhu
src/model.py                    # U-Net (GroupNorm) dan loss BCE+Dice
src/data.py                     # LAS → DTM, terrain, split, dataset
src/spatial.py                  # aturan label, kandidat, penyaring
src/train.py                    # pelatihan, evaluasi, preflight GPU
src/report.py                   # laporan, ringkasan, grafik, ZIP
src/terrain.py                  # kanal terrain 5 kanal
src/targets.py                  # target rujukan biner
src/revision_experiments.py     # protokol eksperimen spasial dan grid run
configs/default.example.json    # contoh konfigurasi utama
configs/control_small.json      # U-Net 16 filter (kontrol)
configs/spatial_bottom.json     # varian pembagian T_bottom
configs/independent_labels.example.json
input/README.md                 # di mana menaruh data
input/labels_provenance.example.json
tests/                          # uji unit + smoke test sintetis
conftest.py                     # menambahkan root repositori ke sys.path
```

## Lingkungan

Target Python 3.12 (versi yang dipakai saat eksperimen dijalankan).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`torch` dipakai dengan CUDA untuk run yang sesungguhnya. `pytest` hanya
untuk pengujian.

## Menjalankan pipeline klasik

Letakkan konfigurasi dan data di dalam satu workspace (direktori repositori
atau direktori lain lewat `--workspace`):

```bash
# 1. pemeriksaan awal: konfigurasi, perangkat, sumber data
python scripts/run_pipeline.py check --config configs/default.example.json

# 2. seluruh tahap (butuh input/data.las dan penanda koordinat yang benar)
python scripts/run_pipeline.py all --config configs/default.example.json

# tahap tunggal
python scripts/run_pipeline.py preprocess --config configs/default.example.json
```

`default.example.json` memakai `resolution 0.25`, `require_cuda: true`,
`epochs 100`, `seeds [42, 137, 2026]`. Ubah `run_name` per percobaan; run
yang sudah selesai menolak konfigurasi berbeda dengan nama yang sama.
Keluaran ditulis ke `<workspace>/outputs/<run_name>/` dan ZIP hasil ke
`<workspace>/deliverables/RESULT_<run_name>.zip`.

Untuk uji sintetis tanpa GPU, `tests/test_pipeline_smoke.py` membangun awan
titik sintetis dan menjalankan seluruh pipeline di direktori sementara.

## Menjalankan validasi spasial

Masukan yang dibutuhkan (tidak disertakan di repositori):

- direktori baseline berisi `tiles/` (tiap tile `y.npy`, `v.npy`, `f.npy`
  5 kanal) beserta `manifest.json` dan `grid.json` (CRS + transform raster);
- ZIP berisi shapefile rujukan tata guna lahan dan nama layer di dalamnya.

Variabel lingkungan yang dikenali: `THESIS_DATA_DIR`, `THESIS_BASE_DIR`,
`THESIS_WORK_DIR` (default `<repo>/outputs/spatial_validation`).

```bash
# preflight saja (default; tidak melatih apa pun)
python scripts/spatial_validation.py \
  --out outputs/spatial_validation/run_001 \
  --baseline-dir /path/ke/baseline \
  --landuse-zip /path/ke/rujukan_landuse.zip \
  --landuse-layer nama_layer.shp

# dengan pelatihan: hanya berjalan bila kedua flag diberikan
python scripts/spatial_validation.py \
  --out outputs/spatial_validation/run_002 \
  --baseline-dir /path/ke/baseline \
  --landuse-zip /path/ke/rujukan_landuse.zip --landuse-layer nama_layer.shp \
  --run-training --authorize-local
```

Flag lain yang tersedia: `--resume` (memakai ulang konteks preflight yang
sudah ada), `--limit-runs N`, `--only-runs <run_id ...>`, `--no-neural`,
`--no-rf`, `--n-per-class N`.

API Python langsung:

```python
from src import revision_experiments as rx

manifest = rx.preflight(
    out_dir="outputs/spatial_validation/run_001",
    baseline_dir="/path/ke/baseline",
    landuse_zip="/path/ke/rujukan_landuse.zip",
    landuse_layer="nama_layer.shp",
    write=True, pipeline_verified=True, full_hashes=False,
    authorized=False,
)
```

Audit pasangan RF vs U-Net setelah namespace eksperimen ada:

```bash
python scripts/paired_rf_unet_audit.py \
  --experiment outputs/spatial_validation/run_002 \
  --out outputs/spatial_validation/audit_001
```

## Pengujian

```bash
PYTHONPATH=. pytest -q
```

Cakupan: uji multiblok, desain BMP, perbandingan rancangan, kontribusi model, uji geometris lipatan/guard, dukungan piksel, ambang
beku, augmentasi rot90, gerbang peluncuran, pelatihan 1 epoch U-Net kecil
(C4/C5), tiga lipatan RandomForest sintetis, uji terrain/target/loss, audit
RF vs U-Net, dan smoke test sintetis seluruh pipeline klasik. Semua uji
berjalan tanpa data survei; uji yang memerlukan CUDA ditandai skip bila
tidak tersedia.

## Batasan ilmiah

- Label pada jalur historis (`rule_imitation`) diturunkan dari DTM yang sama, sehingga skor
  model mengukur **peniruan aturan**, bukan akurasi kebenaran lapangan.
  Mode `independent_human` memerlukan label terpisah dengan catatan provenance.
- Objek rujukan yang sama dapat muncul pada peran yang berbeda di lipatan
  berbeda; hasil bukan bukti generalisasi *unseen-object*.
- Lipatan adalah zona spasial berputar di satu situs survei dengan satu
  rujukan tata guna lahan; hasil tidak dapat dipindahkan ke situs lain.
- Guard 80 m membatasi penyebaran spasial antar peran; angka performa berlaku
  untuk rezim guard tersebut.
- Exposure `E*` adalah proksi geometris, bukan radiasi; nilai mentahnya tidak
  disamakan dengan SEI* yang dinormalisasi terhadap maksimum.
- Augmentasi rot90 hanya mengubah posisi piksel dan kanal aspek secara
  konsisten; `rotation_fixture_report()` memverifikasi konsistensi ini dan
  batasannya dicatat di readiness manifest.
- Pembanding RF dievaluasi pada sampel 300 piksel per patch; skor itu tidak
  dapat dibandingkan langsung dengan U-Net yang dievaluasi pada seluruh piksel
  sah. Gunakan `scripts/paired_rf_unet_audit.py` untuk perbandingan pada
  himpunan piksel yang sama.
- Angka pada readiness manifest bersifat diagnostik kesiapan, bukan klaim
  hasil. Tidak ada validasi lapangan, akses jalan, posisi bibir teras, atau
  analisis cut/fill di repositori ini.

## Yang sengaja tidak disertakan

- Data survei, DTM asli, poligon rujukan, label, bobot model, keluaran
  eksperimen, log, dan berkas ZIP hasil.
- Lembar kerja internal, rancangan ahli, dokumen tesis, konfigurasi mesin dan berkas dari proyek lain.

## Ketentuan penggunaan

Repositori ini mendokumentasikan kode penelitian tesis. Belum ada lisensi sumber terbuka yang diberikan. Untuk penggunaan di luar hak yang sudah diberikan oleh hukum atau ketentuan GitHub, mintalah izin pemegang hak cipta.
