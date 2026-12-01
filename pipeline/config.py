"""
config.py
=========
Konfigurasi Terpusat (Single Source of Truth) untuk Pipeline Tugas Akhir:
Klasifikasi dan Identifikasi Spasial Padi Rojolele Srinuk Menggunakan
Agro-Phenological Time-Weighted Dynamic Time Warping (Agro-TWDTW).

Seluruh path diselesaikan relatif terhadap direktori modul `PROGRAM_FINAL/`
sehingga program dapat dieksekusi secara mandiri (self-contained & portable)
dari direktori kerja (working directory) maupun mesin mana pun.
"""

import os
import sys
from pathlib import Path


# =============================================================================
# 1. DIREKTORI UTAMA & STRUKTUR PATH PORTABEL
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
PIPELINE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_SPATIAL_DIR = DATA_DIR / "spatial"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINT_DIR = DATA_PROCESSED_DIR / "checkpoints_full_delanggu"

WEBAPP_DIR = BASE_DIR / "webapp"
WEBAPP_PAYLOAD_JSON = WEBAPP_DIR / "data" / "srinuk_payload.json"

OUTPUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Berkas Data Mentah (Ground Truth & Batas Non-Sawah)
RAW_KLATEN_DIR = DATA_RAW_DIR / "Data Dikasih" / "Klaten"
RAW_SALATIGA_DIR = DATA_RAW_DIR / "Data Dikasih" / "Salatiga"
RAW_DELANGGU_TUNED = DATA_RAW_DIR / "delanggu_geojson_tuned.geojson"
RAW_NON_SAWAH = DATA_RAW_DIR / "non_sawah.geojson"

# Berkas Output Tahap 1 - 4 (Spasial & Deret Waktu)
SNIC_TUNING_CSV = OUTPUT_DIR / "snic_tuning_results_delanggu.csv"
CLUSTERS_OPTIMAL_GEOJSON = DATA_SPATIAL_DIR / "delanggu_snic_clusters_optimal.geojson"
GADM_KLATEN_GEOJSON = DATA_SPATIAL_DIR / "klaten_gadm_kecamatan.geojson"

UNIFIED_GT_GEOJSON = DATA_PROCESSED_DIR / "unified_ground_truth_all.geojson"
CLUSTERS_LABELED_GEOJSON = DATA_SPATIAL_DIR / "delanggu_snic_clusters_labeled.geojson"
CLUSTER_LABELS_CSV = DATA_PROCESSED_DIR / "cluster_labels_groundtruth.csv"

TS_FULL_LONG_CSV = DATA_PROCESSED_DIR / "timeseries_full_delanggu_2019_2026_long.csv"
TS_FULL_MATRIX_CSV = DATA_PROCESSED_DIR / "timeseries_full_delanggu_2019_2026_matrix.csv"
TS_GT_LONG_CSV = DATA_PROCESSED_DIR / "timeseries_long_delanggu_clusters.csv"

DATASET_CYCLES_CSV = DATA_PROCESSED_DIR / "dataset_crop_cycles.csv"
CACHE_EVI_2024_JSON = DATA_PROCESSED_DIR / "delanggu_clusters_evi_profiles_2024.json"
MULTIYEAR_CACHE_JSON = DATA_PROCESSED_DIR / "delanggu_multiyear_predictions_2019_2025.json"

# Berkas Output Tahap 5 - 8 (Model, Evaluasi, & WebGIS)
MODEL_BUNDLE_PATH = MODELS_DIR / "agro_twdtw_bundle.joblib"
STAGE1_EVAL_CSV = OUTPUT_DIR / "evaluasi_tahap1_sawah_vs_nonsawah.csv"
MODEL_COMPARISON_CSV = OUTPUT_DIR / "komparasi_performa_model_siklus.csv"
DIAGNOSTIC_EVAL_CSV = OUTPUT_DIR / "evaluasi_diagnostik_groupkfold_mk.csv"

PRED_GEOJSON = OUTPUT_DIR / "delanggu_predictions_2024_mk.geojson"
PRED_SUMMARY_CSV = OUTPUT_DIR / "delanggu_predictions_summary.csv"
MULTIYEAR_SUMMARY_CSV = OUTPUT_DIR / "delanggu_multiyear_summary_2019_2025.csv"
WEBGIS_HTML = OUTPUT_DIR / "webgis_srinuk_klaten.html"
WEBGIS_KLATEN_HTML = OUTPUT_DIR / "webgis_srinuk_klaten.html"


# =============================================================================
# 2. KONSTANTA GEE, PROYEKSI SPASIAL & SEGMENTASI SNIC
# =============================================================================
GEE_PROJECT_ID = os.environ.get("GEE_PROJECT_ID", "ardent-particle-480118-k7")
UTM_CRS = "EPSG:32749"   # UTM Zone 49S (Jawa Tengah / Klaten)
WGS84_CRS = "EPSG:4326"
SCALE = 10               # Resolusi target 10 meter (Sentinel-2)

# Batas Administrasi Resmi GADM 4.1
GADM_GEE_ASSET = "projects/ardent-particle-480118-k7/assets/gadm41_IDN_3"
GADM_KABUPATEN = "Klaten"
DEFAULT_KECAMATAN = "Delanggu"
DELANGGU_BBOX = (110.6676, -7.6553, 110.7101, -7.6101)

# Parameter Grid Search SNIC
SNIC_SIZE_LIST = [4, 5, 6, 7, 8, 9, 10]
SNIC_COMPACTNESS_LIST = [1, 5, 10, 25, 50, 100]
WEIGHT_VARIANCE = 0.3

# Rentang Ekstraksi Deret Waktu & Inferensi Multi-Tahun
TS_START_DATE = "2019-01-01"
TS_END_DATE = "2026-05-31"
TS_YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
MULTIYEAR_YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
DEFAULT_DISPLAY_YEAR = 2024


# =============================================================================
# 3. KONSTANTA FENOLOGI, KLASIFIKASI HIERARKIS & AGRONOMI
# =============================================================================
# Penghalusan & Segmentasi Siklus (Tahap 4)
SAVGOL_WINDOW = 9
SAVGOL_POLYORDER = 2
MIN_LOS_DAYS = 75
MAX_LOS_DAYS = 145
CURVE_POINTS = 20

# Tahap 1: Penyaringan Lahan Sawah Aktif vs Non-Sawah
STAGE1_MIN_AMPLITUDE = 0.18
STAGE1_MIN_PEAK_EVI = 0.38

# Tahap 2: Parameter Model Agro-TWDTW (Evaluasi 5-Fold CV pada Tahap 5)
DTW_RADIUS = 4
KNN_K = 5
W_SEASON = 2.0
W_LOS = 0.3
CV_N_SPLITS = 5
RANDOM_STATE = 42

# Parameter Kalibrasi Inferensi Spasial Single-Season MK 2024 (Tahap 7)
INFERENCE_K_TEMPLATES = 3
INFERENCE_MARGIN_SRINUK = 0.106

# Parameter Produktivitas & Ekonomi (SK Mentan & BPS Klaten)
SRINUK_YIELD_TON_HA = 7.5
SRINUK_RENDEMEN = 0.65
SRINUK_PRICE_IDR_KG = 20000

INPARI_YIELD_TON_HA = 6.8
INPARI_RENDEMEN = 0.64
INPARI_PRICE_IDR_KG = 14000

# Pengaturan Font Portabel Lintas OS (Windows, macOS, Linux)
MATPLOTLIB_FONT_SANS = ["Arial", "DejaVu Sans", "Liberation Sans", "sans-serif"]


# =============================================================================
# 4. FUNGSI UTILITAS BERSAMA
# =============================================================================
def configure_console_utf8() -> None:
    """Memastikan output terminal Windows mendukung encoding UTF-8 tanpa crash."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and getattr(stream, "encoding", "").lower() != "utf-8":
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def ensure_directories() -> None:
    """Membuat seluruh direktori data dan keluaran yang diperlukan pipeline."""
    for d in (
        DATA_RAW_DIR,
        DATA_SPATIAL_DIR,
        DATA_PROCESSED_DIR,
        CHECKPOINT_DIR,
        WEBAPP_PAYLOAD_JSON.parent,
        OUTPUT_DIR,
        MODELS_DIR,
        FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def get_optional_skripsi_gambar_dir():
    """
    Mengembalikan path folder `../SKRIPSI HAKIM/Gambar` hanya jika folder tersebut
    sudah ada pada struktur induk repositori skripsi; mengembalikan None jika dijalankan
    secara mandiri di luar repositori utama.
    """
    candidate = BASE_DIR.parent / "SKRIPSI HAKIM" / "Gambar"
    return candidate if candidate.is_dir() else None


def get_kecamatan_gadm_gdf(kecamatan: str = DEFAULT_KECAMATAN):
    """
    Mengembalikan GeoDataFrame (EPSG:4326) untuk satu kecamatan Kabupaten Klaten
    dari berkas lokal `GADM_KLATEN_GEOJSON`.
    """
    import geopandas as gpd

    if not GADM_KLATEN_GEOJSON.exists():
        raise FileNotFoundError(
            f"Berkas batas GADM '{GADM_KLATEN_GEOJSON}' tidak ditemukan."
        )
    gdf = gpd.read_file(GADM_KLATEN_GEOJSON)
    sub = gdf[gdf["NAME_3"].str.lower() == str(kecamatan).strip().lower()].copy()
    if sub.empty:
        available = sorted(gdf["NAME_3"].astype(str).tolist())
        raise ValueError(f"Kecamatan '{kecamatan}' tidak ditemukan di GADM Klaten: {available}")
    return sub.to_crs(WGS84_CRS).reset_index(drop=True)


def get_kecamatan_gee_roi(kecamatan: str = DEFAULT_KECAMATAN):
    """
    Mengembalikan ee.Geometry poligon batas resmi GADM 4.1 untuk kecamatan terpilih
    (mengikuti lekuk poligon administratif asli, bukan kotak bounding box).
    """
    import ee

    try:
        fc = (
            ee.FeatureCollection(GADM_GEE_ASSET)
            .filter(ee.Filter.eq("NAME_2", GADM_KABUPATEN))
            .filter(ee.Filter.eq("NAME_3", kecamatan))
        )
        if fc.size().getInfo() > 0:
            return fc.geometry()
    except Exception as exc:
        print(f"[WARN] Gagal mengambil aset GADM GEE ({exc}); fallback ke GeoJSON lokal.")

    sub = get_kecamatan_gadm_gdf(kecamatan)
    geom_json = sub.iloc[0].geometry.__geo_interface__
    return ee.Geometry(geom_json)
