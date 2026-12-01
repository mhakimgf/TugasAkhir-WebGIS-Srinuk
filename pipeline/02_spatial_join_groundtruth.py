"""
02_spatial_join_groundtruth.py
==============================
Modul Penyatuan Dataset Ground Truth (Survei Lapangan BPS/DKPP & Referensi Dosen)
serta Pelabelan Spasial Klaster Superpixel SNIC Berbobot Tumpang Tindih.

Mendukung Arsitektur Klasifikasi Berjenjang Dua Tahap:
- Tahap 1: Lahan Sawah Aktif vs Non-Sawah (`data/raw/non_sawah.geojson`)
- Tahap 2: Varietas Padi Spesifik (Rojolele Srinuk vs Inpari 32 / Membramo)
"""

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

import config

config.configure_console_utf8()


def load_and_standardize_ground_truth():
    """
    Membaca seluruh berkas GeoJSON ground truth lokal (Klaten, Salatiga,
    Delanggu terkalibrasi, dan poligon Non-Sawah) lalu menstandardisasi skema atributnya.
    """
    print("[INFO] Menyatukan seluruh dataset ground truth lapangan & referensi...")
    gdfs = []

    # 1. Dataset Klaten (13 file GeoJSON)
    klaten_files = sorted(config.RAW_KLATEN_DIR.glob("*.geojson"))
    for fpath in klaten_files:
        try:
            fname = fpath.name.lower()
            gdf = gpd.read_file(fpath)

            if "srinuk" in fname or "srinunuk" in fname:
                variety = "Rojolele Srinuk"
            elif "membramo" in fname:
                variety = "Membramo"
            elif "mapan" in fname:
                variety = "Mapan"
            elif "inpari" in fname or "_32_" in fname or "_33_" in fname:
                variety = "Inpari 32"
            else:
                variety = "Other Sawah"

            age_str = "unknown"
            for token in ["1 minggu", "1,5 bulan", "2 bulan", "2,5 bulan", "3 bulan", "3,5 bulan", "1 bulan"]:
                if token in fname:
                    age_str = token
                    break

            gdf["varietas"] = variety
            gdf["kelas_sawah"] = "sawah"
            gdf["usia_fase"] = age_str
            gdf["lokasi"] = "Klaten"
            gdf["source_file"] = fpath.name
            gdfs.append(gdf[["varietas", "kelas_sawah", "usia_fase", "lokasi", "source_file", "geometry"]])
        except Exception as exc:
            print(f"[WARN] Gagal membaca {fpath}: {exc}")

    # 2. Dataset Salatiga (7 file GeoJSON)
    salatiga_files = sorted(config.RAW_SALATIGA_DIR.glob("*.geojson"))
    for fpath in salatiga_files:
        try:
            gdf = gpd.read_file(fpath)
            gdf["varietas"] = "Inpari 32"
            gdf["kelas_sawah"] = "sawah"
            gdf["usia_fase"] = "2-3 bulan"
            gdf["lokasi"] = "Salatiga"
            gdf["source_file"] = fpath.name
            gdfs.append(gdf[["varietas", "kelas_sawah", "usia_fase", "lokasi", "source_file", "geometry"]])
        except Exception as exc:
            print(f"[WARN] Gagal membaca {fpath}: {exc}")

    # 3. Dataset Delanggu Tuned
    if config.RAW_DELANGGU_TUNED.exists():
        gdf_tuned = gpd.read_file(config.RAW_DELANGGU_TUNED)
        for _, row in gdf_tuned.iterrows():
            v_raw = str(row.get("variety", "")).lower()
            v_clean = "Rojolele Srinuk" if "srinuk" in v_raw else ("Inpari 32" if "inpari" in v_raw else "Sawah")
            sub_gdf = gpd.GeoDataFrame(
                [{
                    "varietas": v_clean,
                    "kelas_sawah": "sawah",
                    "usia_fase": "terkalibrasi",
                    "lokasi": "Delanggu",
                    "source_file": config.RAW_DELANGGU_TUNED.name,
                    "geometry": row.geometry,
                }],
                crs=gdf_tuned.crs,
            )
            gdfs.append(sub_gdf)

    # 4. Dataset Non-Sawah (Pemukiman/Urban/Jalan)
    if config.RAW_NON_SAWAH.exists():
        gdf_nonsawah = gpd.read_file(config.RAW_NON_SAWAH)
        gdf_nonsawah["varietas"] = "non-sawah"
        gdf_nonsawah["kelas_sawah"] = "non-sawah"
        gdf_nonsawah["usia_fase"] = "non-tanaman"
        gdf_nonsawah["lokasi"] = "Delanggu"
        gdf_nonsawah["source_file"] = config.RAW_NON_SAWAH.name
        gdfs.append(gdf_nonsawah[["varietas", "kelas_sawah", "usia_fase", "lokasi", "source_file", "geometry"]])

    if not gdfs:
        raise FileNotFoundError(f"Tidak ada berkas ground truth yang ditemukan di '{config.DATA_RAW_DIR}'.")

    unified = pd.concat(gdfs, ignore_index=True)
    unified_gdf = gpd.GeoDataFrame(unified, crs=config.WGS84_CRS)

    config.UNIFIED_GT_GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    unified_gdf.to_file(config.UNIFIED_GT_GEOJSON, driver="GeoJSON")
    print(f"[SUKSES] Ground Truth Terpadu disimpan: '{config.UNIFIED_GT_GEOJSON}' ({len(unified_gdf)} fitur).")
    print(unified_gdf[["kelas_sawah", "varietas"]].value_counts())
    return unified_gdf


def run_spatial_join_labeling(clusters_path=config.CLUSTERS_OPTIMAL_GEOJSON):
    """
    Melakukan Spatial Join Overlay berbobot overlap ratio antara poligon klaster
    superpixel SNIC optimal dengan poligon ground truth terpadu.
    """
    print("=================================================================")
    print(" [TAHAP 2] SPATIAL JOIN & PELABELAN KLASTER SNIC BERBOBOT OVERLAP")
    print("=================================================================")

    clusters_path = Path(clusters_path)
    if not clusters_path.exists():
        raise FileNotFoundError(
            f"Berkas klaster optimal '{clusters_path}' tidak ditemukan. "
            "Jalankan Tahap 01 terlebih dahulu."
        )

    print(f"[INFO] Membaca klaster SNIC dari: '{clusters_path}'...")
    gdf_clusters = gpd.read_file(clusters_path)

    unified_gt = load_and_standardize_ground_truth()

    # Transformasi ke proyeksi metrik UTM Zone 49S (EPSG:32749) agar luas akurat (m²)
    clusters_utm = gdf_clusters.to_crs(config.UTM_CRS).copy()
    gt_utm = unified_gt.to_crs(config.UTM_CRS).copy()

    gt_exploded = gt_utm.explode(index_parts=False).reset_index(drop=True)
    clusters_utm["cluster_area"] = clusters_utm.geometry.area

    print("[INFO] Melakukan operasi irisan spasial (geometric overlay intersection)...")
    intersection = gpd.overlay(
        clusters_utm[["cluster_id", "cluster_area", "geometry"]],
        gt_exploded[["kelas_sawah", "varietas", "usia_fase", "source_file", "geometry"]],
        how="intersection",
    )
    intersection["overlap_area"] = intersection.geometry.area

    agg = (
        intersection.groupby(["cluster_id", "cluster_area", "kelas_sawah", "varietas", "usia_fase"])["overlap_area"]
        .sum()
        .reset_index()
    )
    agg["overlap_ratio"] = agg["overlap_area"] / agg["cluster_area"]

    # 1. Klaster Sawah (ambang batas toleransi petak kecil >= 2%)
    sawah_matches = agg[(agg["kelas_sawah"] == "sawah") & (agg["overlap_ratio"] >= 0.02)].copy()
    sawah_matches = sawah_matches.sort_values(by=["cluster_id", "overlap_area"], ascending=[True, False])
    sawah_unique = sawah_matches.drop_duplicates(subset=["cluster_id"], keep="first").copy()

    # 2. Klaster Non-Sawah (ambang batas >= 15%, disampel seimbang 30 klaster)
    nonsawah_matches = agg[(agg["kelas_sawah"] == "non-sawah") & (agg["overlap_ratio"] >= 0.15)].copy()
    nonsawah_matches = nonsawah_matches.sort_values(by=["cluster_id", "overlap_area"], ascending=[True, False])
    nonsawah_unique = nonsawah_matches.drop_duplicates(subset=["cluster_id"], keep="first").copy()
    nonsawah_sample = nonsawah_unique.sample(n=min(30, len(nonsawah_unique)), random_state=config.RANDOM_STATE)

    valid_unique = pd.concat([sawah_unique, nonsawah_sample], ignore_index=True)

    print(f"[INFO] Ditemukan {len(valid_unique)} klaster berlabel:")
    print(valid_unique[["kelas_sawah", "varietas"]].value_counts())

    labeled_gdf = gdf_clusters.copy()
    labeled_gdf = labeled_gdf.merge(
        valid_unique[["cluster_id", "kelas_sawah", "varietas", "usia_fase", "overlap_ratio"]],
        on="cluster_id",
        how="left",
    )

    labeled_gdf["kelas_sawah"] = labeled_gdf["kelas_sawah"].fillna("unlabeled")
    labeled_gdf["varietas"] = labeled_gdf["varietas"].fillna("unlabeled")
    labeled_gdf["overlap_ratio"] = labeled_gdf["overlap_ratio"].fillna(0.0)
    labeled_gdf["is_ground_truth"] = labeled_gdf["kelas_sawah"] != "unlabeled"

    labeled_utm = labeled_gdf.to_crs(config.UTM_CRS)
    labeled_gdf["area_m2"] = labeled_utm.geometry.area
    labeled_gdf["area_ha"] = labeled_gdf["area_m2"] / 10000.0

    config.CLUSTERS_LABELED_GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    config.CLUSTER_LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)

    labeled_gdf.to_file(config.CLUSTERS_LABELED_GEOJSON, driver="GeoJSON")

    gt_df = labeled_gdf[labeled_gdf["is_ground_truth"]][
        ["cluster_id", "kelas_sawah", "varietas", "usia_fase", "overlap_ratio", "area_m2", "area_ha"]
    ].copy()
    gt_df.to_csv(config.CLUSTER_LABELS_CSV, index=False)

    print("=================================================================")
    print(f"[SUKSES] Klaster berlabel disimpan : '{config.CLUSTERS_LABELED_GEOJSON}'")
    print(f"[SUKSES] Tabel ground truth CSV    : '{config.CLUSTER_LABELS_CSV}' ({len(gt_df)} klaster)")
    print("=================================================================")
    return labeled_gdf, gt_df


def main():
    config.ensure_directories()
    run_spatial_join_labeling()


if __name__ == "__main__":
    main()
