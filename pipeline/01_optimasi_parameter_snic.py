"""
01_optimasi_parameter_snic.py
=============================
Modul Penentuan Parameter SNIC (Simple Non-Iterative Clustering) Optimal
Program Studi Teknik Informatika FTIS UNPAR
Penulis: Muhammad Hakim Ghifari (NPM: 6182201096)

DESKRIPSI MODUL:
----------------
Modul ini mencari pasangan parameter optimal untuk algoritma segmentasi citra
SNIC (Simple Non-Iterative Clustering) pada Google Earth Engine (GEE) dengan
fungsi biaya multi-objektif berbobot:
    Score = w * Mean_Var_norm + (1 - w) * Clusters_norm   (w = 0.3)

MODE EKSEKUSI:
- Mode Default (Offline / Cache): Jika `outputs/snic_tuning_results_delanggu.csv`
  dan `data/spatial/delanggu_snic_clusters_optimal.geojson` sudah tersedia,
  modul memuat dan memverifikasi hasil tanpa memerlukan koneksi GEE.
- Mode Live GEE (`--force-gee`): Mengeksekusi ulang grid search 42 kombinasi
  parameter SNIC secara langsung ke server Google Earth Engine.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

import config

config.configure_console_utf8()


def initialize_gee(project_id=config.GEE_PROJECT_ID):
    """Menginisialisasi koneksi ke server Google Earth Engine."""
    import ee

    try:
        ee.Initialize(project=project_id)
        print(f"[OK] GEE terhubung dengan Google Cloud Project: {project_id}")
    except Exception as exc:
        print(f"[WARN] Inisialisasi spesifik project gagal ({exc}), menggunakan autentikasi default...")
        ee.Initialize()
        print("[OK] GEE terinisialisasi secara default.")


def build_analysis_roi(kecamatan=config.DEFAULT_KECAMATAN):
    """Membangun ROI batas administratif resmi GADM 4.1 sesuai poligon kecamatan terpilih."""
    roi = config.get_kecamatan_gee_roi(kecamatan)
    print(f"[INFO] Batas ROI Spasial GADM Kecamatan '{kecamatan}' berhasil dibangun (mengikuti poligon resmi).")
    return roi


def get_snic_input_image(roi):
    """Menyiapkan citra komposit 5-kanal Sentinel-2 (B4, B3, B2, NDVI, EVI) bebas awan."""
    import ee

    print("[INFO] Mengambil citra Sentinel-2 bersih awan (2020-08-21) untuk segmentasi SNIC...", flush=True)
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate("2020-05-01", "2020-09-30")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 2))
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )
    chosen_img = s2.first()

    nir = chosen_img.select("B8").divide(10000.0)
    red = chosen_img.select("B4").divide(10000.0)
    blue = chosen_img.select("B2").divide(10000.0)

    evi = (
        nir.subtract(red)
        .multiply(2.5)
        .divide(nir.add(red.multiply(6.0)).subtract(blue.multiply(7.5)).add(1.0))
        .rename("evi")
        .clamp(-1.0, 1.0)
        .toFloat()
    )
    ndvi = chosen_img.normalizedDifference(["B8", "B4"]).rename("ndvi").clamp(-1.0, 1.0).toFloat()

    utm_proj = ee.Projection(config.UTM_CRS)
    input_snic = (
        chosen_img.select(["B4", "B3", "B2"])
        .addBands([ndvi, evi])
        .clip(roi)
        .setDefaultProjection(crs=utm_proj, scale=config.SCALE)
    )

    date_str = ee.Date(chosen_img.get("system:time_start")).format("YYYY-MM-dd").getInfo()
    print(f"[INFO] Citra SNIC terpilih: Sentinel-2 akuisisi {date_str} (resolusi {config.SCALE}m, CRS {config.UTM_CRS}).", flush=True)
    return input_snic


def run_snic_single(input_snic, roi, size, compactness, connectivity=8):
    """Menjalankan segmentasi SNIC tunggal pada server GEE dan mengembalikan metrik + poligon."""
    import ee

    snic = ee.Algorithms.Image.Segmentation.SNIC(
        image=input_snic,
        size=size,
        compactness=compactness,
        connectivity=connectivity,
        neighborhoodSize=2 * size,
    )
    clusters = snic.select("clusters").clip(roi)

    vectors = clusters.reduceToVectors(
        geometry=roi,
        crs=ee.Projection(config.UTM_CRS),
        geometryType="polygon",
        scale=config.SCALE,
        eightConnected=True,
        maxPixels=1e9,
        labelProperty="cluster_id",
    )

    variance_clusters = input_snic.select("evi").reduceRegions(
        collection=vectors.select(["cluster_id"]),
        reducer=ee.Reducer.variance(),
        scale=config.SCALE,
        crs=config.UTM_CRS,
    )

    metrics = ee.Dictionary({
        "variance_mean": variance_clusters.aggregate_mean("variance"),
        "cluster_count": vectors.size(),
    })
    return metrics, vectors


def execute_parameter_tuning(
    input_snic,
    roi,
    kecamatan=config.DEFAULT_KECAMATAN,
    size_list=config.SNIC_SIZE_LIST,
    compactness_list=config.SNIC_COMPACTNESS_LIST,
):
    """Menjalankan grid search 42 kombinasi parameter SNIC dan mengekspor poligon terbaik."""
    import geemap

    print("=================================================================")
    print(" [TAHAP 1] GRID SEARCH & EVALUASI PARAMETER OPTIMAL SNIC")
    print("=================================================================")
    print(f" • Ruang Grid Size        : {size_list}")
    print(f" • Ruang Grid Compactness : {compactness_list}")
    print(f" • Total Pasangan Uji     : {len(size_list) * len(compactness_list)} percobaan")
    print("-----------------------------------------------------------------")

    results = []
    total_iter = len(size_list) * len(compactness_list)
    idx = 0
    t_start = time.time()

    for size in size_list:
        for comp in compactness_list:
            idx += 1
            t0 = time.time()
            try:
                metrics, _ = run_snic_single(input_snic, roi, size, comp)
                metrics_dict = metrics.getInfo()
                v_mean_val = float(metrics_dict["variance_mean"])
                n_clusters_val = int(metrics_dict["cluster_count"])
                dt = time.time() - t0
                print(
                    f"[{idx:02d}/{total_iter:02d}] size={size:2d} | compactness={comp:3d} => "
                    f"Variance Mean: {v_mean_val:.6f} | Clusters: {n_clusters_val:5d} ({dt:.2f}s)",
                    flush=True,
                )
                results.append({
                    "size": size,
                    "compactness": comp,
                    "variance_mean": v_mean_val,
                    "clusters": n_clusters_val,
                })
            except Exception as exc:
                print(f"[{idx:02d}/{total_iter:02d}] ERROR pada size={size}, comp={comp}: {exc}", flush=True)

    df = pd.DataFrame(results)
    v_min, v_max = df["variance_mean"].min(), df["variance_mean"].max()
    c_min, c_max = df["clusters"].min(), df["clusters"].max()

    df["variance_norm"] = (df["variance_mean"] - v_min) / (v_max - v_min) if v_max != v_min else 0.0
    df["clusters_norm"] = (df["clusters"] - c_min) / (c_max - c_min) if c_max != c_min else 0.0
    df["score"] = (config.WEIGHT_VARIANCE * df["variance_norm"]) + (
        (1.0 - config.WEIGHT_VARIANCE) * df["clusters_norm"]
    )

    df_sorted = df.sort_values(by="score", ascending=True).reset_index(drop=True)
    config.SNIC_TUNING_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_sorted.to_csv(config.SNIC_TUNING_CSV, index=False)

    best_row = df_sorted.iloc[0]
    total_time = time.time() - t_start

    print("=================================================================", flush=True)
    print(f"[SELESAI] Grid search selesai dalam {total_time:.1f} detik.", flush=True)
    print(f" • Optimal Size          : {int(best_row['size'])}", flush=True)
    print(f" • Optimal Compactness   : {int(best_row['compactness'])}", flush=True)
    print(f" • Variance Mean         : {best_row['variance_mean']:.6f}", flush=True)
    print(f" • Total Poligon Klaster : {int(best_row['clusters'])}", flush=True)
    print(f" • Multi-Objective Score : {best_row['score']:.6f}", flush=True)
    print(f"[SIMPAN] Tabel hasil disimpan: '{config.SNIC_TUNING_CSV}'", flush=True)

    print("\nTop 5 Parameter Terbaik:", flush=True)
    print(df_sorted.head(5)[["size", "compactness", "variance_mean", "clusters", "score"]].to_string(index=False), flush=True)

    _, best_vectors = run_snic_single(input_snic, roi, int(best_row["size"]), int(best_row["compactness"]))
    config.CLUSTERS_OPTIMAL_GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    try:
        gdf = geemap.ee_to_gdf(best_vectors)
    except Exception:
        fc_dict = best_vectors.getInfo()
        gdf = gpd.GeoDataFrame.from_features(fc_dict["features"], crs=config.WGS84_CRS)

    gdf["cluster_id"] = gdf["cluster_id"].astype(int)
    gdf = gdf.dissolve(by="cluster_id", as_index=False)
    gadm_kec = config.get_kecamatan_gadm_gdf(kecamatan)
    gdf = gpd.clip(gdf.to_crs(config.WGS84_CRS), gadm_kec)

    gdf_utm = gdf.to_crs(config.UTM_CRS)
    gdf["area_m2"] = gdf_utm.geometry.area
    gdf = gdf[gdf["area_m2"] >= 100.0].copy().reset_index(drop=True)
    gdf["area_ha"] = gdf["area_m2"] / 10000.0
    if len(gdf) == 0:
        raise RuntimeError(f"Tidak ada klaster valid yang dihasilkan untuk Kecamatan '{kecamatan}'.")

    gadm_ha = float(gadm_kec.to_crs(config.UTM_CRS).geometry.area.sum() / 10000.0)
    gdf.to_file(config.CLUSTERS_OPTIMAL_GEOJSON, driver="GeoJSON")
    print(
        f"[SUKSES] {len(gdf)} klaster optimal ({gdf['area_ha'].sum():.2f} Ha vs GADM {gadm_ha:.2f} Ha) "
        f"diekspor ke: '{config.CLUSTERS_OPTIMAL_GEOJSON}'"
    )
    return df_sorted, best_row


def verify_cached_outputs():
    """Memuat dan memverifikasi hasil optimasi SNIC dari cache lokal (mode offline)."""
    print("=================================================================")
    print(" [TAHAP 1] VERIFIKASI HASIL OPTIMASI SNIC (MODE CACHE OFFLINE)")
    print("=================================================================")
    df_sorted = pd.read_csv(config.SNIC_TUNING_CSV).sort_values(by="score", ascending=True).reset_index(drop=True)
    best_row = df_sorted.iloc[0]
    gdf = gpd.read_file(config.CLUSTERS_OPTIMAL_GEOJSON)

    print(f"[CACHE] Tabel grid search : '{config.SNIC_TUNING_CSV}' ({len(df_sorted)} kombinasi)")
    print(f"[CACHE] Poligon klaster   : '{config.CLUSTERS_OPTIMAL_GEOJSON}' ({len(gdf):,} klaster)")
    print(f" • Optimal Size          : {int(best_row['size'])}")
    print(f" • Optimal Compactness   : {int(best_row['compactness'])}")
    print(f" • Variance Mean         : {best_row['variance_mean']:.6f}")
    print(f" • Multi-Objective Score : {best_row['score']:.6f}")
    print("\nTop 5 Parameter Terbaik:")
    print(df_sorted.head(5)[["size", "compactness", "variance_mean", "clusters", "score"]].to_string(index=False))
    print("=================================================================")
    print("[INFO] Gunakan flag `--force-gee` jika ingin mengeksekusi ulang ke server GEE.")


def main(force_gee=False, kecamatan=config.DEFAULT_KECAMATAN):
    config.ensure_directories()
    if (
        not force_gee
        and config.SNIC_TUNING_CSV.exists()
        and config.CLUSTERS_OPTIMAL_GEOJSON.exists()
    ):
        verify_cached_outputs()
        return

    initialize_gee()
    roi = build_analysis_roi(kecamatan=kecamatan)
    input_snic = get_snic_input_image(roi)
    execute_parameter_tuning(input_snic, roi, kecamatan=kecamatan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tahap 1: Optimasi Parameter SNIC Berbasis Poligon GADM")
    parser.add_argument("--kecamatan", type=str, default=config.DEFAULT_KECAMATAN, help="Nama kecamatan GADM Klaten (default: Delanggu).")
    parser.add_argument("--force-gee", action="store_true", help="Jalankan ulang grid search ke Google Earth Engine.")
    args = parser.parse_args()
    main(force_gee=args.force_gee, kecamatan=args.kecamatan)
