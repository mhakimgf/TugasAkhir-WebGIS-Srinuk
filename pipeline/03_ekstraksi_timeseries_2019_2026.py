"""
03_ekstraksi_timeseries_2019_2026.py
====================================
Modul Ekstraksi Deret Waktu Murni (Pure Non-Composite) Multi-Sensor (2019 - 2026)
untuk Seluruh 2.530 Klaster Superpixel SNIC Se-Kecamatan Delanggu.

KELUARAN MODUL:
1. `data/processed/timeseries_full_delanggu_2019_2026_long.csv`   (807.070 baris murni)
2. `data/processed/timeseries_full_delanggu_2019_2026_matrix.csv` (Matriks EVI zero-NaN)
3. `data/processed/timeseries_long_delanggu_clusters.csv`         (Subset 49 klaster GT untuk Tahap 4)

MODE EKSEKUSI:
- Mode Default (Offline / Cache): Jika file deret waktu penuh sudah ada, memvalidasi
  skema serta memastikan `timeseries_long_delanggu_clusters.csv` sinkron dengan
  `cluster_labels_groundtruth.csv` tanpa memerlukan koneksi GEE.
- Mode Live GEE (`--force-gee`): Mengekstrak ulang citra Sentinel-2 + Landsat 7/8/9
  lintas tahun dari Google Earth Engine API.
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
    """Menginisialisasi koneksi ke Google Earth Engine API."""
    import ee

    try:
        ee.Initialize(project=project_id)
        print(f"[OK] GEE terinisialisasi dengan Project ID: {project_id}")
    except Exception:
        ee.Initialize()
        print("[OK] GEE terinisialisasi secara default.")


def resample_bicubic_10m(image):
    """Resampling spasial bikubik Landsat (30m -> 10m grid) agar selaras dengan Sentinel-2."""
    import ee

    img = ee.Image(image)
    return img.resample("bicubic").copyProperties(img, ["system:time_start", "system:id"])


def build_pure_sensor_collections(roi, start_date=config.TS_START_DATE, end_date=config.TS_END_DATE):
    """Menyiapkan koleksi citra murni bebas awan untuk Sentinel-2 dan Landsat 7/8/9."""
    import ee

    print(f"[INFO] Menyiapkan koleksi citra murni {start_date} s.d. {end_date}...", flush=True)

    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
    )
    cs_col = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )

    def prep_s2(img):
        img = ee.Image(img)
        mask = img.select("cs").gte(0.60)
        nir = img.select("B8").multiply(0.0001)
        red = img.select("B4").multiply(0.0001)
        blue = img.select("B2").multiply(0.0001)
        evi = (
            nir.subtract(red)
            .multiply(2.5)
            .divide(nir.add(red.multiply(6.0)).subtract(blue.multiply(7.5)).add(1.0))
            .rename("evi")
            .clamp(-1.0, 1.0)
            .toFloat()
        )
        date_str = ee.Date(img.get("system:time_start")).format("YYYYMMdd")
        return img.updateMask(mask).addBands(evi).set("date", date_str).set("sensor", "Sentinel-2")

    s2_clean = s2_col.linkCollection(cs_col, ["cs"]).map(prep_s2)

    def prep_landsat(img, nir_band, red_band, blue_band, sensor_name):
        img = ee.Image(img)
        qa = img.select("QA_PIXEL")
        mask_cloud = qa.bitwiseAnd(31).eq(0)
        low_conf = (
            qa.rightShift(8).bitwiseAnd(3).lt(2)
            .And(qa.rightShift(10).bitwiseAnd(3).lt(2))
            .And(qa.rightShift(14).bitwiseAnd(3).lt(2))
        )
        optical = img.select("SR_B.*").multiply(0.0000275).add(-0.2)
        scaled_img = img.addBands(optical, None, True).updateMask(mask_cloud.And(low_conf))

        nir = scaled_img.select(nir_band)
        red = scaled_img.select(red_band)
        blue = scaled_img.select(blue_band)
        evi = (
            nir.subtract(red)
            .multiply(2.5)
            .divide(nir.add(red.multiply(6.0)).subtract(blue.multiply(7.5)).add(1.0))
            .rename("evi")
            .clamp(-1.0, 1.0)
            .toFloat()
        )
        date_str = ee.Date(img.get("system:time_start")).format("YYYYMMdd")
        processed = ee.Image([evi]).set("date", date_str).set("sensor", sensor_name)
        return resample_bicubic_10m(processed)

    l8_clean = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUD_COVER", 60))
        .map(lambda img: prep_landsat(img, "SR_B5", "SR_B4", "SR_B2", "Landsat-8"))
    )
    l9_clean = (
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
        .filterBounds(roi)
        .filterDate("2021-10-31", end_date)
        .filter(ee.Filter.lt("CLOUD_COVER", 60))
        .map(lambda img: prep_landsat(img, "SR_B5", "SR_B4", "SR_B2", "Landsat-9"))
    )
    l7_clean = (
        ee.ImageCollection("LANDSAT/LE07/C02/T1_L2")
        .filterBounds(roi)
        .filterDate(start_date, "2024-01-01")
        .filter(ee.Filter.lt("CLOUD_COVER", 60))
        .map(lambda img: prep_landsat(img, "SR_B4", "SR_B3", "SR_B1", "Landsat-7"))
    )
    return s2_clean, l8_clean, l9_clean, l7_clean


def extract_year_block(year, roi, s2_col, l8_col, l9_col, l7_col, cluster_chunks):
    """Mengekstrak seluruh tanggal murni pada 1 tahun kalender untuk seluruh klaster."""
    import ee

    ckpt_file = config.CHECKPOINT_DIR / f"ckpt_delanggu_{year}.json"
    if ckpt_file.exists():
        print(f"\n>>> [CACHE HIT] Tahun {year} sudah ada di checkpoint. Memuat data...", flush=True)
        with open(ckpt_file, "r", encoding="utf-8") as f:
            return json.load(f)

    y_start = f"{year}-01-01"
    y_end = f"{year}-12-31" if year < 2026 else config.TS_END_DATE

    print(f"\n=================================================================", flush=True)
    print(f" [PROSES] Mengekstrak Deret Waktu Murni Tahun {year} ({y_start} s.d. {y_end})", flush=True)
    print(f"=================================================================", flush=True)

    s2_y = s2_col.filterDate(y_start, y_end)
    l8_y = l8_col.filterDate(y_start, y_end)
    l9_y = l9_col.filterDate(y_start, y_end)
    l7_y = l7_col.filterDate(y_start, y_end)

    unique_dates = sorted(
        set(s2_y.aggregate_array("date").getInfo())
        | set(l8_y.aggregate_array("date").getInfo())
        | set(l9_y.aggregate_array("date").getInfo())
        | set(l7_y.aggregate_array("date").getInfo())
    )
    print(f" • Ditemukan {len(unique_dates)} tanggal pengamatan satelit murni pada tahun {year}.", flush=True)
    if not unique_dates:
        return []

    daily_bands = []
    for d_str in unique_dates:
        t_start = pd.to_datetime(d_str).strftime("%Y-%m-%d")
        t_end = (pd.to_datetime(d_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        combined_day = (
            s2_y.filterDate(t_start, t_end).select("evi")
            .merge(l8_y.filterDate(t_start, t_end).select("evi"))
            .merge(l9_y.filterDate(t_start, t_end).select("evi"))
            .merge(l7_y.filterDate(t_start, t_end).select("evi"))
        )
        daily_bands.append(combined_day.mean().rename(f"evi_{d_str}"))

    multiband_img = ee.Image(daily_bands).clip(roi)
    year_records = []
    t_start_y = time.time()

    for c_idx, chunk in enumerate(cluster_chunks):
        t0 = time.time()
        feats = [
            ee.Feature(ee.Geometry(r["geometry"].__geo_interface__), {"cid": int(r["cluster_id"])})
            for _, r in chunk.iterrows()
        ]
        reduced = multiband_img.reduceRegions(
            collection=ee.FeatureCollection(feats),
            reducer=ee.Reducer.mean(),
            scale=config.SCALE,
        ).getInfo()

        for feat in reduced.get("features", []):
            props = feat["properties"]
            cid = props["cid"]
            for d_str in unique_dates:
                val = props.get(f"evi_{d_str}")
                if val is not None:
                    year_records.append({"cluster_id": cid, "date": d_str, "evi": round(float(val), 4)})

        print(
            f"   - Batch Klaster {c_idx+1}/{len(cluster_chunks)} ({len(chunk)} klaster) selesai dalam {time.time()-t0:.1f}s",
            flush=True,
        )

    print(f" • Tahun {year} tuntas: {len(year_records):,} baris dalam {time.time()-t_start_y:.1f}s", flush=True)
    with open(ckpt_file, "w", encoding="utf-8") as f:
        json.dump(year_records, f)
    return year_records


def export_gt_subset_from_full(df_full=None):
    """Menurunkan subset 52 klaster ground truth (`timeseries_long_delanggu_clusters.csv`) dari deret waktu penuh."""
    if not config.CLUSTER_LABELS_CSV.exists():
        print(f"[WARN] '{config.CLUSTER_LABELS_CSV}' tidak ditemukan; lewati pembuatan subset GT.")
        return

    df_gt = pd.read_csv(config.CLUSTER_LABELS_CSV)
    gt_ids = set(df_gt["cluster_id"].astype(int))

    if df_full is None:
        df_full = pd.read_csv(config.TS_FULL_LONG_CSV)

    df_sub = df_full[df_full["cluster_id"].isin(gt_ids)].copy()
    df_sub.to_csv(config.TS_GT_LONG_CSV, index=False)
    print(
        f"[SIMPAN] Subset GT 52 klaster disinkronkan ke: '{config.TS_GT_LONG_CSV}' "
        f"({len(df_sub):,} baris, {df_sub['cluster_id'].nunique()} klaster)"
    )


def verify_cached_timeseries():
    """Memvalidasi dataset deret waktu cache (mode offline) & menyinkronkan subset GT."""
    print("=================================================================")
    print(" [TAHAP 3] VERIFIKASI DERET WAKTU MURNI 2019-2026 (MODE CACHE)")
    print("=================================================================")
    df_full = pd.read_csv(config.TS_FULL_LONG_CSV)
    df_mat = pd.read_csv(config.TS_FULL_MATRIX_CSV)

    print(f"[CACHE] Deret waktu penuh (long)   : '{config.TS_FULL_LONG_CSV}' ({len(df_full):,} baris)")
    print(f"        • Klaster unik             : {df_full['cluster_id'].nunique():,} klaster")
    print(f"        • Rentang tanggal          : {df_full['date'].min()} s.d. {df_full['date'].max()}")
    print(f"[CACHE] Matriks pivot zero-NaN     : '{config.TS_FULL_MATRIX_CSV}' (Dimensi: {df_mat.shape})")

    if not config.TS_GT_LONG_CSV.exists():
        export_gt_subset_from_full(df_full)
    else:
        df_gt_ts = pd.read_csv(config.TS_GT_LONG_CSV)
        if config.CLUSTER_LABELS_CSV.exists():
            expected_ids = set(pd.read_csv(config.CLUSTER_LABELS_CSV)["cluster_id"].astype(int))
            actual_ids = set(df_gt_ts["cluster_id"].astype(int))
            if expected_ids != actual_ids:
                print("[INFO] Subset GT tidak sinkron dengan label terbaru; menyinkronkan ulang...")
                export_gt_subset_from_full(df_full)
                df_gt_ts = pd.read_csv(config.TS_GT_LONG_CSV)
        print(
            f"[CACHE] Deret waktu klaster GT    : '{config.TS_GT_LONG_CSV}' "
            f"({len(df_gt_ts):,} baris, {df_gt_ts['cluster_id'].nunique()} klaster)"
        )
    print("=================================================================")
    print("[INFO] Gunakan flag `--force-gee` jika ingin mengekstrak ulang dari Google Earth Engine.")


def main(force_gee=False, kecamatan=config.DEFAULT_KECAMATAN, resume=False):
    config.ensure_directories()
    if (
        not force_gee
        and config.TS_FULL_LONG_CSV.exists()
        and config.TS_FULL_MATRIX_CSV.exists()
    ):
        verify_cached_timeseries()
        return

    print("=========================================================================", flush=True)
    print(f" [TAHAP 3] EKSTRAKSI DERET WAKTU MURNI 2019-2026 (KEC. {kecamatan.upper()})", flush=True)
    print("=========================================================================", flush=True)

    if not resume:
        old_ckpts = list(config.CHECKPOINT_DIR.glob("ckpt_delanggu_*.json"))
        for ck in old_ckpts:
            ck.unlink()
        if old_ckpts:
            print(f"[INFO] Menghapus {len(old_ckpts)} checkpoint lama agar selaras dengan poligon GADM baru.", flush=True)

    initialize_gee()
    if not config.CLUSTERS_OPTIMAL_GEOJSON.exists():
        raise FileNotFoundError(f"Berkas '{config.CLUSTERS_OPTIMAL_GEOJSON}' tidak ditemukan!")

    gdf_clusters = gpd.read_file(config.CLUSTERS_OPTIMAL_GEOJSON)
    print(f"[INFO] Membaca {len(gdf_clusters)} klaster optimal Kecamatan {kecamatan}.", flush=True)

    gt_map = {}
    if config.CLUSTER_LABELS_CSV.exists():
        df_gt = pd.read_csv(config.CLUSTER_LABELS_CSV)
        gt_map = {
            int(row["cluster_id"]): (
                row["kelas_sawah"],
                row["varietas"],
                row["overlap_ratio"],
                row["area_m2"],
                row["area_ha"],
            )
            for _, row in df_gt.iterrows()
        }
        print(f"[INFO] {len(gt_map)} klaster memiliki label Ground Truth lapangan.", flush=True)

    area_map = dict(zip(gdf_clusters["cluster_id"].astype(int), gdf_clusters.get("area_ha", 0.0)))
    area_m2_map = dict(zip(gdf_clusters["cluster_id"].astype(int), gdf_clusters.get("area_m2", 0.0)))

    chunk_size = 500
    cluster_chunks = [gdf_clusters.iloc[i : i + chunk_size] for i in range(0, len(gdf_clusters), chunk_size)]

    roi = config.get_kecamatan_gee_roi(kecamatan)
    s2_col, l8_col, l9_col, l7_col = build_pure_sensor_collections(roi)

    all_records = []
    t_global_start = time.time()
    for yr in config.TS_YEARS:
        all_records.extend(extract_year_block(yr, roi, s2_col, l8_col, l9_col, l7_col, cluster_chunks))

    print(f"[SUKSES] Ekstraksi 2019-2026 selesai dalam {time.time()-t_global_start:.1f} detik.", flush=True)
    df_long = pd.DataFrame(all_records)
    df_daily = df_long.groupby(["cluster_id", "date"]).agg({"evi": "mean"}).reset_index()

    df_daily["area_ha"] = df_daily["cluster_id"].map(lambda cid: area_map.get(int(cid), 0.0))
    df_daily["area_m2"] = df_daily["cluster_id"].map(lambda cid: area_m2_map.get(int(cid), 0.0))
    df_daily["overlap_ratio"] = df_daily["cluster_id"].map(lambda cid: gt_map.get(int(cid), ("sawah", "unlabeled_surrounding", 0.0))[2])
    df_daily["kelas_sawah"] = df_daily["cluster_id"].map(lambda cid: gt_map.get(int(cid), ("sawah", "unlabeled_surrounding", 0.0))[0])
    df_daily["varietas"] = df_daily["cluster_id"].map(lambda cid: gt_map.get(int(cid), ("sawah", "unlabeled_surrounding", 0.0))[1])
    df_daily["is_ground_truth"] = df_daily["varietas"].map(lambda v: v not in ["unlabeled_surrounding", "unlabeled"])

    df_daily["date_dt"] = pd.to_datetime(df_daily["date"].astype(str), format="%Y%m%d")
    df_daily = df_daily.sort_values(by=["cluster_id", "date_dt"]).reset_index(drop=True)

    cols_long = [
        "cluster_id", "date", "evi", "area_ha", "area_m2",
        "overlap_ratio", "kelas_sawah", "varietas", "is_ground_truth",
    ]
    df_daily[cols_long].to_csv(config.TS_FULL_LONG_CSV, index=False)
    print(f"[SIMPAN] Long CSV disimpan ke: '{config.TS_FULL_LONG_CSV}' ({len(df_daily):,} baris)", flush=True)

    export_gt_subset_from_full(df_daily[cols_long])

    matrix_pivot = df_daily.pivot(
        index=["cluster_id", "kelas_sawah", "varietas", "is_ground_truth"],
        columns="date",
        values="evi",
    )
    matrix_clean = matrix_pivot.interpolate(method="linear", axis=1).bfill(axis=1).ffill(axis=1)
    df_matrix_out = matrix_clean.reset_index()
    df_matrix_out.to_csv(config.TS_FULL_MATRIX_CSV, index=False)
    print(f"[SIMPAN] Matriks Pivot disimpan ke: '{config.TS_FULL_MATRIX_CSV}' (Dimensi: {df_matrix_out.shape})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tahap 3: Ekstraksi Deret Waktu Multi-Sensor 2019-2026")
    parser.add_argument("--kecamatan", type=str, default=config.DEFAULT_KECAMATAN, help="Nama kecamatan GADM Klaten (default: Delanggu).")
    parser.add_argument("--force-gee", action="store_true", help="Ekstrak ulang seluruh citra 2019-2026 dari server GEE.")
    parser.add_argument("--resume", action="store_true", help="Lanjutkan dari checkpoint tahunan jika terhenti.")
    args = parser.parse_args()
    main(force_gee=args.force_gee, kecamatan=args.kecamatan, resume=args.resume)
