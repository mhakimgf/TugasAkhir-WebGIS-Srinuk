"""
07_inferensi_spasial_delanggu_webgis.py
=======================================
Modul Inferensi Spasial Multi-Tahun (2019-2025 MK) Se-Kecamatan Delanggu
(2.921 Klaster Superpixel SNIC) dan Pembangkitan WebGIS Interaktif Mandiri
berbasis UI Google Stitch + GADM 4.1 Kabupaten Klaten (26 Kecamatan).

Program Studi Teknik Informatika FTIS UNPAR
Penulis: Muhammad Hakim Ghifari (NPM: 6182201096)

FITUR UTAMA:
1. Precomputed Multi-Year Spatial Inference (2019-2025 Musim Kemarau):
   - Tahap 1: Penyaringan Lahan Sawah Aktif vs Non-Sawah (Amplitudo >= 0.18, EVI_max >= 0.38).
   - Tahap 2: Vektorisasi DTW Sakoe-Chiba (`cdist_dtw`, r=4, k=3 template MK terdekat)
     dengan margin keputusan terkalibrasi (`INFERENCE_MARGIN_SRINUK = 0.106`).
   - Tahun 2024 menggunakan cache profil EVI Sentinel-2 MK 2024 sehingga hasil
     identik dengan Tabel 4.11 naskah skripsi (230 Srinuk / 157,40 Ha).
2. WebGIS Mandiri (Standalone HTML):
   - UI Dark Geospatial modern (desain Google Stitch) + Tailwind CSS.
   - Peta Leaflet.js (preferCanvas) + Google Satellite Hybrid / Roadmap / Dark Matter.
   - Dropdown 26 Kecamatan Kabupaten Klaten (GADM 4.1) dengan highlight batas poligon.
   - Grafik Chart.js Kurva Fenologi EVI per klaster + Tren Perkembangan Srinuk 2019-2025.
   - Simulator Estimasi Panen (Produktivitas & Rendemen real-time), Detail Klaster
     lintas tahun, Riwayat & Evaluasi 6 Model, pencarian ID klaster, & ekspor GeoJSON/CSV.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from tslearn.metrics import cdist_dtw
from tslearn.utils import to_time_series

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

import config

config.configure_console_utf8()

MK_INTERVALS = [
    ("evi_01_may1", "0501", "0520", "2024-05-01", "2024-05-20"),
    ("evi_02_may2", "0521", "0610", "2024-05-21", "2024-06-10"),
    ("evi_03_jun1", "0611", "0630", "2024-06-11", "2024-06-30"),
    ("evi_04_jul1", "0701", "0720", "2024-07-01", "2024-07-20"),
    ("evi_05_jul2", "0721", "0810", "2024-07-21", "2024-08-10"),
    ("evi_06_aug1", "0811", "0831", "2024-08-11", "2024-08-31"),
    ("evi_07_sep1", "0901", "0920", "2024-09-01", "2024-09-20"),
    ("evi_08_sep2", "0921", "1015", "2024-09-21", "2024-10-15"),
]


def load_calibrated_agro_templates():
    """Memuat template kurva fenologi Musim Kemarau (MK) dari bundel model Tahap 05 atau CSV."""
    print("\n[1/5] Memuat Siklus Referensi Agro-TWDTW (Musim Kemarau)...", flush=True)
    if config.MODEL_BUNDLE_PATH.exists():
        bundle = joblib.load(config.MODEL_BUNDLE_PATH)
        ts_srinuk = bundle["mk_templates_srinuk"]
        ts_inpari = bundle["mk_templates_inpari"]
        print(
            f" • Dimuat dari '{config.MODEL_BUNDLE_PATH.name}': "
            f"{len(ts_srinuk)} Srinuk vs {len(ts_inpari)} Inpari 32.",
            flush=True,
        )
    else:
        df_train = pd.read_csv(config.DATASET_CYCLES_CSV)
        curve_cols = [c for c in df_train.columns if c.startswith("norm_evi_t")]
        mk_srinuk = df_train[
            (df_train["season"] == "Kemarau (MK)") & (df_train["cycle_label_dynamic"] == "Rojolele Srinuk")
        ]
        mk_inpari = df_train[
            (df_train["season"] == "Kemarau (MK)") & (df_train["cycle_label_dynamic"] == "Inpari 32")
        ]
        ts_srinuk = [to_time_series(t) for t in mk_srinuk[curve_cols].values]
        ts_inpari = [to_time_series(t) for t in mk_inpari[curve_cols].values]
        print(
            f" • Dimuat dari '{config.DATASET_CYCLES_CSV.name}': "
            f"{len(ts_srinuk)} Srinuk vs {len(ts_inpari)} Inpari 32.",
            flush=True,
        )

    print(
        f" • Sakoe-Chiba DTW (r={config.DTW_RADIUS}, k={config.INFERENCE_K_TEMPLATES}, "
        f"margin={config.INFERENCE_MARGIN_SRINUK:.3f}).",
        flush=True,
    )
    return ts_srinuk, ts_inpari


def extract_multitemporal_evi_2024(gdf_clusters, force_gee=False, kecamatan=config.DEFAULT_KECAMATAN):
    """Memuat cache profil EVI MK 2024 lokal (dengan validasi ID klaster) atau mengekstrak via GEE."""
    cids_expected = set(gdf_clusters["cluster_id"].astype(int))
    if not force_gee and config.CACHE_EVI_2024_JSON.exists():
        with open(config.CACHE_EVI_2024_JSON, "r", encoding="utf-8") as f:
            cached = {int(k): v for k, v in json.load(f).items()}
        overlap_ratio = len(cids_expected & set(cached.keys())) / max(1, len(cids_expected))
        if overlap_ratio >= 0.95:
            print(f" • Memuat cache EVI MK 2024 dari '{config.CACHE_EVI_2024_JSON.name}' ({overlap_ratio*100:.1f}% klaster cocok)...", flush=True)
            return cached
        print(f"[WARN] Cache EVI 2024 tidak cocok dengan poligon GADM terbaru ({overlap_ratio*100:.1f}%); mengekstrak ulang...", flush=True)

    try:
        import ee
    except ImportError:
        if config.TS_FULL_MATRIX_CSV.exists():
            print("[INFO] Modul `ee` tidak tersedia; menurunkan profil MK 2024 dari matriks deret waktu lokal...", flush=True)
            mat = pd.read_csv(config.TS_FULL_MATRIX_CSV)
            date_cols = [c for c in mat.columns if c.isdigit() and len(c) == 8]
            mat_idx = mat.set_index("cluster_id")
            cids_list = gdf_clusters["cluster_id"].astype(int).tolist()
            iv_cols = []
            for _, s_md, e_md, _, _ in MK_INTERVALS:
                cols = [c for c in date_cols if f"2024{s_md}" <= c <= f"2024{e_md}"]
                iv_cols.append(mat_idx[cols].median(axis=1).reindex(cids_list).values if cols else np.full(len(cids_list), np.nan))
            df_iv = pd.DataFrame(np.column_stack(iv_cols)).interpolate(axis=1, limit_direction="both").fillna(0.25)
            results = {int(cid): [round(float(v), 4) for v in row] for cid, row in zip(cids_list, df_iv.values)}
            with open(config.CACHE_EVI_2024_JSON, "w", encoding="utf-8") as f:
                json.dump(results, f)
            return results
        raise

    print(f" • Mengekstrak 8-interval EVI MK 2024 untuk Kec. {kecamatan} dari Google Earth Engine...", flush=True)
    try:
        ee.Initialize(project=config.GEE_PROJECT_ID)
    except Exception:
        ee.Initialize()

    roi = config.get_kecamatan_gee_roi(kecamatan)

    bands = []
    for name, _, _, start, end in MK_INTERVALS:
        s2_col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(roi)
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
        )

        def calc_evi(img, band_name=name):
            nir = img.select("B8").multiply(0.0001)
            red = img.select("B4").multiply(0.0001)
            blue = img.select("B2").multiply(0.0001)
            return (
                nir.subtract(red)
                .multiply(2.5)
                .divide(nir.add(red.multiply(6.0)).subtract(blue.multiply(7.5)).add(1.0))
                .rename(band_name)
                .clamp(-1.0, 1.0)
            )

        bands.append(s2_col.map(calc_evi).median().rename(name))

    multiband = ee.Image(bands).clip(roi)
    chunk_size = 500
    chunks = [gdf_clusters.iloc[i : i + chunk_size] for i in range(0, len(gdf_clusters), chunk_size)]
    results = {}

    for idx, chunk in enumerate(chunks):
        feats = [
            ee.Feature(ee.Geometry(r["geometry"].__geo_interface__), {"cid": int(r["cluster_id"])})
            for _, r in chunk.iterrows()
        ]
        reduced = multiband.reduceRegions(
            collection=ee.FeatureCollection(feats),
            reducer=ee.Reducer.mean(),
            scale=config.SCALE,
        ).getInfo()
        for feat in reduced.get("features", []):
            props = feat["properties"]
            cid = props["cid"]
            vals = [props.get(iv[0], 0.25) for iv in MK_INTERVALS]
            results[cid] = [0.25 if v is None else float(v) for v in vals]
        print(f"   - Batch GEE 2024 {idx+1}/{len(chunks)} selesai.", flush=True)

    config.CACHE_EVI_2024_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(config.CACHE_EVI_2024_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f)
    return results


def build_multiyear_evi_profiles(gdf_clusters, force_gee=False, kecamatan=config.DEFAULT_KECAMATAN):
    """
    Menyusun profil 8-interval EVI MK untuk setiap tahun (2019-2025):
    - Tahun 2024 menggunakan `CACHE_EVI_2024_JSON`.
    - Tahun 2019-2023 & 2025 diagregasi dari matriks deret waktu 7-tahun (Tahap 03).
    """
    print(f"\n[2/5] Menyusun Profil EVI Multi-Tahun (2019-2025 MK) untuk {len(gdf_clusters):,} Klaster...", flush=True)
    cids = gdf_clusters["cluster_id"].astype(int).tolist()
    profiles_by_year = {}

    # Tahun 2024 dari cache/GEE
    evi_2024 = extract_multitemporal_evi_2024(gdf_clusters, force_gee=force_gee, kecamatan=kecamatan)
    profiles_by_year[2024] = np.array([evi_2024.get(cid, [0.25] * 8) for cid in cids], dtype=float)

    # Tahun lain dari matriks deret waktu penuh 2019-2026
    other_years = [y for y in config.MULTIYEAR_YEARS if y != 2024]
    if other_years and config.TS_FULL_MATRIX_CSV.exists():
        print(f" • Membaca matriks deret waktu '{config.TS_FULL_MATRIX_CSV.name}'...", flush=True)
        mat = pd.read_csv(config.TS_FULL_MATRIX_CSV)
        date_cols = [c for c in mat.columns if c.isdigit() and len(c) == 8]
        mat_idx = mat.set_index("cluster_id")

        for yr in other_years:
            iv_cols = []
            for _, s_md, e_md, _, _ in MK_INTERVALS:
                cols = [c for c in date_cols if f"{yr}{s_md}" <= c <= f"{yr}{e_md}"]
                if cols:
                    s_series = mat_idx[cols].median(axis=1).reindex(cids).values
                else:
                    s_series = np.full(len(cids), np.nan)
                iv_cols.append(s_series)
            df_iv = pd.DataFrame(np.column_stack(iv_cols)).interpolate(axis=1, limit_direction="both").fillna(0.25)
            profiles_by_year[yr] = df_iv.values
    else:
        for yr in other_years:
            profiles_by_year[yr] = profiles_by_year[2024].copy()

    return profiles_by_year


def _round_coords(coords, precision=5):
    """Membulatkan koordinat geometri GeoJSON rekursif untuk memperkecil ukuran HTML."""
    if isinstance(coords, (int, float)):
        return round(float(coords), precision)
    return [_round_coords(c, precision) for c in coords]


def _write_2024_outputs(gdf_clusters, year_2024_entry):
    """Menulis file GeoJSON dan ringkasan CSV tahun 2024 agar tetap sinkron dengan pipeline skripsi."""
    s = year_2024_entry["summary"]
    summary_data = {
        "Kategori": ["Rojolele Srinuk", "Varietas Lain (Inpari 32)", "Non-Sawah (Pemukiman/dll)", "TOTAL"],
        "Jumlah_Klaster": [s["srinuk_n"], s["inpari_n"], s["nonsawah_n"], s["total_n"]],
        "Total_Luas_Ha": [s["srinuk_ha"], s["inpari_ha"], s["nonsawah_ha"], s["total_ha"]],
        "Persen_Sawah": [
            round(s["srinuk_ha"] / s["sawah_ha"] * 100, 1) if s["sawah_ha"] else 0.0,
            round(s["inpari_ha"] / s["sawah_ha"] * 100, 1) if s["sawah_ha"] else 0.0,
            0.0,
            100.0,
        ],
        "Estimasi_Gabah_Ton": [s["gkg_srinuk"], s["gkg_inpari"], 0.0, s["gkg_total"]],
        "Estimasi_Beras_Ton": [s["beras_srinuk"], s["beras_inpari"], 0.0, s["beras_total"]],
    }
    pd.DataFrame(summary_data).to_csv(config.PRED_SUMMARY_CSV, index=False)

    code_to_label = {0: "Non-Sawah", 1: "Varietas Lain (Inpari 32)", 2: "Rojolele Srinuk"}
    rows = []
    clusters_map = year_2024_entry["clusters"]
    for _, r in gdf_clusters.iterrows():
        cid = int(r["cluster_id"])
        rec = clusters_map[str(cid)]
        code, pmax, amp, d_sr, d_in, evi_8 = rec
        ha = float(r["area_ha"])
        rows.append({
            "cluster_id": cid,
            "prediksi_akhir": code_to_label[code],
            "tahap1_sawah": "Non-Sawah" if code == 0 else "Sawah",
            "puncak_evi": pmax,
            "amplitudo_evi": amp,
            "area_ha": round(ha, 3),
            "area_m2": round(float(r.get("area_m2", ha * 10000.0)), 1),
            "d_srinuk": d_sr,
            "d_inpari": d_in,
            "d_diff": round(d_sr - d_in, 4) if (d_sr is not None and d_in is not None) else None,
            "evi_profile": evi_8,
        })
    df_2024 = pd.DataFrame(rows)
    gdf_merged = gdf_clusters[["cluster_id", "geometry"]].merge(df_2024, on="cluster_id", how="left")
    gdf_merged.to_file(config.PRED_GEOJSON, driver="GeoJSON")
    print(f" • Ringkasan 2024 disimpan ke: '{config.PRED_SUMMARY_CSV}'", flush=True)
    print(f" • GeoJSON 2024 disimpan ke  : '{config.PRED_GEOJSON}'", flush=True)


def run_multiyear_inference(gdf_clusters, ts_srinuk, ts_inpari, recompute=False, force_gee=False, kecamatan=config.DEFAULT_KECAMATAN):
    """
    Menjalankan (atau memuat dari cache) inferensi Agro-TWDTW 2-tahap
    untuk seluruh klaster poligon GADM pada rentang tahun 2019-2025 MK.
    """
    expected_cids = set(gdf_clusters["cluster_id"].astype(int))
    if not recompute and not force_gee and config.MULTIYEAR_CACHE_JSON.exists():
        with open(config.MULTIYEAR_CACHE_JSON, "r", encoding="utf-8") as f:
            multiyear_data = json.load(f)
        cached_cids = {int(k) for k in multiyear_data["years"]["2024"]["clusters"].keys()}
        if cached_cids == expected_cids:
            print(f"\n[3/5] Memuat Cache Prediksi Multi-Tahun (2019-2025) dari '{config.MULTIYEAR_CACHE_JSON.name}'...", flush=True)
            _write_2024_outputs(gdf_clusters, multiyear_data["years"]["2024"])
            return multiyear_data
        print(f"[INFO] Cache multi-tahun ({len(cached_cids)} klaster) berbeda dengan GeoJSON ({len(expected_cids)} klaster); menghitung ulang...", flush=True)

    profiles_by_year = build_multiyear_evi_profiles(gdf_clusters, force_gee=force_gee, kecamatan=kecamatan)

    print(
        f"\n[3/5] Menjalankan Inferensi Vektorisasi Multi-Tahun ({len(config.MULTIYEAR_YEARS)} tahun x "
        f"{len(gdf_clusters):,} klaster)...",
        flush=True,
    )
    t0 = time.time()

    cids = gdf_clusters["cluster_id"].astype(int).tolist()
    areas = gdf_clusters["area_ha"].astype(float).values
    tpl_srinuk = np.array(ts_srinuk)
    tpl_inpari = np.array(ts_inpari)

    x_raw = np.linspace(0, 1, len(MK_INTERVALS))
    x_interp = np.linspace(0, 1, config.CURVE_POINTS)

    years_dict = {}
    summary_rows = []

    for yr in config.MULTIYEAR_YEARS:
        prof_arr = profiles_by_year[yr]
        p_max_arr = prof_arr.max(axis=1)
        amp_arr = p_max_arr - prof_arr.min(axis=1)
        is_sawah = (amp_arr >= config.STAGE1_MIN_AMPLITUDE) & (p_max_arr >= config.STAGE1_MIN_PEAK_EVI)
        sawah_idx = np.where(is_sawah)[0]

        curves_20 = np.array([np.interp(x_interp, x_raw, prof_arr[i]) for i in sawah_idx])[:, :, np.newaxis]
        ds_mat = cdist_dtw(
            curves_20, tpl_srinuk, global_constraint="sakoe_chiba", sakoe_chiba_radius=config.DTW_RADIUS, n_jobs=-1
        )
        di_mat = cdist_dtw(
            curves_20, tpl_inpari, global_constraint="sakoe_chiba", sakoe_chiba_radius=config.DTW_RADIUS, n_jobs=-1
        )

        k_tpl = config.INFERENCE_K_TEMPLATES
        ds_mean = np.sort(ds_mat, axis=1)[:, :k_tpl].mean(axis=1)
        di_mean = np.sort(di_mat, axis=1)[:, :k_tpl].mean(axis=1)

        sawah_lookup = {int(sawah_idx[j]): (float(ds_mean[j]), float(di_mean[j])) for j in range(len(sawah_idx))}

        clusters_out = {}
        sr_n = in_n = ns_n = 0
        sr_ha = in_ha = ns_ha = 0.0

        for idx_row, cid in enumerate(cids):
            ha = float(areas[idx_row])
            pmax = round(float(p_max_arr[idx_row]), 3)
            amp = round(float(amp_arr[idx_row]), 3)
            evi_8 = [round(float(v), 3) for v in prof_arr[idx_row]]

            if not is_sawah[idx_row]:
                code = 0
                d_sr = None
                d_in = None
                ns_n += 1
                ns_ha += ha
            else:
                d_sr_raw, d_in_raw = sawah_lookup[idx_row]
                d_sr = round(d_sr_raw, 4)
                d_in = round(d_in_raw, 4)
                if (d_sr_raw - d_in_raw) < -config.INFERENCE_MARGIN_SRINUK:
                    code = 2
                    sr_n += 1
                    sr_ha += ha
                else:
                    code = 1
                    in_n += 1
                    in_ha += ha

            clusters_out[str(cid)] = [code, pmax, amp, d_sr, d_in, evi_8]

        sawah_ha = sr_ha + in_ha
        total_ha = sawah_ha + ns_ha
        gkg_sr = sr_ha * config.SRINUK_YIELD_TON_HA
        beras_sr = gkg_sr * config.SRINUK_RENDEMEN
        gkg_in = in_ha * config.INPARI_YIELD_TON_HA
        beras_in = gkg_in * config.INPARI_RENDEMEN
        gkg_tot = gkg_sr + gkg_in
        beras_tot = beras_sr + beras_in

        summary_obj = {
            "year": yr,
            "srinuk_n": sr_n,
            "srinuk_ha": round(sr_ha, 2),
            "inpari_n": in_n,
            "inpari_ha": round(in_ha, 2),
            "nonsawah_n": ns_n,
            "nonsawah_ha": round(ns_ha, 2),
            "sawah_ha": round(sawah_ha, 2),
            "total_n": len(cids),
            "total_ha": round(total_ha, 2),
            "pct_srinuk_sawah": round((sr_ha / sawah_ha * 100.0) if sawah_ha else 0.0, 1),
            "gkg_srinuk": round(gkg_sr, 1),
            "beras_srinuk": round(beras_sr, 1),
            "gkg_inpari": round(gkg_in, 1),
            "beras_inpari": round(beras_in, 1),
            "gkg_total": round(gkg_tot, 1),
            "beras_total": round(beras_tot, 1),
        }
        years_dict[str(yr)] = {"summary": summary_obj, "clusters": clusters_out}
        summary_rows.append({
            "Tahun": yr,
            "Srinuk_Klaster": sr_n,
            "Srinuk_Ha": summary_obj["srinuk_ha"],
            "Inpari_Klaster": in_n,
            "Inpari_Ha": summary_obj["inpari_ha"],
            "NonSawah_Klaster": ns_n,
            "NonSawah_Ha": summary_obj["nonsawah_ha"],
            "Persen_Srinuk_Sawah": summary_obj["pct_srinuk_sawah"],
            "Est_Gabah_Srinuk_Ton": summary_obj["gkg_srinuk"],
            "Est_Beras_Srinuk_Ton": summary_obj["beras_srinuk"],
            "Total_Gabah_Ton": summary_obj["gkg_total"],
            "Total_Beras_Ton": summary_obj["beras_total"],
        })
        print(
            f"   - {yr} MK: Srinuk={sr_n:3d} ({sr_ha:6.2f} Ha) | Inpari={in_n:4d} ({in_ha:6.2f} Ha) | "
            f"NonSawah={ns_n:4d} ({ns_ha:7.2f} Ha) | GKG Srinuk={gkg_sr:7.1f} Ton",
            flush=True,
        )

    print(f" • Inferensi 7 tahun selesai dalam {time.time()-t0:.1f} detik.", flush=True)

    multiyear_data = {"years": years_dict, "summary_list": summary_rows}
    config.MULTIYEAR_CACHE_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(config.MULTIYEAR_CACHE_JSON, "w", encoding="utf-8") as f:
        json.dump(multiyear_data, f, separators=(",", ":"))

    pd.DataFrame(summary_rows).to_csv(config.MULTIYEAR_SUMMARY_CSV, index=False)
    print(f" • Cache multi-tahun disimpan ke : '{config.MULTIYEAR_CACHE_JSON}'", flush=True)
    print(f" • Ringkasan multi-tahun CSV     : '{config.MULTIYEAR_SUMMARY_CSV}'", flush=True)

    _write_2024_outputs(gdf_clusters, years_dict["2024"])
    return multiyear_data


def build_compact_webgis_payload(gdf_clusters, multiyear_data, ts_srinuk, ts_inpari):
    """Menyiapkan payload JSON ramping (geometri tunggal + matriks tahunan + GADM 26 kecamatan)."""
    print("\n[4/5] Menyusun Payload Spasial Ramping, Referensi Kurva, & GADM Klaten...", flush=True)

    # 1. Geometri tunggal 2.921 klaster Delanggu (koordinat dibulatkan 5 desimal)
    cluster_features = []
    for _, row in gdf_clusters.iterrows():
        geom = row["geometry"].__geo_interface__
        geom_rounded = {"type": geom["type"], "coordinates": _round_coords(geom["coordinates"], 5)}
        ha = round(float(row["area_ha"]), 3)
        m2 = round(float(row.get("area_m2", ha * 10000.0)), 1)
        cluster_features.append({
            "type": "Feature",
            "properties": {"id": int(row["cluster_id"]), "ha": ha, "m2": m2},
            "geometry": geom_rounded,
        })

    bounds = gdf_clusters.total_bounds
    delanggu_bounds = [
        [round(float(bounds[1]), 5), round(float(bounds[0]), 5)],
        [round(float(bounds[3]), 5), round(float(bounds[2]), 5)],
    ]

    # 2. Kurva referensi rata-rata Srinuk & Inpari (di-resample ke 8 titik MK agar sejajar dengan sumbu X Chart.js)
    mean_sr_20 = np.mean(np.array(ts_srinuk)[:, :, 0], axis=0)
    mean_in_20 = np.mean(np.array(ts_inpari)[:, :, 0], axis=0)
    x_20 = np.linspace(0, 1, len(mean_sr_20))
    x_8 = np.linspace(0, 1, 8)
    ref_curves = {
        "labels": ["Mei 1", "Mei 2", "Jun 1", "Jun 2", "Jul 1", "Jul 2", "Agu", "Sep"],
        "srinuk": [round(float(v), 3) for v in np.interp(x_8, x_20, mean_sr_20)],
        "inpari": [round(float(v), 3) for v in np.interp(x_8, x_20, mean_in_20)],
    }

    # 3. GADM 4.1 Kabupaten Klaten (26 Kecamatan)
    gadm_features = []
    if config.GADM_KLATEN_GEOJSON.exists():
        gdf_gadm = gpd.read_file(config.GADM_KLATEN_GEOJSON)
        for _, r in gdf_gadm.iterrows():
            name = str(r["NAME_3"])
            geom = r["geometry"].__geo_interface__
            geom_rounded = {"type": geom["type"], "coordinates": _round_coords(geom["coordinates"], 5)}
            status = "active" if name == "Delanggu" else ("expansion" if name == "Tulung" else "gadm")
            gadm_features.append({
                "type": "Feature",
                "properties": {
                    "name": name,
                    "gid": str(r.get("GID_3", "")),
                    "area_ha": round(float(r.get("area_ha", 0.0)), 2),
                    "lat": round(float(r.get("centroid_lat", 0.0)), 5),
                    "lon": round(float(r.get("centroid_lon", 0.0)), 5),
                    "status": status,
                },
                "geometry": geom_rounded,
            })
        print(f" • Dimuat {len(gadm_features)} kecamatan GADM 4.1 Kabupaten Klaten.", flush=True)
    else:
        print(f"[WARN] '{config.GADM_KLATEN_GEOJSON}' tidak ditemukan; dropdown hanya berisi Delanggu.", flush=True)

    # 4. Benchmark 6 Model
    model_rows = []
    if config.MODEL_COMPARISON_CSV.exists():
        df_m = pd.read_csv(config.MODEL_COMPARISON_CSV)
        for _, r in df_m.iterrows():
            model_rows.append({
                "model": str(r["Model"]),
                "kategori": str(r["Kategori"]),
                "acc": float(r["Akurasi (%)"]),
                "f1_w": float(r["F1-Score Weighted (%)"]),
                "sr_prec": float(r["Srinuk Precision (%)"]),
                "sr_rec": float(r["Srinuk Recall (%)"]),
                "sr_f1": float(r["Srinuk F1-Score (%)"]),
            })

    # Pilih klaster sampel Srinuk terbaik (tahun 2024) sebagai pilihan default saat halaman dibuka
    y24_clusters = multiyear_data["years"]["2024"]["clusters"]
    default_cid = None
    best_score = 999.0
    for cid_str, vals in y24_clusters.items():
        if vals[0] == 2 and vals[3] is not None and vals[4] is not None:
            margin_gap = vals[3] - vals[4]
            if margin_gap < best_score:
                best_score = margin_gap
                default_cid = int(cid_str)
    if default_cid is None:
        default_cid = int(gdf_clusters.iloc[0]["cluster_id"])

    # 5. Parameter SNIC Optimal dari CSV
    snic_params = {"size": 9, "compactness": 25}
    if config.SNIC_TUNING_CSV.exists():
        df_snic = pd.read_csv(config.SNIC_TUNING_CSV).sort_values("score", ascending=True)
        if not df_snic.empty:
            snic_params = {
                "size": int(df_snic.iloc[0]["size"]),
                "compactness": int(df_snic.iloc[0]["compactness"]),
            }

    return {
        "clusters_geojson": {"type": "FeatureCollection", "features": cluster_features},
        "delanggu_bounds": delanggu_bounds,
        "years_data": multiyear_data["years"],
        "years_list": config.MULTIYEAR_YEARS,
        "default_year": config.DEFAULT_DISPLAY_YEAR,
        "default_cid": default_cid,
        "ref_curves": ref_curves,
        "gadm_klaten": {"type": "FeatureCollection", "features": gadm_features},
        "model_benchmark": model_rows,
        "snic_params": snic_params,
        "agronomy": {
            "srinuk_yield": config.SRINUK_YIELD_TON_HA,
            "srinuk_rendemen": config.SRINUK_RENDEMEN,
            "srinuk_price": config.SRINUK_PRICE_IDR_KG,
            "inpari_yield": config.INPARI_YIELD_TON_HA,
            "inpari_rendemen": config.INPARI_RENDEMEN,
            "inpari_price": config.INPARI_PRICE_IDR_KG,
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="id" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SRINUK-GIS — Pemetaan Spasial Padi Rojolele Srinuk (Klaten)</title>

  <!-- Tailwind CSS & Stitch Design System Tokens -->
  <script src="https://cdn.tailwindcss.com?plugins=forms"></script>
  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          colors: {
            'ground': '#090D16',
            'surface': '#0F172A',
            'surface-container': '#131C31',
            'surface-container-high': '#1E293B',
            'on-surface': '#F8FAFC',
            'on-surface-variant': '#94A3B8',
            'outline': '#1E293B',
            'outline-subtle': '#334155',
            'primary': '#10B981',
            'primary-container': '#003824',
            'secondary': '#F59E0B',
            'tertiary': '#38BDF8',
            'non-sawah-slate': '#64748B',
          },
          fontFamily: {
            'headline': ['"Plus Jakarta Sans"', 'sans-serif'],
            'body': ['"Plus Jakarta Sans"', 'sans-serif'],
            'label': ['"Plus Jakarta Sans"', 'sans-serif'],
            'mono': ['"JetBrains Mono"', 'monospace'],
          },
        }
      }
    };
  </script>

  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@200..600,0..1&display=swap" rel="stylesheet" />

  <!-- Leaflet.js & Chart.js -->
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>

  <style>
    .material-symbols-outlined {
      display: inline-block; width: 1em; height: 1em; line-height: 1 !important;
      vertical-align: middle; user-select: none;
    }
    html, body { height: 100%; overflow: hidden; }
    #map { width: 100%; height: 100%; background: #090D16; }
    .leaflet-popup-content-wrapper {
      background: rgba(15, 23, 42, 0.96) !important;
      border: 1px solid #334155 !important;
      border-radius: 10px !important;
      color: #F8FAFC !important;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.65) !important;
      padding: 2px !important;
    }
    .leaflet-popup-tip { background: #0F172A !important; }
    .leaflet-popup-close-button { color: #94A3B8 !important; }
    ::-webkit-scrollbar { width: 5px; height: 5px; }
    ::-webkit-scrollbar-track { background: #090D16; }
    ::-webkit-scrollbar-thumb { background: #1E293B; border-radius: 9999px; }
  </style>
</head>
<body class="bg-ground text-on-surface font-body antialiased selection:bg-primary selection:text-ground">

  <div id="app-root" class="h-screen w-screen flex flex-col bg-ground overflow-hidden">

    <!-- 1. TOP HEADER BAR (52px) -->
    <header class="h-[52px] shrink-0 bg-surface border-b border-outline px-3 flex items-center justify-between gap-3 z-30">
      <div class="flex items-center gap-2.5">
        <button id="btn-toggle-legend" type="button" title="Tampilkan/Sembunyikan Legenda"
          class="inline-flex items-center justify-center w-8 h-8 rounded-[6px] text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high transition-colors">
          <span class="material-symbols-outlined text-[19px]">menu</span>
        </button>
        <div class="flex items-center gap-2">
          <h1 class="font-headline font-bold text-[17px] tracking-tight text-on-surface whitespace-nowrap">SRINUK-GIS</h1>
          <span id="header-acc-badge" class="hidden sm:inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-primary-container/80 border border-primary/40 text-primary font-mono text-[10px] font-semibold">
            Agro-TWDTW
          </span>
        </div>
      </div>

      <!-- Header Right Controls -->
      <div class="flex items-center gap-2">
        <!-- Cluster Search -->
        <div class="relative flex items-center">
          <span class="material-symbols-outlined text-[16px] text-on-surface-variant absolute left-2.5 pointer-events-none">search</span>
          <input id="cluster-search" type="search" placeholder="Cari ID Klaster..."
            class="w-36 sm:w-44 h-8 bg-ground border border-outline rounded-[6px] pl-8 pr-2.5 text-[12px] font-mono text-on-surface placeholder:text-on-surface-variant focus:border-primary focus:ring-0" />
        </div>

        <!-- Export Menu -->
        <div class="relative">
          <button id="btn-export-menu" type="button" title="Unduh Data GeoJSON / CSV"
            class="inline-flex items-center justify-center h-8 px-2.5 gap-1.5 rounded-[6px] bg-ground border border-outline text-on-surface-variant hover:text-primary hover:border-primary/50 transition-colors text-[12px] font-semibold">
            <span class="material-symbols-outlined text-[16px]">download</span>
            <span class="hidden md:inline">Ekspor</span>
          </button>
          <div id="export-dropdown" class="hidden absolute right-0 mt-1.5 w-52 bg-surface border border-outline-subtle rounded-[8px] shadow-xl py-1 z-50">
            <button id="btn-dl-geojson" type="button" class="w-full text-left px-3 py-2 text-[12px] hover:bg-surface-container-high flex items-center gap-2">
              <span class="material-symbols-outlined text-[16px] text-primary">public</span>
              <span>GeoJSON Prediksi (<span id="dl-year-label">2024</span>)</span>
            </button>
            <button id="btn-dl-csv" type="button" class="w-full text-left px-3 py-2 text-[12px] hover:bg-surface-container-high flex items-center gap-2">
              <span class="material-symbols-outlined text-[16px] text-tertiary">table_view</span>
              <span>CSV Tren 2019–2025</span>
            </button>
          </div>
        </div>

        <!-- Methodology Info -->
        <button id="btn-info-modal" type="button" title="Metodologi & Informasi TA"
          class="inline-flex items-center justify-center w-8 h-8 rounded-[6px] bg-ground border border-outline text-on-surface-variant hover:text-on-surface transition-colors">
          <span class="material-symbols-outlined text-[17px]">info</span>
        </button>
      </div>
    </header>

    <!-- MAIN WORKSPACE BODY -->
    <main class="flex-1 flex items-stretch overflow-hidden min-h-0">

      <!-- 2. FAR-LEFT SLIM ICON RAIL (52px) -->
      <nav aria-label="Navigasi Utama" class="w-[52px] shrink-0 bg-surface border-r border-outline py-3 flex flex-col items-center gap-2 z-20">
        <button id="rail-home" type="button" title="Reset Tampilan Peta Delanggu"
          class="rail-btn w-9 h-9 rounded-[6px] bg-primary-container text-primary flex items-center justify-center transition-colors">
          <span class="material-symbols-outlined text-[19px]">home</span>
        </button>
        <button id="rail-layers" type="button" title="Lapisan Peta & Basemap"
          class="rail-btn w-9 h-9 rounded-[6px] text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high flex items-center justify-center transition-colors">
          <span class="material-symbols-outlined text-[19px]">layers</span>
        </button>
        <button id="rail-years" type="button" title="Bar Cepat Tahun 2019–2025"
          class="rail-btn w-9 h-9 rounded-[6px] text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high flex items-center justify-center transition-colors">
          <span class="material-symbols-outlined text-[19px]">calendar_today</span>
        </button>
        <button id="rail-analytics" type="button" title="Tab Riwayat & Evaluasi Model"
          class="rail-btn w-9 h-9 rounded-[6px] text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high flex items-center justify-center transition-colors">
          <span class="material-symbols-outlined text-[19px]">analytics</span>
        </button>
      </nav>

      <!-- 3. CENTER FULL-BLEED LEAFLET MAP CANVAS -->
      <section aria-label="Peta Spasial Kabupaten Klaten" class="flex-1 relative bg-ground overflow-hidden min-w-0">
        <div id="map"></div>

        <!-- Top-Left Controls: Zoom + Layers + GADM Kecamatan Dropdown -->
        <div class="absolute top-3 left-3 z-[900] flex items-start gap-2">
          <div class="flex flex-col gap-1.5">
            <div class="flex flex-col bg-surface/95 backdrop-blur border border-outline-subtle rounded-[6px] overflow-hidden shadow-lg">
              <button id="map-zoom-in" type="button" title="Perbesar"
                class="w-8 h-8 flex items-center justify-center text-on-surface hover:bg-surface-container-high border-b border-outline">
                <span class="material-symbols-outlined text-[16px]">add</span>
              </button>
              <button id="map-zoom-out" type="button" title="Perkecil"
                class="w-8 h-8 flex items-center justify-center text-on-surface hover:bg-surface-container-high">
                <span class="material-symbols-outlined text-[16px]">remove</span>
              </button>
            </div>
            <button id="map-layers-btn" type="button" title="Pengaturan Lapisan Peta"
              class="w-8 h-8 rounded-[6px] bg-surface/95 backdrop-blur border border-outline-subtle flex items-center justify-center text-on-surface-variant hover:text-on-surface shadow-lg">
              <span class="material-symbols-outlined text-[16px]">layers</span>
            </button>
          </div>

          <!-- GADM Kecamatan Dropdown Pill -->
          <div class="relative">
            <button id="kec-dropdown-btn" type="button"
              class="bg-surface/95 backdrop-blur border border-outline-subtle hover:border-primary/60 rounded-[6px] px-3 py-1.5 flex items-center gap-3 shadow-lg transition-colors text-left">
              <div class="flex flex-col">
                <div class="flex items-center gap-1.5">
                  <span id="kec-active-name" class="font-label font-semibold text-[12px] text-on-surface leading-tight">Delanggu</span>
                  <span id="kec-active-badge" class="px-1.5 py-0.5 rounded bg-primary/20 text-primary font-mono text-[9px] font-semibold">- Klaster</span>
                </div>
                <span id="kec-active-sub" class="font-body text-[11px] text-on-surface-variant leading-tight">Kab. Klaten (GADM 4.1)</span>
              </div>
              <span class="material-symbols-outlined text-[16px] text-on-surface-variant">expand_more</span>
            </button>

            <!-- Dropdown Menu (26 Kecamatan Klaten) -->
            <div id="kec-dropdown-menu" class="hidden absolute left-0 mt-1.5 w-72 bg-surface/98 backdrop-blur border border-outline-subtle rounded-[8px] shadow-2xl overflow-hidden z-[1100]">
              <div class="p-2 border-b border-outline">
                <input id="kec-search-input" type="search" placeholder="Filter 26 kecamatan Klaten..."
                  class="w-full h-7 bg-ground border border-outline rounded-[5px] px-2.5 text-[11px] text-on-surface placeholder:text-on-surface-variant focus:border-primary focus:ring-0" />
              </div>
              <div id="kec-list-container" class="max-h-72 overflow-y-auto divide-y divide-outline/60"></div>
            </div>
          </div>
        </div>

        <!-- Layer & Basemap Popover -->
        <div id="layer-popover" class="hidden absolute top-24 left-12 z-[1050] w-64 bg-surface/98 backdrop-blur border border-outline-subtle rounded-[8px] p-3 shadow-2xl">
          <div class="flex items-center justify-between pb-2 mb-2 border-b border-outline">
            <span class="font-headline font-semibold text-[12px]">Lapisan & Peta Dasar</span>
            <button id="btn-close-layers" type="button" class="text-on-surface-variant hover:text-on-surface">
              <span class="material-symbols-outlined text-[15px]">close</span>
            </button>
          </div>
          <div class="space-y-1.5 text-[12px] mb-3">
            <label class="flex items-center justify-between cursor-pointer">
              <span class="flex items-center gap-2"><span class="w-2.5 h-2.5 rounded-sm bg-primary inline-block"></span>Rojolele Srinuk</span>
              <input id="chk-srinuk" type="checkbox" checked class="rounded bg-ground border-outline-subtle text-primary focus:ring-0" />
            </label>
            <label class="flex items-center justify-between cursor-pointer">
              <span class="flex items-center gap-2"><span class="w-2.5 h-2.5 rounded-sm bg-secondary inline-block"></span>Inpari 32</span>
              <input id="chk-inpari" type="checkbox" checked class="rounded bg-ground border-outline-subtle text-secondary focus:ring-0" />
            </label>
            <label class="flex items-center justify-between cursor-pointer">
              <span class="flex items-center gap-2"><span class="w-2.5 h-2.5 rounded-sm bg-non-sawah-slate inline-block"></span>Non-Sawah</span>
              <input id="chk-nonsawah" type="checkbox" checked class="rounded bg-ground border-outline-subtle text-slate-400 focus:ring-0" />
            </label>
            <label class="flex items-center justify-between cursor-pointer">
              <span class="flex items-center gap-2"><span class="w-2.5 h-2.5 rounded-sm border border-tertiary inline-block"></span>Batas GADM Klaten</span>
              <input id="chk-gadm" type="checkbox" checked class="rounded bg-ground border-outline-subtle text-tertiary focus:ring-0" />
            </label>
          </div>
          <div class="pt-2 border-t border-outline space-y-1 text-[11px]">
            <div class="text-on-surface-variant font-semibold mb-1">Peta Dasar</div>
            <label class="flex items-center gap-2 cursor-pointer">
              <input type="radio" name="basemap" value="hybrid" checked class="text-primary bg-ground border-outline-subtle focus:ring-0" />
              <span>Google Satellite Hybrid</span>
            </label>
            <label class="flex items-center gap-2 cursor-pointer">
              <input type="radio" name="basemap" value="roadmap" class="text-primary bg-ground border-outline-subtle focus:ring-0" />
              <span>Google Roadmap</span>
            </label>
            <label class="flex items-center gap-2 cursor-pointer">
              <input type="radio" name="basemap" value="dark" class="text-primary bg-ground border-outline-subtle focus:ring-0" />
              <span>CartoDB Dark Matter</span>
            </label>
          </div>
        </div>

        <!-- Top-Right Compact Map Tools -->
        <div class="absolute top-3 right-3 z-[900] flex items-center gap-1.5">
          <button id="map-reset-btn" type="button" title="Pusatkan ke Kecamatan Aktif"
            class="w-8 h-8 rounded-[6px] bg-surface/95 backdrop-blur border border-outline-subtle flex items-center justify-center text-on-surface-variant hover:text-on-surface shadow-lg">
            <span class="material-symbols-outlined text-[16px]">my_location</span>
          </button>
          <button id="map-fullscreen-btn" type="button" title="Layar Penuh"
            class="w-8 h-8 rounded-[6px] bg-surface/95 backdrop-blur border border-outline-subtle flex items-center justify-center text-on-surface-variant hover:text-on-surface shadow-lg">
            <span class="material-symbols-outlined text-[16px]">fullscreen</span>
          </button>
        </div>

        <!-- Non-Delanggu GADM Notice Banner (hidden when Delanggu active) -->
        <div id="gadm-notice-banner" class="hidden absolute top-16 left-1/2 -translate-x-1/2 z-[950] max-w-md bg-surface/95 backdrop-blur border border-secondary/50 rounded-[8px] px-3.5 py-2 shadow-xl flex items-center gap-3">
          <span class="material-symbols-outlined text-[18px] text-secondary shrink-0">travel_explore</span>
          <div class="text-[11px] leading-snug">
            <div class="font-semibold text-on-surface"><span id="notice-kec-name">Kecamatan</span> — Batas GADM 4.1 (<span id="notice-kec-ha">0</span> Ha)</div>
            <div class="text-on-surface-variant">Inferensi <span id="notice-cluster-count">0</span> klaster SNIC (poligon GADM) saat ini aktif untuk <b>Kecamatan Delanggu</b>.</div>
          </div>
          <button id="btn-back-delanggu" type="button" class="shrink-0 px-2 py-1 rounded bg-primary text-ground font-semibold text-[11px] hover:opacity-90">
            Ke Delanggu
          </button>
        </div>

        <!-- Quick Multi-Year Strip (Top-Center of Map, Always Visible) -->
        <div id="quick-year-bar" class="absolute top-3 left-1/2 -translate-x-1/2 z-[900] bg-surface/90 backdrop-blur-md border border-outline-subtle/80 rounded-full p-1 shadow-[0_8px_24px_rgba(0,0,0,0.55)] flex items-center gap-0.5 whitespace-nowrap"></div>

        <!-- Bottom-Left Floating Compact Legend -->
        <div id="map-legend-card" class="absolute bottom-3 left-3 z-[900] bg-surface/92 backdrop-blur border border-outline-subtle rounded-[8px] px-3 py-2.5 shadow-xl w-[268px]">
          <div class="flex items-center justify-between pb-1.5 mb-2 border-b border-outline">
            <span class="font-headline font-semibold text-[12px] text-on-surface">Legenda Delanggu</span>
            <span id="legend-year-badge" class="font-mono text-[10px] text-primary font-semibold">2024 MK</span>
          </div>
          <div class="space-y-1.5 text-[11px]">
            <button type="button" data-filter-layer="srinuk" class="legend-toggle w-full flex items-center justify-between hover:bg-surface-container-high/60 px-1 py-0.5 rounded transition-colors">
              <span class="flex items-center gap-2"><span class="w-2.5 h-2.5 rounded-sm bg-primary"></span><span class="font-semibold text-on-surface">Rojolele Srinuk</span></span>
              <span id="leg-srinuk-stat" class="font-mono text-[11px] text-primary tabular-nums">-</span>
            </button>
            <button type="button" data-filter-layer="inpari" class="legend-toggle w-full flex items-center justify-between hover:bg-surface-container-high/60 px-1 py-0.5 rounded transition-colors">
              <span class="flex items-center gap-2"><span class="w-2.5 h-2.5 rounded-sm bg-secondary"></span><span>Inpari 32</span></span>
              <span id="leg-inpari-stat" class="font-mono text-[11px] text-on-surface-variant tabular-nums">-</span>
            </button>
            <button type="button" data-filter-layer="nonsawah" class="legend-toggle w-full flex items-center justify-between hover:bg-surface-container-high/60 px-1 py-0.5 rounded transition-colors">
              <span class="flex items-center gap-2"><span class="w-2.5 h-2.5 rounded-sm bg-non-sawah-slate"></span><span>Non-Sawah</span></span>
              <span id="leg-nonsawah-stat" class="font-mono text-[11px] text-on-surface-variant tabular-nums">-</span>
            </button>
          </div>
        </div>
      </section>

      <!-- 4. RIGHT ANALYTICS & YIELD SIMULATOR PANEL (360px) -->
      <aside aria-label="Panel Fenologi dan Simulator" class="w-[360px] shrink-0 bg-surface border-l border-outline flex flex-col z-20 min-h-0">

        <!-- Underline Tabs (exact Stitch 3-tab structure) -->
        <div role="tablist" class="flex items-center border-b border-outline px-3 gap-5 shrink-0">
          <button id="tab-btn-fenologi" role="tab" aria-selected="true" data-tab="fenologi"
            class="tab-btn py-3 border-b-2 border-primary font-label font-semibold text-[12px] text-primary whitespace-nowrap">
            Fenologi &amp; Panen
          </button>
          <button id="tab-btn-detail" role="tab" aria-selected="false" data-tab="detail"
            class="tab-btn py-3 border-b-2 border-transparent font-label font-semibold text-[12px] text-on-surface-variant hover:text-on-surface whitespace-nowrap">
            Detail Klaster
          </button>
          <button id="tab-btn-riwayat" role="tab" aria-selected="false" data-tab="riwayat"
            class="tab-btn py-3 border-b-2 border-transparent font-label font-semibold text-[12px] text-on-surface-variant hover:text-on-surface whitespace-nowrap">
            Riwayat
          </button>
        </div>

        <!-- TAB 1: FENOLOGI & PANEN -->
        <div id="tab-panel-fenologi" class="tab-panel p-3 flex flex-col gap-3 overflow-y-auto flex-1 min-h-0">

          <!-- Card 1: Kurva Fenologi EVI -->
          <section class="bg-surface-container border border-outline rounded-[10px] p-3 flex flex-col gap-2">
            <header class="flex items-center justify-between">
              <h2 class="font-headline font-semibold text-[14px] text-on-surface">Kurva Fenologi EVI</h2>
              <span id="curve-class-badge" class="px-2 py-0.5 rounded bg-primary/15 text-primary font-mono text-[10px] font-semibold">Rojolele Srinuk</span>
            </header>
            <div class="flex items-center justify-between text-[11px] font-mono tabular-nums">
              <span id="curve-cluster-id" class="text-primary">Klaster #-</span>
              <span id="curve-peak-evi" class="text-on-surface-variant">Puncak: -</span>
            </div>
            <div class="h-[158px] w-full relative">
              <canvas id="chart-evi-curve"></canvas>
            </div>
          </section>

          <!-- Card 2: Yield Simulator (Stitch style) -->
          <section class="bg-surface-container border border-outline rounded-[10px] p-3 flex flex-col gap-2.5">
            <header class="flex items-center justify-between">
              <h2 class="font-headline font-semibold text-[14px] text-on-surface">Yield Simulator</h2>
              <span id="sim-year-pill" class="font-mono text-[10px] text-tertiary bg-tertiary/10 border border-tertiary/30 px-1.5 py-0.5 rounded">2024 MK</span>
            </header>

            <div class="flex flex-col gap-1.5">
              <div class="flex items-center justify-between gap-2">
                <span class="text-[12px] text-on-surface">Produktivitas Srinuk (Ton/Ha)</span>
                <select id="sim-unit-select" aria-label="Mode tampilan estimasi"
                  class="bg-ground border border-outline rounded-[5px] px-2 py-0.5 font-mono text-[11px] text-on-surface focus:border-primary focus:ring-0">
                  <option value="ha" selected>Ha (Srinuk)</option>
                  <option value="total">Total Sawah</option>
                </select>
              </div>
              <input id="sim-prod-slider" type="range" min="6.3" max="8.4" value="7.5" step="0.1"
                class="w-full h-1.5 bg-surface-container-high rounded-full appearance-none cursor-pointer accent-primary" />
              <div class="flex items-center justify-between font-mono text-[10px] text-on-surface-variant tabular-nums">
                <span>6,3</span>
                <span id="sim-prod-val" class="text-primary font-semibold">7,5 Ton/Ha</span>
                <span>8,4</span>
              </div>
            </div>

            <div class="flex flex-col gap-1">
              <div class="flex items-center justify-between text-[11px]">
                <span class="text-on-surface-variant">Rendemen Beras Giling</span>
                <span id="sim-rendemen-val" class="font-mono text-tertiary font-semibold">65%</span>
              </div>
              <input id="sim-rendemen-slider" type="range" min="60" max="70" value="65" step="1"
                class="w-full h-1.5 bg-surface-container-high rounded-full appearance-none cursor-pointer accent-tertiary" />
            </div>

            <div class="pt-2 border-t border-outline grid grid-cols-2 gap-2">
              <div class="bg-ground border border-outline rounded-[6px] p-2">
                <div id="sim-gkg-label" class="text-[10px] text-on-surface-variant">Est. GKG (157,4 Ha)</div>
                <div id="sim-gkg-out" class="font-mono font-bold text-[13px] text-primary tabular-nums mt-0.5">1.180,5 Ton</div>
              </div>
              <div class="bg-ground border border-outline rounded-[6px] p-2">
                <div class="text-[10px] text-on-surface-variant">Est. Beras Konsumsi</div>
                <div id="sim-beras-out" class="font-mono font-bold text-[13px] text-tertiary tabular-nums mt-0.5">767,3 Ton</div>
              </div>
            </div>
            <div class="flex items-center justify-between text-[11px] bg-ground/70 border border-outline rounded-[6px] px-2.5 py-1.5">
              <span class="text-on-surface-variant">Valuasi Ekonomi Srinuk</span>
              <span id="sim-ekonomi-out" class="font-mono font-semibold text-secondary tabular-nums">Rp 15,35 Miliar</span>
            </div>
          </section>

          <!-- Card 3: Perkembangan Srinuk 2019-2025 -->
          <section class="bg-surface-container border border-outline rounded-[10px] p-3 flex flex-col gap-2">
            <header class="flex items-center justify-between">
              <h2 class="font-headline font-semibold text-[14px] text-on-surface">Perkembangan Srinuk (2019–2025)</h2>
              <span class="text-[10px] text-on-surface-variant">Klik bar</span>
            </header>
            <div class="h-[155px] w-full relative">
              <canvas id="chart-multiyear"></canvas>
            </div>
          </section>
        </div>

        <!-- TAB 2: DETAIL KLASTER -->
        <div id="tab-panel-detail" class="tab-panel hidden p-3 flex-col gap-3 overflow-y-auto flex-1 min-h-0">
          <section class="bg-surface-container border border-outline rounded-[10px] p-3 space-y-2.5">
            <div class="flex items-center justify-between border-b border-outline pb-2">
              <div>
                <div class="text-[10px] text-on-surface-variant uppercase">Identitas Klaster SNIC</div>
                <div id="det-cid" class="font-mono font-bold text-[15px] text-on-surface">#-</div>
              </div>
              <span id="det-badge" class="px-2 py-0.5 rounded bg-primary/20 text-primary font-mono text-[11px] font-semibold">-</span>
            </div>
            <div class="grid grid-cols-2 gap-2 text-[11px]">
              <div class="bg-ground border border-outline rounded p-2">
                <div class="text-on-surface-variant text-[10px]">Luas Poligon</div>
                <div id="det-area" class="font-mono font-semibold text-on-surface mt-0.5">-</div>
              </div>
              <div class="bg-ground border border-outline rounded p-2">
                <div class="text-on-surface-variant text-[10px]">Puncak / Amplitudo</div>
                <div id="det-evi" class="font-mono font-semibold text-on-surface mt-0.5">-</div>
              </div>
              <div class="bg-ground border border-outline rounded p-2">
                <div class="text-on-surface-variant text-[10px]">DTW Srinuk vs Inpari</div>
                <div id="det-dtw" class="font-mono font-semibold text-tertiary mt-0.5">-</div>
              </div>
              <div class="bg-ground border border-outline rounded p-2">
                <div class="text-on-surface-variant text-[10px]">Est. Panen Petak</div>
                <div id="det-yield" class="font-mono font-semibold text-primary mt-0.5">-</div>
              </div>
            </div>
          </section>

          <section class="bg-surface-container border border-outline rounded-[10px] p-3 space-y-2">
            <div class="flex items-center justify-between">
              <h3 class="font-headline font-semibold text-[13px]">Riwayat Prediksi Klaster (2019–2025)</h3>
              <span class="text-[10px] text-on-surface-variant">Klik tahun</span>
            </div>
            <div id="det-history-chips" class="grid grid-cols-2 gap-1.5 text-[11px]"></div>
          </section>
        </div>

        <!-- TAB 3: RIWAYAT & MODEL -->
        <div id="tab-panel-riwayat" class="tab-panel hidden p-3 flex-col gap-3 overflow-y-auto flex-1 min-h-0">
          <section class="bg-surface-container border border-outline rounded-[10px] p-3 space-y-2">
            <div class="flex items-center justify-between">
              <h3 class="font-headline font-semibold text-[13px]">Rekap Tahunan Delanggu (MK)</h3>
              <span class="text-[10px] text-on-surface-variant">Klik baris</span>
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-[11px] text-left">
                <thead class="text-[10px] text-on-surface-variant border-b border-outline">
                  <tr>
                    <th class="py-1.5">Thn</th>
                    <th class="py-1.5 text-right">Srinuk</th>
                    <th class="py-1.5 text-right">GKG</th>
                    <th class="py-1.5 text-right">Beras</th>
                  </tr>
                </thead>
                <tbody id="history-table-body" class="divide-y divide-outline/60 font-mono text-[11px]"></tbody>
              </table>
            </div>
          </section>

          <section class="bg-surface-container border border-outline rounded-[10px] p-3 space-y-2">
            <h3 class="font-headline font-semibold text-[13px]">Benchmark 6 Model (5-Fold CV)</h3>
            <div id="model-benchmark-list" class="space-y-1.5 text-[11px]"></div>
          </section>
        </div>

      </aside>
    </main>
  </div>

  <!-- METHODOLOGY MODAL -->
  <div id="info-modal" class="hidden fixed inset-0 z-[2000] bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
    <div class="bg-surface border border-outline-subtle rounded-[12px] max-w-lg w-full p-5 shadow-2xl space-y-3">
      <div class="flex items-center justify-between border-b border-outline pb-2.5">
        <h3 class="font-headline font-bold text-[15px] text-on-surface">Metodologi SRINUK-GIS (Agro-TWDTW)</h3>
        <button id="btn-close-modal" type="button" class="text-on-surface-variant hover:text-on-surface">
          <span class="material-symbols-outlined text-[18px]">close</span>
        </button>
      </div>
      <div class="text-[12px] text-on-surface-variant space-y-2 leading-relaxed">
        <p><b class="text-on-surface">Segmentasi SNIC:</b> Citra Sentinel-2 (10m) di dalam poligon batas resmi GADM 4.1 Kecamatan Delanggu disegmentasi menjadi <b id="modal-cluster-count">- klaster superpixel</b> optimal (<span id="modal-snic-params"><i>size</i>=9, <i>compactness</i>=25</span>).</p>
        <p><b class="text-on-surface">Klasifikasi Dua Tahap:</b> Tahap 1 memisahkan lahan sawah aktif vs non-sawah (Amplitudo EVI &ge; 0,18; Puncak &ge; 0,38). Tahap 2 mencocokkan kurva fenologi terhadap template MK menggunakan Sakoe-Chiba DTW (<i>r</i>=4) dengan margin terkalibrasi.</p>
        <p><b class="text-on-surface">Multi-Tahun &amp; GADM:</b> Prediksi 2019–2025 telah diprakomputasi agar perpindahan tahun serta simulasi produksi berjalan instan. Dropdown GADM 4.1 memuat 26 kecamatan di Kabupaten Klaten.</p>
      </div>
    </div>
  </div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;

    (function () {
      let activeYear = PAYLOAD.default_year;
      let activeCid = PAYLOAD.default_cid;
      let activeKec = "Delanggu";
      let layerVisibility = { srinuk: true, inpari: true, nonsawah: true, gadm: true };

      // -----------------------------------------------------------------------
      // 1. INISIALISASI PETA LEAFLET.JS
      // -----------------------------------------------------------------------
      const map = L.map("map", { zoomControl: false, preferCanvas: true });
      const basemaps = {
        hybrid: L.tileLayer("https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}", { attribution: "© Google Satellite Hybrid", maxZoom: 20 }),
        roadmap: L.tileLayer("https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}", { attribution: "© Google Roadmap", maxZoom: 20 }),
        dark: L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", { attribution: "© CartoDB Dark Matter", maxZoom: 19 }),
      };
      let currentBasemap = basemaps.hybrid.addTo(map);
      map.fitBounds(PAYLOAD.delanggu_bounds, { padding: [24, 24] });

      const gadmLayerGroup = L.layerGroup().addTo(map);
      const clusterLayerGroup = L.layerGroup().addTo(map);
      const layerByCid = new Map();

      function renderGadmBoundaries() {
        gadmLayerGroup.clearLayers();
        if (!layerVisibility.gadm || !PAYLOAD.gadm_klaten.features.length) return;
        L.geoJSON(PAYLOAD.gadm_klaten, {
          style: function (f) {
            const isSel = f.properties.name === activeKec;
            return {
              color: isSel ? "#38BDF8" : "#475569",
              weight: isSel ? 2.2 : 0.8,
              dashArray: isSel ? null : "4 3",
              fillColor: isSel ? "#38BDF8" : "transparent",
              fillOpacity: isSel ? 0.06 : 0,
              interactive: false,
            };
          }
        }).addTo(gadmLayerGroup);
      }

      function styleCluster(cid) {
        const yClusters = PAYLOAD.years_data[String(activeYear)].clusters;
        const rec = yClusters[String(cid)];
        const code = rec ? rec[0] : 0;
        const isSel = cid === activeCid;
        if (code === 2 && !layerVisibility.srinuk) return { opacity: 0, fillOpacity: 0, interactive: false };
        if (code === 1 && !layerVisibility.inpari) return { opacity: 0, fillOpacity: 0, interactive: false };
        if (code === 0 && !layerVisibility.nonsawah) return { opacity: 0, fillOpacity: 0, interactive: false };

        let fillColor = "#64748B", color = "#94A3B8", fillOpacity = 0.25, weight = 0.4;
        if (code === 2) { fillColor = "#10B981"; color = "#34D399"; fillOpacity = 0.62; weight = 1.0; }
        else if (code === 1) { fillColor = "#F59E0B"; color = "#FBBF24"; fillOpacity = 0.44; weight = 0.7; }

        if (isSel) { color = "#F8FAFC"; weight = 2.6; fillOpacity = Math.min(0.85, fillOpacity + 0.2); }
        return { fillColor, color, weight, opacity: 0.9, fillOpacity };
      }

      function buildClusterPopupHtml(cid, props) {
        const rec = PAYLOAD.years_data[String(activeYear)].clusters[String(cid)];
        if (!rec) return "";
        const [code, pmax, amp, dSr, dIn] = rec;
        const label = code === 2 ? "Rojolele Srinuk" : (code === 1 ? "Inpari 32" : "Non-Sawah");
        const color = code === 2 ? "#10B981" : (code === 1 ? "#F59E0B" : "#94A3B8");
        const prod = parseFloat(document.getElementById("sim-prod-slider").value);
        const rend = parseFloat(document.getElementById("sim-rendemen-slider").value) / 100.0;
        const gkg = code === 2 ? props.ha * prod : (code === 1 ? props.ha * PAYLOAD.agronomy.inpari_yield : 0);
        const beras = code === 2 ? gkg * rend : (code === 1 ? gkg * PAYLOAD.agronomy.inpari_rendemen : 0);
        return `
          <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:12px;width:230px;">
            <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1E293B;padding-bottom:5px;margin-bottom:6px;">
              <b style="font-family:'JetBrains Mono',monospace;">Klaster #${cid}</b>
              <span style="font-size:10px;padding:1px 6px;border-radius:4px;background:rgba(255,255,255,0.08);color:${color};font-weight:700;">${label}</span>
            </div>
            <div style="display:grid;grid-template-columns:1fr auto;row-gap:3px;font-size:11px;color:#94A3B8;">
              <span>Luas:</span><b style="color:#F8FAFC;font-family:'JetBrains Mono',monospace;">${props.ha.toFixed(2)} Ha</b>
              <span>Puncak / Amp EVI:</span><b style="color:#F8FAFC;font-family:'JetBrains Mono',monospace;">${pmax} / ${amp}</b>
              ${code !== 0 ? `<span>DTW Srinuk / Inpari:</span><b style="color:#38BDF8;font-family:'JetBrains Mono',monospace;">${dSr} / ${dIn}</b>
              <span>Est. Gabah / Beras:</span><b style="color:#10B981;font-family:'JetBrains Mono',monospace;">${gkg.toFixed(1)}t / ${beras.toFixed(1)}t</b>` : ""}
            </div>
          </div>`;
      }

      const geoLayer = L.geoJSON(PAYLOAD.clusters_geojson, {
        style: function (f) { return styleCluster(f.properties.id); },
        onEachFeature: function (feature, layer) {
          const cid = feature.properties.id;
          layerByCid.set(cid, layer);
          layer.on("click", function () {
            selectCluster(cid, true);
          });
        }
      }).addTo(clusterLayerGroup);

      // -----------------------------------------------------------------------
      // 2. CHART.JS: KURVA FENOLOGI EVI & PERKEMBANGAN MULTI-TAHUN
      // -----------------------------------------------------------------------
      const eviChartCtx = document.getElementById("chart-evi-curve").getContext("2d");
      const eviChart = new Chart(eviChartCtx, {
        type: "line",
        data: {
          labels: PAYLOAD.ref_curves.labels,
          datasets: [
            { label: "Klaster Terpilih", data: [], borderColor: "#10B981", backgroundColor: "rgba(16,185,129,0.14)", borderWidth: 2.5, tension: 0.32, fill: true, pointRadius: 3.5, pointBackgroundColor: "#10B981" },
            { label: "Ref. Srinuk", data: PAYLOAD.ref_curves.srinuk, borderColor: "#34D399", borderWidth: 1.3, borderDash: [4, 4], tension: 0.32, pointRadius: 0 },
            { label: "Ref. Inpari 32", data: PAYLOAD.ref_curves.inpari, borderColor: "#F59E0B", borderWidth: 1.3, borderDash: [4, 4], tension: 0.32, pointRadius: 0 },
          ]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: "#94A3B8", boxWidth: 10, font: { size: 10, family: "Plus Jakarta Sans" } } }
          },
          scales: {
            x: { ticks: { color: "#94A3B8", font: { size: 9, family: "JetBrains Mono" } }, grid: { color: "#1E293B" } },
            y: { min: 0, max: 1.0, ticks: { color: "#94A3B8", stepSize: 0.25, font: { size: 9, family: "JetBrains Mono" } }, grid: { color: "#1E293B" } }
          }
        }
      });

      const myChartCtx = document.getElementById("chart-multiyear").getContext("2d");
      const multiyearChart = new Chart(myChartCtx, {
        data: {
          labels: PAYLOAD.years_list.map(String),
          datasets: [
            { type: "bar", label: "Luas Srinuk (Ha)", data: [], backgroundColor: [], borderRadius: 4, yAxisID: "y" },
            { type: "line", label: "Est. GKG (Ton)", data: [], borderColor: "#38BDF8", backgroundColor: "#38BDF8", borderWidth: 2, tension: 0.25, pointRadius: 3, yAxisID: "y1" }
          ]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          onClick: function (_, elements) {
            if (elements && elements.length > 0) {
              const yr = PAYLOAD.years_list[elements[0].index];
              setActiveYear(yr);
            }
          },
          plugins: { legend: { labels: { color: "#94A3B8", boxWidth: 10, font: { size: 10 } } } },
          scales: {
            x: { ticks: { color: "#94A3B8", font: { size: 10, family: "JetBrains Mono" } }, grid: { display: false } },
            y: { position: "left", ticks: { color: "#10B981", font: { size: 9, family: "JetBrains Mono" } }, grid: { color: "#1E293B" } },
            y1: { position: "right", ticks: { color: "#38BDF8", font: { size: 9, family: "JetBrains Mono" } }, grid: { display: false } }
          }
        }
      });

      // -----------------------------------------------------------------------
      // 3. FUNGSI PEMBARUAN UI, KLASTER, SIMULATOR, & TAHUN
      // -----------------------------------------------------------------------
      function fmtID(val, dec = 1) {
        return Number(val).toLocaleString("id-ID", { minimumFractionDigits: dec, maximumFractionDigits: dec });
      }

      function updateClusterPanel(cid) {
        const layer = layerByCid.get(cid);
        const props = layer ? layer.feature.properties : { id: cid, ha: 0, m2: 0 };
        const rec = PAYLOAD.years_data[String(activeYear)].clusters[String(cid)];
        if (!rec) return;
        const [code, pmax, amp, dSr, dIn, evi8] = rec;

        const label = code === 2 ? "Rojolele Srinuk" : (code === 1 ? "Inpari 32" : "Non-Sawah");
        const color = code === 2 ? "#10B981" : (code === 1 ? "#F59E0B" : "#94A3B8");
        const badgeCls = code === 2 ? "bg-primary/15 text-primary" : (code === 1 ? "bg-secondary/15 text-secondary" : "bg-slate-600/30 text-slate-300");

        document.getElementById("curve-cluster-id").textContent = "Klaster #" + cid;
        document.getElementById("curve-peak-evi").textContent = "Puncak: " + fmtID(pmax, 3);
        const cBadge = document.getElementById("curve-class-badge");
        cBadge.textContent = label;
        cBadge.className = "px-2 py-0.5 rounded font-mono text-[10px] font-semibold " + badgeCls;

        eviChart.data.datasets[0].data = evi8;
        eviChart.data.datasets[0].borderColor = color;
        eviChart.data.datasets[0].pointBackgroundColor = color;
        eviChart.data.datasets[0].backgroundColor = code === 2 ? "rgba(16,185,129,0.16)" : (code === 1 ? "rgba(245,158,11,0.14)" : "rgba(100,116,139,0.14)");
        eviChart.update("none");

        // Tab Detail Klaster
        document.getElementById("det-cid").textContent = "#" + cid;
        const dBadge = document.getElementById("det-badge");
        dBadge.textContent = label;
        dBadge.className = "px-2 py-0.5 rounded font-mono text-[11px] font-semibold " + badgeCls;
        document.getElementById("det-area").textContent = fmtID(props.ha, 2) + " Ha (" + fmtID(props.m2, 0) + " m²)";
        document.getElementById("det-evi").textContent = fmtID(pmax, 3) + " / " + fmtID(amp, 3);
        document.getElementById("det-dtw").textContent = code === 0 ? "Non-Sawah" : (dSr + " vs " + dIn);

        const prod = parseFloat(document.getElementById("sim-prod-slider").value);
        const rend = parseFloat(document.getElementById("sim-rendemen-slider").value) / 100.0;
        const gkgP = code === 2 ? props.ha * prod : (code === 1 ? props.ha * PAYLOAD.agronomy.inpari_yield : 0);
        const berP = code === 2 ? gkgP * rend : (code === 1 ? gkgP * PAYLOAD.agronomy.inpari_rendemen : 0);
        document.getElementById("det-yield").textContent = code === 0 ? "-" : (fmtID(gkgP, 2) + "t / " + fmtID(berP, 2) + "t");

        const chips = document.getElementById("det-history-chips");
        chips.innerHTML = "";
        PAYLOAD.years_list.forEach(function (yr) {
          const yRec = PAYLOAD.years_data[String(yr)].clusters[String(cid)];
          const yCode = yRec ? yRec[0] : 0;
          const yLbl = yCode === 2 ? "Srinuk" : (yCode === 1 ? "Inpari 32" : "Non-Sawah");
          const dot = yCode === 2 ? "bg-primary" : (yCode === 1 ? "bg-secondary" : "bg-non-sawah-slate");
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "flex items-center justify-between px-2.5 py-1.5 rounded bg-ground border " + (yr === activeYear ? "border-primary" : "border-outline hover:border-outline-subtle");
          btn.innerHTML = `<span class="font-mono font-semibold">${yr}</span><span class="flex items-center gap-1.5 text-[10px]"><span class="w-2 h-2 rounded-full ${dot}"></span>${yLbl}</span>`;
          btn.onclick = function () { setActiveYear(yr); };
          chips.appendChild(btn);
        });
      }

      function selectCluster(cid, openPopup) {
        activeCid = cid;
        geoLayer.setStyle(function (f) { return styleCluster(f.properties.id); });
        updateClusterPanel(cid);
        const layer = layerByCid.get(cid);
        if (layer && openPopup) {
          layer.bindPopup(buildClusterPopupHtml(cid, layer.feature.properties)).openPopup();
        }
      }

      function updateSimulatorAndCharts() {
        const s = PAYLOAD.years_data[String(activeYear)].summary;
        const prod = parseFloat(document.getElementById("sim-prod-slider").value);
        const rendPct = parseFloat(document.getElementById("sim-rendemen-slider").value);
        const rend = rendPct / 100.0;
        const mode = document.getElementById("sim-unit-select").value;

        document.getElementById("sim-prod-val").textContent = fmtID(prod, 1) + " Ton/Ha";
        document.getElementById("sim-rendemen-val").textContent = rendPct + "%";
        document.getElementById("sim-year-pill").textContent = activeYear + " MK";

        const gkgSr = s.srinuk_ha * prod;
        const berSr = gkgSr * rend;
        const valM = (berSr * 1000 * PAYLOAD.agronomy.srinuk_price) / 1e9;

        if (mode === "ha") {
          document.getElementById("sim-gkg-label").textContent = "Est. GKG (" + fmtID(s.srinuk_ha, 1) + " Ha)";
          document.getElementById("sim-gkg-out").textContent = fmtID(gkgSr, 1) + " Ton";
          document.getElementById("sim-beras-out").textContent = fmtID(berSr, 1) + " Ton";
        } else {
          const gkgTot = gkgSr + s.gkg_inpari;
          const berTot = berSr + s.beras_inpari;
          document.getElementById("sim-gkg-label").textContent = "Total Sawah (" + fmtID(s.sawah_ha, 1) + " Ha)";
          document.getElementById("sim-gkg-out").textContent = fmtID(gkgTot, 1) + " Ton";
          document.getElementById("sim-beras-out").textContent = fmtID(berTot, 1) + " Ton";
        }
        document.getElementById("sim-ekonomi-out").textContent = "Rp " + fmtID(valM, 2) + " Miliar";

        // Update multi-year chart dynamically with slider productivity
        multiyearChart.data.datasets[0].data = PAYLOAD.years_list.map(y => PAYLOAD.years_data[String(y)].summary.srinuk_ha);
        multiyearChart.data.datasets[0].backgroundColor = PAYLOAD.years_list.map(y => y === activeYear ? "#10B981" : "rgba(16,185,129,0.38)");
        multiyearChart.data.datasets[1].data = PAYLOAD.years_list.map(y => Number((PAYLOAD.years_data[String(y)].summary.srinuk_ha * prod).toFixed(1)));
        multiyearChart.update("none");

        // Update Riwayat table
        const tbody = document.getElementById("history-table-body");
        tbody.innerHTML = "";
        PAYLOAD.years_list.forEach(function (yr) {
          const ys = PAYLOAD.years_data[String(yr)].summary;
          const gkgY = ys.srinuk_ha * prod;
          const berY = gkgY * rend;
          const tr = document.createElement("tr");
          tr.className = "cursor-pointer transition-colors " + (yr === activeYear ? "bg-primary/15 text-on-surface" : "hover:bg-surface-container-high/50 text-on-surface-variant");
          tr.innerHTML = `<td class="py-1.5 font-semibold text-on-surface">${yr}</td><td class="py-1.5 text-right text-primary">${fmtID(ys.srinuk_ha, 1)} Ha</td><td class="py-1.5 text-right">${fmtID(gkgY, 0)}t</td><td class="py-1.5 text-right text-tertiary">${fmtID(berY, 0)}t</td>`;
          tr.onclick = function () { setActiveYear(yr); };
          tbody.appendChild(tr);
        });
      }

      function setActiveYear(yr) {
        activeYear = Number(yr);
        document.getElementById("dl-year-label").textContent = String(activeYear);
        document.getElementById("legend-year-badge").textContent = activeYear + " MK";

        const s = PAYLOAD.years_data[String(activeYear)].summary;
        document.getElementById("leg-srinuk-stat").textContent = s.srinuk_n + " • " + fmtID(s.srinuk_ha, 1) + " Ha";
        document.getElementById("leg-inpari-stat").textContent = s.inpari_n + " • " + fmtID(s.inpari_ha, 1) + " Ha";
        document.getElementById("leg-nonsawah-stat").textContent = s.nonsawah_n + " • " + fmtID(s.nonsawah_ha, 1) + " Ha";

        document.querySelectorAll(".quick-yr-btn").forEach(function (b) {
          const by = Number(b.dataset.year);
          b.className = "quick-yr-btn px-3 py-1 rounded-full font-mono text-[12px] tracking-tight transition-all duration-150 cursor-pointer " +
            (by === activeYear
              ? "bg-primary text-[#090D16] font-bold shadow-[0_0_14px_rgba(16,185,129,0.45)]"
              : "text-on-surface-variant font-medium hover:text-on-surface hover:bg-surface-container-high/70");
        });

        geoLayer.setStyle(function (f) { return styleCluster(f.properties.id); });
        updateSimulatorAndCharts();
        updateClusterPanel(activeCid);
      }

      // -----------------------------------------------------------------------
      // 4. DROPDOWN GADM 26 KECAMATAN KABUPATEN KLATEN
      // -----------------------------------------------------------------------
      const TOTAL_CLUSTERS_FMT = PAYLOAD.clusters_geojson.features.length.toLocaleString("id-ID");
      document.getElementById("notice-cluster-count").textContent = TOTAL_CLUSTERS_FMT;
      document.getElementById("modal-cluster-count").textContent = TOTAL_CLUSTERS_FMT + " klaster superpixel";
      if (PAYLOAD.snic_params) {
        document.getElementById("modal-snic-params").innerHTML = `<i>size</i>=${PAYLOAD.snic_params.size}, <i>compactness</i>=${PAYLOAD.snic_params.compactness}`;
      }
      const agroRow = PAYLOAD.model_benchmark.find(m => m.model.includes("Agro-Phenological"));
      if (agroRow) {
        document.getElementById("header-acc-badge").textContent = "Agro-TWDTW • " + fmtID(agroRow.acc, 2) + "%";
      }

      function selectKecamatan(name) {
        activeKec = name;
        const feat = PAYLOAD.gadm_klaten.features.find(f => f.properties.name === name);
        document.getElementById("kec-active-name").textContent = name;
        const badge = document.getElementById("kec-active-badge");
        const notice = document.getElementById("gadm-notice-banner");

        if (name === "Delanggu") {
          badge.textContent = TOTAL_CLUSTERS_FMT + " Klaster";
          badge.className = "px-1.5 py-0.5 rounded bg-primary/20 text-primary font-mono text-[9px] font-semibold";
          notice.classList.add("hidden");
          if (!map.hasLayer(clusterLayerGroup)) clusterLayerGroup.addTo(map);
          map.fitBounds(PAYLOAD.delanggu_bounds, { padding: [24, 24] });
        } else {
          badge.textContent = name === "Tulung" ? "Sentra GADM" : "Batas GADM";
          badge.className = "px-1.5 py-0.5 rounded bg-secondary/20 text-secondary font-mono text-[9px] font-semibold";
          document.getElementById("notice-kec-name").textContent = "Kec. " + name;
          document.getElementById("notice-kec-ha").textContent = feat ? fmtID(feat.properties.area_ha, 1) : "-";
          notice.classList.remove("hidden");
          if (map.hasLayer(clusterLayerGroup)) map.removeLayer(clusterLayerGroup);
          if (feat) {
            const b = L.geoJSON(feat).getBounds();
            map.fitBounds(b, { padding: [30, 30] });
          }
        }
        renderGadmBoundaries();
        document.getElementById("kec-dropdown-menu").classList.add("hidden");
      }

      function populateKecDropdown(filterText = "") {
        const container = document.getElementById("kec-list-container");
        container.innerHTML = "";
        const q = filterText.trim().toLowerCase();
        PAYLOAD.gadm_klaten.features
          .filter(f => !q || f.properties.name.toLowerCase().includes(q))
          .forEach(function (f) {
            const p = f.properties;
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "w-full text-left px-3 py-2 flex items-center justify-between hover:bg-surface-container-high transition-colors";
            const statusTag = p.name === "Delanggu"
              ? `<span class="text-[9px] font-mono px-1.5 py-0.5 rounded bg-primary/20 text-primary">Aktif • ${TOTAL_CLUSTERS_FMT}</span>`
              : (p.name === "Tulung"
                ? '<span class="text-[9px] font-mono px-1.5 py-0.5 rounded bg-secondary/20 text-secondary">Pengembangan</span>'
                : '<span class="text-[9px] font-mono text-on-surface-variant">GADM 4.1</span>');
            btn.innerHTML = `<div><div class="text-[12px] font-semibold text-on-surface">${p.name}</div><div class="text-[10px] text-on-surface-variant font-mono">${fmtID(p.area_ha, 0)} Ha</div></div>${statusTag}`;
            btn.onclick = function () { selectKecamatan(p.name); };
            container.appendChild(btn);
          });
      }

      // -----------------------------------------------------------------------
      // 5. POPULATE SELECTOR, MODEL BENCHMARK, & EVENT BINDINGS
      // -----------------------------------------------------------------------
      const quickBar = document.getElementById("quick-year-bar");
      PAYLOAD.years_list.forEach(function (yr) {
        const qBtn = document.createElement("button");
        qBtn.type = "button";
        qBtn.className = "quick-yr-btn px-3 py-1 rounded-full font-mono text-[12px] tracking-tight transition-all duration-150 cursor-pointer text-on-surface-variant font-medium hover:text-on-surface hover:bg-surface-container-high/70";
        qBtn.dataset.year = String(yr);
        qBtn.textContent = String(yr);
        qBtn.onclick = function () { setActiveYear(yr); };
        quickBar.appendChild(qBtn);
      });

      const benchList = document.getElementById("model-benchmark-list");
      PAYLOAD.model_benchmark.forEach(function (m) {
        const isNovel = m.model.includes("Agro-Phenological");
        const row = document.createElement("div");
        row.className = "p-2 rounded bg-ground border " + (isNovel ? "border-primary/60" : "border-outline");
        row.innerHTML = `
          <div class="flex items-center justify-between gap-2">
            <span class="font-semibold ${isNovel ? "text-primary" : "text-on-surface"}">${m.model}</span>
            <span class="font-mono font-bold ${isNovel ? "text-primary" : "text-on-surface"}">${fmtID(m.acc, 2)}%</span>
          </div>
          <div class="text-[10px] text-on-surface-variant font-mono mt-0.5">F1-W: ${fmtID(m.f1_w, 2)}% • Recall Srinuk: ${fmtID(m.sr_rec, 2)}%</div>`;
        benchList.appendChild(row);
      });

      populateKecDropdown();
      document.getElementById("kec-dropdown-btn").onclick = function (e) {
        e.stopPropagation();
        document.getElementById("kec-dropdown-menu").classList.toggle("hidden");
      };
      document.getElementById("kec-search-input").oninput = function (e) { populateKecDropdown(e.target.value); };
      document.getElementById("btn-back-delanggu").onclick = function () { selectKecamatan("Delanggu"); };

      // Right Panel Tabs
      function switchTab(tabName) {
        document.querySelectorAll(".tab-btn").forEach(function (b) {
          const active = b.dataset.tab === tabName;
          b.className = "tab-btn py-3 border-b-2 font-label font-semibold text-[12px] whitespace-nowrap " +
            (active ? "border-primary text-primary" : "border-transparent text-on-surface-variant hover:text-on-surface");
          b.setAttribute("aria-selected", active ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach(function (p) {
          const active = p.id === "tab-panel-" + tabName;
          p.classList.toggle("hidden", !active);
          p.classList.toggle("flex", active);
        });
      }
      document.querySelectorAll(".tab-btn").forEach(b => b.onclick = () => switchTab(b.dataset.tab));

      // Map Controls & Left Rail
      document.getElementById("map-zoom-in").onclick = () => map.zoomIn();
      document.getElementById("map-zoom-out").onclick = () => map.zoomOut();
      document.getElementById("map-reset-btn").onclick = () => selectKecamatan(activeKec);
      document.getElementById("rail-home").onclick = () => selectKecamatan("Delanggu");
      document.getElementById("rail-years").onclick = () => document.getElementById("quick-year-bar").classList.toggle("hidden");
      document.getElementById("rail-analytics").onclick = () => switchTab("riwayat");
      document.getElementById("btn-toggle-legend").onclick = () => document.getElementById("map-legend-card").classList.toggle("hidden");

      const toggleLayers = (e) => { e.stopPropagation(); document.getElementById("layer-popover").classList.toggle("hidden"); };
      document.getElementById("map-layers-btn").onclick = toggleLayers;
      document.getElementById("rail-layers").onclick = toggleLayers;
      document.getElementById("btn-close-layers").onclick = () => document.getElementById("layer-popover").classList.add("hidden");

      function setLayerVisibility(key, visible) {
        layerVisibility[key] = visible;
        const chk = document.getElementById("chk-" + key);
        if (chk) chk.checked = visible;
        const legBtn = document.querySelector(`.legend-toggle[data-filter-layer="${key}"]`);
        if (legBtn) legBtn.classList.toggle("opacity-40", !visible);
        if (key === "gadm") renderGadmBoundaries();
        else geoLayer.setStyle(f => styleCluster(f.properties.id));
      }

      ["srinuk", "inpari", "nonsawah", "gadm"].forEach(function (key) {
        document.getElementById("chk-" + key).onchange = function (e) {
          setLayerVisibility(key, e.target.checked);
        };
      });
      document.querySelectorAll(".legend-toggle").forEach(function (btn) {
        btn.onclick = function () {
          const key = btn.dataset.filterLayer;
          setLayerVisibility(key, !layerVisibility[key]);
        };
      });
      document.querySelectorAll("input[name='basemap']").forEach(function (radio) {
        radio.onchange = function (e) {
          map.removeLayer(currentBasemap);
          currentBasemap = basemaps[e.target.value].addTo(map);
        };
      });

      document.getElementById("map-fullscreen-btn").onclick = function () {
        if (!document.fullscreenElement) document.getElementById("app-root").requestFullscreen();
        else document.exitFullscreen();
      };

      // Cluster Search
      document.getElementById("cluster-search").addEventListener("keydown", function (e) {
        if (e.key !== "Enter") return;
        const val = e.target.value.replace("#", "").trim();
        const cid = Number(val);
        const layer = layerByCid.get(cid);
        if (layer) {
          map.fitBounds(layer.getBounds(), { maxZoom: 17, padding: [40, 40] });
          selectCluster(cid, true);
        }
      });

      // Sliders
      document.getElementById("sim-prod-slider").oninput = updateSimulatorAndCharts;
      document.getElementById("sim-rendemen-slider").oninput = updateSimulatorAndCharts;
      document.getElementById("sim-unit-select").onchange = updateSimulatorAndCharts;

      // Export Downloads
      document.getElementById("btn-export-menu").onclick = function (e) {
        e.stopPropagation();
        document.getElementById("export-dropdown").classList.toggle("hidden");
      };
      function triggerDownload(filename, content, mime) {
        const blob = new Blob([content], { type: mime });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url; a.download = filename; a.click();
        URL.revokeObjectURL(url);
      }
      document.getElementById("btn-dl-geojson").onclick = function () {
        const yCl = PAYLOAD.years_data[String(activeYear)].clusters;
        const lbl = { 0: "Non-Sawah", 1: "Varietas Lain (Inpari 32)", 2: "Rojolele Srinuk" };
        const fc = {
          type: "FeatureCollection",
          features: PAYLOAD.clusters_geojson.features.map(f => {
            const r = yCl[String(f.properties.id)];
            return {
              type: "Feature",
              geometry: f.geometry,
              properties: { cluster_id: f.properties.id, area_ha: f.properties.ha, tahun: activeYear, prediksi: lbl[r[0]], puncak_evi: r[1], amplitudo_evi: r[2], d_srinuk: r[3], d_inpari: r[4] }
            };
          })
        };
        triggerDownload(`delanggu_srinuk_${activeYear}_mk.geojson`, JSON.stringify(fc), "application/geo+json");
      };
      document.getElementById("btn-dl-csv").onclick = function () {
        const header = "Tahun,Srinuk_Klaster,Srinuk_Ha,Inpari_Klaster,Inpari_Ha,NonSawah_Klaster,NonSawah_Ha,Est_Gabah_Srinuk_Ton,Est_Beras_Srinuk_Ton\n";
        const rows = PAYLOAD.years_list.map(y => {
          const s = PAYLOAD.years_data[String(y)].summary;
          return [y, s.srinuk_n, s.srinuk_ha, s.inpari_n, s.inpari_ha, s.nonsawah_n, s.nonsawah_ha, s.gkg_srinuk, s.beras_srinuk].join(",");
        }).join("\n");
        triggerDownload("delanggu_tren_srinuk_2019_2025.csv", header + rows, "text/csv;charset=utf-8;");
      };

      // Modal & Outside Click Close
      document.getElementById("btn-info-modal").onclick = () => document.getElementById("info-modal").classList.remove("hidden");
      document.getElementById("btn-close-modal").onclick = () => document.getElementById("info-modal").classList.add("hidden");
      document.addEventListener("click", function (e) {
        if (!e.target.closest("#kec-dropdown-menu") && !e.target.closest("#kec-dropdown-btn")) {
          document.getElementById("kec-dropdown-menu").classList.add("hidden");
        }
        if (!e.target.closest("#export-dropdown") && !e.target.closest("#btn-export-menu")) {
          document.getElementById("export-dropdown").classList.add("hidden");
        }
        if (!e.target.closest("#layer-popover") && !e.target.closest("#map-layers-btn") && !e.target.closest("#rail-layers")) {
          document.getElementById("layer-popover").classList.add("hidden");
        }
      });

      // Initial render
      selectKecamatan(activeKec);
      setActiveYear(activeYear);
      selectCluster(activeCid, false);
    })();
  </script>
</body>
</html>
"""


def generate_stitch_webgis_html(payload):
    """Menulis payload JSON modular ke webapp/data/ dan bundel HTML WebGIS mandiri."""
    print("\n[5/5] Merender Aplikasi WebGIS (Modular WebApp + HTML Mandiri)...", flush=True)
    payload_json = json.dumps(payload, separators=(",", ":"))

    config.WEBAPP_PAYLOAD_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(config.WEBAPP_PAYLOAD_JSON, "w", encoding="utf-8") as f:
        f.write(payload_json)
    payload_mb = config.WEBAPP_PAYLOAD_JSON.stat().st_size / (1024 * 1024)
    print(f" • Payload WebApp disimpan ke: '{config.WEBAPP_PAYLOAD_JSON}' ({payload_mb:.2f} MB)", flush=True)

    html_out = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    config.WEBGIS_KLATEN_HTML.parent.mkdir(parents=True, exist_ok=True)
    with open(config.WEBGIS_KLATEN_HTML, "w", encoding="utf-8") as f:
        f.write(html_out)
    size_mb = config.WEBGIS_KLATEN_HTML.stat().st_size / (1024 * 1024)
    print(f" • WebGIS HTML mandiri disimpan ke: '{config.WEBGIS_KLATEN_HTML}' ({size_mb:.2f} MB)", flush=True)


def main(force_gee=False, recompute=False, kecamatan=config.DEFAULT_KECAMATAN):
    config.ensure_directories()
    print("=" * 78, flush=True)
    print(f" [TAHAP 7] INFERENSI MULTI-TAHUN (2019-2025) & WEBGIS SRINUK-GIS ({kecamatan.upper()})", flush=True)
    print("=" * 78, flush=True)

    if not config.CLUSTERS_OPTIMAL_GEOJSON.exists():
        raise FileNotFoundError(
            f"Berkas '{config.CLUSTERS_OPTIMAL_GEOJSON}' tidak ditemukan! "
            "Jalankan Tahap 01 terlebih dahulu."
        )

    gdf_clusters = gpd.read_file(config.CLUSTERS_OPTIMAL_GEOJSON)
    print(f"Total Klaster Optimal ({kecamatan}): {len(gdf_clusters):,} klaster.", flush=True)

    ts_srinuk, ts_inpari = load_calibrated_agro_templates()
    multiyear_data = run_multiyear_inference(
        gdf_clusters, ts_srinuk, ts_inpari, recompute=recompute, force_gee=force_gee, kecamatan=kecamatan
    )
    payload = build_compact_webgis_payload(gdf_clusters, multiyear_data, ts_srinuk, ts_inpari)
    generate_stitch_webgis_html(payload)

    print("=" * 78, flush=True)
    print(f" SELESAI! Buka '{config.WEBGIS_KLATEN_HTML}' di browser Anda.", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tahap 7: Inferensi Multi-Tahun Delanggu & WebGIS")
    parser.add_argument("--kecamatan", type=str, default=config.DEFAULT_KECAMATAN, help="Nama kecamatan GADM Klaten (default: Delanggu).")
    parser.add_argument("--force-gee", action="store_true", help="Ekstrak ulang profil EVI 2024 dari server GEE.")
    parser.add_argument("--recompute", action="store_true", help="Hitung ulang prediksi multi-tahun 2019-2025.")
    args = parser.parse_args()
    main(force_gee=args.force_gee, recompute=args.recompute, kecamatan=args.kecamatan)
