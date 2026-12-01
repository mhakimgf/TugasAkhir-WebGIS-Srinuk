"""
04_ekstraksi_siklus_tanam_fenologi.py
=====================================
Modul Ekstraksi Siklus Tanam Fenologi Padi Sawah (Crop Cycle Segmentation)
Program Studi Teknik Informatika FTIS UNPAR
Penulis: Muhammad Hakim Ghifari (NPM: 6182201096)

FUNGSI UTAMA MODUL:
1. Membaca deret waktu EVI 52 klaster ground truth (`timeseries_long_delanggu_clusters.csv`),
   atau menurunkannya otomatis dari deret waktu penuh jika belum tersedia.
2. Melakukan resampling 5-harian + interpolasi linier + penapisan Savitzky-Golay (W=9, d=2).
3. Mendeteksi titik fenologi SOS, POS, EOS serta durasi umur tanam (LOS = EOS - SOS).
4. Menormalisasi kurva EVI ke 20 titik waktu dan menerapkan pelabelan dinamis berbasis
   rotasi tanam lokal (Srinuk di MK, Inpari 32 di MH).
5. Menyimpan hasil akhir ke `data/processed/dataset_crop_cycles.csv` (274 siklus bersih).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

import config
from agro_twdtw import smooth_series

config.configure_console_utf8()


def extract_cycles_for_cluster(df_c, cluster_id, kelas_sawah, varietas_gt):
    """Mengekstraksi siklus tanam individual untuk satu klaster superpixel (2019-2026)."""
    df_c = df_c.sort_values("date_dt").drop_duplicates("date_dt").reset_index(drop=True)

    full_dates = pd.date_range(df_c["date_dt"].min(), df_c["date_dt"].max(), freq="5D")
    df_resampled = pd.merge_asof(
        pd.DataFrame({"date_dt": full_dates}),
        df_c[["date_dt", "evi"]],
        on="date_dt",
        direction="nearest",
        tolerance=pd.Timedelta("10D"),
    )
    df_resampled["evi"] = df_resampled["evi"].interpolate(method="linear").bfill().ffill()

    evi_smooth = smooth_series(
        df_resampled["evi"].values,
        window_length=config.SAVGOL_WINDOW,
        polyorder=config.SAVGOL_POLYORDER,
    )
    dates = df_resampled["date_dt"].values

    amp = np.percentile(evi_smooth, 95) - np.percentile(evi_smooth, 5)
    if kelas_sawah == "non-sawah" or amp < 0.25:
        return []

    peaks, _ = find_peaks(evi_smooth, height=0.40, distance=12, prominence=0.15)
    cycles = []

    for i, p_idx in enumerate(peaks):
        pos_date = pd.to_datetime(dates[p_idx])
        pos_evi = float(evi_smooth[p_idx])

        left_bound = max(0, p_idx - 16)
        if i > 0 and peaks[i - 1] > left_bound:
            left_bound = peaks[i - 1]
        sos_idx = left_bound + int(np.argmin(evi_smooth[left_bound:p_idx]))
        sos_date = pd.to_datetime(dates[sos_idx])
        sos_evi = float(evi_smooth[sos_idx])

        right_bound = min(len(evi_smooth), p_idx + 16)
        if i < len(peaks) - 1 and peaks[i + 1] < right_bound:
            right_bound = peaks[i + 1]
        eos_idx = p_idx + int(np.argmin(evi_smooth[p_idx:right_bound]))
        eos_date = pd.to_datetime(dates[eos_idx])
        eos_evi = float(evi_smooth[eos_idx])

        los_days = (eos_date - sos_date).days
        if config.MIN_LOS_DAYS <= los_days <= config.MAX_LOS_DAYS:
            season = "Kemarau (MK)" if 6 <= pos_date.month <= 11 else "Hujan (MH)"

            cycle_evi = evi_smooth[sos_idx : eos_idx + 1]
            x_old = np.linspace(0, 1, len(cycle_evi))
            x_new = np.linspace(0, 1, config.CURVE_POINTS)
            norm_evi = np.interp(x_new, x_old, cycle_evi)

            if varietas_gt == "Rojolele Srinuk":
                cycle_label = "Rojolele Srinuk" if season == "Kemarau (MK)" else "Inpari 32"
            elif varietas_gt == "Inpari 32":
                cycle_label = "Inpari 32"
            else:
                continue

            record = {
                "cycle_id": f"c_{cluster_id}_{pos_date.strftime('%Y%m%d')}",
                "cluster_id": cluster_id,
                "year": pos_date.year,
                "season": season,
                "sos_date": sos_date.strftime("%Y-%m-%d"),
                "pos_date": pos_date.strftime("%Y-%m-%d"),
                "eos_date": eos_date.strftime("%Y-%m-%d"),
                "los_days": los_days,
                "sos_evi": round(sos_evi, 4),
                "pos_evi": round(pos_evi, 4),
                "eos_evi": round(eos_evi, 4),
                "amplitude_evi": round(pos_evi - min(sos_evi, eos_evi), 4),
                "cluster_gt_static": varietas_gt,
                "cycle_label_dynamic": cycle_label,
            }
            for t_step, val in enumerate(norm_evi):
                record[f"norm_evi_t{t_step+1:02d}"] = round(float(val), 4)
            cycles.append(record)

    return cycles


def load_ground_truth_timeseries():
    """Memuat deret waktu 52 klaster ground truth (menurunkan dari full CSV bila perlu)."""
    if config.TS_GT_LONG_CSV.exists():
        return pd.read_csv(config.TS_GT_LONG_CSV)

    if config.TS_FULL_LONG_CSV.exists() and config.CLUSTER_LABELS_CSV.exists():
        print(f"[INFO] Menurunkan '{config.TS_GT_LONG_CSV.name}' dari '{config.TS_FULL_LONG_CSV.name}'...")
        gt_ids = set(pd.read_csv(config.CLUSTER_LABELS_CSV)["cluster_id"].astype(int))
        df_full = pd.read_csv(config.TS_FULL_LONG_CSV)
        df_sub = df_full[df_full["cluster_id"].isin(gt_ids)].copy()
        df_sub.to_csv(config.TS_GT_LONG_CSV, index=False)
        return df_sub

    raise FileNotFoundError(
        f"Berkas deret waktu '{config.TS_GT_LONG_CSV}' tidak ditemukan. "
        "Jalankan Tahap 03 terlebih dahulu."
    )


def main():
    config.ensure_directories()
    print("=========================================================================")
    print(" [TAHAP 4] EKSTRAKSI SIKLUS TANAM FENOLOGI (BOSCHETTI ET AL., 2017)")
    print("=========================================================================")

    if not config.CLUSTER_LABELS_CSV.exists():
        raise FileNotFoundError(f"File ground truth '{config.CLUSTER_LABELS_CSV}' tidak ditemukan!")

    df = load_ground_truth_timeseries()
    df["date_dt"] = pd.to_datetime(df["date"].astype(str))
    df_modern = df[(df["date_dt"] >= config.TS_START_DATE) & (df["date_dt"] <= config.TS_END_DATE)].copy()

    print(f" • Jumlah observasi 2019-2026 : {len(df_modern):,} baris data")
    print(f" • Jumlah klaster superpixel  : {df_modern['cluster_id'].nunique()} klaster")

    gt_df = pd.read_csv(config.CLUSTER_LABELS_CSV)
    gt_map = dict(zip(gt_df["cluster_id"], gt_df["varietas"]))
    kelas_map = dict(zip(gt_df["cluster_id"], gt_df["kelas_sawah"]))

    all_cycles = []
    for c_id in df_modern["cluster_id"].unique():
        sub_df = df_modern[df_modern["cluster_id"] == c_id]
        all_cycles.extend(
            extract_cycles_for_cluster(
                sub_df,
                c_id,
                kelas_map.get(c_id, "sawah"),
                gt_map.get(c_id, "sawah"),
            )
        )

    df_cycles = pd.DataFrame(all_cycles)
    print(f"\n[HASIL] Total Siklus Tanam Berhasil Terekstraksi: {len(df_cycles)} siklus!")
    print(
        f" • Rata-rata siklus per klaster sawah: "
        f"{len(df_cycles) / max(1, df_cycles['cluster_id'].nunique()):.1f} siklus (2019-2026)"
    )
    print("\nDistribusi Tipe Musim Tanam:")
    print(df_cycles["season"].value_counts())
    print("\nDistribusi Label Dinamis Varietas (Memperhitungkan Rotasi Tanam Lapangan):")
    print(df_cycles["cycle_label_dynamic"].value_counts())
    print("\nStatistik Deskriptif Durasi Siklus (LOS) dalam Satuan Hari:")
    print(df_cycles.groupby("cycle_label_dynamic")["los_days"].describe()[["mean", "std", "min", "50%", "max"]])

    df_cycles.to_csv(config.DATASET_CYCLES_CSV, index=False)
    print(f"\n[SUKSES] Dataset siklus tanam disimpan ke: '{config.DATASET_CYCLES_CSV}'")


if __name__ == "__main__":
    main()
