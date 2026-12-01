"""
05_pelatihan_evaluasi_model_agro_twdtw.py
=========================================
Modul Pelatihan, Evaluasi Komparatif, Diagnostik Robustnes, dan Ekspor Model
Klasifikasi Hierarkis Dua Tahap (Tahap 1: Sawah vs Non-Sawah; Tahap 2: Agro-TWDTW).
Program Studi Teknik Informatika FTIS UNPAR
Penulis: Muhammad Hakim Ghifari (NPM: 6182201096)

DESKRIPSI MODUL:
----------------
1. Evaluasi Tahap 1 (Sawah vs Non-Sawah) pada 52 klaster ground truth menggunakan
   dual-threshold (Amplitudo EVI >= 0.18 dan Puncak EVI >= 0.38) pada profil
   Savitzky-Golay 2024 serta komposit 20-harian 2024.
2. Benchmark Komparatif 6 Model pada 274 siklus tanam (`dataset_crop_cycles.csv`)
   dengan protokol Stratified 5-Fold Cross-Validation:
   - KNN-DTW Standar (Vico Baseline r=4, k=5)
   - KNN-Euclidean (k=5)
   - Random Forest (Kurva Saja)
   - Random Forest + Metrik Fenologi
   - Random Forest Agro-Fenologi
   - Agro-Phenological KNN-DTW (TWDTW Hakim, r=4, k=5, w_season=2.0, w_los=0.3)
3. Evaluasi Diagnostik Tambahan: StratifiedGroupKFold per `cluster_id` dan
   evaluasi khusus subset Musim Kemarau (MK-only).
4. Pelatihan final Agro-TWDTW pada seluruh 274 siklus dan ekspor bundel model ke
   `outputs/models/agro_twdtw_bundle.joblib`.
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from tslearn.utils import to_time_series

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

import config
from agro_twdtw import AgroDTWMetric, FastDTWWrapper, smooth_series

config.configure_console_utf8()
plt.rcParams["font.sans-serif"] = config.MATPLOTLIB_FONT_SANS


def evaluate_stage1_sawah_vs_nonsawah():
    """Mengevaluasi penyaringan Tahap 1 (Sawah vs Non-Sawah) pada 52 klaster ground truth."""
    print("\n[TAHAP 1] Evaluasi Penyaringan Lahan Sawah Aktif vs Non-Sawah (52 Klaster GT)...")
    if not config.CLUSTER_LABELS_CSV.exists():
        print(f"[WARN] '{config.CLUSTER_LABELS_CSV}' tidak ditemukan; evaluasi Tahap 1 dilewati.")
        return None

    gt_df = pd.read_csv(config.CLUSTER_LABELS_CSV)
    y_true = (gt_df["kelas_sawah"] == "sawah").astype(int).values
    stage1_rows = []
    cm_for_plot = None

    # A. Evaluasi berbasis deret waktu Savitzky-Golay tahun 2024 (data murni Tahap 3)
    if config.TS_GT_LONG_CSV.exists():
        ts_df = pd.read_csv(config.TS_GT_LONG_CSV)
        ts_df["date_dt"] = pd.to_datetime(ts_df["date"].astype(str))
        preds_sg = []
        for _, r in gt_df.iterrows():
            cid = int(r["cluster_id"])
            sub = ts_df[ts_df["cluster_id"] == cid].sort_values("date_dt").drop_duplicates("date_dt")
            if sub.empty:
                preds_sg.append(0)
                continue
            full_dates = pd.date_range(sub["date_dt"].min(), sub["date_dt"].max(), freq="5D")
            res = pd.merge_asof(
                pd.DataFrame({"date_dt": full_dates}),
                sub[["date_dt", "evi"]],
                on="date_dt",
                direction="nearest",
                tolerance=pd.Timedelta("10D"),
            )
            res["evi"] = res["evi"].interpolate(method="linear").bfill().ffill()
            sm = smooth_series(res["evi"].values, config.SAVGOL_WINDOW, config.SAVGOL_POLYORDER)
            mask_2024 = (res["date_dt"] >= "2024-01-01") & (res["date_dt"] <= "2024-12-31")
            sm_2024 = sm[mask_2024] if mask_2024.any() else sm
            amp = float(np.max(sm_2024) - np.min(sm_2024))
            pmax = float(np.max(sm_2024))
            preds_sg.append(int(amp >= config.STAGE1_MIN_AMPLITUDE and pmax >= config.STAGE1_MIN_PEAK_EVI))

        y_pred_sg = np.array(preds_sg)
        cm_for_plot = confusion_matrix(y_true, y_pred_sg)
        stage1_rows.append({
            "Sumber_Profil_2024": "Deret Waktu Murni 2024 (Savitzky-Golay)",
            "Jumlah_Klaster_GT": len(y_true),
            "Amplitudo_Min": config.STAGE1_MIN_AMPLITUDE,
            "EVI_Max_Min": config.STAGE1_MIN_PEAK_EVI,
            "Akurasi (%)": round(accuracy_score(y_true, y_pred_sg) * 100, 2),
            "Precision_Sawah (%)": round(precision_score(y_true, y_pred_sg, zero_division=0) * 100, 2),
            "Recall_Sawah (%)": round(recall_score(y_true, y_pred_sg, zero_division=0) * 100, 2),
            "F1_Sawah (%)": round(f1_score(y_true, y_pred_sg, zero_division=0) * 100, 2),
            "TP": int(cm_for_plot[1, 1]),
            "TN": int(cm_for_plot[0, 0]),
            "FP": int(cm_for_plot[0, 1]),
            "FN": int(cm_for_plot[1, 0]),
        })

    # B. Evaluasi berbasis cache profil 8-interval komposit MK 2024 (input Tahap 7)
    if config.CACHE_EVI_2024_JSON.exists():
        with open(config.CACHE_EVI_2024_JSON, "r", encoding="utf-8") as f:
            prof2024 = {int(k): v for k, v in json.load(f).items()}
        matched_gt = len(set(gt_df["cluster_id"].astype(int)) & set(prof2024.keys()))
        if matched_gt >= max(1, len(gt_df) // 2):
            preds_comp = []
            for _, r in gt_df.iterrows():
                arr = np.array(prof2024.get(int(r["cluster_id"]), [0.25] * 8))
                amp = float(np.max(arr) - np.min(arr))
                pmax = float(np.max(arr))
                preds_comp.append(int(amp >= config.STAGE1_MIN_AMPLITUDE and pmax >= config.STAGE1_MIN_PEAK_EVI))
            y_pred_comp = np.array(preds_comp)
            cm_comp = confusion_matrix(y_true, y_pred_comp)
            if cm_for_plot is None:
                cm_for_plot = cm_comp
            stage1_rows.append({
                "Sumber_Profil_2024": "Komposit 8-Interval MK 2024 (Cache Inferensi)",
                "Jumlah_Klaster_GT": len(y_true),
                "Amplitudo_Min": config.STAGE1_MIN_AMPLITUDE,
                "EVI_Max_Min": config.STAGE1_MIN_PEAK_EVI,
                "Akurasi (%)": round(accuracy_score(y_true, y_pred_comp) * 100, 2),
                "Precision_Sawah (%)": round(precision_score(y_true, y_pred_comp, zero_division=0) * 100, 2),
                "Recall_Sawah (%)": round(recall_score(y_true, y_pred_comp, zero_division=0) * 100, 2),
                "F1_Sawah (%)": round(f1_score(y_true, y_pred_comp, zero_division=0) * 100, 2),
                "TP": int(cm_comp[1, 1]),
                "TN": int(cm_comp[0, 0]),
                "FP": int(cm_comp[0, 1]),
                "FN": int(cm_comp[1, 0]),
            })
        else:
            print(f"[INFO] Cache 2024 belum sinkron dengan GT terbaru ({matched_gt}/{len(gt_df)}); evaluasi cache MK 2024 dilewati.")

    if not stage1_rows:
        return None

    df_stage1 = pd.DataFrame(stage1_rows)
    df_stage1.to_csv(config.STAGE1_EVAL_CSV, index=False)
    print(df_stage1.to_string(index=False))
    print(f"[SIMPAN] Evaluasi Tahap 1 disimpan ke: '{config.STAGE1_EVAL_CSV}'")

    if cm_for_plot is not None:
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm_for_plot,
            annot=True,
            fmt="d",
            cmap="Greens",
            xticklabels=["Non-Sawah", "Sawah"],
            yticklabels=["Non-Sawah", "Sawah"],
            cbar=False,
            annot_kws={"size": 11, "weight": "bold"},
        )
        plt.title(
            f"Confusion Matrix Tahap 1 (Sawah vs Non-Sawah)\n"
            f"Amplitudo >= {config.STAGE1_MIN_AMPLITUDE}, EVI_max >= {config.STAGE1_MIN_PEAK_EVI}",
            fontsize=9,
            fontweight="bold",
            pad=10,
        )
        plt.xlabel("Prediksi Tahap 1", fontsize=9)
        plt.ylabel("Ground Truth Lapangan", fontsize=9)
        plt.tight_layout()
        cm1_path = config.FIGURES_DIR / "cm_tahap1_sawah_vs_nonsawah.png"
        plt.savefig(cm1_path, dpi=200)
        plt.close()
        print(f"[SIMPAN] Confusion Matrix Tahap 1 disimpan ke: '{cm1_path}'")

    return df_stage1


def _compute_metrics_row(name, kategori, y_true, y_pred, srinuk_idx):
    """Menghitung metrik klasifikasi global dan spesifik kelas target Rojolele Srinuk."""
    return {
        "Model": name,
        "Kategori": kategori,
        "Akurasi (%)": round(accuracy_score(y_true, y_pred) * 100, 2),
        "Precision Weighted (%)": round(precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100, 2),
        "Recall Weighted (%)": round(recall_score(y_true, y_pred, average="weighted", zero_division=0) * 100, 2),
        "F1-Score Weighted (%)": round(f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100, 2),
        "Srinuk Precision (%)": round(precision_score(y_true == srinuk_idx, y_pred == srinuk_idx, zero_division=0) * 100, 2),
        "Srinuk Recall (%)": round(recall_score(y_true == srinuk_idx, y_pred == srinuk_idx, zero_division=0) * 100, 2),
        "Srinuk F1-Score (%)": round(f1_score(y_true == srinuk_idx, y_pred == srinuk_idx, zero_division=0) * 100, 2),
    }


def evaluate_supplementary_diagnostics(df, curve_cols, y_enc, srinuk_idx):
    """
    Menjalankan uji ketahanan metodologis:
    1. StratifiedGroupKFold berdasarkan `cluster_id` (mencegah kebocoran antar-siklus satu petak).
    2. Stratified 5-Fold CV khusus pada siklus Musim Kemarau (MK-only, meniadakan bias musim).
    """
    print("\n[DIAGNOSTIK] Uji Ketahanan GroupKFold (per cluster_id) & Subset MK-Only...")
    diag_rows = []
    X_agro_all = np.hstack([df[curve_cols].values, df[["is_kemarau", "los_norm"]].values])
    X_curve_all = df[curve_cols].values
    groups = df["cluster_id"].values

    min_groups_per_class = int(df.groupby("cycle_label_dynamic")["cluster_id"].nunique().min())
    n_splits_group = max(2, min(config.CV_N_SPLITS, min_groups_per_class))
    sgkf = StratifiedGroupKFold(n_splits=n_splits_group)
    for model_name, X_mat, clf in [
        (
            "KNN-DTW Standar (StratifiedGroupKFold cluster_id)",
            X_curve_all,
            KNeighborsClassifier(n_neighbors=config.KNN_K, metric=FastDTWWrapper(radius=config.DTW_RADIUS)),
        ),
        (
            "Agro-TWDTW Hakim (StratifiedGroupKFold cluster_id)",
            X_agro_all,
            KNeighborsClassifier(
                n_neighbors=config.KNN_K,
                metric=AgroDTWMetric(radius=config.DTW_RADIUS, w_season=config.W_SEASON, w_los=config.W_LOS),
            ),
        ),
    ]:
        y_pred_g = cross_val_predict(clf, X_mat, y_enc, cv=sgkf, groups=groups)
        diag_rows.append(_compute_metrics_row(model_name, "GroupKFold (Anti-Leakage)", y_enc, y_pred_g, srinuk_idx))

    # Subset khusus Musim Kemarau (MK): S_A == S_B == 1 sehingga penalti musim = 0
    df_mk = df[df["season"] == "Kemarau (MK)"].copy().reset_index(drop=True)
    y_mk = (df_mk["cycle_label_dynamic"] == "Rojolele Srinuk").astype(int).values
    df_mk["los_norm_mk"] = (df_mk["los_days"] - df_mk["los_days"].mean()) / df_mk["los_days"].std()
    X_mk_curve = df_mk[curve_cols].values
    X_mk_agro = np.hstack([df_mk[curve_cols].values, df_mk[["is_kemarau", "los_norm_mk"]].values])
    skf_mk = StratifiedKFold(n_splits=config.CV_N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)

    for model_name, X_mat, clf in [
        (
            "KNN-DTW Standar (Subset MK-Only)",
            X_mk_curve,
            KNeighborsClassifier(n_neighbors=config.KNN_K, metric=FastDTWWrapper(radius=config.DTW_RADIUS)),
        ),
        (
            "Agro-TWDTW Hakim (Subset MK-Only)",
            X_mk_agro,
            KNeighborsClassifier(
                n_neighbors=config.KNN_K,
                metric=AgroDTWMetric(radius=config.DTW_RADIUS, w_season=config.W_SEASON, w_los=config.W_LOS),
            ),
        ),
    ]:
        y_pred_mk = cross_val_predict(clf, X_mat, y_mk, cv=skf_mk)
        diag_rows.append(_compute_metrics_row(model_name, f"MK-Only (n={len(df_mk)})", y_mk, y_pred_mk, 1))

    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(config.DIAGNOSTIC_EVAL_CSV, index=False)
    print(df_diag[["Model", "Kategori", "Akurasi (%)", "Srinuk Precision (%)", "Srinuk Recall (%)", "Srinuk F1-Score (%)"]].to_string(index=False))
    print(f"[SIMPAN] Diagnostik ketahanan disimpan ke: '{config.DIAGNOSTIC_EVAL_CSV}'")
    return df_diag


def main():
    config.ensure_directories()
    print("=========================================================================")
    print(" [TAHAP 5] PELATIHAN & EVALUASI KOMPARATIF MODEL KLASIFIKASI (AGRO-TWDTW)")
    print("=========================================================================")

    # 1. Evaluasi Tahap 1 (Sawah vs Non-Sawah)
    evaluate_stage1_sawah_vs_nonsawah()

    # 2. Validasi dataset 274 siklus hasil Tahap 4
    if not config.DATASET_CYCLES_CSV.exists():
        raise FileNotFoundError(
            f"Dataset '{config.DATASET_CYCLES_CSV}' tidak ditemukan! "
            "Jalankan '04_ekstraksi_siklus_tanam_fenologi.py' terlebih dahulu."
        )

    df = pd.read_csv(config.DATASET_CYCLES_CSV)
    print(f"\n[TAHAP 2] Membaca dataset siklus tanam: {len(df)} total siklus ({df['cluster_id'].nunique()} klaster unik).")
    print("\nDistribusi Ground Truth Siklus Lapangan:")
    print(df["cycle_label_dynamic"].value_counts())

    curve_cols = [c for c in df.columns if c.startswith("norm_evi_t")]
    metric_cols = ["los_days", "pos_evi", "amplitude_evi"]

    df["is_kemarau"] = (df["season"] == "Kemarau (MK)").astype(float)
    los_mean = float(df["los_days"].mean())
    los_std = float(df["los_days"].std())
    df["los_norm"] = (df["los_days"] - los_mean) / los_std

    X_curve = df[curve_cols].values
    X_curve_metrics = df[curve_cols + metric_cols].values
    X_full_rf = df[curve_cols + metric_cols + ["is_kemarau"]].values
    X_agro_dtw = np.hstack([df[curve_cols].values, df[["is_kemarau", "los_norm"]].values])

    y = df["cycle_label_dynamic"].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = le.classes_
    srinuk_idx = list(classes).index("Rojolele Srinuk")
    print(f"\n[INFO] Indeks Kelas Target: 0={classes[0]}, 1={classes[1]}")

    skf = StratifiedKFold(n_splits=config.CV_N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)

    experiments = [
        {
            "name": "KNN-DTW Standar (Vico Baseline r=4, k=5)",
            "X": X_curve,
            "model": KNeighborsClassifier(n_neighbors=config.KNN_K, metric=FastDTWWrapper(radius=config.DTW_RADIUS)),
            "kategori": "Shape-based (Standard DTW)",
        },
        {
            "name": "KNN-Euclidean (k=5)",
            "X": X_curve,
            "model": KNeighborsClassifier(n_neighbors=config.KNN_K, metric="euclidean"),
            "kategori": "Shape-based (Euclidean)",
        },
        {
            "name": "Random Forest (Kurva Saja)",
            "X": X_curve,
            "model": RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE),
            "kategori": "Machine Learning (Curve Only)",
        },
        {
            "name": "Random Forest + Metrik Fenologi",
            "X": X_curve_metrics,
            "model": RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE),
            "kategori": "Phenology-Enriched",
        },
        {
            "name": "Random Forest Agro-Fenologi",
            "X": X_full_rf,
            "model": RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE),
            "kategori": "Full Agro-Phenology",
        },
        {
            "name": "Agro-Phenological KNN-DTW (TWDTW Hakim)",
            "X": X_agro_dtw,
            "model": KNeighborsClassifier(
                n_neighbors=config.KNN_K,
                metric=AgroDTWMetric(radius=config.DTW_RADIUS, w_season=config.W_SEASON, w_los=config.W_LOS),
            ),
            "kategori": "Agro-DTW (Novelty Skripsi)",
        },
    ]

    results = []
    print("\n[PROSES EVALUASI STRATIFIED 5-FOLD CROSS-VALIDATION (274 SIKLUS)]")
    print("-------------------------------------------------------------------------")

    for exp in experiments:
        name = exp["name"]
        print(f"\n>>> Menguji Model: {name} ...")
        y_pred = cross_val_predict(exp["model"], exp["X"], y_enc, cv=skf)
        row = _compute_metrics_row(name, exp["kategori"], y_enc, y_pred, srinuk_idx)
        results.append(row)

        print(f" • Akurasi Total       : {row['Akurasi (%)']:.2f}%")
        print(f" • F1-Score Weighted   : {row['F1-Score Weighted (%)']:.2f}%")
        print(f" • Srinuk Precision    : {row['Srinuk Precision (%)']:.2f}%")
        print(f" • Srinuk Recall       : {row['Srinuk Recall (%)']:.2f}%")
        print(f" • Srinuk F1-Score     : {row['Srinuk F1-Score (%)']:.2f}%")

        cm = confusion_matrix(y_enc, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
            cbar=False,
            annot_kws={"size": 11, "weight": "bold"},
        )
        plt.title(f"Confusion Matrix\n{name}", fontsize=9, fontweight="bold", pad=10)
        plt.xlabel("Prediksi Model", fontsize=9)
        plt.ylabel("Ground Truth Lapangan", fontsize=9)
        plt.tight_layout()

        safe_name = (
            name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("+", "plus")
            .replace(",", "")[:25]
        )
        plt.savefig(config.FIGURES_DIR / f"cm_{safe_name}.png", dpi=200)
        plt.close()

    df_results = pd.DataFrame(results)
    print("\n=========================================================================")
    print(" [TABEL PERBANDINGAN PERFORMA LENGKAP MODEL SIKLUS TANAM]")
    print("=========================================================================")
    print(
        df_results[
            ["Model", "Akurasi (%)", "F1-Score Weighted (%)", "Srinuk Precision (%)", "Srinuk Recall (%)", "Srinuk F1-Score (%)"]
        ].to_string(index=False)
    )

    df_results.to_csv(config.MODEL_COMPARISON_CSV, index=False)
    print(f"\n[SIMPAN] Tabel komparasi disimpan ke: '{config.MODEL_COMPARISON_CSV}'")

    # 3. Diagnostik Tambahan (GroupKFold & MK-Only)
    evaluate_supplementary_diagnostics(df, curve_cols, y_enc, srinuk_idx)

    # 4. Latih model Agro-TWDTW final pada seluruh 274 siklus & simpan ke bundle joblib
    final_model = KNeighborsClassifier(
        n_neighbors=config.KNN_K,
        metric=AgroDTWMetric(radius=config.DTW_RADIUS, w_season=config.W_SEASON, w_los=config.W_LOS),
    )
    final_model.fit(X_agro_dtw, y_enc)

    mk_srinuk = df[(df["season"] == "Kemarau (MK)") & (df["cycle_label_dynamic"] == "Rojolele Srinuk")]
    mk_inpari = df[(df["season"] == "Kemarau (MK)") & (df["cycle_label_dynamic"] == "Inpari 32")]

    bundle = {
        "model": final_model,
        "label_encoder": le,
        "curve_cols": curve_cols,
        "los_mean": los_mean,
        "los_std": los_std,
        "mk_templates_srinuk": [to_time_series(t) for t in mk_srinuk[curve_cols].values],
        "mk_templates_inpari": [to_time_series(t) for t in mk_inpari[curve_cols].values],
        "params": {
            "k": config.KNN_K,
            "dtw_radius": config.DTW_RADIUS,
            "w_season": config.W_SEASON,
            "w_los": config.W_LOS,
            "stage1_min_amplitude": config.STAGE1_MIN_AMPLITUDE,
            "stage1_min_peak_evi": config.STAGE1_MIN_PEAK_EVI,
            "n_cycles_train": len(df),
        },
    }
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.MODEL_BUNDLE_PATH)
    print(f"[SIMPAN] Bundel model final Agro-TWDTW disimpan ke: '{config.MODEL_BUNDLE_PATH}'")


if __name__ == "__main__":
    main()
