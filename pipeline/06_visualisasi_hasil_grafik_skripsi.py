"""
06_visualisasi_hasil_grafik_skripsi.py
======================================
Modul Visualisasi Komprehensif Hasil Model Fenologi Siklus Tanam (300 DPI)
Program Studi Teknik Informatika FTIS UNPAR
Penulis: Muhammad Hakim Ghifari (NPM: 6182201096)

DESKRIPSI MODUL:
----------------
Menghasilkan 4 grafik ilmiah resmi Bab 4 Buku Skripsi ke `outputs/figures/`:
1. `01_kurva_fenologi_srinuk_vs_inpari.png` : Kurva Profil Fenologi Rata-rata EVI (±1 sigma).
2. `02_distribusi_metrik_fenologi.png`      : Distribusi Umur Tanaman (LOS) dan Peak EVI.
3. `03_rotasi_tanam_dan_musim.png`          : Proporsi Musim Tanam & Kronologi Rotasi (2019-2026).
4. `04_komparasi_performa_model.png`        : Grafik Batang Komparasi Performa 6 Model (Akurasi 85.40%).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

import config

config.configure_console_utf8()

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = config.MATPLOTLIB_FONT_SANS
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def plot_mean_phenology_curves(df):
    """Plot kurva rata-rata trajektori EVI Rojolele Srinuk vs Inpari 32 (±1 sigma)."""
    feature_cols = [c for c in df.columns if c.startswith("norm_evi_t")]
    timesteps = np.linspace(0, 100, len(feature_cols))

    plt.figure(figsize=(9, 5.5))
    colors = {"Rojolele Srinuk": "#2E7D32", "Inpari 32": "#1565C0"}
    fill_colors = {"Rojolele Srinuk": "#A5D6A7", "Inpari 32": "#90CAF9"}

    for label, group in df.groupby("cycle_label_dynamic"):
        curves = group[feature_cols].values
        mean_curve = np.mean(curves, axis=0)
        std_curve = np.std(curves, axis=0)
        plt.plot(
            timesteps,
            mean_curve,
            label=f"{label} (n={len(group)} siklus)",
            color=colors.get(label, "#333333"),
            linewidth=2.5,
        )
        plt.fill_between(
            timesteps,
            mean_curve - std_curve,
            mean_curve + std_curve,
            color=fill_colors.get(label, "#cccccc"),
            alpha=0.35,
            label=f"±1σ {label}",
        )

    plt.title(
        "Kurva Profil Fenologi Rata-rata EVI (Srinuk vs Inpari 32)\n"
        "Hasil Ekstraksi Siklus Tanam Berbasis Savitzky-Golay (2019–2026)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    plt.xlabel("Progres Siklus Tanam (% dari SOS / Tanam s.d. EOS / Panen)", fontsize=10, labelpad=8)
    plt.ylabel("Nilai EVI", fontsize=10, labelpad=8)
    plt.axvline(x=50, color="gray", linestyle=":", alpha=0.7, label="Fase Puncak / Heading (~50% LOS)")
    plt.legend(loc="lower center", frameon=True, framealpha=0.9, fontsize=9, ncol=2)
    plt.tight_layout()

    out_path = config.FIGURES_DIR / "01_kurva_fenologi_srinuk_vs_inpari.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[PLOT 1] Disimpan ke: {out_path}")


def plot_phenological_metrics(df):
    """Plot distribusi Length of Season (LOS) dan Peak EVI saat heading."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    palette = {"Rojolele Srinuk": "#4CAF50", "Inpari 32": "#2196F3"}

    sns.boxplot(
        data=df,
        x="cycle_label_dynamic",
        y="los_days",
        hue="cycle_label_dynamic",
        palette=palette,
        ax=axes[0],
        width=0.45,
        legend=False,
    )
    sns.stripplot(data=df, x="cycle_label_dynamic", y="los_days", color="black", alpha=0.3, jitter=0.2, size=5, ax=axes[0])
    axes[0].set_title("Distribusi Umur Tanaman (Length of Season / LOS)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Varietas Teridentifikasi", fontsize=10)
    axes[0].set_ylabel("Panjang Siklus (Hari)", fontsize=10)

    sns.boxplot(
        data=df,
        x="cycle_label_dynamic",
        y="pos_evi",
        hue="cycle_label_dynamic",
        palette=palette,
        ax=axes[1],
        width=0.45,
        legend=False,
    )
    sns.stripplot(data=df, x="cycle_label_dynamic", y="pos_evi", color="black", alpha=0.3, jitter=0.2, size=5, ax=axes[1])
    axes[1].set_title("Nilai Maksimum EVI pada Fase Heading (Peak EVI)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Varietas Teridentifikasi", fontsize=10)
    axes[1].set_ylabel("EVI Puncak (pos_evi)", fontsize=10)

    plt.tight_layout()
    out_path = config.FIGURES_DIR / "02_distribusi_metrik_fenologi.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[PLOT 2] Disimpan ke: {out_path}")


def plot_seasonality_and_rotation(df):
    """Plot proporsi penanaman per musim dan kronologi rotasi tanam 2019-2026."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    cross_tab = pd.crosstab(df["season"], df["cycle_label_dynamic"], normalize="index") * 100
    cross_tab.plot(kind="bar", stacked=True, color=["#2196F3", "#4CAF50"], ax=axes[0], edgecolor="white", width=0.5)
    axes[0].set_title(
        "Proporsi Varietas Berdasarkan Musim Tanam\n(Membuktikan Srinuk Dominan di Kemarau/MK)",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_xlabel("Musim Tanam", fontsize=10)
    axes[0].set_ylabel("Persentase Penanaman (%)", fontsize=10)
    axes[0].set_xticklabels(["Musim Hujan (MH / Rendengan)", "Musim Kemarau (MK / Gadu)"], rotation=0)
    axes[0].legend(title="Varietas", loc="upper right")

    for p in axes[0].patches:
        width, height = p.get_width(), p.get_height()
        if height > 5:
            x, y = p.get_xy()
            axes[0].text(
                x + width / 2,
                y + height / 2,
                f"{height:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                fontsize=9,
            )

    sample_clusters = df["cluster_id"].drop_duplicates().head(8).values
    df_sample = df[df["cluster_id"].isin(sample_clusters)].copy()
    df_sample["sos_year"] = (
        pd.to_datetime(df_sample["sos_date"]).dt.year
        + pd.to_datetime(df_sample["sos_date"]).dt.dayofyear / 365.25
    )
    df_sample["eos_year"] = (
        pd.to_datetime(df_sample["eos_date"]).dt.year
        + pd.to_datetime(df_sample["eos_date"]).dt.dayofyear / 365.25
    )

    color_map = {"Rojolele Srinuk": "#2E7D32", "Inpari 32": "#1565C0"}
    for cid in sample_clusters:
        c_cycles = df_sample[df_sample["cluster_id"] == cid]
        for _, row in c_cycles.iterrows():
            axes[1].barh(
                y=f"Petak #{cid}",
                left=row["sos_year"],
                width=(row["eos_year"] - row["sos_year"]),
                color=color_map.get(row["cycle_label_dynamic"], "#999999"),
                height=0.55,
                edgecolor="black",
                linewidth=0.5,
            )

    axes[1].set_title(
        "Kronologi Siklus Tanam Berurutan (Rotasi Selang-Seling)\n"
        "Sampel 8 Petak Sawah Delanggu (2019–2026)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel("Tahun Pengamatan Satelit Sentinel-2 & Landsat", fontsize=10)
    axes[1].set_xlim(2019, 2026.5)

    legend_elements = [
        Patch(facecolor="#1565C0", edgecolor="black", label="Inpari 32 (MH / Rendengan)"),
        Patch(facecolor="#2E7D32", edgecolor="black", label="Rojolele Srinuk (MK / Gadu)"),
    ]
    axes[1].legend(handles=legend_elements, loc="upper left", fontsize=8.5)

    plt.tight_layout()
    out_path = config.FIGURES_DIR / "03_rotasi_tanam_dan_musim.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[PLOT 3] Disimpan ke: {out_path}")


def plot_model_comparison():
    """Plot grafik batang komparasi performa 6 model klasifikasi (Stratified 5-Fold CV)."""
    if not config.MODEL_COMPARISON_CSV.exists():
        print(f"[WARN] File '{config.MODEL_COMPARISON_CSV}' belum ada. Plot komparasi dilewati.")
        return

    df_perf = pd.read_csv(config.MODEL_COMPARISON_CSV)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(df_perf))
    width = 0.25

    rects1 = ax.bar(x - width, df_perf["Akurasi (%)"], width, label="Akurasi Total (%)", color="#455A64")
    rects2 = ax.bar(x, df_perf["F1-Score Weighted (%)"], width, label="F1-Score Rata-rata (%)", color="#0288D1")
    rects3 = ax.bar(x + width, df_perf["Srinuk F1-Score (%)"], width, label="F1-Score Rojolele Srinuk (%)", color="#2E7D32")

    ax.set_title(
        "Komparasi Performa Model Klasifikasi Varietas Per-Siklus Tanam\n"
        "(Stratified 5-Fold Cross Validation - 274 Siklus)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Nilai Metrik (%)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(df_perf["Model"], fontsize=8.5, rotation=18, ha="right")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper left", frameon=True)

    def autolabel(rects):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.tight_layout()
    out_path = config.FIGURES_DIR / "04_komparasi_performa_model.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[PLOT 4] Disimpan ke: {out_path}")


def main():
    config.ensure_directories()
    print("=========================================================================")
    print(" [TAHAP 6] GENERASI VISUALISASI ILMIAH HASIL MODEL SIKLUS TANAM")
    print("=========================================================================")

    if not config.DATASET_CYCLES_CSV.exists():
        raise FileNotFoundError(
            f"Data siklus tanam '{config.DATASET_CYCLES_CSV}' tidak ditemukan. "
            "Jalankan Tahap 04 terlebih dahulu."
        )

    df = pd.read_csv(config.DATASET_CYCLES_CSV)
    plot_mean_phenology_curves(df)
    plot_phenological_metrics(df)
    plot_seasonality_and_rotation(df)
    plot_model_comparison()

    print(f"\n[SUKSES] Seluruh visualisasi ilmiah Bab 4 disimpan di: '{config.FIGURES_DIR}'")


if __name__ == "__main__":
    main()
