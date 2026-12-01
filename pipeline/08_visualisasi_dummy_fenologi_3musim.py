"""
08_visualisasi_dummy_fenologi_3musim.py
=======================================
Modul Visualisasi Dummy Dinamika Fenologi EVI Padi Inpari 32 vs Rojolele Srinuk
pada 3 Region Musim Tanam Resmi Kabupaten Klaten (MT-1, MT-2, MT-3), serta
pemetaannya ke penalti musim biner Agro-TWDTW (S=0 Musim Hujan vs S=1 Musim Kemarau).

KELUARAN MODUL:
1. `outputs/figures/grafik_dummy_srinuk_vs_inpari_single.png`
2. `outputs/figures/grafik_dummy_srinuk_vs_inpari_musim.png`
(Jika folder induk `../SKRIPSI HAKIM/Gambar/` tersedia, salinan juga disinkronkan.)
"""

import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

import config

config.configure_console_utf8()

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = config.MATPLOTLIB_FONT_SANS


def _bell_curve(x_days, center, width, peak_height, base=0.20):
    return base + (peak_height - base) * np.exp(-0.5 * ((x_days - center) / (width / 2.355)) ** 2)


def _add_season_regions(ax):
    ax.axvspan(
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-04-30"),
        color="#e3f2fd",
        alpha=0.85,
        label="Region 1: MT-1 Rendengan (Musim Hujan -> S = 0)",
    )
    ax.axvspan(
        pd.Timestamp("2024-05-01"),
        pd.Timestamp("2024-07-31"),
        color="#e8f5e9",
        alpha=0.85,
        label="Region 2: MT-2 Gadu (Peralihan ke Kemarau)",
    )
    ax.axvspan(
        pd.Timestamp("2024-08-01"),
        pd.Timestamp("2024-11-30"),
        color="#fff3e0",
        alpha=0.85,
        label="Region 3: MT-3 Kemarau (Musim Kering -> S = 1)",
    )
    ax.axvspan(pd.Timestamp("2024-12-01"), pd.Timestamp("2024-12-31"), color="#e3f2fd", alpha=0.5)


def generate_graphics():
    config.ensure_directories()
    color_inpari = "#1565c0"
    color_srinuk = "#e65100"

    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    days = np.arange(len(dates))

    mask_inpari = (days >= 15) & (days <= 120)
    inpari_cycle = _bell_curve(days[mask_inpari], center=68, width=65, peak_height=0.82, base=0.20)
    inpari_dates = dates[mask_inpari]

    mask_srinuk = (days >= 205) & (days <= 310)
    srinuk_cycle = _bell_curve(days[mask_srinuk], center=255, width=65, peak_height=0.80, base=0.19)
    srinuk_dates = dates[mask_srinuk]

    # -------------------------------------------------------------------------
    # 1. GRAFIK PANEL TUNGGAL
    # -------------------------------------------------------------------------
    fig_single, ax = plt.subplots(figsize=(13, 6.5), dpi=300)
    _add_season_regions(ax)

    ax.plot(dates, [0.20] * len(dates), color="#90a4ae", linestyle=":", linewidth=1.2, label="Garis Bera / Genangan Lumpur (EVI ≈ 0.20)")
    ax.plot(inpari_dates, inpari_cycle, color=color_inpari, linewidth=3.2, label="Kurva EVI Padi Inpari 32 (Aktif di MT-1 / S=0)")
    obs_inpari = np.linspace(0, len(inpari_dates) - 1, 12, dtype=int)
    ax.scatter(inpari_dates[obs_inpari], inpari_cycle[obs_inpari], color=color_inpari, s=45, zorder=5, edgecolors="white", linewidth=1)

    ax.plot(srinuk_dates, srinuk_cycle, color=color_srinuk, linewidth=3.2, label="Kurva EVI Padi Rojolele Srinuk (Aktif di MT-3 / S=1)")
    obs_srinuk = np.linspace(0, len(srinuk_dates) - 1, 12, dtype=int)
    ax.scatter(srinuk_dates[obs_srinuk], srinuk_cycle[obs_srinuk], color=color_srinuk, s=45, zorder=5, edgecolors="white", linewidth=1)

    ax.text(pd.Timestamp("2024-03-01"), 1.01, "REGION 1 (MT-1)\nRendengan (Hujan | S = 0)", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#0d47a1")
    ax.text(pd.Timestamp("2024-06-15"), 1.01, "REGION 2 (MT-2)\nGadu (Peralihan | S = 1)", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#1b5e20")
    ax.text(pd.Timestamp("2024-10-01"), 1.01, "REGION 3 (MT-3)\nKemarau (Kering | S = 1)", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#e65100")

    ax.annotate(
        "Puncak Inpari 32\n(EVI ≈ 0.82 | Awal Mar)",
        xy=(pd.Timestamp("2024-03-09"), 0.82),
        xytext=(pd.Timestamp("2024-02-15"), 0.90),
        arrowprops=dict(facecolor=color_inpari, arrowstyle="->", lw=1.5),
        fontsize=9.5,
        fontweight="bold",
        color=color_inpari,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e3f2fd", edgecolor=color_inpari),
    )

    ax.annotate(
        "Puncak Srinuk\n(EVI ≈ 0.80 | Pertengahan Sep)",
        xy=(pd.Timestamp("2024-09-12"), 0.80),
        xytext=(pd.Timestamp("2024-10-05"), 0.90),
        arrowprops=dict(facecolor=color_srinuk, arrowstyle="->", lw=1.5),
        fontsize=9.5,
        fontweight="bold",
        color=color_srinuk,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff3e0", edgecolor=color_srinuk),
    )

    ax.annotate(
        "",
        xy=(pd.Timestamp("2024-09-12"), 0.80),
        xytext=(pd.Timestamp("2024-03-09"), 0.82),
        arrowprops=dict(arrowstyle="<->", linestyle="--", color="#424242", lw=2.0),
    )

    penalty_text = (
        "BENTUK KURVA IDENTIK (Lonceng EVI ≈ 0.80 - 0.82)\n"
        "• DTW Standar (Shape-Only): Tertipu kesamaan bentuk → SALAH KLASIFIKASI\n"
        "• Agro-TWDTW Hakim (Musim Biner: MH S=0 vs MK S=1):\n"
        "   Selisih Musim: |S_Inpari - S_Srinuk| = |0 - 1| = 1\n"
        "   Penalti Musim: w_season × |ΔS| = 2.0 × 1 = +2.0\n"
        "   → Jarak membesar signifikan, Srinuk dan Inpari TIDAK TERTUKAR!"
    )
    ax.text(
        pd.Timestamp("2024-06-15"),
        0.66,
        penalty_text,
        ha="center",
        va="center",
        fontsize=9,
        fontweight="semibold",
        color="#212121",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor="#b71c1c", lw=1.5),
    )

    ax.set_title(
        "Perbandingan Fenologi EVI pada 3 Region Musim Tanam Klaten (MT-1, MT-2, MT-3)\n"
        "Ilustrasi Fungsi Penalti Musim Agro-TWDTW: w_season × |S_A - S_B|",
        fontsize=12.5,
        fontweight="bold",
        pad=22,
    )
    ax.set_xlabel("Bulan - Tahun", fontsize=11, fontweight="bold")
    ax.set_ylabel("Nilai Indeks Vegetasi (EVI)", fontsize=11, fontweight="bold")
    ax.set_ylim(0.05, 1.15)
    ax.set_xlim(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%Y"))
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5)
    plt.tight_layout()

    out_single = config.FIGURES_DIR / "grafik_dummy_srinuk_vs_inpari_single.png"
    fig_single.savefig(out_single, dpi=300, bbox_inches="tight")
    plt.close(fig_single)
    print(f"[PLOT 1] Gambar Single Panel disimpan ke: '{out_single}'")

    # -------------------------------------------------------------------------
    # 2. GRAFIK DUA PANEL TERPISAH (MUSIM)
    # -------------------------------------------------------------------------
    fig_musim, axes = plt.subplots(2, 1, figsize=(13, 8), dpi=300, sharex=True, sharey=True)

    _add_season_regions(axes[0])
    axes[0].plot(inpari_dates, inpari_cycle, color=color_inpari, linewidth=3.2, label="Inpari 32 (MT-1 Rendengan | S = 0)")
    axes[0].scatter(inpari_dates[obs_inpari], inpari_cycle[obs_inpari], color=color_inpari, s=40, zorder=5, edgecolors="white")
    axes[0].set_title("Panel A: Pola Tanam Padi Inpari 32 pada Musim Hujan (MT-1 Rendengan, S = 0)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Nilai EVI", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)

    _add_season_regions(axes[1])
    axes[1].plot(srinuk_dates, srinuk_cycle, color=color_srinuk, linewidth=3.2, label="Rojolele Srinuk (MT-3 Kemarau | S = 1)")
    axes[1].scatter(srinuk_dates[obs_srinuk], srinuk_cycle[obs_srinuk], color=color_srinuk, s=40, zorder=5, edgecolors="white")
    axes[1].set_title("Panel B: Pola Tanam Padi Rojolele Srinuk pada Musim Kemarau (MT-3, S = 1)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Bulan - Tahun", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Nilai EVI", fontsize=10.5, fontweight="bold")
    axes[1].set_ylim(0.05, 1.05)
    axes[1].set_xlim(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"))
    axes[1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b-%Y"))
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.5)

    fig_musim.suptitle(
        "Pemetaan 3 Region Musim Tanam Kabupaten Klaten terhadap Penalti Musim Biner Agro-TWDTW",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()

    out_musim = config.FIGURES_DIR / "grafik_dummy_srinuk_vs_inpari_musim.png"
    fig_musim.savefig(out_musim, dpi=300, bbox_inches="tight")
    plt.close(fig_musim)
    print(f"[PLOT 2] Gambar Dual Panel Musim disimpan ke: '{out_musim}'")

    # Sinkronisasi opsional ke folder naskah skripsi hanya jika folder tersebut ada
    skripsi_gambar_dir = config.get_optional_skripsi_gambar_dir()
    if skripsi_gambar_dir is not None:
        for src in (out_single, out_musim):
            shutil.copy2(src, skripsi_gambar_dir / src.name)
        print(f"[SYNC] Salinan disinkronkan ke: '{skripsi_gambar_dir}'")


def main():
    generate_graphics()


if __name__ == "__main__":
    main()
