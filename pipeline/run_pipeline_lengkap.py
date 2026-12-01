"""
run_pipeline_lengkap.py
=======================
MASTER RUNNER PIPELINE TUGAS AKHIR (PORTABLE & SELF-CONTAINED)
Identifikasi Spasial Padi Rojolele Srinuk Menggunakan Agro-TWDTW di Kecamatan Delanggu
Penulis: Muhammad Hakim Ghifari (FTIS UNPAR)

PENGGUNAAN:
-----------
- Interaktif (tanpa argumen):
    python run_pipeline_lengkap.py
- Non-interaktif seluruh tahapan (mode offline dari cache):
    python run_pipeline_lengkap.py --all
- Non-interaktif tahapan tertentu:
    python run_pipeline_lengkap.py --step 5
- Jalankan ulang ekstraksi langsung dari Google Earth Engine:
    python run_pipeline_lengkap.py --all --force-gee
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

import config

config.configure_console_utf8()

GEE_SUPPORTED_STEPS = {"1", "3", "7"}
KECAMATAN_SUPPORTED_STEPS = {"1", "3", "7"}
RECOMPUTE_SUPPORTED_STEPS = {"7"}

PIPELINE_SCRIPTS = [
    ("1", "01_optimasi_parameter_snic.py", "Optimasi Parameter SNIC Berbasis Poligon GADM (S=9, m=25)"),
    ("2", "02_spatial_join_groundtruth.py", "Pelabelan Klaster Survei Lapangan BPS/DKPP"),
    ("3", "03_ekstraksi_timeseries_2019_2026.py", "Ekstraksi Deret Waktu Murni 2019-2026 (Sentinel-2 + Landsat)"),
    ("4", "04_ekstraksi_siklus_tanam_fenologi.py", "Ekstraksi Siklus Tanam Bersih (SOS, POS, EOS, LOS, Musim)"),
    ("5", "05_pelatihan_evaluasi_model_agro_twdtw.py", "Pelatihan & Evaluasi Tahap 1 + 6 Model Tahap 2 (Agro-TWDTW)"),
    ("6", "06_visualisasi_hasil_grafik_skripsi.py", "Pembuatan Seluruh Grafik Ilmiah Buku Skripsi (300 DPI)"),
    ("7", "07_inferensi_spasial_delanggu_webgis.py", "Inferensi Multi-Tahun & Dashboard WebGIS SRINUK-GIS"),
    ("8", "08_visualisasi_dummy_fenologi_3musim.py", "Pembuatan Grafik Dummy Fenologi 3 Region Musim Tanam Klaten"),
]


def print_header():
    print("=" * 78)
    print("       PIPELINE FINAL PENELITIAN TUGAS AKHIR - FTIS UNPAR (2026)")
    print("  Identifikasi Spasial Padi Rojolele Srinuk Berbasis Agro-Phenological TWDTW")
    print(f"  Direktori Pipeline: {config.BASE_DIR}")
    print("=" * 78)


def run_script(step_key, script_name, description, force_gee=False, kecamatan=config.DEFAULT_KECAMATAN, recompute=False):
    script_path = config.PIPELINE_DIR / script_name
    cmd = [sys.executable, str(script_path)]
    if kecamatan and step_key in KECAMATAN_SUPPORTED_STEPS:
        cmd.extend(["--kecamatan", kecamatan])
    if force_gee and step_key in GEE_SUPPORTED_STEPS:
        cmd.append("--force-gee")
    if recompute and step_key in RECOMPUTE_SUPPORTED_STEPS:
        cmd.append("--recompute")

    print(f"\n>>> [EKSEKUSI] Menjalankan {script_name}...")
    print(f"    Deskripsi: {description}")
    if kecamatan and step_key in KECAMATAN_SUPPORTED_STEPS:
        print(f"    Kecamatan: {kecamatan}")
    if force_gee and step_key in GEE_SUPPORTED_STEPS:
        print("    Mode     : --force-gee (Live Google Earth Engine)")
    print("-" * 78)

    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(config.BASE_DIR))
    durasi = time.time() - t0
    if result.returncode == 0:
        print(f"[SUKSES] {script_name} selesai dalam {durasi:.1f} detik.\n")
        return True

    print(f"[GAGAL] {script_name} terhenti dengan kode keluar {result.returncode}.\n")
    return False


def run_all(force_gee=False, kecamatan=config.DEFAULT_KECAMATAN, recompute=False):
    print("\n[MULAI] Menjalankan seluruh pipeline secara berurutan...")
    for key, script, desc in PIPELINE_SCRIPTS:
        if not run_script(key, script, desc, force_gee=force_gee, kecamatan=kecamatan, recompute=recompute):
            print(f"[PERINGATAN] Pipeline dihentikan pada {script}.")
            return 1
    print("\n" + "=" * 78)
    print(" SELURUH PIPELINE SELESAI DIEKSEKUSI SECARA LENGKAP!")
    print("=" * 78)
    return 0


def run_single(step_key, force_gee=False, kecamatan=config.DEFAULT_KECAMATAN, recompute=False):
    for key, script, desc in PIPELINE_SCRIPTS:
        if key == str(step_key):
            return 0 if run_script(key, script, desc, force_gee=force_gee, kecamatan=kecamatan, recompute=recompute) else 1
    print(f"[ERROR] Nomor tahapan '{step_key}' tidak dikenal (pilih 1-8).")
    return 1


def main():
    parser = argparse.ArgumentParser(description="Master Runner Pipeline Tugas Akhir Agro-TWDTW")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Jalankan seluruh tahapan 01 s.d. 08 secara berurutan.")
    group.add_argument("--step", type=str, choices=[k for k, _, _ in PIPELINE_SCRIPTS], help="Jalankan satu tahapan spesifik (1-8).")
    parser.add_argument("--kecamatan", type=str, default=config.DEFAULT_KECAMATAN, help="Nama kecamatan GADM Klaten (default: Delanggu).")
    parser.add_argument("--force-gee", action="store_true", help="Paksa ekstraksi ulang ke Google Earth Engine pada Tahap 1, 3, 7.")
    parser.add_argument("--recompute", action="store_true", help="Hitung ulang prediksi multi-tahun pada Tahap 7.")
    args = parser.parse_args()

    print_header()

    if args.all:
        sys.exit(run_all(force_gee=args.force_gee, kecamatan=args.kecamatan, recompute=args.recompute))
    if args.step:
        sys.exit(run_single(args.step, force_gee=args.force_gee, kecamatan=args.kecamatan, recompute=args.recompute))

    print("PILIHAN MENU EKSEKUSI:")
    print("  [0] Jalankan SELURUH Tahapan Pipeline (01 s.d. 08 secara berurutan)")
    for key, script, desc in PIPELINE_SCRIPTS:
        print(f"  [{key}] {script:<42} : {desc}")
    print("  [q] Keluar")
    print("=" * 78)

    choice = input("Masukkan nomor pilihan [0-8/q]: ").strip().lower()
    if choice == "0":
        sys.exit(run_all(force_gee=args.force_gee, kecamatan=args.kecamatan, recompute=args.recompute))
    if choice in {k for k, _, _ in PIPELINE_SCRIPTS}:
        sys.exit(run_single(choice, force_gee=args.force_gee, kecamatan=args.kecamatan, recompute=args.recompute))
    print("Keluar dari pipeline.")


if __name__ == "__main__":
    main()
