# TugasAkhir-WebGIS-Srinuk

**Klasifikasi dan Identifikasi Spasial Padi Rojolele Srinuk Menggunakan Agro-Phenological Time-Weighted Dynamic Time Warping (Agro-TWDTW) serta Implementasi WebGIS di Kecamatan Delanggu, Kabupaten Klaten**

- **Penulis:** Muhammad Hakim Ghifari (NPM: `6182201096`)
- **Program Studi:** Teknik Informatika, Fakultas Teknologi Informasi dan Sains (FTIS), Universitas Katolik Parahyangan
- **Tahun:** 2026

---

## Arsitektur & Struktur Repositori

```text
TugasAkhir-WebGIS-Srinuk/
├── index.html                                  # Pengalihan otomatis ke webapp/ (siap GitHub Pages)
├── requirements.txt                            # Dependensi Python pipeline
├── README.md
│
├── pipeline/                                   # Kode pipeline step-by-step (Tahap 01 s.d. 08)
│   ├── config.py                               # Konfigurasi path portabel & parameter utama
│   ├── agro_twdtw.py                           # Implementasi metrik jarak Agro-TWDTW & Savitzky-Golay
│   ├── run_pipeline_lengkap.py                 # Master runner (--all / --step / --force-gee / interaktif)
│   ├── 01_optimasi_parameter_snic.py           # [Tahap 1] Grid search SNIC pada poligon GADM (S=9, m=25)
│   ├── 02_spatial_join_groundtruth.py          # [Tahap 2] Spatial join ground truth (49 klaster, EPSG:32749)
│   ├── 03_ekstraksi_timeseries_2019_2026.py    # [Tahap 3] Ekstraksi deret waktu EVI 2019-2026 (319 tanggal)
│   ├── 04_ekstraksi_siklus_tanam_fenologi.py   # [Tahap 4] Deteksi SOS/POS/EOS/LOS -> 227 siklus tanam
│   ├── 05_pelatihan_evaluasi_model_agro_twdtw.py # [Tahap 5] Evaluasi 6 model (5-Fold CV & GroupKFold)
│   ├── 06_visualisasi_hasil_grafik_skripsi.py  # [Tahap 6] Generasi 4 grafik ilmiah 300 DPI
│   ├── 07_inferensi_spasial_delanggu_webgis.py # [Tahap 7] Inferensi 2019-2025 & pembundel WebGIS + WebApp
│   └── 08_visualisasi_dummy_fenologi_3musim.py # [Tahap 8] Grafik ilustrasi 3 musim tanam Klaten
│
├── webapp/                                     # Aplikasi WebGIS modular (HTML5 + JS + Tailwind + Leaflet + Chart.js)
│   ├── index.html                              # Antarmuka SRINUK-GIS
│   ├── css/styles.css                          # Gaya peta Leaflet & tema gelap
│   ├── js/app.js                               # Logika peta, grafik fenologi, Yield Simulator, & ekspor
│   └── data/srinuk_payload.json                # Payload spasial & prediksi multi-tahun (2019-2025)
│
├── data/
│   ├── raw/                                    # 22 berkas GeoJSON survei lapangan & non-sawah
│   ├── spatial/                                # Poligon SNIC optimal (2.530 klaster) & 26 kec. GADM 4.1
│   └── processed/                              # Dataset siklus tanam, matriks EVI, & cache prediksi 2019-2025
│
└── outputs/
    ├── *.csv                                   # Rekap SNIC, benchmark model, & ringkasan panen 2019-2025
    ├── delanggu_predictions_2024_mk.geojson    # Poligon prediksi sebaran MK 2024
    ├── webgis_srinuk_klaten.html               # Versi WebGIS bundel tunggal mandiri (bisa dibuka offline)
    ├── models/agro_twdtw_bundle.joblib         # Model Agro-TWDTW terlatih
    └── figures/                                # 13 grafik evaluasi & confusion matrix resmi (300 DPI)
```

---

## Ringkasan Hasil Penelitian

- **Segmentasi OBIA SNIC (Batas GADM 4.1 Delanggu):** Parameter optimal `size = 9`, `compactness = 25` (`score = 0,281759`), membentuk **2.530 klaster unik** seluas **2.036,13 Ha** (`99,47%` luas GADM Delanggu, `0%` *spillover*), mereduksi dimensi piksel sebesar **98,76%**.
- **Dataset Siklus Tanam (2019–2026):** `319` tanggal akuisisi satelit murni (`807.070` baris observasi) pada `49` klaster terverifikasi lapangan menghasilkan **227 siklus tanam bersih** (`77` Rojolele Srinuk ditanam `100%` di Musim Kemarau; `150` Inpari 32 didominasi `88,0%` Musim Hujan).

### Benchmark Model Klasifikasi Tahap 2 (*Stratified 5-Fold CV*, 227 Siklus)

| No | Model Klasifikasi | Akurasi | Weighted F1 | Srinuk Precision | Srinuk Recall | Srinuk F1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | KNN-DTW Standar (Baseline Vico) | 55,95% | 54,51% | 31,15% | 24,68% | 27,54% |
| 2 | KNN-Euclidean (`k=5`) | 54,19% | 52,45% | 27,12% | 20,78% | 23,53% |
| 3 | Random Forest (Kurva Saja) | 60,35% | 56,75% | 34,88% | 19,48% | 25,00% |
| 4 | Random Forest + Metrik Fenologi | 59,03% | 55,15% | 30,95% | 16,88% | 21,85% |
| 5 | Random Forest Agro-Fenologi | 85,90% | 85,58% | 84,62% | 71,43% | 77,46% |
| 6 | **Agro-TWDTW (Diusulkan)** | **90,31%** | **90,47%** | **80,22%** | **94,81%** | **86,90%** |

- **Uji Ketahanan Anti-Kebocoran (`StratifiedGroupKFold` per `cluster_id`):** Agro-TWDTW mencapai akurasi **89,43%** (*Weighted F1* **89,59%**, *Recall* Srinuk **92,21%**).
- **Inferensi Spasial Delanggu (MK 2024):** Rojolele Srinuk **305 klaster** (**212,77 Ha** / `25,4%` sawah, estimasi **1.595,8 ton GKG** atau **1.037,2 ton beras**), Inpari 32 **770 klaster** (`625,19 Ha`), Non-Sawah **1.455 klaster** (`1.198,17 Ha`).

---

## Cara Menjalankan Aplikasi WebGIS (SRINUK-GIS)

### Opsi 1 — Menjalankan WebApp Modular (`webapp/`) via Server Lokal
```bash
python -m http.server 8000
```
Buka di browser: `http://localhost:8000/webapp/` *(atau langsung dari root `http://localhost:8000/`)*.

### Opsi 2 — Membuka Langsung Offline Tanpa Server
Klik dua kali berkas [outputs/webgis_srinuk_klaten.html](outputs/webgis_srinuk_klaten.html) di browser mana saja.

---

## Cara Menjalankan Pipeline Step-by-Step (Python)

1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan seluruh tahapan (`01` s.d. `08`) secara berurutan menggunakan cache data lokal:
   ```bash
   python pipeline/run_pipeline_lengkap.py --all
   ```
3. Atau jalankan tahapan tertentu saja (contoh Tahap 5 atau 7):
   ```bash
   python pipeline/run_pipeline_lengkap.py --step 5
   python pipeline/run_pipeline_lengkap.py --step 7
   ```
*(Untuk ekstraksi ulang langsung ke Google Earth Engine, instal `earthengine-api` dan `geemap`, lalu tambahkan flag `--force-gee`.)*
