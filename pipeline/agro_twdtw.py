"""
agro_twdtw.py
=============
Modul algoritma inti dan metrik jarak Agro-Phenological Time-Weighted
Dynamic Time Warping (Agro-TWDTW) serta fungsi penghalusan Savitzky-Golay.

Ditempatkan dalam modul terpisah yang dapat diimpor secara konsisten oleh
Tahap 04, Tahap 05, dan Tahap 07 sehingga objek model yang diserialisasi
dengan `joblib` dapat dimuat ulang dengan aman di mesin/direktori mana saja.
"""

from scipy.signal import savgol_filter
from tslearn.metrics import dtw
from tslearn.utils import to_time_series


def smooth_series(series, window_length=9, polyorder=2):
    """
    Menghaluskan deret waktu indeks vegetasi EVI menggunakan penapis Savitzky-Golay.

    Parameters
    ----------
    series : array-like
        Vektor nilai EVI mentah hasil interpolasi.
    window_length : int
        Lebar jendela lokal (otomatis disesuaikan menjadi bilangan ganjil).
    polyorder : int
        Derajat polinomial pencocokan lokal (default d=2).
    """
    if len(series) < window_length:
        return series
    if window_length % 2 == 0:
        window_length += 1
    return savgol_filter(series, window_length=window_length, polyorder=polyorder)


class FastDTWWrapper:
    """
    Metrik jarak DTW standar berkendala Sakoe-Chiba (Baseline Vico Pratama, 2025).
    """

    def __init__(self, radius=4):
        self.radius = radius

    def __call__(self, x, y):
        tx = to_time_series(x)
        ty = to_time_series(y)
        return dtw(tx, ty, global_constraint="sakoe_chiba", sakoe_chiba_radius=self.radius)


class AgroDTWMetric:
    """
    Metrik jarak Agro-Phenological Time-Weighted Dynamic Time Warping (Agro-TWDTW):

        D_agro(A, B) = D_DTW(C_A, C_B) + w_season * |S_A - S_B| + w_los * |z(LOS_A) - z(LOS_B)|

    Struktur vektor input berdimensi 22:
    - Indeks 0..19 : 20 titik kurva EVI ternormalisasi (0% s.d. 100% siklus).
    - Indeks 20    : Indikator biner musim tanam (1.0 = Kemarau/MK, 0.0 = Hujan/MH).
    - Indeks 21    : Z-score durasi siklus tanam (Length of Season / LOS).
    """

    def __init__(self, radius=4, w_season=2.0, w_los=0.3):
        self.radius = radius
        self.w_season = w_season
        self.w_los = w_los

    def __call__(self, a, b):
        curve_a = to_time_series(a[:20])
        curve_b = to_time_series(b[:20])
        d_dtw = dtw(curve_a, curve_b, global_constraint="sakoe_chiba", sakoe_chiba_radius=self.radius)
        d_season = abs(a[20] - b[20]) * self.w_season
        d_los = abs(a[21] - b[21]) * self.w_los
        return d_dtw + d_season + d_los
