"""Kontrak data model prakiraan titik panas: nama fitur, target, lokasi artefak.

Satu baris input = satu grid NASA POWER pada satu minggu fitur (Senin s.d. Minggu, tanggal UTC).
Model memprakirakan jumlah deteksi titik panas SiPongi pada minggu berikutnya di grid tersebut.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDER_MODEL = ROOT / "models"
BERKAS_MODEL = "xgb_titik_panas.json"
BERKAS_KARTU = "model_card.json"

# Urutan ini mengikuti data/raw/ml_final_dataset_manifest.json dan wajib sama saat inferensi.
FITUR = [
    "temperature_mean_week",
    "temperature_max_week",
    "temperature_min_week",
    "humidity_mean_week",
    "rainfall_sum_week",
    "wind_speed_mean_week",
    "solar_radiation_mean_week",
    "hotspot_count_week",
    "hotspot_lag_1w",
    "hotspot_lag_2w",
    "hotspot_lag_4w",
    "rainfall_sum_4w_including_current",
    "temperature_mean_4w_including_current",
    "humidity_mean_4w_including_current",
    "target_week_sin",
    "target_week_cos",
    "grid_latitude",
    "grid_longitude",
]
TARGET = "target_hotspot_next_week"

# Fitur hitungan harus bilangan bulat tidak negatif.
FITUR_HITUNGAN = ["hotspot_count_week", "hotspot_lag_1w", "hotspot_lag_2w", "hotspot_lag_4w"]

# Kolom identitas yang diteruskan apa adanya ke keluaran bila tersedia.
KOLOM_IDENTITAS = ["POWER_Grid_ID", "week_start", "target_week_start"]

# Sama dengan build_final_ml_dataset: minggu ISO target dipetakan ke lingkaran setahun.
MINGGU_PER_TAHUN = 52.1775

# Kolom data harian yang dibutuhkan pembangun fitur.
KOLOM_CUACA_HARIAN = [
    "POWER_Grid_ID", "POWER_Grid_Latitude", "POWER_Grid_Longitude", "NASA_Date_UTC",
    "T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "WS10M", "ALLSKY_SFC_SW_DWN",
]
KOLOM_DETEKSI = ["POWER_Grid_ID", "NASA_Date_UTC"]

# Ambang aturan grid waspada pada laporan (subbab 6.4): curah hujan empat minggu <= 50 mm.
AMBANG_HUJAN_WASPADA_MM = 50.0
