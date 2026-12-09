"""Membangun fitur grid-mingguan dari data harian NASA POWER dan deteksi SiPongi.

Definisinya mengikuti dua langkah di proyek sains data (KarthulaEarlierNotifier):
data_understanding_preparation.ipynb (sel 35, 37, 41) dan build_final_ml_dataset.ipynb.
Perbedaan yang disengaja: lag dan jendela 4 minggu dihitung menurut kalender (minggu ke-k
sebelumnya), bukan menurut baris. Hasilnya identik bila data harian lengkap, dan tidak
diam-diam melompati minggu yang hilang bila data harian berlubang.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .skema import FITUR, KOLOM_CUACA_HARIAN, KOLOM_DETEKSI, MINGGU_PER_TAHUN, TARGET

SATU_MINGGU = pd.Timedelta(weeks=1)


def _cek_kolom(df: pd.DataFrame, kolom: list[str], nama: str) -> None:
    hilang = [k for k in kolom if k not in df.columns]
    if hilang:
        raise ValueError(f"{nama}: kolom wajib tidak ditemukan: {hilang}")


def hitung_titik_panas_harian(deteksi: pd.DataFrame) -> pd.DataFrame:
    """Jumlah deteksi per grid per tanggal UTC. Satu baris deteksi = satu titik panas."""
    _cek_kolom(deteksi, KOLOM_DETEKSI, "deteksi")
    d = deteksi[KOLOM_DETEKSI].dropna().copy()
    d["POWER_Grid_ID"] = d["POWER_Grid_ID"].astype("string").str.strip()
    d["NASA_Date_UTC"] = pd.to_datetime(d["NASA_Date_UTC"])
    return d.groupby(KOLOM_DETEKSI).size().rename("hotspot_count").reset_index()


def bangun_fitur_mingguan(cuaca_harian: pd.DataFrame, deteksi: pd.DataFrame) -> pd.DataFrame:
    """Kembalikan satu baris per grid per minggu fitur lengkap (7 hari).

    Kolom keluaran: POWER_Grid_ID, week_start, target_week_start, 18 kolom FITUR, dan TARGET.
    TARGET bernilai NaN bila minggu target belum tersedia (baris untuk prakiraan).
    Baris yang fiturnya belum lengkap (misalnya empat minggu pertama data) dibuang.
    """
    _cek_kolom(cuaca_harian, KOLOM_CUACA_HARIAN, "cuaca_harian")
    c = cuaca_harian[KOLOM_CUACA_HARIAN].copy()
    c["POWER_Grid_ID"] = c["POWER_Grid_ID"].astype("string").str.strip()
    c["NASA_Date_UTC"] = pd.to_datetime(c["NASA_Date_UTC"])
    if c.duplicated(["POWER_Grid_ID", "NASA_Date_UTC"]).any():
        raise ValueError("cuaca_harian: ada pasangan grid-tanggal ganda.")

    koordinat = c[["POWER_Grid_ID", "POWER_Grid_Latitude", "POWER_Grid_Longitude"]].drop_duplicates()
    if koordinat["POWER_Grid_ID"].duplicated().any():
        raise ValueError("cuaca_harian: satu POWER_Grid_ID memiliki lebih dari satu koordinat.")

    # Hari tanpa catatan deteksi dianggap nol, sama dengan ASSUME_NO_RECORD_MEANS_ZERO di proyek asal.
    harian = c.merge(hitung_titik_panas_harian(deteksi), on=KOLOM_DETEKSI, how="left", validate="one_to_one")
    harian["hotspot_count"] = harian["hotspot_count"].fillna(0).astype("int64")
    harian["week_start"] = harian["NASA_Date_UTC"] - pd.to_timedelta(harian["NASA_Date_UTC"].dt.day_of_week, unit="D")

    mingguan = harian.groupby(["POWER_Grid_ID", "week_start"], sort=True).agg(
        n_calendar_days=("NASA_Date_UTC", "nunique"),
        temperature_mean_week=("T2M", "mean"),
        temperature_max_week=("T2M_MAX", "max"),
        temperature_min_week=("T2M_MIN", "min"),
        humidity_mean_week=("RH2M", "mean"),
        rainfall_sum_week=("PRECTOTCORR", lambda s: s.sum(min_count=7)),
        wind_speed_mean_week=("WS10M", "mean"),
        solar_radiation_mean_week=("ALLSKY_SFC_SW_DWN", "mean"),
        hotspot_count_week=("hotspot_count", "sum"),
    ).reset_index()
    mingguan = mingguan[mingguan["n_calendar_days"].eq(7)].drop(columns="n_calendar_days")

    # Lengkapi kalender mingguan setiap grid agar pergeseran = pergeseran waktu, bukan baris.
    def ke_kalender(g: pd.DataFrame) -> pd.DataFrame:
        idx = pd.date_range(g["week_start"].min(), g["week_start"].max(), freq="7D")
        return g.set_index("week_start").reindex(idx).rename_axis("week_start")

    potongan = []
    for grid, g in mingguan.groupby("POWER_Grid_ID", sort=True):
        k = ke_kalender(g.drop(columns="POWER_Grid_ID"))
        for lag in (1, 2, 4):
            k[f"hotspot_lag_{lag}w"] = k["hotspot_count_week"].shift(lag)
        k["rainfall_sum_4w_including_current"] = k["rainfall_sum_week"].rolling(4, min_periods=4).sum()
        k["temperature_mean_4w_including_current"] = k["temperature_mean_week"].rolling(4, min_periods=4).mean()
        k["humidity_mean_4w_including_current"] = k["humidity_mean_week"].rolling(4, min_periods=4).mean()
        k[TARGET] = k["hotspot_count_week"].shift(-1)
        k["POWER_Grid_ID"] = grid
        potongan.append(k.reset_index())
    hasil = pd.concat(potongan, ignore_index=True)

    hasil = hasil.merge(koordinat, on="POWER_Grid_ID", how="left", validate="many_to_one").rename(
        columns={"POWER_Grid_Latitude": "grid_latitude", "POWER_Grid_Longitude": "grid_longitude"})
    hasil["target_week_start"] = hasil["week_start"] + SATU_MINGGU
    minggu_iso = hasil["target_week_start"].dt.isocalendar().week.astype("int64")
    hasil["target_week_sin"] = np.sin(2 * np.pi * (minggu_iso - 1) / MINGGU_PER_TAHUN)
    hasil["target_week_cos"] = np.cos(2 * np.pi * (minggu_iso - 1) / MINGGU_PER_TAHUN)

    hasil = hasil.dropna(subset=FITUR).copy()
    for k in ["hotspot_count_week", "hotspot_lag_1w", "hotspot_lag_2w", "hotspot_lag_4w"]:
        hasil[k] = hasil[k].astype("int64")
    kolom = ["POWER_Grid_ID", "week_start", "target_week_start", *FITUR, TARGET]
    return hasil[kolom].sort_values(["target_week_start", "POWER_Grid_ID"]).reset_index(drop=True)


def cari_periode_kosong(deteksi: pd.DataFrame, mulai: str, selesai: str, min_hari: int = 14,
                        kolom_tanggal: str = "NASA_Date_UTC") -> list[dict]:
    """Periode >= min_hari berturut-turut tanpa satu pun deteksi nasional.

    Aturan yang sama dengan notebook (sel 14, memakai kolom Tanggal WIB). Karhutla di Indonesia
    hampir tidak pernah nol secara nasional selama dua minggu, sehingga periode seperti ini
    dianggap data hilang.
    """
    _cek_kolom(deteksi, [kolom_tanggal], "deteksi")
    tanggal = pd.to_datetime(deteksi[kolom_tanggal]).dt.normalize()
    harian = tanggal.value_counts().reindex(pd.date_range(mulai, selesai), fill_value=0).sort_index()
    nol = harian[harian.eq(0)].index.to_series()
    if nol.empty:
        return []
    blok = (nol.diff() != pd.Timedelta(days=1)).cumsum()
    runs = nol.groupby(blok.values).agg(["min", "max", "count"])
    runs = runs[runs["count"] >= min_hari]
    return [{"mulai": str(r["min"].date()), "selesai": str(r["max"].date()), "hari": int(r["count"])}
            for _, r in runs.iterrows()]


def kena_periode_kosong(df: pd.DataFrame, periode: list[dict]) -> pd.Series:
    """True bila jendela data sebuah baris (4 minggu riwayat s.d. akhir minggu target) menyentuh periode kosong.

    Jendela ini sama dengan aturan pengeluaran baris pada notebook (sel 16).
    """
    if "week_start" not in df.columns or not periode:
        return pd.Series(False, index=df.index)
    week_start = pd.to_datetime(df["week_start"])
    awal = week_start - pd.Timedelta(weeks=4)
    akhir = week_start + SATU_MINGGU + pd.Timedelta(days=6)
    kena = pd.Series(False, index=df.index)
    for p in periode:
        kena |= (awal <= pd.Timestamp(p["selesai"])) & (akhir >= pd.Timestamp(p["mulai"]))
    return kena
