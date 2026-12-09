"""Memuat artefak model dan menjalankan inferensi dengan validasi input."""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .fitur import kena_periode_kosong
from .skema import (AMBANG_HUJAN_WASPADA_MM, BERKAS_KARTU, BERKAS_MODEL, FITUR, FITUR_HITUNGAN,
                    FOLDER_MODEL, KOLOM_IDENTITAS, MINGGU_PER_TAHUN)


class PeringatanInput(UserWarning):
    """Input sah tetapi berada di luar kondisi data latih; prediksi perlu ditafsirkan hati-hati."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


@dataclass
class HasilValidasi:
    data: pd.DataFrame                      # fitur numerik, urutan kolom sesuai FITUR
    peringatan: list[str] = field(default_factory=list)


class ModelTitikPanas:
    """Prakiraan jumlah titik panas minggu berikutnya per grid NASA POWER.

    Contoh:
        model = ModelTitikPanas.muat()
        hasil = model.prediksi_tabel(fitur_df)
    """

    def __init__(self, booster: xgb.Booster, kartu: dict):
        self.booster = booster
        self.kartu = kartu
        self.fitur = list(kartu["fitur"])
        if self.fitur != FITUR:
            raise ValueError("Urutan fitur pada kartu model berbeda dengan skema paket.")

    @classmethod
    def muat(cls, folder: str | Path = FOLDER_MODEL) -> "ModelTitikPanas":
        folder = Path(folder)
        kartu = json.loads((folder / BERKAS_KARTU).read_text(encoding="utf-8"))
        berkas = folder / kartu["artefak"]["berkas"]
        if sha256(berkas) != kartu["artefak"]["sha256"]:
            raise ValueError(f"Checksum {berkas.name} tidak cocok dengan kartu model; artefak berubah atau rusak.")
        booster = xgb.Booster()
        booster.load_model(berkas)
        if booster.num_boosted_rounds() != kartu["pelatihan"]["jumlah_pohon"]:
            raise ValueError("Jumlah pohon pada artefak tidak sesuai kartu model.")
        if list(booster.feature_names or []) != kartu["fitur"]:
            raise ValueError("Nama fitur pada artefak tidak sesuai kartu model.")
        return cls(booster, kartu)

    # ------------------------------------------------------------------ validasi
    def validasi(self, df: pd.DataFrame) -> HasilValidasi:
        """Tolak input yang tidak dapat diprediksi; beri peringatan untuk input di luar data latih."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input harus pandas.DataFrame.")
        if df.empty:
            raise ValueError("Input kosong.")
        hilang = [k for k in self.fitur if k not in df.columns]
        if hilang:
            raise ValueError(f"Kolom fitur tidak ditemukan: {hilang}")

        x = df[self.fitur].apply(pd.to_numeric, errors="coerce")
        tak_angka = [k for k in self.fitur if x[k].isna().any() and not df[k].isna().any()]
        if tak_angka:
            raise ValueError(f"Kolom berisi nilai bukan angka: {tak_angka}")
        kosong = x.columns[~np.isfinite(x.to_numpy(dtype=float)).all(axis=0)].tolist()
        if kosong:
            raise ValueError(f"Kolom berisi nilai kosong/NaN/inf: {kosong}. Model dilatih tanpa imputasi.")
        for k in FITUR_HITUNGAN:
            if (x[k] < 0).any():
                raise ValueError(f"Kolom {k} berisi nilai negatif.")
            if not np.allclose(x[k], np.round(x[k])):
                raise ValueError(f"Kolom {k} harus bilangan bulat (jumlah deteksi).")

        peringatan: list[str] = []
        norma = x["target_week_sin"] ** 2 + x["target_week_cos"] ** 2
        if not np.allclose(norma, 1.0, atol=1e-6):
            raise ValueError("target_week_sin/cos tidak konsisten (sin^2 + cos^2 harus 1).")
        if "target_week_start" in df.columns:
            minggu = pd.to_datetime(df["target_week_start"]).dt.isocalendar().week.astype("int64")
            sudut = 2 * np.pi * (minggu - 1) / MINGGU_PER_TAHUN
            if not (np.allclose(np.sin(sudut), x["target_week_sin"], atol=1e-6)
                    and np.allclose(np.cos(sudut), x["target_week_cos"], atol=1e-6)):
                raise ValueError("target_week_sin/cos tidak sesuai dengan target_week_start.")

        rentang = self.kartu["rentang_fitur_latih"]
        luar = {k: int(((x[k] < rentang[k]["min"]) | (x[k] > rentang[k]["max"])).sum()) for k in self.fitur}
        luar = {k: n for k, n in luar.items() if n}
        if luar:
            peringatan.append(f"Nilai di luar rentang data latih (jumlah baris per fitur): {luar}")
        if "POWER_Grid_ID" in df.columns:
            asing = sorted(set(df["POWER_Grid_ID"].astype(str)) - set(self.kartu["grid_dikenal"]))
            if asing:
                peringatan.append(f"{len(asing)} grid tidak ada di data latih, contoh: {asing[:3]}")
        for p in peringatan:
            warnings.warn(p, PeringatanInput, stacklevel=3)
        return HasilValidasi(x.astype("float64"), peringatan)

    # ----------------------------------------------------------------- prediksi
    def prediksi(self, df: pd.DataFrame) -> np.ndarray:
        """Jumlah titik panas yang diharapkan pada minggu berikutnya (>= 0), satu nilai per baris."""
        x = self.validasi(df).data
        dm = xgb.DMatrix(x, feature_names=self.fitur)
        return np.clip(self.booster.predict(dm), 0, None)

    def prediksi_tabel(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prediksi beserta kolom bantu keputusan.

        peringkat_prioritas: 1 = grid dengan prakiraan tertinggi pada minggu target yang sama.
        Laporan merekomendasikan model dipakai untuk mengurutkan grid prioritas, bukan untuk
        mengumumkan jumlah pasti, karena model meremehkan lonjakan mendadak.
        """
        hasil = df[[k for k in KOLOM_IDENTITAS if k in df.columns]].copy()
        hasil["prediksi_titik_panas"] = self.prediksi(df)
        kunci = "target_week_start" if "target_week_start" in hasil.columns else None
        urut = hasil.groupby(kunci)["prediksi_titik_panas"] if kunci else hasil["prediksi_titik_panas"]
        hasil["peringkat_prioritas"] = urut.rank(ascending=False, method="first").astype("int64")
        hasil["hujan_4mgg_mm"] = pd.to_numeric(df["rainfall_sum_4w_including_current"])
        hasil["grid_waspada_hujan"] = hasil["hujan_4mgg_mm"] <= AMBANG_HUJAN_WASPADA_MM
        hasil["data_tidak_lengkap"] = kena_periode_kosong(df, self.kartu.get("periode_kosong", []))
        return hasil
